// Copyright 2023 Greptime Team
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! D2H (Device-to-Host) streaming index builder.
//!
//! This module contains the logic for building inverted indexes directly from
//! GPU-compacted data streamed to host memory, avoiding the disk round-trip.
//!
//! It is retained for future compaction and index-fusion work and is
//! intentionally not registered as a module.

use std::sync::Arc;

use common_error::ext::{BoxedError, PlainError};
use common_error::status_code::StatusCode;
use datatypes::vectors::{Int64Vector, UInt8Vector, UInt64Vector};

use crate::compaction::gpu_compactor::{
    CUDF_TYPE_ID_STRING, GPU_ERR_BUF_LEN, GpuD2hChunkHandle, StreamingWriteHandle,
    gpu_d2h_chunk_column_data, gpu_d2h_chunk_column_offsets, gpu_d2h_chunk_column_type,
    gpu_d2h_chunk_destroy, gpu_d2h_chunk_num_columns, gpu_d2h_chunk_num_rows,
    gpu_job_d2h_next_chunk,
};
use crate::error::Result;
use crate::read::Batch;
use crate::sst::index::{IndexOutput, Indexer, IndexerBuilder, IndexerBuilderImpl};

/// Build all indexes from streaming D2H data, avoiding the disk round-trip.
/// The parquet write runs concurrently in a background C++ thread.
pub async fn build_indexes_from_streaming_d2h(
    indexer_builder: &IndexerBuilderImpl,
    file_id: store_api::storage::FileId,
    d2h_handle: StreamingWriteHandle,
) -> Result<IndexOutput> {
    let mut indexer: Indexer = IndexerBuilder::build(indexer_builder, file_id).await;

    // D2H stream loop: get chunks, group by PK, feed Batches to Indexer.
    // We buffer a partial PK group that spans chunk boundaries.
    // NOTE: Tag inverted index only needs PK + timestamp + sequence + op_type.
    // Field columns are not part of the inverted index, so they are intentionally
    // omitted from the carry buffers and Batch construction.
    let mut carry_pk: Vec<u8> = Vec::new();
    let mut carry_timestamps: Vec<i64> = Vec::new();
    let mut carry_sequences: Vec<u64> = Vec::new();
    let mut carry_op_types: Vec<u8> = Vec::new();

    let mut err_buf = [0i8; GPU_ERR_BUF_LEN];
    loop {
        let mut chunk_handle = GpuD2hChunkHandle(std::ptr::null_mut());
        let ret = unsafe {
            gpu_job_d2h_next_chunk(
                d2h_handle,
                &mut chunk_handle,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if ret == 1 {
            break; // No more data
        }
        if ret != 0 {
            let msg = unsafe {
                std::ffi::CStr::from_ptr(err_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };
            indexer.abort().await;
            return Err(crate::error::Error::External {
                source: BoxedError::new(PlainError::new(msg, StatusCode::Internal)),
                context: "gpu_job_d2h_next_chunk failed".to_string(),
                location: snafu::location!(),
            });
        }
        if chunk_handle.0.is_null() {
            break;
        }

        // Process the chunk: extract PK groups and build Batches.
        let num_rows = unsafe { gpu_d2h_chunk_num_rows(chunk_handle) } as usize;
        let num_cols = unsafe { gpu_d2h_chunk_num_columns(chunk_handle) } as usize;
        if num_rows == 0 || num_cols == 0 {
            unsafe { gpu_d2h_chunk_destroy(chunk_handle) };
            continue;
        }

        // Column layout: [field0..fieldN, time, pk, seq, op_type]
        // pk_idx = num_cols - 3, time_idx = num_cols - 4,
        // seq_idx = num_cols - 2, op_idx = num_cols - 1
        let pk_idx = (num_cols - 3) as i32;
        let time_idx = (num_cols - 4) as i32;
        let seq_idx = (num_cols - 2) as i32;
        let op_idx = (num_cols - 1) as i32;
        let num_fields = num_cols - 4;

        // Read PK column (string type: offsets + data).
        let pk_offsets = chunk_offsets(chunk_handle, pk_idx).unwrap_or_default();
        let pk_data = chunk_data(chunk_handle, pk_idx).unwrap_or_default();

        // Read fixed-size columns as byte slices.
        let time_data = chunk_data(chunk_handle, time_idx).unwrap_or_default();
        let seq_data = chunk_data(chunk_handle, seq_idx).unwrap_or_default();
        let op_data = chunk_data(chunk_handle, op_idx).unwrap_or_default();

        // Reinterpret byte slices as typed slices.
        // SAFETY: cudf D2H copies data from device buffers which may not
        // be aligned to i64/u64 boundaries.  Use try_cast_slice with a
        // fallback to element-wise conversion if alignment check fails.
        let timestamps: Vec<i64> = bytemuck::try_cast_slice(&time_data)
            .map(|s: &[i64]| s.to_vec())
            .unwrap_or_else(|e| {
                // Fallback: reconstruct aligned data from unaligned bytes.
                // Log alignment failure for debugging; this path is slow.
                common_telemetry::warn!(
                    "cudf D2H timestamp alignment mismatch (len={}, err={:?}), falling back to byte-wise reconstruction",
                    time_data.len(),
                    e
                );
                time_data
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                    .collect()
            });
        let sequences: Vec<u64> = bytemuck::try_cast_slice(&seq_data)
            .map(|s: &[u64]| s.to_vec())
            .unwrap_or_else(|e| {
                // Fallback: reconstruct aligned data from unaligned bytes.
                common_telemetry::warn!(
                    "cudf D2H sequence alignment mismatch (len={}, err={:?}), falling back to byte-wise reconstruction",
                    seq_data.len(),
                    e
                );
                seq_data
                    .chunks_exact(8)
                    .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
                    .collect()
            });
        let op_types: Vec<u8> = op_data;

        // Read field column data (not used for tag inverted index, but
        // retrieved for completeness in case future index types need them).
        let mut field_data_refs: Vec<Vec<u8>> = Vec::with_capacity(num_fields);
        let mut field_offsets_refs: Vec<Option<Vec<i32>>> = Vec::with_capacity(num_fields);
        for f in 0..num_fields {
            let f_idx = f as i32;
            let ftype = unsafe { gpu_d2h_chunk_column_type(chunk_handle, f_idx) };
            field_data_refs.push(chunk_data(chunk_handle, f_idx).unwrap_or_default());
            // String columns have offsets (cudf type_id::STRING = 130)
            if ftype == CUDF_TYPE_ID_STRING {
                field_offsets_refs.push(chunk_offsets(chunk_handle, f_idx));
            } else {
                field_offsets_refs.push(None);
            }
        }

        // Group rows by PK. Data is sorted by PK, so consecutive rows
        // with the same PK form a group.
        // Handle carry from previous chunk.
        let mut group_start = 0usize;

        // If we have carry data, check if the first row continues it.
        let pk_offsets_ref = pk_offsets.as_slice();
        let pk_data_ref = pk_data.as_slice();
        if !carry_pk.is_empty() && num_rows > 0 {
            let first_pk = extract_pk(pk_offsets_ref, pk_data_ref, 0);
            if first_pk == carry_pk.as_slice() {
                // Continue the carry group: merge first row into carry.
                merge_row_into_carry(
                    &mut carry_timestamps,
                    &mut carry_sequences,
                    &mut carry_op_types,
                    timestamps[0],
                    sequences[0],
                    op_types[0],
                );
                group_start = 1;
            } else {
                // Flush the carry group as a Batch.
                flush_carry_batch(
                    &mut indexer,
                    &carry_pk,
                    &carry_timestamps,
                    &carry_sequences,
                    &carry_op_types,
                )
                .await;
                carry_pk.clear();
                carry_timestamps.clear();
                carry_sequences.clear();
                carry_op_types.clear();
            }
        }

        // Scan for PK group boundaries.
        let mut i = group_start;
        while i < num_rows {
            let pk = extract_pk(pk_offsets_ref, pk_data_ref, i);
            let mut j = i + 1;
            while j < num_rows {
                let next_pk = extract_pk(pk_offsets_ref, pk_data_ref, j);
                if next_pk != pk {
                    break;
                }
                j += 1;
            }

            if j < num_rows {
                // Complete group [i..j) - flush directly as a Batch.
                let batch_pk = pk.to_vec();
                let batch_ts = &timestamps[i..j];
                let batch_seq = &sequences[i..j];
                let batch_op = &op_types[i..j];
                match Batch::new(
                    batch_pk,
                    Arc::new(Int64Vector::from_slice(batch_ts)),
                    Arc::new(UInt64Vector::from_slice(batch_seq)),
                    Arc::new(UInt8Vector::from_slice(batch_op)),
                    vec![],
                ) {
                    Ok(mut batch) => {
                        indexer.update(&mut batch).await;
                    }
                    Err(e) => {
                        tracing::error!("Failed to create D2H batch: {e}");
                        // Propagate the error: abort indexing and return.
                        indexer.abort().await;
                        return Err(crate::error::Error::External {
                            source: BoxedError::new(PlainError::new(
                                format!("Failed to create D2H batch: {e}"),
                                StatusCode::Internal,
                            )),
                            context: "build_indexes_from_streaming_d2h".to_string(),
                            location: snafu::location!(),
                        });
                    }
                }
            } else {
                // Partial group at end of chunk - save to carry.
                if carry_pk.as_slice() != pk {
                    carry_pk = pk.to_vec();
                    carry_timestamps.clear();
                    carry_sequences.clear();
                    carry_op_types.clear();
                }
                merge_rows_into_carry(
                    &mut carry_timestamps,
                    &mut carry_sequences,
                    &mut carry_op_types,
                    &timestamps[i..j],
                    &sequences[i..j],
                    &op_types[i..j],
                );
            }
            i = j;
        }

        unsafe { gpu_d2h_chunk_destroy(chunk_handle) };
    }

    // Flush any remaining carry data.
    if !carry_pk.is_empty() {
        flush_carry_batch(
            &mut indexer,
            &carry_pk,
            &carry_timestamps,
            &carry_sequences,
            &carry_op_types,
        )
        .await;
    }

    Ok(indexer.finish().await)
}

/// Extract PK bytes for row `i` from the offsets + data buffers.
fn extract_pk<'a>(offsets: &'a [i32], data: &'a [u8], i: usize) -> &'a [u8] {
    if offsets.is_empty() || i + 1 >= offsets.len() {
        return &[];
    }
    let start = offsets[i] as usize;
    let end = offsets[i + 1] as usize;
    if start >= data.len() || end > data.len() {
        return &[];
    }
    &data[start..end]
}

/// Merge a single row into the carry buffer.
fn merge_row_into_carry(
    timestamps: &mut Vec<i64>,
    sequences: &mut Vec<u64>,
    op_types: &mut Vec<u8>,
    ts: i64,
    seq: u64,
    op: u8,
) {
    timestamps.push(ts);
    sequences.push(seq);
    op_types.push(op);
}

/// Merge multiple rows into the carry buffer while preserving their order.
fn merge_rows_into_carry(
    timestamps: &mut Vec<i64>,
    sequences: &mut Vec<u64>,
    op_types: &mut Vec<u8>,
    ts: &[i64],
    seq: &[u64],
    op: &[u8],
) {
    timestamps.extend_from_slice(ts);
    sequences.extend_from_slice(seq);
    op_types.extend_from_slice(op);
}

/// Flush carry buffers as a single-Batch update to the Indexer.
async fn flush_carry_batch(
    indexer: &mut Indexer,
    pk: &[u8],
    timestamps: &[i64],
    sequences: &[u64],
    op_types: &[u8],
) {
    if pk.is_empty() || timestamps.is_empty() {
        return;
    }
    let batch = Batch::new(
        pk.to_vec(),
        Arc::new(Int64Vector::from_slice(timestamps)),
        Arc::new(UInt64Vector::from_slice(sequences)),
        Arc::new(UInt8Vector::from_slice(op_types)),
        vec![],
    );
    match batch {
        Ok(mut b) => {
            indexer.update(&mut b).await;
        }
        Err(e) => {
            tracing::warn!("Failed to create carry batch: {e}");
        }
    }
}

/// Safe accessor for D2H chunk data buffer.
/// Returns an owned Vec to avoid lifetime issues with C++-managed memory.
fn chunk_data(chunk: GpuD2hChunkHandle, col_idx: i32) -> Option<Vec<u8>> {
    let mut ptr: *const u8 = std::ptr::null();
    let mut size: i64 = 0;
    let ret = unsafe { gpu_d2h_chunk_column_data(chunk, col_idx, &mut ptr, &mut size) };
    if ret != 0 || ptr.is_null() || size <= 0 {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(ptr, size as usize).to_vec() })
    }
}

/// Safe accessor for D2H chunk offsets buffer (string/binary columns).
/// Returns an owned Vec to avoid lifetime issues with C++-managed memory.
fn chunk_offsets(chunk: GpuD2hChunkHandle, col_idx: i32) -> Option<Vec<i32>> {
    let mut ptr: *const i32 = std::ptr::null();
    let mut size: i64 = 0;
    let ret = unsafe { gpu_d2h_chunk_column_offsets(chunk, col_idx, &mut ptr, &mut size) };
    if ret != 0 || ptr.is_null() || size <= 0 {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(ptr, size as usize).to_vec() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ============================================================
    // extract_pk tests
    // ============================================================

    #[test]
    fn test_extract_pk_normal() {
        // Normal: extract middle row PK
        let offsets: Vec<i32> = vec![0, 3, 6, 10];
        let data: Vec<u8> = vec![b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'h', b'i', b'j'];
        assert_eq!(extract_pk(&offsets, &data, 1), b"def");
        assert_eq!(extract_pk(&offsets, &data, 0), b"abc");
        assert_eq!(extract_pk(&offsets, &data, 2), b"ghij");
    }

    #[test]
    fn test_extract_pk_first_row() {
        let offsets: Vec<i32> = vec![0, 2, 5];
        let data: Vec<u8> = vec![b'x', b'y', b'a', b'b', b'c'];
        assert_eq!(extract_pk(&offsets, &data, 0), b"xy");
    }

    #[test]
    fn test_extract_pk_last_row_returns_empty() {
        // Last row: i + 1 >= offsets.len() -> returns &[]
        let offsets: Vec<i32> = vec![0, 2, 5];
        let data: Vec<u8> = vec![b'x', b'y', b'a', b'b', b'c'];
        assert_eq!(extract_pk(&offsets, &data, 2), b"");
    }

    #[test]
    fn test_extract_pk_empty_offsets() {
        let offsets: Vec<i32> = vec![];
        let data: Vec<u8> = vec![b'x'];
        assert_eq!(extract_pk(&offsets, &data, 0), b"");
    }

    #[test]
    fn test_extract_pk_start_out_of_bounds() {
        // start >= data.len() -> returns &[]
        let offsets: Vec<i32> = vec![0, 100];
        let data: Vec<u8> = vec![b'x'];
        assert_eq!(extract_pk(&offsets, &data, 0), b"");
    }

    #[test]
    fn test_extract_pk_end_exceeds_data() {
        // end > data.len() -> returns &[]
        // offset[0]=0, offset[1]=3, but data only has 2 bytes
        let offsets: Vec<i32> = vec![0, 3];
        let data: Vec<u8> = vec![b'x', b'y'];
        assert_eq!(extract_pk(&offsets, &data, 0), b"");
    }

    #[test]
    fn test_extract_pk_end_equals_data_len() {
        // end == data.len() is valid -> returns data[start..end]
        let offsets: Vec<i32> = vec![0, 2];
        let data: Vec<u8> = vec![b'x', b'y'];
        assert_eq!(extract_pk(&offsets, &data, 0), b"xy");
    }

    #[test]
    fn test_extract_pk_empty_data() {
        let offsets: Vec<i32> = vec![0, 0, 0];
        let data: Vec<u8> = vec![];
        // start=0, end=0, data.len()=0, start >= data.len() -> returns &[]
        assert_eq!(extract_pk(&offsets, &data, 0), b"");
    }

    // ============================================================
    // merge_row_into_carry tests
    // ============================================================

    #[test]
    fn test_merge_row_into_carry_single() {
        let mut ts = Vec::new();
        let mut seq = Vec::new();
        let mut ops = Vec::new();

        merge_row_into_carry(&mut ts, &mut seq, &mut ops, 100, 1, 5);

        assert_eq!(ts, vec![100]);
        assert_eq!(seq, vec![1]);
        assert_eq!(ops, vec![5]);
    }

    #[test]
    fn test_merge_row_into_carry_multiple() {
        let mut ts = Vec::new();
        let mut seq = Vec::new();
        let mut ops = Vec::new();

        merge_row_into_carry(&mut ts, &mut seq, &mut ops, 100, 1, 5);
        merge_row_into_carry(&mut ts, &mut seq, &mut ops, 200, 2, 6);
        merge_row_into_carry(&mut ts, &mut seq, &mut ops, 300, 3, 7);

        assert_eq!(ts, vec![100, 200, 300]);
        assert_eq!(seq, vec![1, 2, 3]);
        assert_eq!(ops, vec![5, 6, 7]);
    }

    #[test]
    fn test_merge_row_into_carry_zero_values() {
        let mut ts = Vec::new();
        let mut seq = Vec::new();
        let mut ops = Vec::new();

        merge_row_into_carry(&mut ts, &mut seq, &mut ops, 0, 0, 0);

        assert_eq!(ts, vec![0]);
        assert_eq!(seq, vec![0]);
        assert_eq!(ops, vec![0]);
    }

    #[test]
    fn test_merge_row_into_carry_negative_timestamps() {
        let mut ts = Vec::new();
        let mut seq = Vec::new();
        let mut ops = Vec::new();

        merge_row_into_carry(&mut ts, &mut seq, &mut ops, -100, 1, 1);
        merge_row_into_carry(&mut ts, &mut seq, &mut ops, -200, 2, 2);

        assert_eq!(ts, vec![-100, -200]);
        assert_eq!(seq, vec![1, 2]);
        assert_eq!(ops, vec![1, 2]);
    }

    #[test]
    fn test_merge_row_into_carry_u64_max() {
        let mut ts = Vec::new();
        let mut seq = Vec::new();
        let mut ops = Vec::new();

        merge_row_into_carry(&mut ts, &mut seq, &mut ops, i64::MAX, u64::MAX, u8::MAX);

        assert_eq!(ts, vec![i64::MAX]);
        assert_eq!(seq, vec![u64::MAX]);
        assert_eq!(ops, vec![u8::MAX]);
    }

    #[test]
    fn test_merge_rows_into_carry_preserves_buffered_rows() {
        let mut ts = vec![10, 20];
        let mut seq = vec![1, 2];
        let mut ops = vec![3, 4];

        merge_rows_into_carry(&mut ts, &mut seq, &mut ops, &[30, 40], &[5, 6], &[7, 8]);

        assert_eq!(ts, vec![10, 20, 30, 40]);
        assert_eq!(seq, vec![1, 2, 5, 6]);
        assert_eq!(ops, vec![3, 4, 7, 8]);
    }

    // ============================================================
    // FFI boundary tests (NULL handle -> returns None)
    // ============================================================

    #[test]
    fn test_chunk_data_null_handle() {
        // NULL chunk handle should return None (FFI returns error)
        let result = chunk_data(GpuD2hChunkHandle(std::ptr::null_mut()), 0);
        assert!(result.is_none());
    }

    #[test]
    fn test_chunk_offsets_null_handle() {
        // NULL chunk handle should return None (FFI returns error)
        let result = chunk_offsets(GpuD2hChunkHandle(std::ptr::null_mut()), 0);
        assert!(result.is_none());
    }

    #[test]
    fn test_chunk_data_invalid_column() {
        // Invalid column index on a NULL handle should return None
        let result = chunk_data(GpuD2hChunkHandle(std::ptr::null_mut()), 999);
        assert!(result.is_none());
    }

    #[test]
    fn test_chunk_offsets_invalid_column() {
        // Invalid column index on a NULL handle should return None
        let result = chunk_offsets(GpuD2hChunkHandle(std::ptr::null_mut()), -1);
        assert!(result.is_none());
    }

    // ============================================================
    // Integration tests (require full GPU environment)
    // ============================================================
    //
    // Full integration tests for `build_indexes_from_streaming_d2h` require:
    // - Real IndexerBuilderImpl with metadata and intermediate storage
    // - Real StreamingWriteHandle from C++ GPU runtime
    // - Test SST data files
    //
    // These tests should be run in the full GPU environment with:
    //   cargo test -p mito2 --lib -- d2h_index_builder::tests::test_integration
    //
    // TODO: Add integration test that creates a real GPU compaction job
    //       and verifies the end-to-end index building pipeline.
}
