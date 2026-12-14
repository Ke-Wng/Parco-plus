//! Static metadata-only PK batching for the native cuDF baseline.

use crate::compaction::gpu_compactor::*;

const TARGET_INPUT_BYTES: u64 = 512 * 1024 * 1024;

struct RowGroup {
    input: usize,
    ordinal: u32,
    min_pk: Vec<u8>,
    max_pk: Vec<u8>,
    uncompressed_bytes: u64,
    compressed_bytes: u64,
}

pub(super) async fn plan(
    region: &CompactionRegion,
    output: &CompactionOutput,
    memory_budget_bytes: u64,
) -> std::result::Result<GpuCudfProfile, String> {
    let mut groups = Vec::new();
    for (input, file) in output.inputs.iter().enumerate() {
        let metadata = MetadataLoader::new(
            region.access_layer.object_store().clone(),
            &file.file_path(
                region.access_layer.table_dir(),
                region.access_layer.path_type(),
            ),
            file.meta_ref().file_size,
        )
        .load()
        .await
        .map_err(|error| error.to_string())?;
        for (ordinal, group) in metadata.row_groups().iter().enumerate() {
            if group.num_rows() == 0 {
                continue;
            }
            let (min_pk, max_pk) = parquet_row_group_pk_range(file.meta_ref(), &metadata, ordinal)
                .ok_or_else(|| {
                    format!(
                        "cuDF batching requires PK statistics: input={input}, row_group={ordinal}"
                    )
                })?;
            groups.push(RowGroup {
                input,
                ordinal: ordinal as u32,
                min_pk,
                max_pk,
                uncompressed_bytes: group.total_byte_size() as u64,
                compressed_bytes: group
                    .columns()
                    .iter()
                    .map(|c| c.compressed_size() as u64)
                    .sum(),
            });
        }
    }
    Ok(GpuCudfProfile {
        memory_budget_bytes,
        target_input_bytes: TARGET_INPUT_BYTES,
        partitions: split(&groups, TARGET_INPUT_BYTES),
    })
}

fn select(
    groups: &[RowGroup],
    start: Option<Vec<u8>>,
    end: Option<Vec<u8>>,
) -> GpuCudfPartitionProfile {
    let mut result = GpuCudfPartitionProfile {
        start_pk: start,
        end_pk: end,
        row_groups: Vec::new(),
        uncompressed_input_bytes: 0,
        compressed_input_bytes: 0,
    };
    for group in groups {
        if result
            .start_pk
            .as_ref()
            .is_some_and(|start| group.max_pk < *start)
            || result
                .end_pk
                .as_ref()
                .is_some_and(|end| group.min_pk >= *end)
        {
            continue;
        }
        result.row_groups.push((group.input, group.ordinal));
        result.uncompressed_input_bytes += group.uncompressed_bytes;
        result.compressed_input_bytes += group.compressed_bytes;
    }
    result
}

fn split(groups: &[RowGroup], target: u64) -> Vec<GpuCudfPartitionProfile> {
    let boundaries: BTreeSet<_> = groups
        .iter()
        .flat_map(|group| [group.min_pk.clone(), group.max_pk.clone()])
        .collect();
    let mut result = Vec::new();
    let mut current = select(&[], None, None);
    // The minimum key need not be a cut: no input rows precede it.
    for end in boundaries
        .into_iter()
        .skip(1)
        .map(Some)
        .chain(std::iter::once(None))
    {
        let mut next = select(groups, current.start_pk.clone(), end.clone());
        if next.uncompressed_input_bytes > target
            && !current.row_groups.is_empty()
            && next.row_groups != current.row_groups
        {
            let start = current.end_pk.clone();
            result.push(current);
            next = select(groups, start, end);
        }
        current = next;
    }
    if !current.row_groups.is_empty() {
        result.push(current);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(input: usize, ordinal: u32, min: u8, max: u8) -> RowGroup {
        RowGroup {
            input,
            ordinal,
            min_pk: vec![min],
            max_pk: vec![max],
            uncompressed_bytes: 10,
            compressed_bytes: 5,
        }
    }

    #[test]
    fn ranges_include_crossing_groups_and_keep_boundary_keys_together() {
        let groups = [group(0, 0, 0, 1), group(0, 1, 2, 3), group(1, 0, 1, 2)];
        let parts = split(&groups, 20);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].end_pk, Some(vec![2]));
        assert_eq!(parts[0].row_groups, vec![(0, 0), (1, 0)]);
        assert_eq!(parts[1].start_pk, parts[0].end_pk);
        assert_eq!(parts[1].end_pk, None);
        assert_eq!(parts[1].row_groups, vec![(0, 1), (1, 0)]);
        for key in 0..=3 {
            assert_eq!(
                parts
                    .iter()
                    .filter(|p| p.start_pk.as_ref().is_none_or(|s| vec![key] >= *s)
                        && p.end_pk.as_ref().is_none_or(|e| vec![key] < *e))
                    .count(),
                1
            );
        }
        assert_eq!(split(&groups, 30).len(), 1);
    }

    #[test]
    fn indivisible_key_range_remains_one_batch() {
        let groups = [group(0, 0, 7, 7), group(1, 0, 7, 7)];
        let parts = split(&groups, 5);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].uncompressed_input_bytes, 20);
        assert_eq!(parts[0].row_groups.len(), 2);
        assert!(split(&[], 10).is_empty());
    }
}
