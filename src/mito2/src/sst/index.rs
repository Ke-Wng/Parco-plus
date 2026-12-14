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

pub(crate) mod bloom_filter;
pub(crate) mod fulltext_index;
mod indexer;
pub mod intermediate;
pub(crate) mod inverted_index;
pub mod puffin_manager;
mod statistics;
pub(crate) mod store;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::Arc;

use api::v1::SemanticType;
use bloom_filter::creator::BloomFilterIndexer;
use common_error::ext::BoxedError;
use common_telemetry::{debug, error, info, warn};
use datatypes::arrow::array::BinaryArray;
use datatypes::arrow::record_batch::RecordBatch;
use futures::io::Cursor;
use futures::stream;
use index::Bytes;
use index::bitmap::{Bitmap, BitmapType};
use index::inverted_index::format::writer::{InvertedIndexBlobWriter, InvertedIndexWriter};
use index::target::IndexTarget;
use mito_codec::index::IndexValuesCodec;
use mito_codec::row_converter::CompositeValues;
use puffin::puffin_manager::{PuffinManager, PuffinWriter, PutOptions};
use puffin_manager::SstPuffinManager;
use smallvec::{SmallVec, smallvec};
use snafu::{GenerateImplicitData, OptionExt, ResultExt, ensure};
use statistics::{ByteCount, RowCount};
use store_api::metadata::RegionMetadataRef;
use store_api::storage::{ColumnId, FileId, RegionId};
use strum::IntoStaticStr;
use tokio::sync::mpsc::Sender;

use crate::access_layer::{AccessLayerRef, FilePathProvider, OperationType, RegionFilePathFactory};
use crate::cache::file_cache::{FileType, IndexKey};
use crate::cache::write_cache::{UploadTracker, WriteCacheRef};
use crate::config::{BloomFilterConfig, FulltextIndexConfig, InvertedIndexConfig};
use crate::error::{
    BuildIndexAsyncSnafu, DecodeSnafu, Error, IndexFinishSnafu, InvalidRecordBatchSnafu,
    PuffinAddBlobSnafu, RegionClosedSnafu, RegionDroppedSnafu, RegionTruncatedSnafu, Result,
};
use crate::manifest::action::{RegionEdit, RegionMetaAction, RegionMetaActionList};
use crate::metrics::INDEX_CREATE_MEMORY_USAGE;
use crate::read::{Batch, BatchReader};
use crate::region::options::IndexOptions;
use crate::region::version::VersionControlRef;
use crate::region::{ManifestContextRef, RegionLeaderState};
use crate::request::{
    BackgroundNotify, IndexBuildFailed, IndexBuildFinished, IndexBuildStopped, WorkerRequest,
    WorkerRequestWithTime,
};
use crate::schedule::scheduler::{Job, SchedulerRef};
use crate::sst::file::{FileHandle, FileMeta, IndexType, RegionFileId};
use crate::sst::file_purger::FilePurgerRef;
use crate::sst::index::fulltext_index::creator::FulltextIndexer;
use crate::sst::index::intermediate::IntermediateManager;
use crate::sst::index::inverted_index::INDEX_BLOB_TYPE;
use crate::sst::index::inverted_index::creator::InvertedIndexer;
use crate::sst::parquet::SstInfo;
use crate::sst::parquet::flat_format::primary_key_column_index;
use crate::sst::parquet::format::PrimaryKeyArray;
use crate::worker::WorkerListener;

pub(crate) const TYPE_INVERTED_INDEX: &str = "inverted_index";
pub(crate) const TYPE_FULLTEXT_INDEX: &str = "fulltext_index";
pub(crate) const TYPE_BLOOM_FILTER_INDEX: &str = "bloom_filter_index";

/// Output of the index creation.
#[derive(Debug, Clone, Default)]
pub struct IndexOutput {
    /// Size of the file.
    pub file_size: u64,
    /// Inverted index output.
    pub inverted_index: InvertedIndexOutput,
    /// Fulltext index output.
    pub fulltext_index: FulltextIndexOutput,
    /// Bloom filter output.
    pub bloom_filter: BloomFilterOutput,
}

impl IndexOutput {
    pub fn build_available_indexes(&self) -> SmallVec<[IndexType; 4]> {
        let mut indexes = SmallVec::new();
        if self.inverted_index.is_available() {
            indexes.push(IndexType::InvertedIndex);
        }
        if self.fulltext_index.is_available() {
            indexes.push(IndexType::FulltextIndex);
        }
        if self.bloom_filter.is_available() {
            indexes.push(IndexType::BloomFilterIndex);
        }
        indexes
    }
}

/// Base output of the index creation.
#[derive(Debug, Clone, Default)]
pub struct IndexBaseOutput {
    /// Size of the index.
    pub index_size: ByteCount,
    /// Number of rows in the index.
    pub row_count: RowCount,
    /// Available columns in the index.
    pub columns: Vec<ColumnId>,
}

impl IndexBaseOutput {
    pub fn is_available(&self) -> bool {
        self.index_size > 0
    }
}

/// Output of the inverted index creation.
pub type InvertedIndexOutput = IndexBaseOutput;
/// Output of the fulltext index creation.
pub type FulltextIndexOutput = IndexBaseOutput;
/// Output of the bloom filter creation.
pub type BloomFilterOutput = IndexBaseOutput;

/// The index creator that hides the error handling details.
#[derive(Default)]
pub struct Indexer {
    file_id: FileId,
    region_id: RegionId,
    puffin_manager: Option<SstPuffinManager>,
    inverted_indexer: Option<InvertedIndexer>,
    last_mem_inverted_index: usize,
    fulltext_indexer: Option<FulltextIndexer>,
    last_mem_fulltext_index: usize,
    bloom_filter_indexer: Option<BloomFilterIndexer>,
    last_mem_bloom_filter: usize,
    intermediate_manager: Option<IntermediateManager>,
}

impl Indexer {
    /// Updates the index with the given batch.
    pub async fn update(&mut self, batch: &mut Batch) {
        self.do_update(batch).await;

        self.flush_mem_metrics();
    }

    /// Updates the index with the given flat format RecordBatch.
    pub async fn update_flat(&mut self, batch: &RecordBatch) {
        self.do_update_flat(batch).await;

        self.flush_mem_metrics();
    }

    /// Finalizes the index creation.
    pub async fn finish(&mut self) -> IndexOutput {
        let output = self.do_finish().await;

        self.flush_mem_metrics();
        output
    }

    /// Aborts the index creation.
    pub async fn abort(&mut self) {
        self.do_abort().await;

        self.flush_mem_metrics();
    }

    fn flush_mem_metrics(&mut self) {
        let inverted_mem = self
            .inverted_indexer
            .as_ref()
            .map_or(0, |creator| creator.memory_usage());
        INDEX_CREATE_MEMORY_USAGE
            .with_label_values(&[TYPE_INVERTED_INDEX])
            .add(inverted_mem as i64 - self.last_mem_inverted_index as i64);
        self.last_mem_inverted_index = inverted_mem;

        let fulltext_mem = self
            .fulltext_indexer
            .as_ref()
            .map_or(0, |creator| creator.memory_usage());
        INDEX_CREATE_MEMORY_USAGE
            .with_label_values(&[TYPE_FULLTEXT_INDEX])
            .add(fulltext_mem as i64 - self.last_mem_fulltext_index as i64);
        self.last_mem_fulltext_index = fulltext_mem;

        let bloom_filter_mem = self
            .bloom_filter_indexer
            .as_ref()
            .map_or(0, |creator| creator.memory_usage());
        INDEX_CREATE_MEMORY_USAGE
            .with_label_values(&[TYPE_BLOOM_FILTER_INDEX])
            .add(bloom_filter_mem as i64 - self.last_mem_bloom_filter as i64);
        self.last_mem_bloom_filter = bloom_filter_mem;
    }
}

#[async_trait::async_trait]
pub trait IndexerBuilder {
    /// Builds indexer of given file id to [index_file_path].
    async fn build(&self, file_id: FileId) -> Indexer;
}
#[derive(Clone)]
pub(crate) struct IndexerBuilderImpl {
    pub(crate) build_type: IndexBuildType,
    pub(crate) metadata: RegionMetadataRef,
    pub(crate) row_group_size: usize,
    pub(crate) puffin_manager: SstPuffinManager,
    pub(crate) intermediate_manager: IntermediateManager,
    pub(crate) index_options: IndexOptions,
    pub(crate) inverted_index_config: InvertedIndexConfig,
    pub(crate) fulltext_index_config: FulltextIndexConfig,
    pub(crate) bloom_filter_index_config: BloomFilterConfig,
}

#[async_trait::async_trait]
impl IndexerBuilder for IndexerBuilderImpl {
    /// Sanity check for arguments and create a new [Indexer] if arguments are valid.
    async fn build(&self, file_id: FileId) -> Indexer {
        let mut indexer = Indexer {
            file_id,
            region_id: self.metadata.region_id,
            ..Default::default()
        };

        indexer.inverted_indexer = self.build_inverted_indexer(file_id);
        indexer.fulltext_indexer = self.build_fulltext_indexer(file_id).await;
        indexer.bloom_filter_indexer = self.build_bloom_filter_indexer(file_id);
        indexer.intermediate_manager = Some(self.intermediate_manager.clone());
        if indexer.inverted_indexer.is_none()
            && indexer.fulltext_indexer.is_none()
            && indexer.bloom_filter_indexer.is_none()
        {
            indexer.abort().await;
            return Indexer::default();
        }

        indexer.puffin_manager = Some(self.puffin_manager.clone());
        indexer
    }
}

impl IndexerBuilderImpl {
    fn build_inverted_indexer(&self, file_id: FileId) -> Option<InvertedIndexer> {
        let create = match self.build_type {
            IndexBuildType::Flush => self.inverted_index_config.create_on_flush.auto(),
            IndexBuildType::Compact => self.inverted_index_config.create_on_compaction.auto(),
            _ => true,
        };

        if !create {
            debug!(
                "Skip creating inverted index due to config, region_id: {}, file_id: {}",
                self.metadata.region_id, file_id,
            );
            return None;
        }

        let indexed_column_ids = self.metadata.inverted_indexed_column_ids(
            self.index_options.inverted_index.ignore_column_ids.iter(),
        );
        if indexed_column_ids.is_empty() {
            debug!(
                "No columns to be indexed, skip creating inverted index, region_id: {}, file_id: {}",
                self.metadata.region_id, file_id,
            );
            return None;
        }

        let Some(mut segment_row_count) =
            NonZeroUsize::new(self.index_options.inverted_index.segment_row_count)
        else {
            warn!(
                "Segment row count is 0, skip creating index, region_id: {}, file_id: {}",
                self.metadata.region_id, file_id,
            );
            return None;
        };

        let Some(row_group_size) = NonZeroUsize::new(self.row_group_size) else {
            warn!(
                "Row group size is 0, skip creating index, region_id: {}, file_id: {}",
                self.metadata.region_id, file_id,
            );
            return None;
        };

        // if segment row count not aligned with row group size, adjust it to be aligned.
        if row_group_size.get() % segment_row_count.get() != 0 {
            segment_row_count = row_group_size;
        }

        let indexer = InvertedIndexer::new(
            file_id,
            &self.metadata,
            self.intermediate_manager.clone(),
            self.inverted_index_config.mem_threshold_on_create(),
            segment_row_count,
            indexed_column_ids,
        );

        Some(indexer)
    }

    async fn build_fulltext_indexer(&self, file_id: FileId) -> Option<FulltextIndexer> {
        let create = match self.build_type {
            IndexBuildType::Flush => self.fulltext_index_config.create_on_flush.auto(),
            IndexBuildType::Compact => self.fulltext_index_config.create_on_compaction.auto(),
            _ => true,
        };

        if !create {
            debug!(
                "Skip creating full-text index due to config, region_id: {}, file_id: {}",
                self.metadata.region_id, file_id,
            );
            return None;
        }

        let mem_limit = self.fulltext_index_config.mem_threshold_on_create();
        let creator = FulltextIndexer::new(
            &self.metadata.region_id,
            &file_id,
            &self.intermediate_manager,
            &self.metadata,
            self.fulltext_index_config.compress,
            mem_limit,
        )
        .await;

        let err = match creator {
            Ok(creator) => {
                if creator.is_none() {
                    debug!(
                        "Skip creating full-text index due to no columns require indexing, region_id: {}, file_id: {}",
                        self.metadata.region_id, file_id,
                    );
                }
                return creator;
            }
            Err(err) => err,
        };

        if cfg!(any(test, feature = "test")) {
            panic!(
                "Failed to create full-text indexer, region_id: {}, file_id: {}, err: {:?}",
                self.metadata.region_id, file_id, err
            );
        } else {
            warn!(
                err; "Failed to create full-text indexer, region_id: {}, file_id: {}",
                self.metadata.region_id, file_id,
            );
        }

        None
    }

    fn build_bloom_filter_indexer(&self, file_id: FileId) -> Option<BloomFilterIndexer> {
        let create = match self.build_type {
            IndexBuildType::Flush => self.bloom_filter_index_config.create_on_flush.auto(),
            IndexBuildType::Compact => self.bloom_filter_index_config.create_on_compaction.auto(),
            _ => true,
        };

        if !create {
            debug!(
                "Skip creating bloom filter due to config, region_id: {}, file_id: {}",
                self.metadata.region_id, file_id,
            );
            return None;
        }

        let mem_limit = self.bloom_filter_index_config.mem_threshold_on_create();
        let indexer = BloomFilterIndexer::new(
            file_id,
            &self.metadata,
            self.intermediate_manager.clone(),
            mem_limit,
        );

        let err = match indexer {
            Ok(indexer) => {
                if indexer.is_none() {
                    debug!(
                        "Skip creating bloom filter due to no columns require indexing, region_id: {}, file_id: {}",
                        self.metadata.region_id, file_id,
                    );
                }
                return indexer;
            }
            Err(err) => err,
        };

        if cfg!(any(test, feature = "test")) {
            panic!(
                "Failed to create bloom filter, region_id: {}, file_id: {}, err: {:?}",
                self.metadata.region_id, file_id, err
            );
        } else {
            warn!(
                err; "Failed to create bloom filter, region_id: {}, file_id: {}",
                self.metadata.region_id, file_id,
            );
        }

        None
    }
}

/// Type of an index build task.
#[derive(Debug, Clone, IntoStaticStr)]
pub enum IndexBuildType {
    /// Build index when schema change.
    SchemaChange,
    /// Create or update index after flush.
    Flush,
    /// Create or update index after compact.
    Compact,
    /// Manually build index.
    Manual,
}

impl IndexBuildType {
    fn as_str(&self) -> &'static str {
        self.into()
    }

    // Higher value means higher priority.
    fn priority(&self) -> u8 {
        match self {
            IndexBuildType::Manual => 3,
            IndexBuildType::SchemaChange => 2,
            IndexBuildType::Flush => 1,
            IndexBuildType::Compact => 0,
        }
    }
}

impl From<OperationType> for IndexBuildType {
    fn from(op_type: OperationType) -> Self {
        match op_type {
            OperationType::Flush => IndexBuildType::Flush,
            OperationType::Compact => IndexBuildType::Compact,
        }
    }
}

/// Outcome of an index build task.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IndexBuildOutcome {
    Finished,
    Aborted(String),
}

/// Mpsc output result sender.
pub type ResultMpscSender = Sender<Result<IndexBuildOutcome>>;

#[derive(Clone)]
pub struct IndexBuildTask {
    /// The file meta to build index for.
    pub file_meta: FileMeta,
    pub reason: IndexBuildType,
    pub access_layer: AccessLayerRef,
    pub(crate) listener: WorkerListener,
    pub(crate) manifest_ctx: ManifestContextRef,
    pub write_cache: Option<WriteCacheRef>,
    pub file_purger: FilePurgerRef,
    /// When write cache is enabled, the indexer builder should be built from the write cache.
    /// Otherwise, it should be built from the access layer.
    pub indexer_builder: Arc<dyn IndexerBuilder + Send + Sync>,
    /// Request sender to notify the region worker.
    pub(crate) request_sender: Sender<WorkerRequestWithTime>,
    /// Index build result sender.
    pub(crate) result_sender: ResultMpscSender,
}

impl std::fmt::Debug for IndexBuildTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexBuildTask")
            .field("region_id", &self.file_meta.region_id)
            .field("file_id", &self.file_meta.file_id)
            .field("reason", &self.reason)
            .finish()
    }
}

impl IndexBuildTask {
    /// Notify the caller the job is success.
    pub async fn on_success(&self, outcome: IndexBuildOutcome) {
        let _ = self.result_sender.send(Ok(outcome)).await;
    }

    /// Send index build error to waiter.
    pub async fn on_failure(&self, err: Arc<Error>) {
        let _ = self
            .result_sender
            .send(Err(err.clone()).context(BuildIndexAsyncSnafu {
                region_id: self.file_meta.region_id,
            }))
            .await;
    }

    fn into_index_build_job(mut self, version_control: VersionControlRef) -> Job {
        Box::pin(async move {
            self.do_index_build(version_control).await;
        })
    }

    async fn do_index_build(&mut self, version_control: VersionControlRef) {
        self.listener
            .on_index_build_begin(RegionFileId::new(
                self.file_meta.region_id,
                self.file_meta.file_id,
            ))
            .await;
        match self.index_build(version_control).await {
            Ok(outcome) => self.on_success(outcome).await,
            Err(e) => {
                warn!(
                    e; "Index build task failed, region: {}, file_id: {}",
                    self.file_meta.region_id, self.file_meta.file_id,
                );
                self.on_failure(e.into()).await
            }
        }
        let worker_request = WorkerRequest::Background {
            region_id: self.file_meta.region_id,
            notify: BackgroundNotify::IndexBuildStopped(IndexBuildStopped {
                region_id: self.file_meta.region_id,
                file_id: self.file_meta.file_id,
            }),
        };
        let _ = self
            .request_sender
            .send(WorkerRequestWithTime::new(worker_request))
            .await;
    }

    // Checks if the SST file still exists in object store and version to avoid conflict with compaction.
    async fn check_sst_file_exists(&self, version_control: &VersionControlRef) -> bool {
        let file_id = self.file_meta.file_id;
        let level = self.file_meta.level;
        // We should check current version instead of the version when the job is created.
        let version = version_control.current().version;

        let Some(level_files) = version.ssts.levels().get(level as usize) else {
            warn!(
                "File id {} not found in level {} for index build, region: {}",
                file_id, level, self.file_meta.region_id
            );
            return false;
        };

        match level_files.files.get(&file_id) {
            Some(handle) if !handle.is_deleted() && !handle.compacting() => {
                // If the file's metadata is present in the current version, the physical SST file
                // is guaranteed to exist on object store. The file purger removes the physical
                // file only after its metadata is removed from the version.
                true
            }
            _ => {
                warn!(
                    "File id {} not found in region version for index build, region: {}",
                    file_id, self.file_meta.region_id
                );
                false
            }
        }
    }

    async fn index_build(
        &mut self,
        version_control: VersionControlRef,
    ) -> Result<IndexBuildOutcome> {
        let index_file_id = if self.file_meta.index_file_size > 0 {
            // Generate new file ID if index file exists to avoid overwrite.
            FileId::random()
        } else {
            self.file_meta.file_id
        };
        let mut indexer = self.indexer_builder.build(index_file_id).await;

        // Check SST file existence before building index to avoid failure of parquet reader.
        if !self.check_sst_file_exists(&version_control).await {
            // Calls abort to clean up index files.
            indexer.abort().await;
            self.listener
                .on_index_build_abort(RegionFileId::new(
                    self.file_meta.region_id,
                    self.file_meta.file_id,
                ))
                .await;
            return Ok(IndexBuildOutcome::Aborted(format!(
                "SST file not found during index build, region: {}, file_id: {}",
                self.file_meta.region_id, self.file_meta.file_id
            )));
        }

        let mut parquet_reader = self
            .access_layer
            .read_sst(FileHandle::new(
                self.file_meta.clone(),
                self.file_purger.clone(),
            ))
            .build()
            .await?;

        // TODO(SNC123): optimize index batch
        loop {
            match parquet_reader.next_batch().await {
                Ok(Some(batch)) => {
                    indexer.update(&mut batch.clone()).await;
                }
                Ok(None) => break,
                Err(e) => {
                    indexer.abort().await;
                    return Err(e);
                }
            }
        }
        let index_output = indexer.finish().await;

        if index_output.file_size > 0 {
            // Check SST file existence again after building index.
            if !self.check_sst_file_exists(&version_control).await {
                // Calls abort to clean up index files.
                indexer.abort().await;
                self.listener
                    .on_index_build_abort(RegionFileId::new(
                        self.file_meta.region_id,
                        self.file_meta.file_id,
                    ))
                    .await;
                return Ok(IndexBuildOutcome::Aborted(format!(
                    "SST file not found during index build, region: {}, file_id: {}",
                    self.file_meta.region_id, self.file_meta.file_id
                )));
            }

            // Upload index file if write cache is enabled.
            self.maybe_upload_index_file(index_output.clone(), index_file_id)
                .await?;

            let worker_request = match self.update_manifest(index_output, index_file_id).await {
                Ok(edit) => {
                    let index_build_finished = IndexBuildFinished {
                        region_id: self.file_meta.region_id,
                        edit,
                    };
                    WorkerRequest::Background {
                        region_id: self.file_meta.region_id,
                        notify: BackgroundNotify::IndexBuildFinished(index_build_finished),
                    }
                }
                Err(e) => {
                    let err = Arc::new(e);
                    WorkerRequest::Background {
                        region_id: self.file_meta.region_id,
                        notify: BackgroundNotify::IndexBuildFailed(IndexBuildFailed { err }),
                    }
                }
            };

            let _ = self
                .request_sender
                .send(WorkerRequestWithTime::new(worker_request))
                .await;
        }
        Ok(IndexBuildOutcome::Finished)
    }

    async fn maybe_upload_index_file(
        &self,
        output: IndexOutput,
        index_file_id: FileId,
    ) -> Result<()> {
        if let Some(write_cache) = &self.write_cache {
            let file_id = self.file_meta.file_id;
            let region_id = self.file_meta.region_id;
            let remote_store = self.access_layer.object_store();
            let mut upload_tracker = UploadTracker::new(region_id);
            let mut err = None;
            let puffin_key = IndexKey::new(region_id, index_file_id, FileType::Puffin);
            let puffin_path = RegionFilePathFactory::new(
                self.access_layer.table_dir().to_string(),
                self.access_layer.path_type(),
            )
            .build_index_file_path(RegionFileId::new(region_id, file_id));
            if let Err(e) = write_cache
                .upload(puffin_key, &puffin_path, remote_store)
                .await
            {
                err = Some(e);
            }
            upload_tracker.push_uploaded_file(puffin_path);
            if let Some(err) = err {
                // Cleans index files on failure.
                upload_tracker
                    .clean(
                        &smallvec![SstInfo {
                            file_id,
                            index_metadata: output,
                            ..Default::default()
                        }],
                        &write_cache.file_cache(),
                        remote_store,
                    )
                    .await;
                return Err(err);
            }
        } else {
            debug!("write cache is not available, skip uploading index file");
        }
        Ok(())
    }

    async fn update_manifest(
        &mut self,
        output: IndexOutput,
        index_file_id: FileId,
    ) -> Result<RegionEdit> {
        self.file_meta.available_indexes = output.build_available_indexes();
        self.file_meta.index_file_size = output.file_size;
        self.file_meta.index_file_id = Some(index_file_id);
        let edit = RegionEdit {
            files_to_add: vec![self.file_meta.clone()],
            files_to_remove: vec![],
            timestamp_ms: Some(chrono::Utc::now().timestamp_millis()),
            flushed_sequence: None,
            flushed_entry_id: None,
            committed_sequence: None,
            compaction_time_window: None,
        };
        let version = self
            .manifest_ctx
            .update_manifest(
                RegionLeaderState::Writable,
                RegionMetaActionList::with_action(RegionMetaAction::Edit(edit.clone())),
            )
            .await?;
        info!(
            "Successfully update manifest version to {version}, region: {}, reason: {}",
            self.file_meta.region_id,
            self.reason.as_str()
        );
        Ok(edit)
    }
}

impl PartialEq for IndexBuildTask {
    fn eq(&self, other: &Self) -> bool {
        self.reason.priority() == other.reason.priority()
    }
}

impl Eq for IndexBuildTask {}

impl PartialOrd for IndexBuildTask {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for IndexBuildTask {
    fn cmp(&self, other: &Self) -> Ordering {
        self.reason.priority().cmp(&other.reason.priority())
    }
}

/// Tracks the index build status of a region scheduled by the [IndexBuildScheduler].
pub struct IndexBuildStatus {
    pub region_id: RegionId,
    pub building_files: HashSet<FileId>,
    pub pending_tasks: BinaryHeap<IndexBuildTask>,
}

impl IndexBuildStatus {
    pub fn new(region_id: RegionId) -> Self {
        IndexBuildStatus {
            region_id,
            building_files: HashSet::new(),
            pending_tasks: BinaryHeap::new(),
        }
    }

    async fn on_failure(self, err: Arc<Error>) {
        for task in self.pending_tasks {
            task.on_failure(err.clone()).await;
        }
    }
}

pub struct IndexBuildScheduler {
    /// Background job scheduler.
    scheduler: SchedulerRef,
    /// Tracks regions need to build index.
    region_status: HashMap<RegionId, IndexBuildStatus>,
    /// Limit of files allowed to build index concurrently for a region.
    files_limit: usize,
}

/// Manager background index build tasks of a worker.
impl IndexBuildScheduler {
    pub fn new(scheduler: SchedulerRef, files_limit: usize) -> Self {
        IndexBuildScheduler {
            scheduler,
            region_status: HashMap::new(),
            files_limit,
        }
    }

    pub(crate) async fn schedule_build(
        &mut self,
        version_control: &VersionControlRef,
        task: IndexBuildTask,
    ) -> Result<()> {
        let status = self
            .region_status
            .entry(task.file_meta.region_id)
            .or_insert_with(|| IndexBuildStatus::new(task.file_meta.region_id));

        if status.building_files.contains(&task.file_meta.file_id) {
            let region_file_id =
                RegionFileId::new(task.file_meta.region_id, task.file_meta.file_id);
            debug!(
                "Aborting index build task since index is already being built for region file {:?}",
                region_file_id
            );
            task.on_success(IndexBuildOutcome::Aborted(format!(
                "Index is already being built for region file {:?}",
                region_file_id
            )))
            .await;
            task.listener.on_index_build_abort(region_file_id).await;
            return Ok(());
        }

        status.pending_tasks.push(task);

        self.schedule_next_build_batch(version_control);
        Ok(())
    }

    /// Schedule tasks until reaching the files limit or no more tasks.
    fn schedule_next_build_batch(&mut self, version_control: &VersionControlRef) {
        let mut building_count = 0;
        for status in self.region_status.values() {
            building_count += status.building_files.len();
        }

        while building_count < self.files_limit {
            if let Some(task) = self.find_next_task() {
                let region_id = task.file_meta.region_id;
                let file_id = task.file_meta.file_id;
                let job = task.into_index_build_job(version_control.clone());
                if self.scheduler.schedule(job).is_ok() {
                    if let Some(status) = self.region_status.get_mut(&region_id) {
                        status.building_files.insert(file_id);
                        building_count += 1;
                        status
                            .pending_tasks
                            .retain(|t| t.file_meta.file_id != file_id);
                    } else {
                        error!(
                            "Region status not found when scheduling index build task, region: {}",
                            region_id
                        );
                    }
                } else {
                    error!(
                        "Failed to schedule index build job, region: {}, file_id: {}",
                        region_id, file_id
                    );
                }
            } else {
                // No more tasks to schedule.
                break;
            }
        }
    }

    /// Find the next task which has the highest priority to run.
    fn find_next_task(&self) -> Option<IndexBuildTask> {
        self.region_status
            .iter()
            .filter_map(|(_, status)| status.pending_tasks.peek())
            .max()
            .cloned()
    }

    pub(crate) fn on_task_stopped(
        &mut self,
        region_id: RegionId,
        file_id: FileId,
        version_control: &VersionControlRef,
    ) {
        if let Some(status) = self.region_status.get_mut(&region_id) {
            status.building_files.remove(&file_id);
            if status.building_files.is_empty() && status.pending_tasks.is_empty() {
                // No more tasks for this region, remove it.
                self.region_status.remove(&region_id);
            }
        }

        self.schedule_next_build_batch(version_control);
    }

    pub(crate) async fn on_failure(&mut self, region_id: RegionId, err: Arc<Error>) {
        error!(
            err; "Index build scheduler encountered failure for region {}, removing all pending tasks.",
            region_id
        );
        let Some(status) = self.region_status.remove(&region_id) else {
            return;
        };
        status.on_failure(err).await;
    }

    /// Notifies the scheduler that the region is dropped.
    pub(crate) async fn on_region_dropped(&mut self, region_id: RegionId) {
        self.remove_region_on_failure(
            region_id,
            Arc::new(RegionDroppedSnafu { region_id }.build()),
        )
        .await;
    }

    /// Notifies the scheduler that the region is closed.
    pub(crate) async fn on_region_closed(&mut self, region_id: RegionId) {
        self.remove_region_on_failure(region_id, Arc::new(RegionClosedSnafu { region_id }.build()))
            .await;
    }

    /// Notifies the scheduler that the region is truncated.
    pub(crate) async fn on_region_truncated(&mut self, region_id: RegionId) {
        self.remove_region_on_failure(
            region_id,
            Arc::new(RegionTruncatedSnafu { region_id }.build()),
        )
        .await;
    }

    async fn remove_region_on_failure(&mut self, region_id: RegionId, err: Arc<Error>) {
        let Some(status) = self.region_status.remove(&region_id) else {
            return;
        };
        status.on_failure(err).await;
    }
}

/// Decodes primary keys from a flat format RecordBatch.
/// Returns a list of (decoded_pk_value, count) tuples where count is the number of occurrences.
pub(crate) fn decode_primary_keys_with_counts(
    batch: &RecordBatch,
    codec: &IndexValuesCodec,
) -> Result<Vec<(CompositeValues, usize)>> {
    let primary_key_index = primary_key_column_index(batch.num_columns());
    let pk_dict_array = batch
        .column(primary_key_index)
        .as_any()
        .downcast_ref::<PrimaryKeyArray>()
        .context(InvalidRecordBatchSnafu {
            reason: "Primary key column is not a dictionary array",
        })?;
    let pk_values_array = pk_dict_array
        .values()
        .as_any()
        .downcast_ref::<BinaryArray>()
        .context(InvalidRecordBatchSnafu {
            reason: "Primary key values are not binary array",
        })?;
    let keys = pk_dict_array.keys();

    // Decodes primary keys and count consecutive occurrences
    let mut result: Vec<(CompositeValues, usize)> = Vec::new();
    let mut prev_key: Option<u32> = None;

    for i in 0..keys.len() {
        let current_key = keys.value(i);

        // Checks if current key is the same as previous key
        if let Some(prev) = prev_key
            && prev == current_key
        {
            // Safety: We already have a key in the result vector.
            result.last_mut().unwrap().1 += 1;
            continue;
        }

        // New key, decodes it.
        let pk_bytes = pk_values_array.value(current_key as usize);
        let decoded_value = codec.decoder().decode(pk_bytes).context(DecodeSnafu)?;

        result.push((decoded_value, 1));
        prev_key = Some(current_key);
    }

    Ok(result)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn build_tag_inverted_index_from_gpu_tag_grouped(
    metadata: &RegionMetadataRef,
    access_layer: &AccessLayerRef,
    file_meta: &FileMeta,
    index_options: &IndexOptions,
    _inverted_index_config: &InvertedIndexConfig,
    row_group_size: usize,
    entry_column_ids: Vec<u32>,
    entry_value_offsets: Vec<u32>,
    entry_segment_starts: Vec<u32>,
    entry_segment_counts: Vec<u32>,
    value_bytes: Vec<u8>,
    segment_ids: Vec<u32>,
    null_column_ids: Vec<u32>,
    null_segment_ids: Vec<u32>,
) -> Result<IndexOutput> {
    if (entry_column_ids.is_empty() && null_column_ids.is_empty()) || file_meta.num_rows == 0 {
        return Ok(IndexOutput::default());
    }

    let indexed_tag_column_ids = metadata
        .inverted_indexed_column_ids(index_options.inverted_index.ignore_column_ids.iter())
        .into_iter()
        .filter(|column_id| {
            metadata
                .column_by_id(*column_id)
                .is_some_and(|column| column.semantic_type == SemanticType::Tag)
        })
        .collect::<HashSet<_>>();
    if indexed_tag_column_ids.is_empty() {
        return Ok(IndexOutput::default());
    }

    let Some(mut segment_row_count) =
        NonZeroUsize::new(index_options.inverted_index.segment_row_count)
    else {
        return Ok(IndexOutput::default());
    };
    let Some(row_group_size) = NonZeroUsize::new(row_group_size) else {
        return Ok(IndexOutput::default());
    };
    if row_group_size.get() % segment_row_count.get() != 0 {
        segment_row_count = row_group_size;
    }

    struct TagIndexRows {
        null_segments: Vec<u32>,
        values: BTreeMap<Bytes, Vec<u32>>,
    }

    fn bitmap_from_segments(mut segments: Vec<u32>) -> Bitmap {
        segments.sort_unstable();
        segments.dedup();
        let mut bitmap = Bitmap::new_roaring();
        for segment_id in segments {
            bitmap.insert_range(segment_id as usize..=segment_id as usize);
        }
        bitmap
    }

    ensure!(
        entry_value_offsets.len() == entry_column_ids.len() + 1
            && entry_segment_starts.len() == entry_column_ids.len()
            && entry_segment_counts.len() == entry_column_ids.len()
            && null_column_ids.len() == null_segment_ids.len(),
        InvalidRecordBatchSnafu {
            reason: format!(
                "invalid flat GPU tag inverted buffers: entries={}, value_offsets={}, starts={}, counts={}, null_column_ids={}, null_segment_ids={}",
                entry_column_ids.len(),
                entry_value_offsets.len(),
                entry_segment_starts.len(),
                entry_segment_counts.len(),
                null_column_ids.len(),
                null_segment_ids.len(),
            ),
        }
    );

    let mut rows_by_column = indexed_tag_column_ids
        .iter()
        .map(|column_id| {
            (
                *column_id,
                TagIndexRows {
                    null_segments: Vec::new(),
                    values: BTreeMap::new(),
                },
            )
        })
        .collect::<HashMap<_, _>>();

    for row in 0..entry_column_ids.len() {
        let column_id = entry_column_ids[row];
        if !indexed_tag_column_ids.contains(&column_id) {
            continue;
        }

        let value_start = entry_value_offsets[row] as usize;
        let value_end = entry_value_offsets[row + 1] as usize;
        ensure!(
            value_end >= value_start && value_end <= value_bytes.len(),
            InvalidRecordBatchSnafu {
                reason: format!(
                    "tag value slice out of bounds: start={}, end={}, value_bytes_len={}",
                    value_start,
                    value_end,
                    value_bytes.len(),
                ),
            }
        );

        let start = entry_segment_starts[row] as usize;
        let count = entry_segment_counts[row] as usize;
        let end = start + count;
        ensure!(
            end <= segment_ids.len(),
            InvalidRecordBatchSnafu {
                reason: format!(
                    "segment slice out of bounds: start={}, count={}, values_len={}",
                    start,
                    count,
                    segment_ids.len()
                ),
            }
        );

        rows_by_column
            .get_mut(&column_id)
            .unwrap()
            .values
            .entry(value_bytes[value_start..value_end].to_vec())
            .or_default()
            .extend(segment_ids[start..end].iter().copied());
    }

    for row in 0..null_column_ids.len() {
        let column_id = null_column_ids[row];
        if let Some(rows) = rows_by_column.get_mut(&column_id) {
            rows.null_segments.push(null_segment_ids[row]);
        }
    }

    let mut blob = Cursor::new(Vec::new());
    let mut index_writer = InvertedIndexBlobWriter::new(&mut blob);
    let mut indexed_columns = rows_by_column.keys().copied().collect::<Vec<_>>();
    indexed_columns.sort_unstable();
    indexed_columns.retain(|column_id| {
        rows_by_column
            .get(column_id)
            .is_some_and(|rows| !rows.null_segments.is_empty() || !rows.values.is_empty())
    });

    for column_id in &indexed_columns {
        let rows = rows_by_column.remove(column_id).unwrap();
        let null_bitmap = bitmap_from_segments(rows.null_segments);
        index_writer
            .add_index(
                format!("{}", IndexTarget::ColumnId(*column_id)),
                null_bitmap,
                Box::new(stream::iter(rows.values.into_iter().map(
                    |(value, segments)| Ok((value, bitmap_from_segments(segments))),
                ))),
                BitmapType::Roaring,
            )
            .await
            .context(IndexFinishSnafu)?;
    }

    if indexed_columns.is_empty() {
        return Ok(IndexOutput::default());
    }

    index_writer
        .finish(file_meta.num_rows, segment_row_count)
        .await
        .context(IndexFinishSnafu)?;
    drop(index_writer);

    let puffin_manager = access_layer.build_puffin_manager();
    let region_file_id = RegionFileId::new(file_meta.region_id, file_meta.file_id);
    let mut puffin_writer = puffin_manager
        .writer(&region_file_id)
        .await
        .map_err(|err| Error::External {
            source: BoxedError::new(err),
            context: "failed to create puffin writer for GPU tag inverted index".to_string(),
            location: snafu::Location::generate(),
        })?;
    puffin_writer
        .put_blob(
            INDEX_BLOB_TYPE,
            Cursor::new(blob.into_inner()),
            PutOptions::default(),
            Default::default(),
        )
        .await
        .context(PuffinAddBlobSnafu)?;
    let file_size = puffin_writer
        .finish()
        .await
        .map_err(|err| Error::External {
            source: BoxedError::new(err),
            context: "failed to finish puffin writer for GPU tag inverted index".to_string(),
            location: snafu::Location::generate(),
        })?;

    Ok(IndexOutput {
        file_size,
        inverted_index: InvertedIndexOutput {
            index_size: file_size,
            row_count: file_meta.num_rows as usize,
            columns: indexed_columns,
        },
        ..Default::default()
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn build_indexes_from_existing_sst(
    metadata: &RegionMetadataRef,
    access_layer: &AccessLayerRef,
    file_meta: &FileMeta,
    index_options: &IndexOptions,
    inverted_index_config: &InvertedIndexConfig,
    fulltext_index_config: &FulltextIndexConfig,
    bloom_filter_index_config: &BloomFilterConfig,
    row_group_size: usize,
    build_type: IndexBuildType,
) -> Result<IndexOutput> {
    let indexer_builder = IndexerBuilderImpl {
        build_type,
        metadata: metadata.clone(),
        row_group_size,
        puffin_manager: access_layer.build_puffin_manager(),
        intermediate_manager: access_layer.intermediate_manager().clone(),
        index_options: index_options.clone(),
        inverted_index_config: inverted_index_config.clone(),
        fulltext_index_config: fulltext_index_config.clone(),
        bloom_filter_index_config: bloom_filter_index_config.clone(),
    };
    let mut indexer = indexer_builder.build(file_meta.file_id).await;

    let mut parquet_reader = access_layer
        .read_sst(FileHandle::new(
            file_meta.clone(),
            Arc::new(crate::sst::file_purger::NoopFilePurger),
        ))
        .build()
        .await?;

    loop {
        match parquet_reader.next_batch().await {
            Ok(Some(batch)) => {
                indexer.update(&mut batch.clone()).await;
            }
            Ok(None) => break,
            Err(err) => {
                indexer.abort().await;
                return Err(err);
            }
        }
    }

    Ok(indexer.finish().await)
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::sync::Arc;

    use api::v1::SemanticType;
    use common_base::readable_size::ReadableSize;
    use datafusion_common::HashMap;
    use datafusion_expr::{col, lit};
    use datatypes::data_type::ConcreteDataType;
    use datatypes::schema::{
        ColumnSchema, FulltextOptions, SkippingIndexOptions, SkippingIndexType,
    };
    use datatypes::value::ValueRef;
    use mito_codec::row_converter::{DensePrimaryKeyCodec, PrimaryKeyCodecExt, SortField};
    use object_store::ObjectStore;
    use object_store::services::Memory;
    use puffin_manager::PuffinManagerFactory;
    use store_api::codec::PrimaryKeyEncoding;
    use store_api::metadata::{ColumnMetadata, RegionMetadataBuilder};
    use store_api::storage::RegionId;
    use tokio::sync::mpsc;

    use super::*;
    use crate::access_layer::{FilePathProvider, Metrics, SstWriteRequest, WriteType};
    use crate::cache::write_cache::WriteCache;
    use crate::compaction::gpu_compactor::{
        GpuCompactionInput, GpuCompactionJob, GpuCompactionOptions, GpuCompactionOutput,
        GpuCompactionProfile, GpuCompactionResult, GpuCompactor, GpuComputeHandle,
        GpuRowGroupRange, GpuTagInvertedResult, gpu_job_create, gpu_job_destroy,
        gpu_job_start_compute, gpu_job_wait_compute, gpu_job_wait_read,
        gpu_job_write_outputs_with_tag_inverted, gpu_tag_inverted_destroy,
    };
    use crate::config::{FulltextIndexConfig, GpuMergeBackend, IndexBuildMode, MitoConfig, Mode};
    use crate::memtable::time_partition::TimePartitions;
    use crate::region::options::MergeMode;
    use crate::region::version::{VersionBuilder, VersionControl};
    use crate::sst::file::RegionFileId;
    use crate::sst::file_purger::NoopFilePurger;
    use crate::sst::index::inverted_index::applier::builder::InvertedIndexApplierBuilder;
    use crate::sst::location;
    use crate::sst::parquet::WriteOptions;
    use crate::test_util::memtable_util::EmptyMemtableBuilder;
    use crate::test_util::scheduler_util::SchedulerEnv;
    use crate::test_util::sst_util::{new_batch_by_range, new_source, sst_region_metadata};

    struct MetaConfig {
        with_inverted: bool,
        with_fulltext: bool,
        with_skipping_bloom: bool,
    }

    fn mock_region_metadata(
        MetaConfig {
            with_inverted,
            with_fulltext,
            with_skipping_bloom,
        }: MetaConfig,
    ) -> RegionMetadataRef {
        let mut builder = RegionMetadataBuilder::new(RegionId::new(1, 2));
        let mut column_schema = ColumnSchema::new("a", ConcreteDataType::int64_datatype(), false);
        if with_inverted {
            column_schema = column_schema.with_inverted_index(true);
        }
        builder
            .push_column_metadata(ColumnMetadata {
                column_schema,
                semantic_type: SemanticType::Field,
                column_id: 1,
            })
            .push_column_metadata(ColumnMetadata {
                column_schema: ColumnSchema::new("b", ConcreteDataType::float64_datatype(), false),
                semantic_type: SemanticType::Field,
                column_id: 2,
            })
            .push_column_metadata(ColumnMetadata {
                column_schema: ColumnSchema::new(
                    "c",
                    ConcreteDataType::timestamp_millisecond_datatype(),
                    false,
                ),
                semantic_type: SemanticType::Timestamp,
                column_id: 3,
            });

        if with_fulltext {
            let column_schema =
                ColumnSchema::new("text", ConcreteDataType::string_datatype(), true)
                    .with_fulltext_options(FulltextOptions {
                        enable: true,
                        ..Default::default()
                    })
                    .unwrap();

            let column = ColumnMetadata {
                column_schema,
                semantic_type: SemanticType::Field,
                column_id: 4,
            };

            builder.push_column_metadata(column);
        }

        if with_skipping_bloom {
            let column_schema =
                ColumnSchema::new("bloom", ConcreteDataType::string_datatype(), false)
                    .with_skipping_options(SkippingIndexOptions::new_unchecked(
                        42,
                        0.01,
                        SkippingIndexType::BloomFilter,
                    ))
                    .unwrap();

            let column = ColumnMetadata {
                column_schema,
                semantic_type: SemanticType::Field,
                column_id: 5,
            };

            builder.push_column_metadata(column);
        }

        Arc::new(builder.build().unwrap())
    }

    fn mock_object_store() -> ObjectStore {
        ObjectStore::new(Memory::default()).unwrap().finish()
    }

    async fn mock_intm_mgr(path: impl AsRef<str>) -> IntermediateManager {
        IntermediateManager::init_fs(path).await.unwrap()
    }
    struct NoopPathProvider;

    impl FilePathProvider for NoopPathProvider {
        fn build_index_file_path(&self, _file_id: RegionFileId) -> String {
            unreachable!()
        }

        fn build_sst_file_path(&self, _file_id: RegionFileId) -> String {
            unreachable!()
        }
    }

    async fn mock_sst_file(
        metadata: RegionMetadataRef,
        env: &SchedulerEnv,
        build_mode: IndexBuildMode,
    ) -> SstInfo {
        let source = new_source(&[
            new_batch_by_range(&["a", "d"], 0, 60),
            new_batch_by_range(&["b", "f"], 0, 40),
            new_batch_by_range(&["b", "h"], 100, 200),
        ]);
        let mut index_config = MitoConfig::default().index;
        index_config.build_mode = build_mode;
        let write_request = SstWriteRequest {
            op_type: OperationType::Flush,
            metadata: metadata.clone(),
            source: either::Left(source),
            storage: None,
            max_sequence: None,
            cache_manager: Default::default(),
            index_options: IndexOptions::default(),
            index_config,
            inverted_index_config: Default::default(),
            fulltext_index_config: Default::default(),
            bloom_filter_index_config: Default::default(),
        };
        let mut metrics = Metrics::new(WriteType::Flush);
        env.access_layer
            .write_sst(write_request, &WriteOptions::default(), &mut metrics)
            .await
            .unwrap()
            .remove(0)
    }

    async fn mock_version_control(
        metadata: RegionMetadataRef,
        file_purger: FilePurgerRef,
        files: HashMap<FileId, FileMeta>,
    ) -> VersionControlRef {
        let mutable = Arc::new(TimePartitions::new(
            metadata.clone(),
            Arc::new(EmptyMemtableBuilder::default()),
            0,
            None,
        ));
        let version_builder = VersionBuilder::new(metadata, mutable)
            .add_files(file_purger, files.values().cloned())
            .build();
        Arc::new(VersionControl::new(version_builder))
    }

    async fn mock_indexer_builder(
        metadata: RegionMetadataRef,
        env: &SchedulerEnv,
    ) -> Arc<dyn IndexerBuilder + Send + Sync> {
        let (dir, factory) = PuffinManagerFactory::new_for_test_async("mock_indexer_builder").await;
        let intm_manager = mock_intm_mgr(dir.path().to_string_lossy()).await;
        let puffin_manager = factory.build(
            env.access_layer.object_store().clone(),
            RegionFilePathFactory::new(
                env.access_layer.table_dir().to_string(),
                env.access_layer.path_type(),
            ),
        );
        Arc::new(IndexerBuilderImpl {
            build_type: IndexBuildType::Flush,
            metadata,
            row_group_size: 1024,
            puffin_manager,
            intermediate_manager: intm_manager,
            index_options: IndexOptions::default(),
            inverted_index_config: InvertedIndexConfig::default(),
            fulltext_index_config: FulltextIndexConfig::default(),
            bloom_filter_index_config: BloomFilterConfig::default(),
        })
    }

    #[tokio::test]
    async fn test_build_indexer_basic() {
        let (dir, factory) =
            PuffinManagerFactory::new_for_test_async("test_build_indexer_basic_").await;
        let intm_manager = mock_intm_mgr(dir.path().to_string_lossy()).await;

        let metadata = mock_region_metadata(MetaConfig {
            with_inverted: true,
            with_fulltext: true,
            with_skipping_bloom: true,
        });
        let indexer = IndexerBuilderImpl {
            build_type: IndexBuildType::Flush,
            metadata,
            row_group_size: 1024,
            puffin_manager: factory.build(mock_object_store(), NoopPathProvider),
            intermediate_manager: intm_manager,
            index_options: IndexOptions::default(),
            inverted_index_config: InvertedIndexConfig::default(),
            fulltext_index_config: FulltextIndexConfig::default(),
            bloom_filter_index_config: BloomFilterConfig::default(),
        }
        .build(FileId::random())
        .await;

        assert!(indexer.inverted_indexer.is_some());
        assert!(indexer.fulltext_indexer.is_some());
        assert!(indexer.bloom_filter_indexer.is_some());
    }

    #[tokio::test]
    async fn test_build_indexer_disable_create() {
        let (dir, factory) =
            PuffinManagerFactory::new_for_test_async("test_build_indexer_disable_create_").await;
        let intm_manager = mock_intm_mgr(dir.path().to_string_lossy()).await;

        let metadata = mock_region_metadata(MetaConfig {
            with_inverted: true,
            with_fulltext: true,
            with_skipping_bloom: true,
        });
        let indexer = IndexerBuilderImpl {
            build_type: IndexBuildType::Flush,
            metadata: metadata.clone(),
            row_group_size: 1024,
            puffin_manager: factory.build(mock_object_store(), NoopPathProvider),
            intermediate_manager: intm_manager.clone(),
            index_options: IndexOptions::default(),
            inverted_index_config: InvertedIndexConfig {
                create_on_flush: Mode::Disable,
                ..Default::default()
            },
            fulltext_index_config: FulltextIndexConfig::default(),
            bloom_filter_index_config: BloomFilterConfig::default(),
        }
        .build(FileId::random())
        .await;

        assert!(indexer.inverted_indexer.is_none());
        assert!(indexer.fulltext_indexer.is_some());
        assert!(indexer.bloom_filter_indexer.is_some());

        let indexer = IndexerBuilderImpl {
            build_type: IndexBuildType::Compact,
            metadata: metadata.clone(),
            row_group_size: 1024,
            puffin_manager: factory.build(mock_object_store(), NoopPathProvider),
            intermediate_manager: intm_manager.clone(),
            index_options: IndexOptions::default(),
            inverted_index_config: InvertedIndexConfig::default(),
            fulltext_index_config: FulltextIndexConfig {
                create_on_compaction: Mode::Disable,
                ..Default::default()
            },
            bloom_filter_index_config: BloomFilterConfig::default(),
        }
        .build(FileId::random())
        .await;

        assert!(indexer.inverted_indexer.is_some());
        assert!(indexer.fulltext_indexer.is_none());
        assert!(indexer.bloom_filter_indexer.is_some());

        let indexer = IndexerBuilderImpl {
            build_type: IndexBuildType::Compact,
            metadata,
            row_group_size: 1024,
            puffin_manager: factory.build(mock_object_store(), NoopPathProvider),
            intermediate_manager: intm_manager,
            index_options: IndexOptions::default(),
            inverted_index_config: InvertedIndexConfig::default(),
            fulltext_index_config: FulltextIndexConfig::default(),
            bloom_filter_index_config: BloomFilterConfig {
                create_on_compaction: Mode::Disable,
                ..Default::default()
            },
        }
        .build(FileId::random())
        .await;

        assert!(indexer.inverted_indexer.is_some());
        assert!(indexer.fulltext_indexer.is_some());
        assert!(indexer.bloom_filter_indexer.is_none());
    }

    #[tokio::test]
    async fn test_build_indexer_no_required() {
        let (dir, factory) =
            PuffinManagerFactory::new_for_test_async("test_build_indexer_no_required_").await;
        let intm_manager = mock_intm_mgr(dir.path().to_string_lossy()).await;

        let metadata = mock_region_metadata(MetaConfig {
            with_inverted: false,
            with_fulltext: true,
            with_skipping_bloom: true,
        });
        let indexer = IndexerBuilderImpl {
            build_type: IndexBuildType::Flush,
            metadata: metadata.clone(),
            row_group_size: 1024,
            puffin_manager: factory.build(mock_object_store(), NoopPathProvider),
            intermediate_manager: intm_manager.clone(),
            index_options: IndexOptions::default(),
            inverted_index_config: InvertedIndexConfig::default(),
            fulltext_index_config: FulltextIndexConfig::default(),
            bloom_filter_index_config: BloomFilterConfig::default(),
        }
        .build(FileId::random())
        .await;

        assert!(indexer.inverted_indexer.is_none());
        assert!(indexer.fulltext_indexer.is_some());
        assert!(indexer.bloom_filter_indexer.is_some());

        let metadata = mock_region_metadata(MetaConfig {
            with_inverted: true,
            with_fulltext: false,
            with_skipping_bloom: true,
        });
        let indexer = IndexerBuilderImpl {
            build_type: IndexBuildType::Flush,
            metadata: metadata.clone(),
            row_group_size: 1024,
            puffin_manager: factory.build(mock_object_store(), NoopPathProvider),
            intermediate_manager: intm_manager.clone(),
            index_options: IndexOptions::default(),
            inverted_index_config: InvertedIndexConfig::default(),
            fulltext_index_config: FulltextIndexConfig::default(),
            bloom_filter_index_config: BloomFilterConfig::default(),
        }
        .build(FileId::random())
        .await;

        assert!(indexer.inverted_indexer.is_some());
        assert!(indexer.fulltext_indexer.is_none());
        assert!(indexer.bloom_filter_indexer.is_some());

        let metadata = mock_region_metadata(MetaConfig {
            with_inverted: true,
            with_fulltext: true,
            with_skipping_bloom: false,
        });
        let indexer = IndexerBuilderImpl {
            build_type: IndexBuildType::Flush,
            metadata: metadata.clone(),
            row_group_size: 1024,
            puffin_manager: factory.build(mock_object_store(), NoopPathProvider),
            intermediate_manager: intm_manager,
            index_options: IndexOptions::default(),
            inverted_index_config: InvertedIndexConfig::default(),
            fulltext_index_config: FulltextIndexConfig::default(),
            bloom_filter_index_config: BloomFilterConfig::default(),
        }
        .build(FileId::random())
        .await;

        assert!(indexer.inverted_indexer.is_some());
        assert!(indexer.fulltext_indexer.is_some());
        assert!(indexer.bloom_filter_indexer.is_none());
    }

    #[tokio::test]
    async fn test_build_indexer_zero_row_group() {
        let (dir, factory) =
            PuffinManagerFactory::new_for_test_async("test_build_indexer_zero_row_group_").await;
        let intm_manager = mock_intm_mgr(dir.path().to_string_lossy()).await;

        let metadata = mock_region_metadata(MetaConfig {
            with_inverted: true,
            with_fulltext: true,
            with_skipping_bloom: true,
        });
        let indexer = IndexerBuilderImpl {
            build_type: IndexBuildType::Flush,
            metadata,
            row_group_size: 0,
            puffin_manager: factory.build(mock_object_store(), NoopPathProvider),
            intermediate_manager: intm_manager,
            index_options: IndexOptions::default(),
            inverted_index_config: InvertedIndexConfig::default(),
            fulltext_index_config: FulltextIndexConfig::default(),
            bloom_filter_index_config: BloomFilterConfig::default(),
        }
        .build(FileId::random())
        .await;

        assert!(indexer.inverted_indexer.is_none());
    }

    #[tokio::test]
    async fn test_index_build_task_sst_not_exist() {
        let env = SchedulerEnv::new().await;
        let (tx, _rx) = mpsc::channel(4);
        let (result_tx, mut result_rx) = mpsc::channel::<Result<IndexBuildOutcome>>(4);
        let mut scheduler = env.mock_index_build_scheduler(4);
        let metadata = Arc::new(sst_region_metadata());
        let manifest_ctx = env.mock_manifest_context(metadata.clone()).await;
        let file_purger = Arc::new(NoopFilePurger {});
        let files = HashMap::new();
        let version_control =
            mock_version_control(metadata.clone(), file_purger.clone(), files).await;
        let region_id = metadata.region_id;
        let indexer_builder = mock_indexer_builder(metadata, &env).await;

        // Create mock task.
        let task = IndexBuildTask {
            file_meta: FileMeta {
                region_id,
                file_id: FileId::random(),
                file_size: 100,
                ..Default::default()
            },
            reason: IndexBuildType::Flush,
            access_layer: env.access_layer.clone(),
            listener: WorkerListener::default(),
            manifest_ctx,
            write_cache: None,
            file_purger,
            indexer_builder,
            request_sender: tx,
            result_sender: result_tx,
        };

        // Schedule the build task and check result.
        scheduler
            .schedule_build(&version_control, task)
            .await
            .unwrap();
        match result_rx.recv().await.unwrap() {
            Ok(outcome) => {
                if outcome == IndexBuildOutcome::Finished {
                    panic!("Expect aborted result due to missing SST file")
                }
            }
            _ => panic!("Expect aborted result due to missing SST file"),
        }
    }

    #[tokio::test]
    async fn test_index_build_task_sst_exist() {
        let env = SchedulerEnv::new().await;
        let mut scheduler = env.mock_index_build_scheduler(4);
        let metadata = Arc::new(sst_region_metadata());
        let manifest_ctx = env.mock_manifest_context(metadata.clone()).await;
        let region_id = metadata.region_id;
        let file_purger = Arc::new(NoopFilePurger {});
        let sst_info = mock_sst_file(metadata.clone(), &env, IndexBuildMode::Async).await;
        let file_meta = FileMeta {
            region_id,
            file_id: sst_info.file_id,
            file_size: sst_info.file_size,
            index_file_size: sst_info.index_metadata.file_size,
            num_rows: sst_info.num_rows as u64,
            num_row_groups: sst_info.num_row_groups,
            ..Default::default()
        };
        let files = HashMap::from([(file_meta.file_id, file_meta.clone())]);
        let version_control =
            mock_version_control(metadata.clone(), file_purger.clone(), files).await;
        let indexer_builder = mock_indexer_builder(metadata.clone(), &env).await;

        // Create mock task.
        let (tx, mut rx) = mpsc::channel(4);
        let (result_tx, mut result_rx) = mpsc::channel::<Result<IndexBuildOutcome>>(4);
        let task = IndexBuildTask {
            file_meta: file_meta.clone(),
            reason: IndexBuildType::Flush,
            access_layer: env.access_layer.clone(),
            listener: WorkerListener::default(),
            manifest_ctx,
            write_cache: None,
            file_purger,
            indexer_builder,
            request_sender: tx,
            result_sender: result_tx,
        };

        scheduler
            .schedule_build(&version_control, task)
            .await
            .unwrap();

        // The task should finish successfully.
        match result_rx.recv().await.unwrap() {
            Ok(outcome) => {
                assert_eq!(outcome, IndexBuildOutcome::Finished);
            }
            _ => panic!("Expect finished result"),
        }

        // A notification should be sent to the worker to update the manifest.
        let worker_req = rx.recv().await.unwrap().request;
        match worker_req {
            WorkerRequest::Background {
                region_id: req_region_id,
                notify: BackgroundNotify::IndexBuildFinished(finished),
            } => {
                assert_eq!(req_region_id, region_id);
                assert_eq!(finished.edit.files_to_add.len(), 1);
                let updated_meta = &finished.edit.files_to_add[0];

                // The mock indexer builder creates all index types.
                assert!(!updated_meta.available_indexes.is_empty());
                assert!(updated_meta.index_file_size > 0);
                assert_eq!(updated_meta.file_id, file_meta.file_id);
            }
            _ => panic!("Unexpected worker request: {:?}", worker_req),
        }
    }

    async fn schedule_index_build_task_with_mode(build_mode: IndexBuildMode) {
        let env = SchedulerEnv::new().await;
        let mut scheduler = env.mock_index_build_scheduler(4);
        let metadata = Arc::new(sst_region_metadata());
        let manifest_ctx = env.mock_manifest_context(metadata.clone()).await;
        let file_purger = Arc::new(NoopFilePurger {});
        let region_id = metadata.region_id;
        let sst_info = mock_sst_file(metadata.clone(), &env, build_mode.clone()).await;
        let file_meta = FileMeta {
            region_id,
            file_id: sst_info.file_id,
            file_size: sst_info.file_size,
            index_file_size: sst_info.index_metadata.file_size,
            num_rows: sst_info.num_rows as u64,
            num_row_groups: sst_info.num_row_groups,
            ..Default::default()
        };
        let files = HashMap::from([(file_meta.file_id, file_meta.clone())]);
        let version_control =
            mock_version_control(metadata.clone(), file_purger.clone(), files).await;
        let indexer_builder = mock_indexer_builder(metadata.clone(), &env).await;

        // Create mock task.
        let (tx, _rx) = mpsc::channel(4);
        let (result_tx, mut result_rx) = mpsc::channel::<Result<IndexBuildOutcome>>(4);
        let task = IndexBuildTask {
            file_meta: file_meta.clone(),
            reason: IndexBuildType::Flush,
            access_layer: env.access_layer.clone(),
            listener: WorkerListener::default(),
            manifest_ctx,
            write_cache: None,
            file_purger,
            indexer_builder,
            request_sender: tx,
            result_sender: result_tx,
        };

        scheduler
            .schedule_build(&version_control, task)
            .await
            .unwrap();

        let puffin_path = location::index_file_path(
            env.access_layer.table_dir(),
            RegionFileId::new(region_id, file_meta.file_id),
            env.access_layer.path_type(),
        );

        if build_mode == IndexBuildMode::Async {
            // The index file should not exist before the task finishes.
            assert!(
                !env.access_layer
                    .object_store()
                    .exists(&puffin_path)
                    .await
                    .unwrap()
            );
        } else {
            // The index file should exist before the task finishes.
            assert!(
                env.access_layer
                    .object_store()
                    .exists(&puffin_path)
                    .await
                    .unwrap()
            );
        }

        // The task should finish successfully.
        match result_rx.recv().await.unwrap() {
            Ok(outcome) => {
                assert_eq!(outcome, IndexBuildOutcome::Finished);
            }
            _ => panic!("Expect finished result"),
        }

        // The index file should exist after the task finishes.
        assert!(
            env.access_layer
                .object_store()
                .exists(&puffin_path)
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_index_build_task_build_mode() {
        schedule_index_build_task_with_mode(IndexBuildMode::Async).await;
        schedule_index_build_task_with_mode(IndexBuildMode::Sync).await;
    }

    #[tokio::test]
    async fn test_index_build_task_no_index() {
        let env = SchedulerEnv::new().await;
        let mut scheduler = env.mock_index_build_scheduler(4);
        let mut metadata = sst_region_metadata();
        // Unset indexes in metadata to simulate no index scenario.
        metadata.column_metadatas.iter_mut().for_each(|col| {
            col.column_schema.set_inverted_index(false);
            let _ = col.column_schema.unset_skipping_options();
        });
        let region_id = metadata.region_id;
        let metadata = Arc::new(metadata);
        let manifest_ctx = env.mock_manifest_context(metadata.clone()).await;
        let file_purger = Arc::new(NoopFilePurger {});
        let sst_info = mock_sst_file(metadata.clone(), &env, IndexBuildMode::Async).await;
        let file_meta = FileMeta {
            region_id,
            file_id: sst_info.file_id,
            file_size: sst_info.file_size,
            index_file_size: sst_info.index_metadata.file_size,
            num_rows: sst_info.num_rows as u64,
            num_row_groups: sst_info.num_row_groups,
            ..Default::default()
        };
        let files = HashMap::from([(file_meta.file_id, file_meta.clone())]);
        let version_control =
            mock_version_control(metadata.clone(), file_purger.clone(), files).await;
        let indexer_builder = mock_indexer_builder(metadata.clone(), &env).await;

        // Create mock task.
        let (tx, mut rx) = mpsc::channel(4);
        let (result_tx, mut result_rx) = mpsc::channel::<Result<IndexBuildOutcome>>(4);
        let task = IndexBuildTask {
            file_meta: file_meta.clone(),
            reason: IndexBuildType::Flush,
            access_layer: env.access_layer.clone(),
            listener: WorkerListener::default(),
            manifest_ctx,
            write_cache: None,
            file_purger,
            indexer_builder,
            request_sender: tx,
            result_sender: result_tx,
        };

        scheduler
            .schedule_build(&version_control, task)
            .await
            .unwrap();

        // The task should finish successfully.
        match result_rx.recv().await.unwrap() {
            Ok(outcome) => {
                assert_eq!(outcome, IndexBuildOutcome::Finished);
            }
            _ => panic!("Expect finished result"),
        }

        // No index is built, so no notification should be sent to the worker.
        let _ = rx.recv().await.is_none();
    }

    #[tokio::test]
    async fn test_index_build_task_with_write_cache() {
        let env = SchedulerEnv::new().await;
        let mut scheduler = env.mock_index_build_scheduler(4);
        let metadata = Arc::new(sst_region_metadata());
        let manifest_ctx = env.mock_manifest_context(metadata.clone()).await;
        let file_purger = Arc::new(NoopFilePurger {});
        let region_id = metadata.region_id;

        let (dir, factory) = PuffinManagerFactory::new_for_test_async("test_write_cache").await;
        let intm_manager = mock_intm_mgr(dir.path().to_string_lossy()).await;

        // Create mock write cache
        let write_cache = Arc::new(
            WriteCache::new_fs(
                dir.path().to_str().unwrap(),
                ReadableSize::mb(10),
                None,
                None,
                factory,
                intm_manager,
            )
            .await
            .unwrap(),
        );
        // Indexer builder built from write cache.
        let indexer_builder = Arc::new(IndexerBuilderImpl {
            build_type: IndexBuildType::Flush,
            metadata: metadata.clone(),
            row_group_size: 1024,
            puffin_manager: write_cache.build_puffin_manager().clone(),
            intermediate_manager: write_cache.intermediate_manager().clone(),
            index_options: IndexOptions::default(),
            inverted_index_config: InvertedIndexConfig::default(),
            fulltext_index_config: FulltextIndexConfig::default(),
            bloom_filter_index_config: BloomFilterConfig::default(),
        });

        let sst_info = mock_sst_file(metadata.clone(), &env, IndexBuildMode::Async).await;
        let file_meta = FileMeta {
            region_id,
            file_id: sst_info.file_id,
            file_size: sst_info.file_size,
            index_file_size: sst_info.index_metadata.file_size,
            num_rows: sst_info.num_rows as u64,
            num_row_groups: sst_info.num_row_groups,
            ..Default::default()
        };
        let files = HashMap::from([(file_meta.file_id, file_meta.clone())]);
        let version_control =
            mock_version_control(metadata.clone(), file_purger.clone(), files).await;

        // Create mock task.
        let (tx, mut _rx) = mpsc::channel(4);
        let (result_tx, mut result_rx) = mpsc::channel::<Result<IndexBuildOutcome>>(4);
        let task = IndexBuildTask {
            file_meta: file_meta.clone(),
            reason: IndexBuildType::Flush,
            access_layer: env.access_layer.clone(),
            listener: WorkerListener::default(),
            manifest_ctx,
            write_cache: Some(write_cache.clone()),
            file_purger,
            indexer_builder,
            request_sender: tx,
            result_sender: result_tx,
        };

        scheduler
            .schedule_build(&version_control, task)
            .await
            .unwrap();

        // The task should finish successfully.
        match result_rx.recv().await.unwrap() {
            Ok(outcome) => {
                assert_eq!(outcome, IndexBuildOutcome::Finished);
            }
            _ => panic!("Expect finished result"),
        }

        // The write cache should contain the uploaded index file.
        let index_key = IndexKey::new(region_id, file_meta.file_id, FileType::Puffin);
        assert!(write_cache.file_cache().contains_key(&index_key));
    }

    async fn create_mock_task_for_schedule(
        env: &SchedulerEnv,
        file_id: FileId,
        region_id: RegionId,
        reason: IndexBuildType,
    ) -> IndexBuildTask {
        let metadata = Arc::new(sst_region_metadata());
        let manifest_ctx = env.mock_manifest_context(metadata.clone()).await;
        let file_purger = Arc::new(NoopFilePurger {});
        let indexer_builder = mock_indexer_builder(metadata, env).await;
        let (tx, _rx) = mpsc::channel(4);
        let (result_tx, _result_rx) = mpsc::channel::<Result<IndexBuildOutcome>>(4);

        IndexBuildTask {
            file_meta: FileMeta {
                region_id,
                file_id,
                file_size: 100,
                ..Default::default()
            },
            reason,
            access_layer: env.access_layer.clone(),
            listener: WorkerListener::default(),
            manifest_ctx,
            write_cache: None,
            file_purger,
            indexer_builder,
            request_sender: tx,
            result_sender: result_tx,
        }
    }

    #[tokio::test]
    async fn test_scheduler_comprehensive() {
        let env = SchedulerEnv::new().await;
        let mut scheduler = env.mock_index_build_scheduler(2);
        let metadata = Arc::new(sst_region_metadata());
        let region_id = metadata.region_id;
        let file_purger = Arc::new(NoopFilePurger {});

        // Prepare multiple files for testing
        let file_id1 = FileId::random();
        let file_id2 = FileId::random();
        let file_id3 = FileId::random();
        let file_id4 = FileId::random();
        let file_id5 = FileId::random();

        let mut files = HashMap::new();
        for file_id in [file_id1, file_id2, file_id3, file_id4, file_id5] {
            files.insert(
                file_id,
                FileMeta {
                    region_id,
                    file_id,
                    file_size: 100,
                    ..Default::default()
                },
            );
        }

        let version_control = mock_version_control(metadata, file_purger, files).await;

        // Test 1: Basic scheduling
        let task1 =
            create_mock_task_for_schedule(&env, file_id1, region_id, IndexBuildType::Flush).await;
        assert!(
            scheduler
                .schedule_build(&version_control, task1)
                .await
                .is_ok()
        );
        assert!(scheduler.region_status.contains_key(&region_id));
        let status = scheduler.region_status.get(&region_id).unwrap();
        assert_eq!(status.building_files.len(), 1);
        assert!(status.building_files.contains(&file_id1));

        // Test 2: Duplicate file scheduling (should be skipped)
        let task1_dup =
            create_mock_task_for_schedule(&env, file_id1, region_id, IndexBuildType::Flush).await;
        scheduler
            .schedule_build(&version_control, task1_dup)
            .await
            .unwrap();
        let status = scheduler.region_status.get(&region_id).unwrap();
        assert_eq!(status.building_files.len(), 1); // Still only one

        // Test 3: Fill up to limit (2 building tasks)
        let task2 =
            create_mock_task_for_schedule(&env, file_id2, region_id, IndexBuildType::Flush).await;
        scheduler
            .schedule_build(&version_control, task2)
            .await
            .unwrap();
        let status = scheduler.region_status.get(&region_id).unwrap();
        assert_eq!(status.building_files.len(), 2); // Reached limit
        assert_eq!(status.pending_tasks.len(), 0);

        // Test 4: Add tasks with different priorities to pending queue
        // Now all new tasks will be pending since we reached the limit
        let task3 =
            create_mock_task_for_schedule(&env, file_id3, region_id, IndexBuildType::Compact).await;
        let task4 =
            create_mock_task_for_schedule(&env, file_id4, region_id, IndexBuildType::SchemaChange)
                .await;
        let task5 =
            create_mock_task_for_schedule(&env, file_id5, region_id, IndexBuildType::Manual).await;

        scheduler
            .schedule_build(&version_control, task3)
            .await
            .unwrap();
        scheduler
            .schedule_build(&version_control, task4)
            .await
            .unwrap();
        scheduler
            .schedule_build(&version_control, task5)
            .await
            .unwrap();

        let status = scheduler.region_status.get(&region_id).unwrap();
        assert_eq!(status.building_files.len(), 2); // Still at limit
        assert_eq!(status.pending_tasks.len(), 3); // Three pending

        // Test 5: Task completion triggers scheduling next highest priority task (Manual)
        scheduler.on_task_stopped(region_id, file_id1, &version_control);
        let status = scheduler.region_status.get(&region_id).unwrap();
        assert!(!status.building_files.contains(&file_id1));
        assert_eq!(status.building_files.len(), 2); // Should schedule next task
        assert_eq!(status.pending_tasks.len(), 2); // One less pending
        // The highest priority task (Manual) should now be building
        assert!(status.building_files.contains(&file_id5));

        // Test 6: Complete another task, should schedule SchemaChange (second highest priority)
        scheduler.on_task_stopped(region_id, file_id2, &version_control);
        let status = scheduler.region_status.get(&region_id).unwrap();
        assert_eq!(status.building_files.len(), 2);
        assert_eq!(status.pending_tasks.len(), 1); // One less pending
        assert!(status.building_files.contains(&file_id4)); // SchemaChange should be building

        // Test 7: Complete remaining tasks and cleanup
        scheduler.on_task_stopped(region_id, file_id5, &version_control);
        scheduler.on_task_stopped(region_id, file_id4, &version_control);

        let status = scheduler.region_status.get(&region_id).unwrap();
        assert_eq!(status.building_files.len(), 1); // Last task (Compact) should be building
        assert_eq!(status.pending_tasks.len(), 0);
        assert!(status.building_files.contains(&file_id3));

        scheduler.on_task_stopped(region_id, file_id3, &version_control);

        // Region should be removed when all tasks complete
        assert!(!scheduler.region_status.contains_key(&region_id));

        // Test 8: Region dropped with pending tasks
        let task6 =
            create_mock_task_for_schedule(&env, file_id1, region_id, IndexBuildType::Flush).await;
        let task7 =
            create_mock_task_for_schedule(&env, file_id2, region_id, IndexBuildType::Flush).await;
        let task8 =
            create_mock_task_for_schedule(&env, file_id3, region_id, IndexBuildType::Manual).await;

        scheduler
            .schedule_build(&version_control, task6)
            .await
            .unwrap();
        scheduler
            .schedule_build(&version_control, task7)
            .await
            .unwrap();
        scheduler
            .schedule_build(&version_control, task8)
            .await
            .unwrap();

        assert!(scheduler.region_status.contains_key(&region_id));
        let status = scheduler.region_status.get(&region_id).unwrap();
        assert_eq!(status.building_files.len(), 2);
        assert_eq!(status.pending_tasks.len(), 1);

        scheduler.on_region_dropped(region_id).await;
        assert!(!scheduler.region_status.contains_key(&region_id));
    }

    fn mock_tag_region_metadata(primary_key_encoding: PrimaryKeyEncoding) -> RegionMetadataRef {
        mock_tag_field_region_metadata(primary_key_encoding, false, true)
    }

    fn mock_multi_tag_region_metadata(
        primary_key_encoding: PrimaryKeyEncoding,
        num_tags: u32,
        indexed_tag_ids: &[u32],
    ) -> RegionMetadataRef {
        let mut builder = RegionMetadataBuilder::new(RegionId::new(11, 22));
        for column_id in 1..=num_tags {
            builder.push_column_metadata(ColumnMetadata {
                column_schema: ColumnSchema::new(
                    format!("tag_{}", column_id - 1),
                    ConcreteDataType::string_datatype(),
                    true,
                )
                .with_inverted_index(indexed_tag_ids.contains(&column_id)),
                semantic_type: SemanticType::Tag,
                column_id,
            });
        }
        builder
            .push_column_metadata(ColumnMetadata {
                column_schema: ColumnSchema::new(
                    "field_0",
                    ConcreteDataType::uint64_datatype(),
                    true,
                ),
                semantic_type: SemanticType::Field,
                column_id: num_tags + 1,
            })
            .push_column_metadata(ColumnMetadata {
                column_schema: ColumnSchema::new(
                    "ts",
                    ConcreteDataType::timestamp_millisecond_datatype(),
                    false,
                ),
                semantic_type: SemanticType::Timestamp,
                column_id: num_tags + 2,
            })
            .primary_key((1..=num_tags).collect())
            .primary_key_encoding(primary_key_encoding);
        Arc::new(builder.build().unwrap())
    }

    fn mock_tag_field_region_metadata(
        primary_key_encoding: PrimaryKeyEncoding,
        field_inverted: bool,
        tag_inverted: bool,
    ) -> RegionMetadataRef {
        let mut builder = RegionMetadataBuilder::new(RegionId::new(11, 22));
        builder
            .push_column_metadata(ColumnMetadata {
                column_schema: ColumnSchema::new(
                    "tag_0",
                    ConcreteDataType::string_datatype(),
                    true,
                )
                .with_inverted_index(tag_inverted),
                semantic_type: SemanticType::Tag,
                column_id: 1,
            })
            .push_column_metadata(ColumnMetadata {
                column_schema: ColumnSchema::new(
                    "tag_1",
                    ConcreteDataType::string_datatype(),
                    true,
                )
                .with_inverted_index(tag_inverted),
                semantic_type: SemanticType::Tag,
                column_id: 2,
            })
            .push_column_metadata(ColumnMetadata {
                column_schema: ColumnSchema::new(
                    "field_0",
                    ConcreteDataType::uint64_datatype(),
                    true,
                )
                .with_inverted_index(field_inverted),
                semantic_type: SemanticType::Field,
                column_id: 3,
            })
            .push_column_metadata(ColumnMetadata {
                column_schema: ColumnSchema::new(
                    "ts",
                    ConcreteDataType::timestamp_millisecond_datatype(),
                    false,
                ),
                semantic_type: SemanticType::Timestamp,
                column_id: 4,
            })
            .primary_key(vec![1, 2])
            .primary_key_encoding(primary_key_encoding);
        Arc::new(builder.build().unwrap())
    }

    fn encode_dense_pk(tag_0: Option<&str>, tag_1: Option<&str>) -> Vec<u8> {
        DensePrimaryKeyCodec::with_fields(vec![
            (1, SortField::new(ConcreteDataType::string_datatype())),
            (2, SortField::new(ConcreteDataType::string_datatype())),
        ])
        .encode(
            [
                tag_0.map(ValueRef::String).unwrap_or(ValueRef::Null),
                tag_1.map(ValueRef::String).unwrap_or(ValueRef::Null),
            ]
            .into_iter(),
        )
        .unwrap()
    }

    fn encode_dense_pk_multi(tags: &[Option<&str>]) -> Vec<u8> {
        let fields = tags
            .iter()
            .enumerate()
            .map(|(idx, _)| {
                (
                    (idx + 1) as u32,
                    SortField::new(ConcreteDataType::string_datatype()),
                )
            })
            .collect();
        let values = tags
            .iter()
            .copied()
            .map(|tag| tag.map(ValueRef::String).unwrap_or(ValueRef::Null));
        DensePrimaryKeyCodec::with_fields(fields)
            .encode(values)
            .unwrap()
    }

    fn single_row_batch(
        pk: &[u8],
        timestamp: i64,
        field_column_id: ColumnId,
        field_0: u64,
    ) -> Batch {
        crate::test_util::new_batch_builder(
            pk,
            &[timestamp],
            &[1000],
            &[api::v1::OpType::Put],
            field_column_id,
            &[field_0],
        )
        .build()
        .unwrap()
    }

    async fn write_tag_field_sst(
        env: &SchedulerEnv,
        metadata: RegionMetadataRef,
        rows: &[(Vec<u8>, i64, u64)],
        row_group_size: usize,
    ) -> FileMeta {
        let field_column_id = metadata.field_columns().next().unwrap().column_id;
        let batches = rows
            .iter()
            .map(|(pk, timestamp, field_0)| {
                single_row_batch(pk, *timestamp, field_column_id, *field_0)
            })
            .collect::<Vec<_>>();
        let mut index_config = MitoConfig::default().index;
        index_config.build_mode = IndexBuildMode::Async;
        let write_request = SstWriteRequest {
            op_type: OperationType::Flush,
            metadata: metadata.clone(),
            source: either::Left(new_source(&batches)),
            storage: None,
            max_sequence: None,
            cache_manager: Default::default(),
            index_options: IndexOptions::default(),
            index_config,
            inverted_index_config: Default::default(),
            fulltext_index_config: Default::default(),
            bloom_filter_index_config: Default::default(),
        };
        let mut metrics = Metrics::new(WriteType::Flush);
        let info = env
            .access_layer
            .write_sst(
                write_request,
                &WriteOptions {
                    row_group_size,
                    ..Default::default()
                },
                &mut metrics,
            )
            .await
            .unwrap()
            .remove(0);
        FileMeta {
            region_id: metadata.region_id,
            file_id: info.file_id,
            time_range: info.time_range,
            level: 0,
            file_size: info.file_size,
            available_indexes: Default::default(),
            index_file_size: 0,
            index_file_id: None,
            num_rows: info.num_rows as u64,
            num_row_groups: info.num_row_groups,
            sequence: None,
            partition_expr: None,
            num_series: info.num_series,
        }
    }

    async fn build_gpu_tag_grouped_index_from_sst(
        env: &SchedulerEnv,
        metadata: RegionMetadataRef,
        input_file_meta: &FileMeta,
        row_group_size: usize,
        segment_row_count: u32,
    ) -> (FileMeta, IndexOutput) {
        let table_dir = env.access_layer.table_dir();
        let path_type = env.access_layer.path_type();
        let local_root = env.path.path().to_path_buf();

        let input_object_path = location::sst_file_path(
            table_dir,
            RegionFileId::new(input_file_meta.region_id, input_file_meta.file_id),
            path_type,
        );
        let local_input_path = local_root
            .join(input_object_path.trim_start_matches('/'))
            .to_string_lossy()
            .to_string();
        let input_cstr = CString::new(local_input_path.clone()).unwrap();
        let inputs = [GpuCompactionInput {
            path_ptr: input_cstr.as_ptr(),
            path_len: local_input_path.len(),
            has_override_sequence: 0,
            override_sequence: 0,
        }];

        let output_file_id = FileId::random();
        let output_region_file_id = RegionFileId::new(metadata.region_id, output_file_id);
        let output_sst_path = location::sst_file_path(table_dir, output_region_file_id, path_type);
        let output_index_path =
            location::index_file_path(table_dir, output_region_file_id, path_type);
        let local_output_sst = local_root
            .join(output_sst_path.trim_start_matches('/'))
            .to_string_lossy()
            .to_string();
        let local_output_index = local_root
            .join(output_index_path.trim_start_matches('/'))
            .to_string_lossy()
            .to_string();
        std::fs::create_dir_all(std::path::Path::new(&local_output_sst).parent().unwrap()).unwrap();
        std::fs::create_dir_all(std::path::Path::new(&local_output_index).parent().unwrap())
            .unwrap();
        let output_sst_cstr = CString::new(local_output_sst.clone()).unwrap();
        let output_index_cstr = CString::new(local_output_index.clone()).unwrap();
        let outputs = [GpuCompactionOutput {
            parquet_path_ptr: output_sst_cstr.as_ptr(),
            parquet_path_len: local_output_sst.len(),
            index_path_ptr: output_index_cstr.as_ptr(),
            index_path_len: local_output_index.len(),
        }];

        let metadata_json = metadata.to_json().unwrap().into_bytes();
        let time_index_column_name = metadata.time_index_column().column_schema.name.as_bytes();
        let output_column_names = crate::sst::to_sst_arrow_schema(&metadata)
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect::<Vec<_>>()
            .join("\n")
            .into_bytes();
        let options = GpuCompactionOptions {
            filter_deleted: 0,
            delete_op_type: api::v1::OpType::Delete as u8,
            append_mode: 0,
            merge_mode: MergeMode::LastRow as i32,
            merge_backend: GpuCompactor::merge_backend_to_i32(GpuMergeBackend::Custom),
            flat_format: 0,
            row_group_size: row_group_size as u32,
            has_output_time_range: 0,
            has_output_time_range_start: 0,
            has_output_time_range_end: 0,
            output_time_range_start: 0,
            output_time_range_end: 0,
            output_time_range_unit: GpuCompactor::time_unit_to_i32(
                common_time::timestamp::TimeUnit::Millisecond,
            ),
            metadata_json_ptr: metadata_json.as_ptr(),
            metadata_json_len: metadata_json.len(),
            time_index_column_name_ptr: time_index_column_name.as_ptr(),
            time_index_column_name_len: time_index_column_name.len(),
            output_column_names_ptr: output_column_names.as_ptr(),
            output_column_names_len: output_column_names.len(),
            tag_index_mode: 0,
            tag_index_segment_row_count: 0,
            dense_pk_column_ids: std::ptr::null(),
            dense_pk_indexed_mask: std::ptr::null(),
            dense_pk_num_fields: 0,
            io_mode: 0,
            memory_budget_bytes: 0,
            prefetch: 0,
            write_coalescing: 0,
        };

        let mut job = GpuCompactionJob(std::ptr::null_mut());
        let mut err_buf = vec![0_i8; 1024];
        let status = unsafe {
            gpu_job_create(
                inputs.as_ptr(),
                inputs.len(),
                &options,
                &mut job,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        assert_eq!(
            status,
            0,
            "{}",
            unsafe { std::ffi::CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy()
        );

        let mut read_profile = GpuCompactionProfile::default();
        let status = unsafe {
            gpu_job_wait_read(job, &mut read_profile, err_buf.as_mut_ptr(), err_buf.len())
        };
        assert_eq!(
            status,
            0,
            "{}",
            unsafe { std::ffi::CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy()
        );

        let selection = GpuRowGroupRange {
            input_index: 0,
            row_group_start: 0,
            row_group_count: input_file_meta.num_row_groups as u32,
            row_offset: 0,
            num_rows: input_file_meta.num_rows,
        };
        let mut compute_handle = GpuComputeHandle(std::ptr::null_mut());
        let status = unsafe {
            gpu_job_start_compute(
                job,
                &selection,
                1,
                0,
                &mut compute_handle,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        assert_eq!(
            status,
            0,
            "{}",
            unsafe { std::ffi::CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy()
        );

        let mut compute_result = GpuCompactionResult {
            parquet_file_size: 0,
            index_file_size: 0,
            num_rows: 0,
            num_row_groups: 0,
            num_series: 0,
            min_ts: 0,
            max_ts: 0,
            ts_unit: GpuCompactor::time_unit_to_i32(common_time::timestamp::TimeUnit::Millisecond),
            available_index_mask: 0,
        };
        let mut compute_profile = GpuCompactionProfile::default();
        let status = unsafe {
            gpu_job_wait_compute(
                compute_handle,
                &mut compute_result,
                &mut compute_profile,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        assert_eq!(
            status,
            0,
            "{}",
            unsafe { std::ffi::CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy()
        );

        let dense_pk_column_ids = [1_u32, 2, 3, 4, 5];
        let dense_pk_indexed_mask = [1_u8, 1, 0, 0, 0];
        let mut results = vec![GpuCompactionResult {
            parquet_file_size: 0,
            index_file_size: 0,
            num_rows: 0,
            num_row_groups: 0,
            num_series: 0,
            min_ts: 0,
            max_ts: 0,
            ts_unit: GpuCompactor::time_unit_to_i32(common_time::timestamp::TimeUnit::Millisecond),
            available_index_mask: 0,
        }];
        let mut outputs_written = 0usize;
        let mut write_profile = GpuCompactionProfile::default();
        let mut tag_result = GpuTagInvertedResult(std::ptr::null_mut());
        let status = unsafe {
            gpu_job_write_outputs_with_tag_inverted(
                job,
                outputs.as_ptr(),
                outputs.len(),
                results.as_mut_ptr(),
                results.len(),
                &mut outputs_written,
                &mut write_profile,
                segment_row_count,
                dense_pk_column_ids.as_ptr(),
                dense_pk_indexed_mask.as_ptr(),
                dense_pk_column_ids.len(),
                &mut tag_result,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        assert_eq!(
            status,
            0,
            "{}",
            unsafe { std::ffi::CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy()
        );
        assert_eq!(outputs_written, 1);
        assert!(!tag_result.0.is_null());

        let output_result = results[0];
        let output_file_meta = FileMeta {
            region_id: metadata.region_id,
            file_id: output_file_id,
            time_range: (
                common_time::Timestamp::new(
                    output_result.min_ts,
                    GpuCompactor::time_unit_from_i32(output_result.ts_unit),
                ),
                common_time::Timestamp::new(
                    output_result.max_ts,
                    GpuCompactor::time_unit_from_i32(output_result.ts_unit),
                ),
            ),
            level: 0,
            file_size: output_result.parquet_file_size,
            available_indexes: GpuCompactor::available_indexes_from_mask(
                output_result.available_index_mask,
            ),
            index_file_size: output_result.index_file_size,
            index_file_id: None,
            num_rows: output_result.num_rows,
            num_row_groups: output_result.num_row_groups,
            sequence: None,
            partition_expr: None,
            num_series: output_result.num_series,
        };

        let flat = unsafe { GpuCompactor::export_tag_inverted_grouped(tag_result) }.unwrap();
        unsafe {
            gpu_tag_inverted_destroy(tag_result);
            gpu_job_destroy(job);
        }

        let mut index_options = IndexOptions::default();
        index_options.inverted_index.segment_row_count = segment_row_count as usize;
        let index_output = build_tag_inverted_index_from_gpu_tag_grouped(
            &metadata,
            &env.access_layer,
            &output_file_meta,
            &index_options,
            &InvertedIndexConfig::default(),
            row_group_size,
            flat.entry_column_ids,
            flat.entry_value_offsets,
            flat.entry_segment_starts,
            flat.entry_segment_counts,
            flat.value_bytes,
            flat.segment_ids,
            flat.null_column_ids,
            flat.null_segment_ids,
        )
        .await
        .unwrap();

        (output_file_meta, index_output)
    }

    async fn build_cpu_reference_index(
        env: &SchedulerEnv,
        metadata: &RegionMetadataRef,
        file_meta: &FileMeta,
        index_options: &IndexOptions,
        row_group_size: usize,
    ) -> IndexOutput {
        build_indexes_from_existing_sst(
            metadata,
            &env.access_layer,
            file_meta,
            index_options,
            &InvertedIndexConfig::default(),
            &FulltextIndexConfig::default(),
            &BloomFilterConfig::default(),
            row_group_size,
            IndexBuildType::Compact,
        )
        .await
        .unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    async fn assert_gpu_tag_grouped_match_cpu_reference(
        env: &SchedulerEnv,
        metadata: &RegionMetadataRef,
        sst_rows: &[(Vec<u8>, i64, u64)],
        entry_column_ids: Vec<u32>,
        entry_value_offsets: Vec<u32>,
        entry_segment_starts: Vec<u32>,
        entry_segment_counts: Vec<u32>,
        value_bytes: Vec<u8>,
        segment_ids: Vec<u32>,
        null_column_ids: Vec<u32>,
        null_segment_ids: Vec<u32>,
        index_options: IndexOptions,
        row_group_size: usize,
        predicates: Vec<datafusion_expr::Expr>,
    ) {
        let cpu_file_meta =
            write_tag_field_sst(env, metadata.clone(), sst_rows, row_group_size).await;
        let cpu_output = build_cpu_reference_index(
            env,
            metadata,
            &cpu_file_meta,
            &index_options,
            row_group_size,
        )
        .await;
        let mut gpu_file_meta = cpu_file_meta.clone();
        gpu_file_meta.file_id = FileId::random();
        let gpu_output = build_tag_inverted_index_from_gpu_tag_grouped(
            metadata,
            &env.access_layer,
            &gpu_file_meta,
            &index_options,
            &InvertedIndexConfig::default(),
            row_group_size,
            entry_column_ids,
            entry_value_offsets,
            entry_segment_starts,
            entry_segment_counts,
            value_bytes,
            segment_ids,
            null_column_ids,
            null_segment_ids,
        )
        .await
        .unwrap();

        let mut cpu_columns = cpu_output.inverted_index.columns.clone();
        let mut gpu_columns = gpu_output.inverted_index.columns.clone();
        cpu_columns.sort_unstable();
        gpu_columns.sort_unstable();
        assert_eq!(cpu_columns, gpu_columns);
        assert_eq!(
            cpu_output.inverted_index.row_count,
            gpu_output.inverted_index.row_count
        );

        for predicate in predicates {
            let cpu = apply_inverted_expr(env, metadata, &cpu_file_meta, predicate.clone()).await;
            let gpu = apply_inverted_expr(env, metadata, &gpu_file_meta, predicate).await;
            assert_eq!(cpu, gpu);
        }
    }

    async fn apply_inverted_expr(
        env: &SchedulerEnv,
        metadata: &RegionMetadataRef,
        file_meta: &FileMeta,
        expr: datafusion_expr::Expr,
    ) -> Vec<usize> {
        let indexed_column_ids = metadata.inverted_indexed_column_ids(std::iter::empty::<&u32>());
        let applier = InvertedIndexApplierBuilder::new(
            env.access_layer.table_dir().to_string(),
            env.access_layer.path_type(),
            env.access_layer.object_store().clone(),
            metadata,
            indexed_column_ids,
            env.access_layer.puffin_manager_factory().clone(),
        )
        .build(&[expr])
        .unwrap()
        .unwrap();

        applier
            .apply(
                RegionFileId::new(file_meta.region_id, file_meta.file_id),
                None,
            )
            .await
            .unwrap()
            .matched_segment_ids
            .iter_ones()
            .collect()
    }

    #[tokio::test]
    async fn test_build_tag_inverted_index_from_gpu_tag_grouped_dense_matches_cpu_reference() {
        let env = SchedulerEnv::new().await;
        let metadata = mock_tag_region_metadata(PrimaryKeyEncoding::Dense);
        let rows = vec![
            (encode_dense_pk(Some("aaa"), Some("x")), 0, 10),
            (encode_dense_pk(Some("aaa"), None), 1, 11),
            (encode_dense_pk(Some("aaa"), Some("x")), 2, 12),
            (encode_dense_pk(Some("bbb"), Some("y")), 3, 13),
        ];
        let mut index_options = IndexOptions::default();
        index_options.inverted_index.segment_row_count = 1;
        assert_gpu_tag_grouped_match_cpu_reference(
            &env,
            &metadata,
            &rows,
            vec![1, 1, 2, 2],
            vec![0, 3, 6, 7, 8],
            vec![0, 3, 4, 6],
            vec![3, 1, 2, 1],
            b"aaabbbxy".to_vec(),
            vec![0, 1, 2, 3, 0, 2, 3],
            vec![2],
            vec![1],
            index_options,
            1,
            vec![
                col("tag_0").eq(lit("aaa")),
                col("tag_1").eq(lit("x")),
                col("tag_1").eq(lit("y")),
            ],
        )
        .await;
    }

    #[tokio::test]
    async fn test_build_tag_inverted_index_from_gpu_tag_grouped_all_null_tags() {
        let env = SchedulerEnv::new().await;
        let metadata = mock_tag_region_metadata(PrimaryKeyEncoding::Dense);
        let rows = vec![
            (encode_dense_pk(None, None), 0, 10),
            (encode_dense_pk(None, None), 1, 11),
        ];
        let mut index_options = IndexOptions::default();
        index_options.inverted_index.segment_row_count = 1;
        assert_gpu_tag_grouped_match_cpu_reference(
            &env,
            &metadata,
            &rows,
            Vec::new(),
            vec![0],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![1, 1, 2, 2],
            vec![0, 1, 0, 1],
            index_options,
            1,
            Vec::new(),
        )
        .await;
    }

    #[tokio::test]
    async fn test_gpu_tag_grouped_dense_five_tags_builds_expected_index() {
        let env = SchedulerEnv::new().await;
        let metadata = mock_multi_tag_region_metadata(PrimaryKeyEncoding::Dense, 5, &[1, 2]);
        let rows = vec![
            (
                encode_dense_pk_multi(&[
                    Some("host_a"),
                    Some("fleet_red"),
                    Some("driver_0"),
                    Some("model_x"),
                    Some("v1"),
                ]),
                0,
                10,
            ),
            (
                encode_dense_pk_multi(&[
                    Some("host_a"),
                    Some("fleet_red"),
                    Some("driver_0"),
                    Some("model_x"),
                    Some("v1"),
                ]),
                1,
                11,
            ),
            (
                encode_dense_pk_multi(&[
                    Some("host_b"),
                    Some("fleet_blue"),
                    Some("driver_1"),
                    Some("model_y"),
                    Some("v2"),
                ]),
                2,
                12,
            ),
            (
                encode_dense_pk_multi(&[
                    Some("host_c"),
                    None,
                    Some("driver_2"),
                    Some("model_z"),
                    Some("v3"),
                ]),
                3,
                13,
            ),
            (
                encode_dense_pk_multi(&[
                    Some("host_d"),
                    Some("fleet_red"),
                    Some("driver_3"),
                    Some("model_y"),
                    Some("v4"),
                ]),
                4,
                14,
            ),
            (
                encode_dense_pk_multi(&[
                    Some("host_b"),
                    Some("fleet_blue"),
                    Some("driver_1"),
                    Some("model_y"),
                    Some("v2"),
                ]),
                5,
                15,
            ),
        ];
        let input_file_meta = write_tag_field_sst(&env, metadata.clone(), &rows, 2).await;
        let (output_file_meta, gpu_output) =
            build_gpu_tag_grouped_index_from_sst(&env, metadata.clone(), &input_file_meta, 2, 2)
                .await;
        let mut index_options = IndexOptions::default();
        index_options.inverted_index.segment_row_count = 2;
        let cpu_output =
            build_cpu_reference_index(&env, &metadata, &input_file_meta, &index_options, 2).await;

        let mut cpu_columns = cpu_output.inverted_index.columns.clone();
        let mut gpu_columns = gpu_output.inverted_index.columns.clone();
        cpu_columns.sort_unstable();
        gpu_columns.sort_unstable();
        assert_eq!(cpu_columns, gpu_columns);
        assert_eq!(
            cpu_output.inverted_index.row_count,
            gpu_output.inverted_index.row_count
        );

        for predicate in [
            col("tag_0").eq(lit("host_a")),
            col("tag_1").eq(lit("fleet_red")),
            col("tag_1").eq(lit("fleet_blue")),
        ] {
            let cpu =
                apply_inverted_expr(&env, &metadata, &input_file_meta, predicate.clone()).await;
            let gpu = apply_inverted_expr(&env, &metadata, &output_file_meta, predicate).await;
            assert_eq!(cpu, gpu);
        }
    }

    #[tokio::test]
    async fn test_build_indexes_from_existing_sst_tag_and_field() {
        let env = SchedulerEnv::new().await;
        let metadata = mock_tag_field_region_metadata(PrimaryKeyEncoding::Dense, true, true);
        let rows = vec![
            (encode_dense_pk(Some("aaa"), Some("x")), 0, 10),
            (encode_dense_pk(Some("bbb"), Some("y")), 1, 110),
            (encode_dense_pk(Some("ddd"), Some("x")), 2, 40),
        ];
        let file_meta = write_tag_field_sst(&env, metadata.clone(), &rows, 1).await;
        let mut index_options = IndexOptions::default();
        index_options.inverted_index.segment_row_count = 1;
        let output =
            build_cpu_reference_index(&env, &metadata, &file_meta, &index_options, 1).await;

        let mut indexed_columns = output.inverted_index.columns.clone();
        indexed_columns.sort_unstable();
        assert_eq!(indexed_columns, vec![1, 2, 3]);

        let matched =
            apply_inverted_expr(&env, &metadata, &file_meta, col("tag_0").eq(lit("aaa"))).await;
        assert_eq!(matched, vec![0]);
        let matched =
            apply_inverted_expr(&env, &metadata, &file_meta, col("field_0").eq(lit(110u64))).await;
        assert_eq!(matched, vec![1]);
        let matched = apply_inverted_expr(
            &env,
            &metadata,
            &file_meta,
            col("tag_1").eq(lit("x")).and(col("field_0").eq(lit(40u64))),
        )
        .await;
        assert_eq!(matched, vec![2]);
    }
}
