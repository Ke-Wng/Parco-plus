//! Metadata-only hierarchical partition planning for GPU compaction.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::error::Error;
use std::fmt::{Display, Formatter};

use async_trait::async_trait;
use object_store::ObjectStore;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::page_index::index::Index;
use tokio::sync::OnceCell;

#[cfg(test)]
use crate::compaction::gpu_compactor::memory_model::RATIO_SCALE;
use crate::compaction::gpu_compactor::memory_model::{MemoryModelMode, MemoryModelSnapshot};
use crate::sst::file::FileTimeRange;
use crate::sst::parquet::flat_format::primary_key_column_index;
use crate::sst::parquet::metadata::MetadataLoader;

const DEFAULT_MEMORY_BUDGET: u64 = 8 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PartitionPlannerConfig {
    pub memory_budget: u64,
}

impl Default for PartitionPlannerConfig {
    fn default() -> Self {
        Self {
            memory_budget: DEFAULT_MEMORY_BUDGET,
        }
    }
}

/// Range of a row group on the compaction sort key `(pk, time, seq desc, op desc)`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SortKeyRange {
    pub pk_range: Option<(Vec<u8>, Vec<u8>)>,
    pub time_range: FileTimeRange,
    pub seq_range: Option<(i64, i64)>,
}

/// Row-group metadata required by the partition planner and future GPU input.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RowGroupMetadata {
    pub file_idx: usize,
    pub row_group_start: usize,
    pub row_group_count: usize,
    pub num_rows: u64,
    pub parquet_uncompressed_size: u64,
    pub row_offset: u64,
    pub sort_key_range: SortKeyRange,
    pub has_override_sequence: bool,
    pub override_sequence: u64,
}

/// Bounds the packed-key width using existing SST statistics. Unknown bounds
/// reserve wide keys; execution still selects its actual width after decoding.
pub(crate) fn packed_key_bytes(groups: &[RowGroupMetadata]) -> u32 {
    let Some(first) = groups.first() else {
        return 8;
    };
    let unit = first.sort_key_range.time_range.0.unit();
    let (mut time_min, mut time_max) = (i64::MAX, i64::MIN);
    let (mut seq_min, mut seq_max) = (u64::MAX, 0);
    for group in groups {
        let (start, end) = group.sort_key_range.time_range;
        if start.unit() != unit || end.unit() != unit {
            return 16;
        }
        time_min = time_min.min(start.value());
        time_max = time_max.max(end.value());
        let Some((mut min, mut max)) = group
            .sort_key_range
            .seq_range
            .map(|(min, max)| (min as u64, max as u64))
            .filter(|(min, max)| min <= max)
        else {
            return 16;
        };
        if group.has_override_sequence && min == 0 {
            // Native execution overrides only all-zero selections. A partial
            // selection may be all zero even when its whole RG is not.
            if max == 0 {
                min = group.override_sequence;
                max = group.override_sequence;
            } else {
                max = max.max(group.override_sequence);
            }
        }
        seq_min = seq_min.min(min);
        seq_max = seq_max.max(max);
    }
    if time_min > time_max {
        return 16;
    }
    let bits = |span: u64| u64::BITS - span.leading_zeros();
    // Dictionary size is int32. SST series counts are estimates and cannot
    // safely bound gids, especially for dictionaries retaining unused keys.
    let gid_bits = i32::BITS - 1;
    let time_span = (i128::from(time_max) - i128::from(time_min)) as u64;
    // Reserve the entire uint8 op domain, including when op stats are absent.
    if gid_bits + bits(time_span) + bits(seq_max - seq_min) + u8::BITS <= 64 {
        8
    } else {
        16
    }
}

/// A boundary always belongs to the partition on its right.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PartitionBoundary {
    pub pk: Vec<u8>,
}

impl PartitionBoundary {
    fn primary_key(pk: Vec<u8>) -> Self {
        Self { pk }
    }
}

/// PK ranges are half-open: `[start, end)`. Page-level ranges are exact filter
/// ranges. Row-Group-level ranges only order whole-RG inputs; adjacent chunks
/// from one sorted SST may share the endpoint PK.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PartitionKeyRange {
    pub start: Option<PartitionBoundary>,
    pub end: Option<PartitionBoundary>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MergeMode {
    MergeFree,
    MergeRequired,
}

/// Returns the PK order and checks whether independent SST ranges intersect.
/// Same-source ranges retain their physical order, including equal endpoints.
pub(crate) fn partition_merge_order(groups: &[RowGroupMetadata]) -> (MergeMode, Vec<usize>) {
    let mut order = (0..groups.len()).collect::<Vec<_>>();
    order.sort_by(|&left, &right| {
        groups[left]
            .sort_key_range
            .pk_range
            .as_ref()
            .map(|range| &range.0)
            .cmp(
                &groups[right]
                    .sort_key_range
                    .pk_range
                    .as_ref()
                    .map(|range| &range.0),
            )
            .then_with(|| groups[left].file_idx.cmp(&groups[right].file_idx))
            .then_with(|| groups[left].row_offset.cmp(&groups[right].row_offset))
    });
    let mut active: Option<(usize, &Vec<u8>)> = None;
    for &index in &order {
        let group = &groups[index];
        let Some((start, end)) = &group.sort_key_range.pk_range else {
            return (MergeMode::MergeRequired, order);
        };
        if let Some((source, previous_end)) = active {
            if source != group.file_idx && previous_end >= start {
                return (MergeMode::MergeRequired, order);
            }
            if previous_end > end {
                continue;
            }
        }
        active = Some((group.file_idx, end));
    }
    (MergeMode::MergeFree, order)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PartitionLevel {
    RowGroup,
    Page,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamingReason {
    OversizedRowGroup,
    NoFeasiblePkBoundary,
    PageIndexUnavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExecutionMode {
    InMemory,
    Streaming { reason: StreamingReason },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct PageId {
    pub file_idx: usize,
    pub row_group_idx: usize,
    pub page_ordinal: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PageRowSlice {
    pub page: PageId,
    pub first_row_index: u64,
    pub num_rows: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CompactionPartition {
    pub key_range: PartitionKeyRange,
    pub row_groups: Vec<RowGroupMetadata>,
    pub page_row_slices: Vec<PageRowSlice>,
    pub estimated_rows: u64,
    pub estimated_uncompressed_bytes: u64,
    pub nominal_working_set_bytes: u64,
    pub index_nominal_working_set_bytes: u64,
    pub predicted_memory_bytes: u64,
    pub index_predicted_memory_bytes: u64,
    pub safe_memory_bytes: u64,
    pub crossing_pk_pages: u64,
    pub merge_mode: MergeMode,
    pub partition_level: PartitionLevel,
    pub execution_mode: ExecutionMode,
}

/// Wraps the complete input in one task without a memory-budget feasibility test.
/// Estimates are diagnostic only; an allocation failure must not split this task.
pub(crate) fn whole_input_partition(
    row_groups: Vec<RowGroupMetadata>,
    memory_model: MemoryModelSnapshot,
) -> Result<Vec<CompactionPartition>, PartitionPlannerError> {
    if row_groups.is_empty() {
        return Ok(Vec::new());
    }
    validate_row_groups(&row_groups)?;
    let (merge_mode, _) = partition_merge_order(&row_groups);
    let rows = row_groups.iter().try_fold(0_u64, |total, group| {
        total
            .checked_add(group.num_rows)
            .ok_or(PartitionPlannerError::ArithmeticOverflow)
    })?;
    let uncompressed = row_groups.iter().try_fold(0_u64, |total, group| {
        total
            .checked_add(group.parquet_uncompressed_size)
            .ok_or(PartitionPlannerError::ArithmeticOverflow)
    })?;
    let estimate = partition_memory_estimate(memory_model, merge_mode, rows, uncompressed)?;
    let mut task = build_rg_partition(merge_mode, ExecutionMode::InMemory, row_groups, estimate);
    task.key_range = PartitionKeyRange {
        start: None,
        end: None,
    };
    Ok(vec![task])
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PkPageSynopsis {
    pub id: PageId,
    pub pk_min: Vec<u8>,
    pub pk_max: Vec<u8>,
    pub first_row_index: u64,
    pub num_rows: u64,
    pub pk_page_offset: u64,
    pub pk_page_length: u64,
}

#[async_trait]
pub(crate) trait PageSynopsisProvider: Send + Sync {
    /// Returns every PK page covered by `row_groups`, exactly once. The
    /// planner validates page identities and ranges, while completeness is a
    /// provider invariant because Parquet metadata owns the page count.
    async fn load_pk_pages(
        &self,
        row_groups: &[RowGroupMetadata],
    ) -> Result<Vec<PkPageSynopsis>, PartitionPlannerError>;
}

pub(crate) struct ParquetPageIndexSource {
    pub file_idx: usize,
    pub object_store: ObjectStore,
    pub file_path: String,
    pub file_size: u64,
}

struct CachedPageIndexSource {
    source: ParquetPageIndexSource,
    metadata: OnceCell<(u64, ParquetMetaData)>,
}

impl CachedPageIndexSource {
    async fn load(&self) -> Result<&(u64, ParquetMetaData), PartitionPlannerError> {
        self.metadata
            .get_or_try_init(|| async {
                let file_size = if self.source.file_size == 0 {
                    self.source
                        .object_store
                        .stat(&self.source.file_path)
                        .await
                        .map_err(|error| PartitionPlannerError::Provider(error.to_string()))?
                        .content_length()
                } else {
                    self.source.file_size
                };
                let metadata = MetadataLoader::new(
                    self.source.object_store.clone(),
                    &self.source.file_path,
                    file_size,
                )
                .load_with_page_indexes()
                .await
                .map_err(|error| PartitionPlannerError::Provider(error.to_string()))?;
                Ok((file_size, metadata))
            })
            .await
    }
}

/// Loads Parquet Page Indexes only when the hierarchical planner requests Page
/// refinement for an oversized Row Group component.
pub(crate) struct ParquetPageSynopsisProvider {
    sources: HashMap<usize, CachedPageIndexSource>,
}

impl ParquetPageSynopsisProvider {
    pub fn new(sources: Vec<ParquetPageIndexSource>) -> Self {
        Self {
            sources: sources
                .into_iter()
                .map(|source| {
                    (
                        source.file_idx,
                        CachedPageIndexSource {
                            source,
                            metadata: OnceCell::new(),
                        },
                    )
                })
                .collect(),
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_file_count(&self) -> usize {
        self.sources
            .values()
            .filter(|source| source.metadata.get().is_some())
            .count()
    }
}

#[async_trait]
impl PageSynopsisProvider for ParquetPageSynopsisProvider {
    async fn load_pk_pages(
        &self,
        row_groups: &[RowGroupMetadata],
    ) -> Result<Vec<PkPageSynopsis>, PartitionPlannerError> {
        let mut by_file: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        for row_group in row_groups {
            let row_group_end = row_group
                .row_group_start
                .checked_add(row_group.row_group_count)
                .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
            by_file
                .entry(row_group.file_idx)
                .or_default()
                .extend(row_group.row_group_start..row_group_end);
        }

        let mut result = Vec::new();
        for (file_idx, row_group_indices) in by_file {
            let source = self
                .sources
                .get(&file_idx)
                .ok_or(PartitionPlannerError::MissingFileMetadata { file_idx })?;
            let (file_size, metadata) = source.load().await?;
            let column_indexes = metadata
                .column_index()
                .ok_or(PartitionPlannerError::MissingPageSynopsis)?;
            let offset_indexes = metadata
                .offset_index()
                .ok_or(PartitionPlannerError::MissingPageSynopsis)?;
            let num_columns = metadata.file_metadata().schema_descr().num_columns();
            if num_columns < 4 {
                return Err(PartitionPlannerError::Provider(format!(
                    "file {file_idx} has {num_columns} columns and no flat-format PK column"
                )));
            }
            let pk_column = primary_key_column_index(num_columns);

            for row_group_idx in row_group_indices {
                let row_group = metadata.row_groups().get(row_group_idx).ok_or_else(|| {
                    PartitionPlannerError::Provider(format!(
                        "row group {row_group_idx} is out of bounds for file {file_idx}"
                    ))
                })?;
                let column_index = column_indexes
                    .get(row_group_idx)
                    .and_then(|columns| columns.get(pk_column))
                    .ok_or(PartitionPlannerError::MissingPageSynopsis)?;
                let offset_index = offset_indexes
                    .get(row_group_idx)
                    .and_then(|columns| columns.get(pk_column))
                    .ok_or(PartitionPlannerError::MissingPageSynopsis)?;
                let pk_index = match column_index {
                    Index::BYTE_ARRAY(index) => index,
                    Index::NONE => return Err(PartitionPlannerError::MissingPageSynopsis),
                    _ => {
                        return Err(PartitionPlannerError::Provider(format!(
                            "PK Page Index in file {file_idx}, row group {row_group_idx} is not BYTE_ARRAY"
                        )));
                    }
                };
                if pk_index.indexes.len() != offset_index.page_locations.len() {
                    return Err(PartitionPlannerError::Provider(format!(
                        "PK ColumnIndex and OffsetIndex page counts differ in file {file_idx}, row group {row_group_idx}"
                    )));
                }
                let row_group_rows = u64::try_from(row_group.num_rows()).map_err(|_| {
                    PartitionPlannerError::Provider(format!(
                        "negative row count in file {file_idx}, row group {row_group_idx}"
                    ))
                })?;

                for (page_ordinal, (page_index, location)) in pk_index
                    .indexes
                    .iter()
                    .zip(&offset_index.page_locations)
                    .enumerate()
                {
                    let id = PageId {
                        file_idx,
                        row_group_idx,
                        page_ordinal,
                    };
                    let pk_min = page_index
                        .min_bytes()
                        .ok_or(PartitionPlannerError::InvalidPageSynopsis { page: id })?
                        .to_vec();
                    let pk_max = page_index
                        .max_bytes()
                        .ok_or(PartitionPlannerError::InvalidPageSynopsis { page: id })?
                        .to_vec();
                    let first_row = u64::try_from(location.first_row_index)
                        .map_err(|_| PartitionPlannerError::InvalidPageSynopsis { page: id })?;
                    if page_ordinal == 0 && first_row != 0 {
                        return Err(PartitionPlannerError::InvalidPageSynopsis { page: id });
                    }
                    let next_row = match offset_index.page_locations.get(page_ordinal + 1) {
                        Some(next) => u64::try_from(next.first_row_index)
                            .map_err(|_| PartitionPlannerError::InvalidPageSynopsis { page: id })?,
                        None => row_group_rows,
                    };
                    if next_row <= first_row || next_row > row_group_rows {
                        return Err(PartitionPlannerError::InvalidPageSynopsis { page: id });
                    }
                    let offset = u64::try_from(location.offset)
                        .map_err(|_| PartitionPlannerError::InvalidPageSynopsis { page: id })?;
                    let length = u64::try_from(location.compressed_page_size)
                        .map_err(|_| PartitionPlannerError::InvalidPageSynopsis { page: id })?;
                    if length == 0
                        || offset
                            .checked_add(length)
                            .is_none_or(|end| end > *file_size)
                    {
                        return Err(PartitionPlannerError::InvalidPageSynopsis { page: id });
                    }
                    result.push(PkPageSynopsis {
                        id,
                        pk_min,
                        pk_max,
                        first_row_index: first_row,
                        num_rows: next_row - first_row,
                        pk_page_offset: offset,
                        pk_page_length: length,
                    });
                }
            }
        }
        result.sort_by_key(|page| page.id);
        Ok(result)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PartitionPlannerError {
    ZeroMemoryBudget,
    MissingFileMetadata {
        file_idx: usize,
    },
    InvalidRowGroupSize {
        file_idx: usize,
        row_group_idx: usize,
    },
    MissingPkStatistics {
        file_idx: usize,
        row_group_idx: usize,
    },
    InvalidPkRange {
        file_idx: usize,
        row_group_idx: usize,
    },
    InvalidSourceOrder {
        file_idx: usize,
        row_group_idx: usize,
    },
    MissingPageSynopsis,
    InvalidPageSynopsis {
        page: PageId,
    },
    IncompletePageSynopsis {
        expected_rows: u64,
        actual_rows: u64,
    },
    ArithmeticOverflow,
    Provider(String),
}

impl Display for PartitionPlannerError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl Error for PartitionPlannerError {}

pub(crate) struct PartitionPlanner<'a> {
    config: PartitionPlannerConfig,

    page_provider: Option<&'a dyn PageSynopsisProvider>,
    #[cfg(test)]
    memory_model: MemoryModelSnapshot,
}

/// A checkpoint refers to metadata and PK boundaries, never to a lambda value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PlannerCheckpoint {
    component: usize,
    page: Option<usize>,
}

pub(crate) struct PartitionCursor {
    components: Vec<Vec<RowGroupMetadata>>,
    position: PlannerCheckpoint,
    pages: HashMap<usize, PageRefinement>,
}

impl PartitionCursor {
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self {
            components: Vec::new(),
            position: PlannerCheckpoint::default(),
            pages: HashMap::new(),
        }
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.position.component >= self.components.len()
    }

    pub(crate) fn checkpoint(&self) -> PlannerCheckpoint {
        self.position
    }

    pub(crate) fn restore(&mut self, checkpoint: PlannerCheckpoint) {
        self.position = checkpoint;
    }
}

struct PageRefinement {
    pages: Vec<WeightedPage<Vec<u8>>>,
    index: PageRangeIndex<Vec<u8>>,
    memory_model: MemoryModelSnapshot,
    row_groups: Vec<RowGroupMetadata>,
    end_component: usize,
}

impl PageRefinement {
    fn new(
        mut pages: Vec<WeightedPage<Vec<u8>>>,
        row_groups: Vec<RowGroupMetadata>,
        end_component: usize,
        merge_mode: MergeMode,
        memory_model: MemoryModelSnapshot,
    ) -> Result<Self, PartitionPlannerError> {
        Self::weight_pages(&mut pages, merge_mode, memory_model)?;
        Ok(Self {
            index: PageRangeIndex::new(&pages),
            pages,
            memory_model,
            row_groups,
            end_component,
        })
    }

    fn weight_pages(
        pages: &mut [WeightedPage<Vec<u8>>],
        merge_mode: MergeMode,
        memory_model: MemoryModelSnapshot,
    ) -> Result<(), PartitionPlannerError> {
        for page in pages {
            let estimate =
                partition_memory_estimate(memory_model, merge_mode, page.rows, page.uncompressed)?;
            page.bytes = if memory_model.index_enabled() {
                memory_model
                    .safe_bytes(merge_mode.into(), estimate.nominal)
                    .ok_or(PartitionPlannerError::ArithmeticOverflow)?
            } else {
                estimate.nominal
            };
            page.index_bytes = estimate
                .index_nominal
                .map(|nominal| {
                    memory_model
                        .index_safe_bytes(nominal)
                        .ok_or(PartitionPlannerError::ArithmeticOverflow)
                })
                .transpose()?
                .unwrap_or_default();
        }
        Ok(())
    }

    fn next_range(
        &mut self,
        start: usize,
        merge_mode: MergeMode,
        memory_model: MemoryModelSnapshot,
        memory_budget: u64,
    ) -> Result<(OptimizedRange<Vec<u8>>, usize), PartitionPlannerError> {
        // Only weights and their prefix sums depend on online calibration.
        if self.memory_model != memory_model {
            Self::weight_pages(&mut self.pages, merge_mode, memory_model)?;
            self.index.reweight(&self.pages);
            self.memory_model = memory_model;
        }
        let page_budget = if memory_model.index_enabled() {
            memory_budget
        } else {
            memory_model.nominal_budget(merge_mode.into(), memory_budget)
        };
        Ok(self
            .index
            .next(start, page_budget)
            .expect("page cursor must precede the terminal boundary"))
    }
}

impl<'a> PartitionPlanner<'a> {
    pub(crate) async fn next_partition_with_budget(
        &self,
        cursor: &mut PartitionCursor,
        memory_model: MemoryModelSnapshot,
        memory_budget: u64,
    ) -> Result<Option<CompactionPartition>, PartitionPlannerError> {
        let planner = Self {
            config: PartitionPlannerConfig { memory_budget },

            page_provider: self.page_provider,
            #[cfg(test)]
            memory_model: self.memory_model,
        };
        planner.next_partition(cursor, memory_model).await
    }

    pub fn new(
        config: PartitionPlannerConfig,
        page_provider: Option<&'a dyn PageSynopsisProvider>,
    ) -> Result<Self, PartitionPlannerError> {
        if config.memory_budget == 0 {
            return Err(PartitionPlannerError::ZeroMemoryBudget);
        }
        Ok(Self {
            config,
            page_provider,
            #[cfg(test)]
            memory_model: MemoryModelSnapshot {
                free_lambda_ppm: RATIO_SCALE,
                merge_lambda_ppm: RATIO_SCALE,
                index_lambda_ppm: RATIO_SCALE,
                free_aux_bytes_per_row: 0,
                merge_aux_bytes_per_row: 0,
                index_aux_bytes_per_row: None,
                safety_numerator: 1,
                safety_denominator: 1,
            },
        })
    }

    #[cfg(test)]
    pub(crate) fn with_memory_model(mut self, memory_model: MemoryModelSnapshot) -> Self {
        self.memory_model = memory_model;
        self
    }

    pub(crate) fn cursor(
        &self,
        mut row_groups: Vec<RowGroupMetadata>,
    ) -> Result<PartitionCursor, PartitionPlannerError> {
        validate_row_groups(&row_groups)?;
        row_groups.sort_by(|left, right| {
            left.sort_key_range
                .pk_range
                .cmp(&right.sort_key_range.pk_range)
                .then_with(|| left.file_idx.cmp(&right.file_idx))
                .then_with(|| left.row_group_start.cmp(&right.row_group_start))
        });
        Ok(PartitionCursor {
            components: source_aware_components(row_groups),
            position: PlannerCheckpoint::default(),
            pages: HashMap::new(),
        })
    }

    /// Produces exactly one partition with the latest memory-model snapshot.
    pub(crate) async fn next_partition(
        &self,
        cursor: &mut PartitionCursor,
        memory_model: MemoryModelSnapshot,
    ) -> Result<Option<CompactionPartition>, PartitionPlannerError> {
        let position = cursor.position;
        let Some(component) = cursor.components.get(position.component) else {
            return Ok(None);
        };
        let (merge_mode, _) = partition_merge_order(component);
        let mut rows = self.row_groups_rows(component)?;
        let mut uncompressed = self.row_groups_uncompressed(component)?;
        let estimate = partition_memory_estimate(memory_model, merge_mode, rows, uncompressed)?;
        let mut partition = if position.page.is_none() && estimate.safe <= self.config.memory_budget
        {
            let mut groups = component.clone();
            cursor.position.component += 1;
            // Packing changes only component grouping, not page refinement or execution mode.
            while let Some(next) = cursor.components.get(cursor.position.component) {
                let can_pack = partition_merge_order(next).0 == merge_mode;
                if !can_pack {
                    break;
                }
                let candidate_rows = rows
                    .checked_add(self.row_groups_rows(next)?)
                    .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
                let candidate_uncompressed = uncompressed
                    .checked_add(self.row_groups_uncompressed(next)?)
                    .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
                let candidate = partition_memory_estimate(
                    memory_model,
                    merge_mode,
                    candidate_rows,
                    candidate_uncompressed,
                )?;
                if candidate.safe > self.config.memory_budget {
                    break;
                }
                rows = candidate_rows;
                uncompressed = candidate_uncompressed;
                groups.extend_from_slice(next);
                cursor.position.component += 1;
            }
            let estimate = partition_memory_estimate(memory_model, merge_mode, rows, uncompressed)?;
            build_rg_partition(merge_mode, ExecutionMode::InMemory, groups, estimate)
        } else {
            self.next_page_partition(cursor, merge_mode, memory_model)
                .await?
        };
        if partition.key_range.end.is_none() {
            partition.key_range.end = cursor
                .components
                .get(cursor.position.component)
                .and_then(|groups| groups[0].sort_key_range.pk_range.as_ref())
                .map(|range| PartitionBoundary::primary_key(range.0.clone()));
        }
        Ok(Some(partition))
    }

    async fn next_page_partition(
        &self,
        cursor: &mut PartitionCursor,
        merge_mode: MergeMode,
        memory_model: MemoryModelSnapshot,
    ) -> Result<CompactionPartition, PartitionPlannerError> {
        let position = cursor.position;
        let end_component = if let Some(refinement) = cursor.pages.get(&position.component) {
            refinement.end_component
        } else {
            let mut end = position.component + 1;
            while let Some(next) = cursor.components.get(end) {
                if partition_merge_order(next).0 != merge_mode {
                    break;
                }
                end += 1;
            }
            end
        };
        let row_groups = cursor.components[position.component..end_component]
            .iter()
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        if let std::collections::hash_map::Entry::Vacant(entry) =
            cursor.pages.entry(position.component)
        {
            if let Some(pages) = self
                .load_pages(&row_groups, end_component, merge_mode, memory_model)
                .await?
            {
                entry.insert(pages);
            } else {
                cursor.position = PlannerCheckpoint {
                    component: end_component,
                    page: None,
                };
                let reason = if self.page_provider.is_none() && row_groups.len() == 1 {
                    StreamingReason::OversizedRowGroup
                } else {
                    StreamingReason::PageIndexUnavailable
                };
                return Ok(build_rg_partition(
                    merge_mode,
                    ExecutionMode::Streaming { reason },
                    row_groups.clone(),
                    partition_memory_estimate(
                        memory_model,
                        merge_mode,
                        self.row_groups_rows(&row_groups)?,
                        self.row_groups_uncompressed(&row_groups)?,
                    )?,
                ));
            }
        }
        let refinement = cursor.pages.get_mut(&position.component).unwrap();
        let (range, end) = refinement.next_range(
            position.page.unwrap_or(0),
            merge_mode,
            memory_model,
            self.config.memory_budget,
        )?;
        cursor.position = if end == refinement.index.keys.len() {
            PlannerCheckpoint {
                component: refinement.end_component,
                page: None,
            }
        } else {
            PlannerCheckpoint {
                component: position.component,
                page: Some(end),
            }
        };
        let mut partition = materialize_ranges(
            vec![range],
            &refinement.pages,
            &refinement.row_groups,
            merge_mode,
            |key| PartitionBoundary::primary_key(key.clone()),
        )
        .pop()
        .unwrap();
        partition.merge_mode = partition_merge_order(&partition.row_groups).0;
        let estimate = partition_memory_estimate(
            memory_model,
            partition.merge_mode,
            partition.estimated_rows,
            partition.estimated_uncompressed_bytes,
        )?;
        partition.nominal_working_set_bytes = estimate.nominal;
        partition.index_nominal_working_set_bytes = estimate.index_nominal.unwrap_or_default();
        partition.predicted_memory_bytes = estimate.predicted;
        partition.index_predicted_memory_bytes = estimate.index_predicted.unwrap_or_default();
        partition.safe_memory_bytes = estimate.safe;
        Ok(partition)
    }

    #[cfg(test)]
    pub async fn plan(
        &self,
        row_groups: Vec<RowGroupMetadata>,
    ) -> Result<Vec<CompactionPartition>, PartitionPlannerError> {
        let mut cursor = self.cursor(row_groups)?;
        let mut result = Vec::new();
        while let Some(partition) = self.next_partition(&mut cursor, self.memory_model).await? {
            result.push(partition);
        }
        Ok(result)
    }

    async fn load_pages(
        &self,
        row_groups: &[RowGroupMetadata],
        end_component: usize,
        merge_mode: MergeMode,
        memory_model: MemoryModelSnapshot,
    ) -> Result<Option<PageRefinement>, PartitionPlannerError> {
        let Some(provider) = self.page_provider else {
            return Ok(None);
        };
        let pages = match provider.load_pk_pages(row_groups).await {
            Ok(pages) => pages,
            Err(PartitionPlannerError::MissingPageSynopsis) => return Ok(None),
            Err(error) => return Err(error),
        };
        if pages.is_empty() {
            return Ok(None);
        }
        validate_page_completeness(&pages, row_groups)?;
        let mut row_group_bpr = HashMap::new();
        for row_group in row_groups {
            let bytes_per_row = row_group
                .parquet_uncompressed_size
                .checked_add(row_group.num_rows - 1)
                .ok_or(PartitionPlannerError::ArithmeticOverflow)?
                / row_group.num_rows;
            let row_group_end = row_group
                .row_group_start
                .checked_add(row_group.row_group_count)
                .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
            for row_group_idx in row_group.row_group_start..row_group_end {
                row_group_bpr.insert((row_group.file_idx, row_group_idx), bytes_per_row.max(1));
            }
        }
        let mut page_ids = HashSet::with_capacity(pages.len());
        let weighted = pages
            .iter()
            .map(|page| {
                let Some(bytes_per_row) = row_group_bpr
                    .get(&(page.id.file_idx, page.id.row_group_idx))
                    .copied()
                else {
                    return Err(PartitionPlannerError::InvalidPageSynopsis { page: page.id });
                };
                if page.pk_min > page.pk_max
                    || page.pk_page_length == 0
                    || !page_ids.insert(page.id)
                {
                    return Err(PartitionPlannerError::InvalidPageSynopsis { page: page.id });
                }
                let uncompressed = checked_mul(page.num_rows, bytes_per_row)?;
                Ok(WeightedPage {
                    min: page.pk_min.clone(),
                    max: page.pk_max.clone(),
                    rows: page.num_rows,
                    uncompressed,
                    bytes: 0,
                    index_bytes: 0,
                    id: page.id,
                    first_row_index: page.first_row_index,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        PageRefinement::new(
            weighted,
            row_groups.to_vec(),
            end_component,
            merge_mode,
            memory_model,
        )
        .map(Some)
    }

    fn row_groups_rows(
        &self,
        row_groups: &[RowGroupMetadata],
    ) -> Result<u64, PartitionPlannerError> {
        row_groups.iter().try_fold(0u64, |total, row_group| {
            total
                .checked_add(row_group.num_rows)
                .ok_or(PartitionPlannerError::ArithmeticOverflow)
        })
    }

    fn row_groups_uncompressed(
        &self,
        row_groups: &[RowGroupMetadata],
    ) -> Result<u64, PartitionPlannerError> {
        row_groups.iter().try_fold(0u64, |total, row_group| {
            total
                .checked_add(row_group.parquet_uncompressed_size)
                .ok_or(PartitionPlannerError::ArithmeticOverflow)
        })
    }
}

fn partition_memory_estimate(
    memory_model: MemoryModelSnapshot,
    merge_mode: MergeMode,
    rows: u64,
    uncompressed: u64,
) -> Result<PartitionMemoryEstimate, PartitionPlannerError> {
    let nominal = memory_model
        .nominal_bytes(merge_mode.into(), rows, uncompressed)
        .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
    let index_nominal = memory_model
        .index_nominal_bytes(rows, uncompressed)
        .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
    let predicted = memory_model
        .compute_predicted_bytes(merge_mode.into(), nominal, index_nominal)
        .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
    let index_predicted = index_nominal
        .map(|value| {
            memory_model
                .index_predicted_bytes(value)
                .ok_or(PartitionPlannerError::ArithmeticOverflow)
        })
        .transpose()?;
    let safe = memory_model
        .compute_safe_bytes(merge_mode.into(), nominal, index_nominal)
        .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
    Ok(PartitionMemoryEstimate {
        uncompressed,
        nominal,
        index_nominal,
        predicted,
        index_predicted,
        safe,
    })
}

fn validate_row_groups(row_groups: &[RowGroupMetadata]) -> Result<(), PartitionPlannerError> {
    for row_group in row_groups {
        let Some((min, max)) = &row_group.sort_key_range.pk_range else {
            return Err(PartitionPlannerError::MissingPkStatistics {
                file_idx: row_group.file_idx,
                row_group_idx: row_group.row_group_start,
            });
        };
        if min > max {
            return Err(PartitionPlannerError::InvalidPkRange {
                file_idx: row_group.file_idx,
                row_group_idx: row_group.row_group_start,
            });
        }
        if row_group.num_rows == 0 || row_group.parquet_uncompressed_size == 0 {
            return Err(PartitionPlannerError::InvalidRowGroupSize {
                file_idx: row_group.file_idx,
                row_group_idx: row_group.row_group_start,
            });
        }
    }
    validate_source_order(row_groups)
}

impl From<MergeMode> for MemoryModelMode {
    fn from(value: MergeMode) -> Self {
        match value {
            MergeMode::MergeFree => Self::MergeFree,
            MergeMode::MergeRequired => Self::MergeRequired,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PartitionMemoryEstimate {
    uncompressed: u64,
    nominal: u64,
    index_nominal: Option<u64>,
    predicted: u64,
    index_predicted: Option<u64>,
    safe: u64,
}

fn checked_mul(left: u64, right: u64) -> Result<u64, PartitionPlannerError> {
    left.checked_mul(right)
        .ok_or(PartitionPlannerError::ArithmeticOverflow)
}

fn validate_page_completeness(
    pages: &[PkPageSynopsis],
    row_groups: &[RowGroupMetadata],
) -> Result<(), PartitionPlannerError> {
    let mut requested = BTreeSet::new();
    let mut expected_physical_rows = BTreeMap::new();
    let expected_rows = row_groups.iter().try_fold(0u64, |total, row_group| {
        let end = row_group
            .row_group_start
            .checked_add(row_group.row_group_count)
            .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
        requested.extend(
            (row_group.row_group_start..end)
                .map(|row_group_idx| (row_group.file_idx, row_group_idx)),
        );
        if row_group.row_group_count == 1 {
            expected_physical_rows.insert(
                (row_group.file_idx, row_group.row_group_start),
                row_group.num_rows,
            );
        }
        total
            .checked_add(row_group.num_rows)
            .ok_or(PartitionPlannerError::ArithmeticOverflow)
    })?;

    let mut by_row_group: BTreeMap<(usize, usize), Vec<&PkPageSynopsis>> = BTreeMap::new();
    let actual_rows = pages.iter().try_fold(0u64, |total, page| {
        if page.num_rows == 0 || !requested.contains(&(page.id.file_idx, page.id.row_group_idx)) {
            return Err(PartitionPlannerError::InvalidPageSynopsis { page: page.id });
        }
        by_row_group
            .entry((page.id.file_idx, page.id.row_group_idx))
            .or_default()
            .push(page);
        total
            .checked_add(page.num_rows)
            .ok_or(PartitionPlannerError::ArithmeticOverflow)
    })?;

    for row_group in &requested {
        let Some(row_group_pages) = by_row_group.get_mut(row_group) else {
            return Err(PartitionPlannerError::IncompletePageSynopsis {
                expected_rows,
                actual_rows,
            });
        };
        row_group_pages.sort_unstable_by_key(|page| page.id.page_ordinal);
        let mut expected_first_row = 0u64;
        for (expected_ordinal, page) in row_group_pages.iter().enumerate() {
            if page.id.page_ordinal != expected_ordinal
                || page.first_row_index != expected_first_row
            {
                return Err(PartitionPlannerError::InvalidPageSynopsis { page: page.id });
            }
            expected_first_row = expected_first_row
                .checked_add(page.num_rows)
                .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
        }
        if expected_physical_rows
            .get(row_group)
            .is_some_and(|expected| *expected != expected_first_row)
        {
            return Err(PartitionPlannerError::IncompletePageSynopsis {
                expected_rows,
                actual_rows,
            });
        }
    }

    if actual_rows != expected_rows {
        return Err(PartitionPlannerError::IncompletePageSynopsis {
            expected_rows,
            actual_rows,
        });
    }
    Ok(())
}

fn validate_source_order(row_groups: &[RowGroupMetadata]) -> Result<(), PartitionPlannerError> {
    let mut by_source: HashMap<usize, Vec<&RowGroupMetadata>> = HashMap::new();
    for row_group in row_groups {
        by_source
            .entry(row_group.file_idx)
            .or_default()
            .push(row_group);
    }
    for source in by_source.values_mut() {
        source.sort_by_key(|row_group| row_group.row_group_start);
        for pair in source.windows(2) {
            let previous = pair[0];
            let current = pair[1];
            let previous_end = previous
                .row_group_start
                .checked_add(previous.row_group_count)
                .ok_or(PartitionPlannerError::ArithmeticOverflow)?;
            let (_, previous_max) = previous.sort_key_range.pk_range.as_ref().unwrap();
            let (current_min, _) = current.sort_key_range.pk_range.as_ref().unwrap();
            if previous_end > current.row_group_start || previous_max > current_min {
                return Err(PartitionPlannerError::InvalidSourceOrder {
                    file_idx: current.file_idx,
                    row_group_idx: current.row_group_start,
                });
            }
        }
    }
    Ok(())
}

#[derive(Debug)]
struct DisjointSet {
    parents: Vec<usize>,
    ranks: Vec<u8>,
}

impl DisjointSet {
    fn new(len: usize) -> Self {
        Self {
            parents: (0..len).collect(),
            ranks: vec![0; len],
        }
    }

    fn find(&mut self, value: usize) -> usize {
        if self.parents[value] != value {
            self.parents[value] = self.find(self.parents[value]);
        }
        self.parents[value]
    }

    fn union(&mut self, left: usize, right: usize) {
        let mut left_root = self.find(left);
        let mut right_root = self.find(right);
        if left_root == right_root {
            return;
        }
        if self.ranks[left_root] < self.ranks[right_root] {
            std::mem::swap(&mut left_root, &mut right_root);
        }
        self.parents[right_root] = left_root;
        if self.ranks[left_root] == self.ranks[right_root] {
            self.ranks[left_root] += 1;
        }
    }
}

/// Builds connected components using only overlaps between independent SST
/// runs plus equal-PK continuation edges inside each sorted SST. Active-source
/// lookup and interval updates are `O(log N)` per Row Group.
fn source_aware_components(row_groups: Vec<RowGroupMetadata>) -> Vec<Vec<RowGroupMetadata>> {
    let mut sets = DisjointSet::new(row_groups.len());
    let mut indices_by_source: HashMap<usize, Vec<usize>> = HashMap::new();
    for (index, row_group) in row_groups.iter().enumerate() {
        indices_by_source
            .entry(row_group.file_idx)
            .or_default()
            .push(index);
    }
    for source in indices_by_source.values_mut() {
        source.sort_by_key(|index| row_groups[*index].row_group_start);
        for pair in source.windows(2) {
            let (_, previous_max) = row_groups[pair[0]]
                .sort_key_range
                .pk_range
                .as_ref()
                .unwrap();
            let (current_min, _) = row_groups[pair[1]]
                .sort_key_range
                .pk_range
                .as_ref()
                .unwrap();
            if previous_max == current_min {
                sets.union(pair[0], pair[1]);
            }
        }
    }

    let mut active_by_end: BTreeSet<(Vec<u8>, usize)> = BTreeSet::new();
    let mut active_by_source: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut cursor = 0;

    while cursor < row_groups.len() {
        let batch_min = row_groups[cursor]
            .sort_key_range
            .pk_range
            .as_ref()
            .unwrap()
            .0
            .clone();
        while active_by_end
            .first()
            .is_some_and(|(end, _)| end < &batch_min)
        {
            let (_, index) = active_by_end.pop_first().unwrap();
            let source = row_groups[index].file_idx;
            let source_active = active_by_source.get_mut(&source).unwrap();
            source_active.remove(&index);
            if source_active.is_empty() {
                active_by_source.remove(&source);
            }
        }

        let mut batch_end = cursor + 1;
        while batch_end < row_groups.len()
            && row_groups[batch_end]
                .sort_key_range
                .pk_range
                .as_ref()
                .unwrap()
                .0
                == batch_min
        {
            batch_end += 1;
        }

        if active_by_source.len() >= 2 {
            let (&first_source, first_indices) = active_by_source.first_key_value().unwrap();
            let (_, second_indices) = active_by_source.last_key_value().unwrap();
            let first = *first_indices.first().unwrap();
            let second = *second_indices.first().unwrap();
            for (offset, row_group) in row_groups[cursor..batch_end].iter().enumerate() {
                let index = cursor + offset;
                let target = if row_group.file_idx == first_source {
                    second
                } else {
                    first
                };
                sets.union(index, target);
            }
        } else if let Some((&active_source, active_indices)) = active_by_source.first_key_value() {
            if let Some(second) =
                (cursor..batch_end).find(|index| row_groups[*index].file_idx != active_source)
            {
                let first = *active_indices.first().unwrap();
                // Same-source RG ranges can only meet at a closed endpoint due
                // to validate_source_order(). At most one survives beyond the
                // current key, so these exceptional scans are linear in total.
                for index in active_indices {
                    sets.union(*index, second);
                }
                for (offset, row_group) in row_groups[cursor..batch_end].iter().enumerate() {
                    let index = cursor + offset;
                    let target = if row_group.file_idx == active_source {
                        second
                    } else {
                        first
                    };
                    sets.union(index, target);
                }
            }
        } else {
            let first = cursor;
            let first_source = row_groups[first].file_idx;
            if let Some(second) =
                (cursor + 1..batch_end).find(|index| row_groups[*index].file_idx != first_source)
            {
                for (offset, row_group) in row_groups[cursor..batch_end].iter().enumerate() {
                    let index = cursor + offset;
                    let target = if row_group.file_idx == first_source {
                        second
                    } else {
                        first
                    };
                    sets.union(index, target);
                }
            }
        }

        for (offset, row_group) in row_groups[cursor..batch_end].iter().enumerate() {
            let index = cursor + offset;
            let (_, max) = row_group.sort_key_range.pk_range.as_ref().unwrap();
            active_by_end.insert((max.clone(), index));
            active_by_source
                .entry(row_group.file_idx)
                .or_default()
                .insert(index);
        }
        cursor = batch_end;
    }

    let mut component_indices: HashMap<usize, Vec<usize>> = HashMap::new();
    for index in 0..row_groups.len() {
        component_indices
            .entry(sets.find(index))
            .or_default()
            .push(index);
    }
    let mut component_indices = component_indices.into_values().collect::<Vec<_>>();
    component_indices.sort_by_key(|indices| indices[0]);
    component_indices
        .into_iter()
        .map(|indices| {
            indices
                .into_iter()
                .map(|index| row_groups[index].clone())
                .collect()
        })
        .collect()
}

fn build_rg_partition(
    merge_mode: MergeMode,
    execution_mode: ExecutionMode,
    row_groups: Vec<RowGroupMetadata>,
    estimate: PartitionMemoryEstimate,
) -> CompactionPartition {
    let start = row_groups
        .first()
        .and_then(|rg| rg.sort_key_range.pk_range.as_ref())
        .map(|(min, _)| PartitionBoundary::primary_key(min.clone()));
    let estimated_rows = row_groups.iter().map(|rg| rg.num_rows).sum();
    CompactionPartition {
        key_range: PartitionKeyRange { start, end: None },

        row_groups,
        page_row_slices: Vec::new(),
        estimated_rows,
        estimated_uncompressed_bytes: estimate.uncompressed,
        nominal_working_set_bytes: estimate.nominal,
        index_nominal_working_set_bytes: estimate.index_nominal.unwrap_or_default(),
        predicted_memory_bytes: estimate.predicted,
        index_predicted_memory_bytes: estimate.index_predicted.unwrap_or_default(),
        safe_memory_bytes: estimate.safe,
        crossing_pk_pages: 0,
        merge_mode,
        partition_level: PartitionLevel::RowGroup,
        execution_mode,
    }
}

#[derive(Debug, Clone)]
struct WeightedPage<K> {
    min: K,
    max: K,
    rows: u64,
    uncompressed: u64,
    bytes: u64,
    index_bytes: u64,
    id: PageId,
    first_row_index: u64,
}

#[derive(Debug)]
struct OptimizedRange<K> {
    start: K,
    end: Option<K>,
    rows: u64,
    uncompressed: u64,
    memory: u64,
    crossing_pages: u64,
    execution_mode: ExecutionMode,
}

/// Prefix sums for closed page ranges intersecting half-open PK intervals.
struct PagePrefix {
    started: Vec<u64>,
    ended: Vec<u64>,
}

impl PagePrefix {
    fn new<K>(
        pages: &[WeightedPage<K>],
        positions: &[(usize, usize)],
        count: usize,
        value: impl Fn(&WeightedPage<K>) -> u64,
    ) -> Self {
        let mut started = vec![0u64; count + 1];
        let mut ended = vec![0u64; count + 1];
        for (page, &(start, end)) in pages.iter().zip(positions) {
            started[start + 1] = started[start + 1].saturating_add(value(page));
            ended[end + 1] = ended[end + 1].saturating_add(value(page));
        }
        for index in 1..=count {
            started[index] = started[index].saturating_add(started[index - 1]);
            ended[index] = ended[index].saturating_add(ended[index - 1]);
        }
        Self { started, ended }
    }

    fn sum(&self, start: usize, end: usize) -> u64 {
        self.started[end].saturating_sub(self.ended[start])
    }
}

struct PageRangeIndex<K> {
    keys: Vec<K>,
    positions: Vec<(usize, usize)>,
    merge: PagePrefix,
    index: PagePrefix,
    rows: PagePrefix,
    uncompressed: PagePrefix,
    pages: PagePrefix,
}

impl<K: Ord + Clone> PageRangeIndex<K> {
    fn new(pages: &[WeightedPage<K>]) -> Self {
        let keys = pages
            .iter()
            .flat_map(|page| [page.min.clone(), page.max.clone()])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let positions = pages
            .iter()
            .map(|page| {
                (
                    keys.binary_search(&page.min).unwrap(),
                    keys.binary_search(&page.max).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        let prefix = |value: fn(&WeightedPage<K>) -> u64| {
            PagePrefix::new(pages, &positions, keys.len(), value)
        };
        Self {
            merge: prefix(|page| page.bytes),
            index: prefix(|page| page.index_bytes),
            rows: prefix(|page| page.rows),
            uncompressed: prefix(|page| page.uncompressed),
            pages: prefix(|_| 1),
            keys,
            positions,
        }
    }

    fn reweight(&mut self, pages: &[WeightedPage<K>]) {
        self.merge = PagePrefix::new(pages, &self.positions, self.keys.len(), |page| page.bytes);
        self.index = PagePrefix::new(pages, &self.positions, self.keys.len(), |page| {
            page.index_bytes
        });
    }

    fn memory(&self, start: usize, end: usize) -> u64 {
        self.merge.sum(start, end).max(self.index.sum(start, end))
    }

    fn next(&self, start: usize, budget: u64) -> Option<(OptimizedRange<K>, usize)> {
        if start == self.keys.len() {
            return None;
        }
        let streaming = self.memory(start, start + 1) > budget;
        let mut end = start + 1;
        while end < self.keys.len()
            && if streaming {
                self.memory(end, end + 1) > budget
            } else {
                self.memory(start, end + 1) <= budget
            }
        {
            end += 1;
        }
        Some((
            OptimizedRange {
                start: self.keys[start].clone(),
                end: self.keys.get(end).cloned(),
                rows: self.rows.sum(start, end),
                uncompressed: self.uncompressed.sum(start, end),
                memory: self.memory(start, end),
                crossing_pages: if end == self.keys.len() {
                    0
                } else {
                    self.pages.sum(end, end)
                },
                execution_mode: if streaming {
                    ExecutionMode::Streaming {
                        reason: StreamingReason::NoFeasiblePkBoundary,
                    }
                } else {
                    ExecutionMode::InMemory
                },
            },
            end,
        ))
    }
}

#[cfg(test)]
fn optimize_pages<K: Ord + Clone>(
    pages: &[WeightedPage<K>],
    budget: u64,
) -> Vec<OptimizedRange<K>> {
    let index = PageRangeIndex::new(pages);
    let mut start = 0;
    let mut result = Vec::new();
    while let Some((range, end)) = index.next(start, budget) {
        result.push(range);
        start = end;
    }
    result
}

fn materialize_ranges<K: Ord + Clone>(
    ranges: Vec<OptimizedRange<K>>,
    pages: &[WeightedPage<K>],
    row_groups: &[RowGroupMetadata],
    merge_mode: MergeMode,
    boundary: impl Fn(&K) -> PartitionBoundary,
) -> Vec<CompactionPartition> {
    let mut physical_row_groups = HashMap::new();
    for (metadata_index, row_group) in row_groups.iter().enumerate() {
        let end = row_group.row_group_start + row_group.row_group_count;
        for row_group_idx in row_group.row_group_start..end {
            physical_row_groups.insert((row_group.file_idx, row_group_idx), metadata_index);
        }
    }

    let mut selected_row_groups = vec![BTreeSet::new(); ranges.len()];
    let mut partitions = ranges
        .iter()
        .map(|range| CompactionPartition {
            key_range: PartitionKeyRange {
                start: Some(boundary(&range.start)),
                end: range.end.as_ref().map(&boundary),
            },

            row_groups: Vec::new(),
            page_row_slices: Vec::new(),
            estimated_rows: range.rows,
            estimated_uncompressed_bytes: range.uncompressed,
            nominal_working_set_bytes: range.memory,
            index_nominal_working_set_bytes: 0,
            predicted_memory_bytes: 0,
            index_predicted_memory_bytes: 0,
            safe_memory_bytes: 0,
            crossing_pk_pages: range.crossing_pages,
            merge_mode,
            partition_level: PartitionLevel::Page,
            execution_mode: range.execution_mode,
        })
        .collect::<Vec<_>>();

    // Assign a Page only to the contiguous partition range it intersects.
    // Repeated entries are unavoidable output when a Page crosses boundaries.
    for page in pages {
        let first =
            ranges.partition_point(|range| range.end.as_ref().is_some_and(|end| end <= &page.min));
        let after_last = ranges.partition_point(|range| range.start <= page.max);
        let metadata_index = physical_row_groups[&(page.id.file_idx, page.id.row_group_idx)];
        for partition_index in first..after_last {
            partitions[partition_index]
                .page_row_slices
                .push(PageRowSlice {
                    page: page.id,
                    first_row_index: page.first_row_index,
                    num_rows: page.rows,
                });
            selected_row_groups[partition_index].insert(metadata_index);
        }
    }

    for (partition, selected) in partitions.iter_mut().zip(selected_row_groups) {
        partition.row_groups = selected
            .into_iter()
            .map(|index| row_groups[index].clone())
            .collect();
    }
    partitions
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use common_time::Timestamp;

    use super::*;

    fn rg(file_idx: usize, start: &[u8], end: &[u8], rows: u64) -> RowGroupMetadata {
        RowGroupMetadata {
            file_idx,
            row_group_start: 0,
            row_group_count: 1,
            num_rows: rows,
            parquet_uncompressed_size: rows * 10,
            row_offset: 0,
            sort_key_range: SortKeyRange {
                pk_range: Some((start.to_vec(), end.to_vec())),
                time_range: (Timestamp::new_millisecond(0), Timestamp::new_millisecond(1)),
                seq_range: None,
            },
            has_override_sequence: false,
            override_sequence: 0,
        }
    }

    #[test]
    fn packed_key_width_reserves_wide_buffers_only_when_needed() {
        let mut group = rg(0, b"a", b"z", 100);
        group.sort_key_range.seq_range = Some((0, 0));
        group.sort_key_range.time_range = (
            Timestamp::new_millisecond(0),
            Timestamp::new_millisecond(60 * 60 * 1000),
        );
        assert_eq!(packed_key_bytes(&[group.clone()]), 8);
        group.sort_key_range.time_range = (
            Timestamp::new_nanosecond(0),
            Timestamp::new_nanosecond(1 << 39),
        );
        group.sort_key_range.seq_range = Some((0, 1 << 22));
        assert_eq!(packed_key_bytes(&[group.clone()]), 16);
        group.has_override_sequence = true;
        group.sort_key_range.time_range = (
            Timestamp::new_millisecond(0),
            Timestamp::new_millisecond(60 * 60 * 1000),
        );
        group.sort_key_range.seq_range = Some((0, 0));
        group.override_sequence = 7;
        assert_eq!(packed_key_bytes(&[group.clone()]), 8);
        group.has_override_sequence = false;
        group.sort_key_range.seq_range = None;
        assert_eq!(packed_key_bytes(&[group]), 16);
    }

    fn rg_at(
        file_idx: usize,
        row_group_idx: usize,
        start: &[u8],
        end: &[u8],
        rows: u64,
    ) -> RowGroupMetadata {
        let mut row_group = rg(file_idx, start, end, rows);
        row_group.row_group_start = row_group_idx;
        row_group.row_offset = row_group_idx as u64 * rows;
        row_group
    }

    #[test]
    fn merge_order_distinguishes_source_boundaries() {
        let groups = vec![rg(0, b"m", b"z", 2), rg(1, b"a", b"b", 2)];
        assert_eq!(
            partition_merge_order(&groups),
            (MergeMode::MergeFree, vec![1, 0])
        );
        let same_source = vec![rg_at(0, 0, b"a", b"m", 2), rg_at(0, 1, b"m", b"z", 2)];
        assert_eq!(partition_merge_order(&same_source).0, MergeMode::MergeFree);
        let touching = vec![rg(0, b"a", b"m", 2), rg(1, b"m", b"z", 2)];
        assert_eq!(partition_merge_order(&touching).0, MergeMode::MergeRequired);
    }

    struct TestPageProvider {
        calls: AtomicUsize,
        pages: Vec<PkPageSynopsis>,
    }

    #[async_trait]
    impl PageSynopsisProvider for TestPageProvider {
        async fn load_pk_pages(
            &self,
            _row_groups: &[RowGroupMetadata],
        ) -> Result<Vec<PkPageSynopsis>, PartitionPlannerError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.pages.clone())
        }
    }

    struct MissingPageProvider;

    #[async_trait]
    impl PageSynopsisProvider for MissingPageProvider {
        async fn load_pk_pages(
            &self,
            _row_groups: &[RowGroupMetadata],
        ) -> Result<Vec<PkPageSynopsis>, PartitionPlannerError> {
            Err(PartitionPlannerError::MissingPageSynopsis)
        }
    }

    #[tokio::test]
    async fn demand_driven_row_groups_use_feedback_and_restore_prefetch() {
        let planner =
            PartitionPlanner::new(PartitionPlannerConfig { memory_budget: 40 }, None).unwrap();
        let groups = (b'a'..=b'h')
            .enumerate()
            .map(|(file, key)| rg(file, &[key], &[key], 2))
            .collect();
        let mut cursor = planner.cursor(groups).unwrap();
        let initial = planner.memory_model;
        let first = planner
            .next_partition(&mut cursor, initial)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.row_groups.len(), 2);
        let checkpoint = cursor.checkpoint();
        let prefetched = planner
            .next_partition(&mut cursor, initial)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(prefetched.row_groups.len(), 2);

        let mut raised = initial;
        raised.free_lambda_ppm = 2 * RATIO_SCALE;
        cursor.restore(checkpoint);
        let retried = planner
            .next_partition(&mut cursor, raised)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(retried.key_range.start, prefetched.key_range.start);
        assert_eq!(retried.row_groups.len(), 1);
        assert_eq!(retried.row_groups[0].file_idx, 2);

        let mut lowered = initial;
        lowered.free_lambda_ppm = RATIO_SCALE / 2;
        let rest = planner
            .next_partition(&mut cursor, lowered)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            rest.row_groups
                .iter()
                .map(|rg| rg.file_idx)
                .collect::<Vec<_>>(),
            vec![3, 4, 5, 6]
        );
        let last = planner
            .next_partition(&mut cursor, lowered)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(last.row_groups[0].file_idx, 7);
        assert!(
            planner
                .next_partition(&mut cursor, lowered)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn page_feedback_reweights_prefixes_without_reloading_metadata() {
        let provider = TestPageProvider {
            calls: AtomicUsize::new(0),
            pages: (b'a'..=b'h')
                .enumerate()
                .map(|(page, key)| PkPageSynopsis {
                    id: PageId {
                        file_idx: 0,
                        row_group_idx: 0,
                        page_ordinal: page,
                    },
                    pk_min: vec![key],
                    pk_max: vec![key],
                    first_row_index: page as u64,
                    num_rows: 1,
                    pk_page_offset: page as u64 * 10,
                    pk_page_length: 10,
                })
                .collect(),
        };
        let planner = PartitionPlanner::new(
            PartitionPlannerConfig { memory_budget: 40 },
            Some(&provider),
        )
        .unwrap();
        let mut cursor = planner.cursor(vec![rg(0, b"a", b"h", 8)]).unwrap();
        let mut initial = planner.memory_model;
        initial.free_lambda_ppm = 2 * RATIO_SCALE;
        let first = planner
            .next_partition(&mut cursor, initial)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.estimated_rows, 2);
        assert_eq!(first.key_range.end.as_ref().unwrap().pk, b"c");
        let checkpoint = cursor.checkpoint();

        let mut lowered = initial;
        lowered.free_lambda_ppm = RATIO_SCALE;
        let prefetched = planner
            .next_partition(&mut cursor, lowered)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(prefetched.estimated_rows, 4);
        assert_eq!(prefetched.key_range.end.as_ref().unwrap().pk, b"g");

        // An index-phase OOM changes only the index coefficient. Rewind the
        // prefetched suffix while keeping the first partition's boundary.
        let mut indexed = lowered;
        indexed.index_aux_bytes_per_row = Some(0);
        indexed.index_lambda_ppm = 3 * RATIO_SCALE;
        cursor.restore(checkpoint);
        let mut retained_pages = first
            .page_row_slices
            .iter()
            .map(|slice| slice.page.page_ordinal)
            .collect::<Vec<_>>();
        while let Some(partition) = planner.next_partition(&mut cursor, indexed).await.unwrap() {
            assert_eq!(partition.estimated_rows, 1);
            assert!(partition.safe_memory_bytes <= 40);
            retained_pages.extend(
                partition
                    .page_row_slices
                    .iter()
                    .map(|slice| slice.page.page_ordinal),
            );
        }
        assert_eq!(retained_pages, (0..8).collect::<Vec<_>>());
        assert_eq!(provider.calls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn whole_input_bypasses_component_partitioning() {
        let groups = vec![
            rg_at(0, 0, b"a", b"b", 2),
            rg_at(1, 0, b"a", b"b", 2),
            rg_at(0, 1, b"m", b"z", 2),
            rg_at(1, 1, b"m", b"z", 2),
        ];
        let snapshot = crate::compaction::gpu_compactor::memory_model::MemoryModelState::default()
            .snapshot(4, 45, Some(5));
        let auto = PartitionPlanner::new(
            PartitionPlannerConfig {
                // Each component fits, but their combined input exceeds the budget.
                memory_budget: 15_000,
            },
            Some(&MissingPageProvider),
        )
        .unwrap()
        .with_memory_model(snapshot)
        .plan(groups.clone())
        .await
        .unwrap();
        assert_eq!(auto.len(), 2);
        assert!(auto.iter().all(|partition| {
            partition.execution_mode == ExecutionMode::InMemory
                && partition.safe_memory_bytes <= 15_000
        }));

        let single = whole_input_partition(groups.clone(), snapshot).unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].row_groups, groups);
        assert_eq!(single[0].estimated_rows, 8);
        assert_eq!(single[0].estimated_uncompressed_bytes, 80);
        assert!(single[0].safe_memory_bytes > 15_000);
        assert_eq!(single[0].merge_mode, MergeMode::MergeRequired);
        assert_eq!(single[0].partition_level, PartitionLevel::RowGroup);
        assert_eq!(single[0].execution_mode, ExecutionMode::InMemory);
        assert!(single[0].page_row_slices.is_empty());
        assert!(single[0].key_range.start.is_none());
        assert!(single[0].key_range.end.is_none());
        assert!(single[0].index_nominal_working_set_bytes > 0);
    }

    #[test]
    fn whole_input_preserves_one_sorted_source_and_rejects_invalid_metadata() {
        let snapshot = crate::compaction::gpu_compactor::memory_model::MemoryModelState::default()
            .snapshot(4, 45, None);
        let task = whole_input_partition(
            vec![rg_at(0, 0, b"a", b"b", 2), rg_at(0, 1, b"c", b"d", 2)],
            snapshot,
        )
        .unwrap();
        assert_eq!(task[0].merge_mode, MergeMode::MergeFree);
        assert!(
            whole_input_partition(Vec::new(), snapshot)
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            whole_input_partition(
                vec![rg_at(0, 0, b"c", b"d", 2), rg_at(0, 1, b"a", b"b", 2)],
                snapshot,
            ),
            Err(PartitionPlannerError::InvalidSourceOrder { .. })
        ));
        let mut oversized = rg(0, b"a", b"b", 1);
        oversized.num_rows = u64::MAX;
        assert_eq!(
            whole_input_partition(vec![oversized, rg(1, b"a", b"b", 1)], snapshot),
            Err(PartitionPlannerError::ArithmeticOverflow)
        );
    }

    #[tokio::test]
    async fn greedily_packs_non_overlapping_row_groups() {
        let planner =
            PartitionPlanner::new(PartitionPlannerConfig { memory_budget: 80 }, None).unwrap();
        let plan = planner
            .plan(vec![
                rg(0, b"a", b"b", 2),
                rg(1, b"c", b"d", 3),
                rg(2, b"e", b"f", 4),
                rg(3, b"g", b"h", 3),
            ])
            .await
            .unwrap();
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].safe_memory_bytes, 50);
        assert_eq!(plan[1].safe_memory_bytes, 70);
        assert!(plan.iter().all(|partition| {
            partition.merge_mode == MergeMode::MergeFree
                && partition.partition_level == PartitionLevel::RowGroup
                && partition.execution_mode == ExecutionMode::InMemory
        }));
    }

    #[tokio::test]
    async fn packs_adjacent_multi_row_group_components_with_matching_modes() {
        let overlapping = || {
            vec![
                rg_at(0, 0, b"a", b"b", 2),
                rg_at(1, 0, b"a", b"b", 2),
                rg_at(0, 1, b"c", b"d", 2),
                rg_at(1, 1, b"c", b"d", 2),
                rg_at(0, 2, b"e", b"f", 2),
                rg_at(1, 2, b"e", b"f", 2),
            ]
        };
        let planner =
            PartitionPlanner::new(PartitionPlannerConfig { memory_budget: 80 }, None).unwrap();
        let plan = planner.plan(overlapping()).await.unwrap();
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].row_groups.len(), 4);
        assert_eq!(plan[0].estimated_rows, 8);
        assert_eq!(plan[0].safe_memory_bytes, 80);
        assert_eq!(plan[0].key_range.end.as_ref().unwrap().pk, b"e");
        assert_eq!(plan[1].estimated_rows, 4);
        assert!(plan.iter().all(|part| {
            part.merge_mode == MergeMode::MergeRequired
                && part.partition_level == PartitionLevel::RowGroup
        }));

        let initial = planner.memory_model;
        let mut cursor = planner.cursor(overlapping()).unwrap();
        let checkpoint = cursor.checkpoint();
        let original = planner
            .next_partition(&mut cursor, initial)
            .await
            .unwrap()
            .unwrap();
        let mut raised = initial;
        raised.merge_lambda_ppm = 2 * RATIO_SCALE;
        cursor.restore(checkpoint);
        let retried = planner
            .next_partition(&mut cursor, raised)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(retried.key_range.start, original.key_range.start);
        assert_eq!(retried.estimated_rows, 4);
        assert_eq!(retried.key_range.end.as_ref().unwrap().pk, b"c");
        let remaining = planner
            .next_partition(&mut cursor, initial)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(remaining.estimated_rows, 8);
        assert_eq!(remaining.key_range.start, retried.key_range.end);
        assert!(
            planner
                .next_partition(&mut cursor, initial)
                .await
                .unwrap()
                .is_none()
        );

        let free = planner
            .plan(vec![
                rg_at(0, 0, b"a", b"b", 2),
                rg_at(0, 1, b"b", b"c", 2),
                rg_at(1, 0, b"d", b"e", 2),
                rg_at(1, 1, b"e", b"f", 2),
            ])
            .await
            .unwrap();
        assert_eq!(free.len(), 1);
        assert_eq!(free[0].estimated_rows, 8);
        assert_eq!(free[0].merge_mode, MergeMode::MergeFree);
    }

    #[tokio::test]
    async fn component_packing_preserves_modes_and_accounts_for_index_memory() {
        let planner =
            PartitionPlanner::new(PartitionPlannerConfig { memory_budget: 300 }, None).unwrap();
        let mixed = planner
            .plan(vec![
                rg(0, b"a", b"b", 2),
                rg(1, b"c", b"d", 2),
                rg(2, b"c", b"d", 2),
                rg(3, b"e", b"f", 2),
            ])
            .await
            .unwrap();
        assert_eq!(mixed.len(), 3);
        assert_eq!(mixed[0].merge_mode, MergeMode::MergeFree);
        assert_eq!(mixed[1].merge_mode, MergeMode::MergeRequired);
        assert_eq!(mixed[2].merge_mode, MergeMode::MergeFree);

        let mut indexed = planner.memory_model;
        indexed.index_aux_bytes_per_row = Some(20);
        indexed.index_lambda_ppm = 2 * RATIO_SCALE;
        let groups = vec![
            rg_at(0, 0, b"a", b"b", 2),
            rg_at(1, 0, b"a", b"b", 2),
            rg_at(0, 1, b"c", b"d", 2),
            rg_at(1, 1, b"c", b"d", 2),
        ];
        assert_eq!(planner.plan(groups.clone()).await.unwrap().len(), 1);
        let plan = planner
            .with_memory_model(indexed)
            .plan(groups)
            .await
            .unwrap();
        assert_eq!(plan.len(), 2);
        assert!(plan.iter().all(|part| part.safe_memory_bytes == 240));
    }

    #[tokio::test]
    async fn uses_parquet_uncompressed_row_group_size_for_memory() {
        let planner =
            PartitionPlanner::new(PartitionPlannerConfig { memory_budget: 80 }, None).unwrap();
        let mut first = rg(0, b"a", b"b", 5);
        first.parquet_uncompressed_size = 60;
        let mut second = rg(1, b"c", b"d", 5);
        second.parquet_uncompressed_size = 30;

        let plan = planner.plan(vec![first, second]).await.unwrap();

        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].safe_memory_bytes, 60);
        assert_eq!(plan[1].safe_memory_bytes, 30);
    }

    #[tokio::test]
    async fn index_memory_can_reduce_partition_size() {
        let memory_model = MemoryModelSnapshot {
            free_lambda_ppm: RATIO_SCALE,
            merge_lambda_ppm: RATIO_SCALE,
            index_lambda_ppm: 2 * RATIO_SCALE,
            free_aux_bytes_per_row: 0,
            merge_aux_bytes_per_row: 0,
            index_aux_bytes_per_row: Some(20),
            safety_numerator: 1,
            safety_denominator: 1,
        };
        let planner = PartitionPlanner::new(PartitionPlannerConfig { memory_budget: 130 }, None)
            .unwrap()
            .with_memory_model(memory_model);

        let plan = planner
            .plan(vec![rg(0, b"a", b"b", 2), rg(1, b"c", b"d", 2)])
            .await
            .unwrap();

        assert_eq!(plan.len(), 2);
        assert!(plan.iter().all(|partition| {
            partition.nominal_working_set_bytes == 20
                && partition.index_nominal_working_set_bytes == 60
                && partition.predicted_memory_bytes == 120
                && partition.index_predicted_memory_bytes == 120
                && partition.safe_memory_bytes == 120
        }));
    }

    #[tokio::test]
    async fn keeps_equal_cross_file_boundary_in_one_overlap_component() {
        let planner =
            PartitionPlanner::new(PartitionPlannerConfig { memory_budget: 100 }, None).unwrap();
        let plan = planner
            .plan(vec![rg(0, b"a", b"b", 5), rg(1, b"b", b"c", 5)])
            .await
            .unwrap();
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].merge_mode, MergeMode::MergeRequired);
        assert_eq!(plan[0].partition_level, PartitionLevel::RowGroup);
        assert_eq!(plan[0].execution_mode, ExecutionMode::InMemory);
    }

    #[tokio::test]
    async fn packs_equal_same_file_boundaries_as_merge_free() {
        let planner =
            PartitionPlanner::new(PartitionPlannerConfig { memory_budget: 100 }, None).unwrap();
        let plan = planner
            .plan(vec![rg_at(0, 0, b"a", b"b", 5), rg_at(0, 1, b"b", b"c", 5)])
            .await
            .unwrap();
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].merge_mode, MergeMode::MergeFree);
    }

    #[test]
    fn source_aware_sweep_keeps_same_file_continuation_together() {
        let mut row_groups = vec![rg_at(0, 0, b"a", b"b", 5), rg_at(0, 1, b"b", b"c", 5)];
        row_groups.sort_by(|left, right| {
            left.sort_key_range
                .pk_range
                .cmp(&right.sort_key_range.pk_range)
        });

        let components = source_aware_components(row_groups);
        assert_eq!(components.len(), 1);
        assert_eq!(components[0].len(), 2);
    }

    #[test]
    fn source_aware_sweep_separates_strict_same_file_gap() {
        let mut row_groups = vec![rg_at(0, 0, b"a", b"b", 5), rg_at(0, 1, b"c", b"d", 5)];
        row_groups.sort_by(|left, right| {
            left.sort_key_range
                .pk_range
                .cmp(&right.sort_key_range.pk_range)
        });

        let components = source_aware_components(row_groups);
        assert_eq!(components.len(), 2);
        assert!(components.iter().all(|component| component.len() == 1));
    }

    #[test]
    fn source_aware_sweep_connects_same_file_boundaries_through_another_run() {
        let mut row_groups = vec![
            rg_at(0, 0, b"a", b"b", 5),
            rg_at(0, 1, b"b", b"c", 5),
            rg_at(1, 0, b"b", b"b", 1),
        ];
        row_groups.sort_by(|left, right| {
            left.sort_key_range
                .pk_range
                .cmp(&right.sort_key_range.pk_range)
                .then_with(|| left.file_idx.cmp(&right.file_idx))
                .then_with(|| left.row_group_start.cmp(&right.row_group_start))
        });

        let components = source_aware_components(row_groups);
        assert_eq!(components.len(), 1);
        assert_eq!(components[0].len(), 3);
    }

    #[test]
    fn source_aware_sweep_handles_many_active_sources() {
        let max = u32::MAX.to_be_bytes();
        let mut row_groups = (0..2048_u32)
            .map(|source| rg(source as usize, &source.to_be_bytes(), &max, 1))
            .collect::<Vec<_>>();
        row_groups.sort_by(|left, right| {
            left.sort_key_range
                .pk_range
                .cmp(&right.sort_key_range.pk_range)
                .then_with(|| left.file_idx.cmp(&right.file_idx))
        });

        let components = source_aware_components(row_groups);
        assert_eq!(components.len(), 1);
        assert_eq!(components[0].len(), 2048);
    }

    #[tokio::test]
    async fn does_not_split_oversized_same_file_continuation() {
        let planner =
            PartitionPlanner::new(PartitionPlannerConfig { memory_budget: 50 }, None).unwrap();

        let plan = planner
            .plan(vec![rg_at(0, 0, b"a", b"b", 5), rg_at(0, 1, b"b", b"c", 5)])
            .await
            .unwrap();
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].merge_mode, MergeMode::MergeFree);
        assert_eq!(plan[0].partition_level, PartitionLevel::RowGroup);
        assert_eq!(
            plan[0].execution_mode,
            ExecutionMode::Streaming {
                reason: StreamingReason::PageIndexUnavailable
            }
        );
    }

    #[tokio::test]
    async fn rejects_out_of_order_row_groups_in_one_file() {
        let planner = PartitionPlanner::new(PartitionPlannerConfig::default(), None).unwrap();
        assert!(matches!(
            planner
                .plan(vec![rg_at(0, 0, b"a", b"c", 5), rg_at(0, 1, b"b", b"d", 5),])
                .await,
            Err(PartitionPlannerError::InvalidSourceOrder { .. })
        ));
    }

    #[tokio::test]
    async fn loads_pages_only_for_an_oversized_overlap_component() {
        let provider = TestPageProvider {
            calls: AtomicUsize::new(0),
            pages: vec![
                PkPageSynopsis {
                    id: PageId {
                        file_idx: 0,
                        row_group_idx: 0,
                        page_ordinal: 0,
                    },
                    pk_min: b"a".to_vec(),
                    pk_max: b"b".to_vec(),
                    first_row_index: 0,
                    num_rows: 3,
                    pk_page_offset: 0,
                    pk_page_length: 30,
                },
                PkPageSynopsis {
                    id: PageId {
                        file_idx: 1,
                        row_group_idx: 0,
                        page_ordinal: 0,
                    },
                    pk_min: b"b".to_vec(),
                    pk_max: b"c".to_vec(),
                    first_row_index: 0,
                    num_rows: 3,
                    pk_page_offset: 0,
                    pk_page_length: 30,
                },
                PkPageSynopsis {
                    id: PageId {
                        file_idx: 0,
                        row_group_idx: 0,
                        page_ordinal: 1,
                    },
                    pk_min: b"d".to_vec(),
                    pk_max: b"e".to_vec(),
                    first_row_index: 3,
                    num_rows: 2,
                    pk_page_offset: 30,
                    pk_page_length: 20,
                },
                PkPageSynopsis {
                    id: PageId {
                        file_idx: 1,
                        row_group_idx: 0,
                        page_ordinal: 1,
                    },
                    pk_min: b"d".to_vec(),
                    pk_max: b"e".to_vec(),
                    first_row_index: 3,
                    num_rows: 2,
                    pk_page_offset: 30,
                    pk_page_length: 20,
                },
            ],
        };
        let planner = PartitionPlanner::new(
            PartitionPlannerConfig { memory_budget: 60 },
            Some(&provider),
        )
        .unwrap();
        let plan = planner
            .plan(vec![rg(0, b"a", b"d", 5), rg(1, b"b", b"e", 5)])
            .await
            .unwrap();
        assert_eq!(provider.calls.load(Ordering::Relaxed), 1);
        assert_eq!(plan.len(), 2);
        assert!(plan.iter().all(|partition| {
            partition.partition_level == PartitionLevel::Page
                && partition.execution_mode == ExecutionMode::InMemory
        }));
        assert!(
            plan.iter()
                .all(|partition| partition.safe_memory_bytes <= 60)
        );
    }

    #[tokio::test]
    async fn forward_page_domain_preserves_prefix_crosses_component_tail_and_stops_at_mode_change()
    {
        let prefix = rg(0, b"a", b"a", 1);
        let first_domain = vec![rg(1, b"c", b"j", 8), rg(2, b"c", b"j", 8)];
        let second_domain = vec![rg(3, b"k", b"r", 8), rg(4, b"k", b"r", 8)];
        let suffix = rg(5, b"t", b"u", 1);
        let mut pages = Vec::new();
        for (file_idx, min, _) in [
            (1, b'c', b'j'),
            (2, b'c', b'j'),
            (3, b'k', b'r'),
            (4, b'k', b'r'),
        ] {
            for (page_ordinal, key) in (min..min + 8).enumerate() {
                pages.push(PkPageSynopsis {
                    id: PageId {
                        file_idx,
                        row_group_idx: 0,
                        page_ordinal,
                    },
                    pk_min: vec![key],
                    pk_max: vec![key],
                    first_row_index: page_ordinal as u64,
                    num_rows: 1,
                    pk_page_offset: (page_ordinal * 10) as u64,
                    pk_page_length: 10,
                });
            }
        }
        let provider = TestPageProvider {
            calls: AtomicUsize::new(0),
            pages,
        };
        let planner = PartitionPlanner::new(
            PartitionPlannerConfig { memory_budget: 60 },
            Some(&provider),
        )
        .unwrap();

        let row_groups = [vec![prefix], first_domain, second_domain, vec![suffix]]
            .into_iter()
            .flatten()
            .collect();
        let mut cursor = planner.cursor(row_groups).unwrap();
        let memory_model = planner.memory_model;
        let prefix_partition = planner
            .next_partition(&mut cursor, memory_model)
            .await
            .unwrap()
            .unwrap();
        let first_page_partition = planner
            .next_partition(&mut cursor, memory_model)
            .await
            .unwrap()
            .unwrap();
        let retry_checkpoint = cursor.checkpoint();
        let attempted_partition = planner
            .next_partition(&mut cursor, memory_model)
            .await
            .unwrap()
            .unwrap();
        cursor.restore(retry_checkpoint);
        let retried_partition = planner
            .next_partition(&mut cursor, memory_model)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(retried_partition.key_range, attempted_partition.key_range);
        let mut plan = vec![prefix_partition, first_page_partition, retried_partition];
        while let Some(partition) = planner
            .next_partition(&mut cursor, memory_model)
            .await
            .unwrap()
        {
            plan.push(partition);
        }

        assert_eq!(provider.calls.load(Ordering::Relaxed), 1);
        assert_eq!(plan[0].partition_level, PartitionLevel::RowGroup);
        assert_eq!(plan[0].row_groups[0].file_idx, 0);
        let page_partitions = plan
            .iter()
            .filter(|partition| partition.partition_level == PartitionLevel::Page)
            .collect::<Vec<_>>();
        assert!(!page_partitions.is_empty());
        assert!(page_partitions.iter().all(|partition| {
            partition
                .row_groups
                .iter()
                .all(|group| group.file_idx != 0 && group.file_idx != 5)
        }));
        assert!(page_partitions.iter().any(|partition| {
            let files = partition
                .row_groups
                .iter()
                .map(|group| group.file_idx)
                .collect::<BTreeSet<_>>();
            files.contains(&1)
                && files.contains(&2)
                && files.contains(&3)
                && files.contains(&4)
                && partition.key_range.start.as_ref().unwrap().pk <= b"j".to_vec()
                && partition.key_range.end.as_ref().unwrap().pk > b"k".to_vec()
        }));
        assert_eq!(
            plan.last().unwrap().partition_level,
            PartitionLevel::RowGroup
        );
        assert_eq!(plan.last().unwrap().row_groups[0].file_idx, 5);
    }

    #[tokio::test]
    async fn streams_an_unsplittable_pk_range() {
        let provider = TestPageProvider {
            calls: AtomicUsize::new(0),
            pages: vec![PkPageSynopsis {
                id: PageId {
                    file_idx: 0,
                    row_group_idx: 0,
                    page_ordinal: 0,
                },
                pk_min: b"hot".to_vec(),
                pk_max: b"hot".to_vec(),
                first_row_index: 0,
                num_rows: 10,
                pk_page_offset: 0,
                pk_page_length: 100,
            }],
        };
        let planner = PartitionPlanner::new(
            PartitionPlannerConfig { memory_budget: 50 },
            Some(&provider),
        )
        .unwrap();
        let plan = planner.plan(vec![rg(0, b"hot", b"hot", 10)]).await.unwrap();
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].partition_level, PartitionLevel::Page);
        assert_eq!(
            plan[0].execution_mode,
            ExecutionMode::Streaming {
                reason: StreamingReason::NoFeasiblePkBoundary
            }
        );
        assert_eq!(plan[0].safe_memory_bytes, 100);
    }

    #[tokio::test]
    async fn streams_when_page_indexes_are_unavailable() {
        let planner = PartitionPlanner::new(
            PartitionPlannerConfig { memory_budget: 50 },
            Some(&MissingPageProvider),
        )
        .unwrap();
        let plan = planner
            .plan(vec![rg(0, b"a", b"c", 5), rg(1, b"b", b"d", 5)])
            .await
            .unwrap();

        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].partition_level, PartitionLevel::RowGroup);
        assert_eq!(
            plan[0].execution_mode,
            ExecutionMode::Streaming {
                reason: StreamingReason::PageIndexUnavailable
            }
        );
    }

    #[test]
    fn greedy_uses_farthest_feasible_boundary() {
        let page = |file_idx, page_ordinal, min, max, bytes| WeightedPage {
            min,
            max,
            rows: 1,
            uncompressed: bytes,
            bytes,
            index_bytes: 0,
            id: PageId {
                file_idx,
                row_group_idx: 0,
                page_ordinal,
            },
            first_row_index: page_ordinal as u64,
        };
        let pages = vec![
            page(0, 0, 0, 0, 4),
            page(1, 0, 1, 3, 2),
            page(2, 0, 1, 3, 2),
            page(3, 0, 2, 3, 4),
        ];

        let ranges = optimize_pages(&pages, 8);

        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].end, Some(2));
        assert_eq!(ranges[0].crossing_pages, 2);
    }

    #[test]
    fn page_optimizer_takes_max_after_aggregating_each_model() {
        let pages = vec![
            WeightedPage {
                min: 0,
                max: 0,
                rows: 1,
                uncompressed: 1,
                bytes: 8,
                index_bytes: 2,
                id: PageId {
                    file_idx: 0,
                    row_group_idx: 0,
                    page_ordinal: 0,
                },
                first_row_index: 0,
            },
            WeightedPage {
                min: 1,
                max: 1,
                rows: 1,
                uncompressed: 1,
                bytes: 2,
                index_bytes: 8,
                id: PageId {
                    file_idx: 0,
                    row_group_idx: 0,
                    page_ordinal: 1,
                },
                first_row_index: 1,
            },
        ];

        let ranges = optimize_pages(&pages, 10);

        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].memory, 10);
    }

    #[test]
    fn page_crossing_is_counted_in_both_partition_memories() {
        let pages = vec![
            WeightedPage {
                min: 0,
                max: 2,
                rows: 5,
                uncompressed: 5,
                bytes: 5,
                index_bytes: 0,
                id: PageId {
                    file_idx: 0,
                    row_group_idx: 0,
                    page_ordinal: 0,
                },
                first_row_index: 0,
            },
            WeightedPage {
                min: 0,
                max: 0,
                rows: 5,
                uncompressed: 5,
                bytes: 5,
                index_bytes: 0,
                id: PageId {
                    file_idx: 1,
                    row_group_idx: 0,
                    page_ordinal: 0,
                },
                first_row_index: 0,
            },
            WeightedPage {
                min: 2,
                max: 2,
                rows: 5,
                uncompressed: 5,
                bytes: 5,
                index_bytes: 0,
                id: PageId {
                    file_idx: 1,
                    row_group_idx: 0,
                    page_ordinal: 1,
                },
                first_row_index: 5,
            },
        ];
        let ranges = optimize_pages(&pages, 10);
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].memory, 10);
        assert_eq!(ranges[1].memory, 10);
        assert_eq!(ranges[0].crossing_pages, 1);

        let row_groups = vec![rg(0, b"a", b"c", 5), rg(1, b"a", b"c", 10)];
        let partitions = materialize_ranges(
            ranges,
            &pages,
            &row_groups,
            MergeMode::MergeRequired,
            |key| PartitionBoundary::primary_key(vec![*key as u8]),
        );
        let crossing = PageId {
            file_idx: 0,
            row_group_idx: 0,
            page_ordinal: 0,
        };
        assert!(partitions.iter().all(|partition| {
            partition
                .page_row_slices
                .iter()
                .any(|slice| slice.page == crossing)
        }));
        assert_eq!(partitions[0].page_row_slices.len(), 2);
        assert_eq!(partitions[1].page_row_slices.len(), 2);
    }

    #[test]
    fn isolates_streaming_island_between_feasible_ranges() {
        let page = |file_idx, page_ordinal, key, bytes| WeightedPage {
            min: key,
            max: key,
            rows: bytes,
            uncompressed: bytes,
            bytes,
            index_bytes: 0,
            id: PageId {
                file_idx,
                row_group_idx: 0,
                page_ordinal,
            },
            first_row_index: 0,
        };
        let pages = vec![
            page(0, 0, 0, 4),
            page(0, 1, 1, 6),
            page(1, 0, 1, 6),
            page(1, 1, 2, 4),
        ];

        let ranges = optimize_pages(&pages, 10);

        assert_eq!(ranges.len(), 3);
        assert_eq!((ranges[0].start, ranges[0].end), (0, Some(1)));
        assert_eq!(ranges[0].execution_mode, ExecutionMode::InMemory);
        assert_eq!((ranges[1].start, ranges[1].end), (1, Some(2)));
        assert_eq!(
            ranges[1].execution_mode,
            ExecutionMode::Streaming {
                reason: StreamingReason::NoFeasiblePkBoundary
            }
        );
        assert_eq!(ranges[1].memory, 12);
        assert_eq!((ranges[2].start, ranges[2].end), (2, None));
        assert_eq!(ranges[2].execution_mode, ExecutionMode::InMemory);
    }

    #[tokio::test]
    async fn rejects_missing_pk_statistics() {
        let planner = PartitionPlanner::new(PartitionPlannerConfig::default(), None).unwrap();
        let mut input = rg(0, b"a", b"b", 1);
        input.sort_key_range.pk_range = None;
        assert!(matches!(
            planner.plan(vec![input]).await,
            Err(PartitionPlannerError::MissingPkStatistics { .. })
        ));
    }

    #[tokio::test]
    async fn rejects_incomplete_page_synopsis() {
        let provider = TestPageProvider {
            calls: AtomicUsize::new(0),
            pages: vec![PkPageSynopsis {
                id: PageId {
                    file_idx: 0,
                    row_group_idx: 0,
                    page_ordinal: 0,
                },
                pk_min: b"a".to_vec(),
                pk_max: b"b".to_vec(),
                first_row_index: 0,
                num_rows: 9,
                pk_page_offset: 0,
                pk_page_length: 90,
            }],
        };
        let planner = PartitionPlanner::new(
            PartitionPlannerConfig { memory_budget: 50 },
            Some(&provider),
        )
        .unwrap();

        assert!(matches!(
            planner.plan(vec![rg(0, b"a", b"b", 10)]).await,
            Err(PartitionPlannerError::IncompletePageSynopsis {
                expected_rows: 10,
                actual_rows: 9,
            })
        ));
    }
}
