//! Online GPU working-set memory model for compaction partitions.

pub(crate) const RATIO_SCALE: u64 = 1_000_000;
const NO_SAFETY_NUMERATOR: u64 = 1;
const NO_SAFETY_DENOMINATOR: u64 = 1;
const EMA_NEW_NUMERATOR: u64 = 3;
const EMA_DENOMINATOR: u64 = 10;

pub(crate) const COLD_FREE_LAMBDA_PPM: u64 = 16 * RATIO_SCALE;
pub(crate) const COLD_MERGE_LAMBDA_PPM: u64 = 16 * RATIO_SCALE;
pub(crate) const COLD_INDEX_LAMBDA_PPM: u64 = 16 * RATIO_SCALE;

// Row/segment/PK identifiers and key-segment pairs use 16 bytes per row.
// Each tag contributes two copies of a (column, value, segment) triple.
// Value bytes and cardinality-dependent amplification are learned online.
const INDEX_BASE_AUX_BYTES_PER_ROW: u64 = 16;
const INDEX_TAG_AUX_BYTES_PER_ROW: u64 = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MemoryModelMode {
    MergeFree,
    MergeRequired,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemoryModelSnapshot {
    pub free_lambda_ppm: u64,
    pub merge_lambda_ppm: u64,
    pub index_lambda_ppm: u64,
    pub free_aux_bytes_per_row: u64,
    pub merge_aux_bytes_per_row: u64,
    pub index_aux_bytes_per_row: Option<u64>,
    pub safety_numerator: u64,
    pub safety_denominator: u64,
}

impl MemoryModelSnapshot {
    pub(crate) fn fixed_raw(coefficients: &MemoryModelState, index_enabled: bool) -> Self {
        Self {
            free_lambda_ppm: coefficients.free_lambda_ppm,
            merge_lambda_ppm: coefficients.merge_lambda_ppm,
            index_lambda_ppm: coefficients.index_lambda_ppm,
            free_aux_bytes_per_row: 0,
            merge_aux_bytes_per_row: 0,
            index_aux_bytes_per_row: index_enabled.then_some(0),
            safety_numerator: NO_SAFETY_NUMERATOR,
            safety_denominator: NO_SAFETY_DENOMINATOR,
        }
    }

    pub(crate) fn coefficients(&self) -> MemoryModelState {
        MemoryModelState {
            free_lambda_ppm: self.free_lambda_ppm,
            merge_lambda_ppm: self.merge_lambda_ppm,
            index_lambda_ppm: self.index_lambda_ppm,
        }
    }

    pub(crate) fn lambda_ppm(&self, mode: MemoryModelMode) -> u64 {
        match mode {
            MemoryModelMode::MergeFree => self.free_lambda_ppm,
            MemoryModelMode::MergeRequired => self.merge_lambda_ppm,
        }
    }

    pub(crate) fn aux_bytes_per_row(&self, mode: MemoryModelMode) -> u64 {
        match mode {
            MemoryModelMode::MergeFree => self.free_aux_bytes_per_row,
            MemoryModelMode::MergeRequired => self.merge_aux_bytes_per_row,
        }
    }

    pub(crate) fn nominal_bytes(
        &self,
        mode: MemoryModelMode,
        rows: u64,
        uncompressed_bytes: u64,
    ) -> Option<u64> {
        let auxiliary = rows.checked_mul(self.aux_bytes_per_row(mode))?;
        uncompressed_bytes.checked_add(auxiliary)
    }

    pub(crate) fn predicted_bytes(&self, mode: MemoryModelMode, nominal: u64) -> Option<u64> {
        mul_div_ceil(nominal, self.lambda_ppm(mode), RATIO_SCALE)
    }

    pub(crate) fn index_nominal_bytes(
        &self,
        rows: u64,
        uncompressed_bytes: u64,
    ) -> Option<Option<u64>> {
        let Some(aux_bytes_per_row) = self.index_aux_bytes_per_row else {
            return Some(None);
        };
        let auxiliary = rows.checked_mul(aux_bytes_per_row)?;
        uncompressed_bytes.checked_add(auxiliary).map(Some)
    }

    pub(crate) fn index_predicted_bytes(&self, nominal: u64) -> Option<u64> {
        mul_div_ceil(nominal, self.index_lambda_ppm, RATIO_SCALE)
    }

    pub(crate) fn index_safe_bytes(&self, nominal: u64) -> Option<u64> {
        let predicted = self.index_predicted_bytes(nominal)?;
        mul_div_ceil(predicted, self.safety_numerator, self.safety_denominator)
    }

    pub(crate) fn compute_predicted_bytes(
        &self,
        mode: MemoryModelMode,
        merge_nominal: u64,
        index_nominal: Option<u64>,
    ) -> Option<u64> {
        let merge = self.predicted_bytes(mode, merge_nominal)?;
        let index = match index_nominal {
            Some(nominal) => self.index_predicted_bytes(nominal)?,
            None => 0,
        };
        Some(merge.max(index))
    }

    pub(crate) fn safe_bytes(&self, mode: MemoryModelMode, nominal: u64) -> Option<u64> {
        let predicted = self.predicted_bytes(mode, nominal)?;
        mul_div_ceil(predicted, self.safety_numerator, self.safety_denominator)
    }

    pub(crate) fn compute_safe_bytes(
        &self,
        mode: MemoryModelMode,
        merge_nominal: u64,
        index_nominal: Option<u64>,
    ) -> Option<u64> {
        if index_nominal.is_none() {
            return self.safe_bytes(mode, merge_nominal);
        }
        let predicted = self.compute_predicted_bytes(mode, merge_nominal, index_nominal)?;
        mul_div_ceil(predicted, self.safety_numerator, self.safety_denominator)
    }

    pub(crate) fn index_enabled(&self) -> bool {
        self.index_aux_bytes_per_row.is_some()
    }

    pub(crate) fn nominal_budget(&self, mode: MemoryModelMode, safe_budget: u64) -> u64 {
        let denominator = u128::from(self.lambda_ppm(mode)) * u128::from(self.safety_numerator);
        if denominator == 0 {
            return 0;
        }
        let numerator =
            u128::from(safe_budget) * u128::from(RATIO_SCALE) * u128::from(self.safety_denominator);
        u64::try_from(numerator / denominator).unwrap_or(u64::MAX)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemoryObservation {
    pub mode: MemoryModelMode,
    pub nominal_bytes: u64,
    pub actual_peak_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IndexMemoryObservation {
    pub nominal_bytes: u64,
    pub actual_peak_bytes: u64,
}

pub(crate) use crate::config::GpuMemoryModelCoefficients as MemoryModelState;

impl Default for MemoryModelState {
    fn default() -> Self {
        Self {
            free_lambda_ppm: COLD_FREE_LAMBDA_PPM,
            merge_lambda_ppm: COLD_MERGE_LAMBDA_PPM,
            index_lambda_ppm: COLD_INDEX_LAMBDA_PPM,
        }
    }
}

impl MemoryModelState {
    pub(crate) fn snapshot(
        &self,
        free_aux_bytes_per_row: u64,
        merge_aux_bytes_per_row: u64,
        indexed_tag_count: Option<usize>,
    ) -> MemoryModelSnapshot {
        let index_aux_bytes_per_row = indexed_tag_count.map(|count| {
            let count = u64::try_from(count).unwrap_or(u64::MAX);
            INDEX_TAG_AUX_BYTES_PER_ROW
                .saturating_mul(count)
                .saturating_add(INDEX_BASE_AUX_BYTES_PER_ROW)
        });
        MemoryModelSnapshot {
            free_lambda_ppm: self.free_lambda_ppm,
            merge_lambda_ppm: self.merge_lambda_ppm,
            index_lambda_ppm: self.index_lambda_ppm,
            free_aux_bytes_per_row,
            merge_aux_bytes_per_row,
            index_aux_bytes_per_row,
            safety_numerator: NO_SAFETY_NUMERATOR,
            safety_denominator: NO_SAFETY_DENOMINATOR,
        }
    }

    pub(crate) fn observe(&mut self, observation: MemoryObservation) {
        let lambda = match observation.mode {
            MemoryModelMode::MergeFree => &mut self.free_lambda_ppm,
            MemoryModelMode::MergeRequired => &mut self.merge_lambda_ppm,
        };
        update_lambda(
            lambda,
            observation.nominal_bytes,
            observation.actual_peak_bytes,
        );
    }

    pub(crate) fn observe_index(&mut self, observation: IndexMemoryObservation) {
        update_lambda(
            &mut self.index_lambda_ppm,
            observation.nominal_bytes,
            observation.actual_peak_bytes,
        );
    }

    pub(crate) fn raise_from_allocation_failure(&mut self, observation: MemoryObservation) {
        let lambda = match observation.mode {
            MemoryModelMode::MergeFree => &mut self.free_lambda_ppm,
            MemoryModelMode::MergeRequired => &mut self.merge_lambda_ppm,
        };
        raise_lambda(
            lambda,
            observation.nominal_bytes,
            observation.actual_peak_bytes,
        );
    }

    pub(crate) fn raise_index_from_allocation_failure(
        &mut self,
        observation: IndexMemoryObservation,
    ) {
        raise_lambda(
            &mut self.index_lambda_ppm,
            observation.nominal_bytes,
            observation.actual_peak_bytes,
        );
    }
}

fn raise_lambda(lambda: &mut u64, nominal_bytes: u64, actual_peak_bytes: u64) {
    if nominal_bytes == 0 || actual_peak_bytes == 0 {
        return;
    }
    let lower_bound = mul_div_ceil(actual_peak_bytes, RATIO_SCALE, nominal_bytes)
        .unwrap_or(u64::MAX)
        .max(1);
    *lambda = (*lambda).max(lower_bound);
}

fn update_lambda(lambda: &mut u64, nominal_bytes: u64, actual_peak_bytes: u64) {
    if nominal_bytes == 0 || actual_peak_bytes == 0 {
        return;
    }
    let ratio_ppm = mul_div_ceil(actual_peak_bytes, RATIO_SCALE, nominal_bytes)
        .unwrap_or(u64::MAX)
        .max(1);
    if ratio_ppm > *lambda {
        *lambda = ratio_ppm;
    } else {
        let updated = u128::from(EMA_NEW_NUMERATOR) * u128::from(ratio_ppm)
            + u128::from(EMA_DENOMINATOR - EMA_NEW_NUMERATOR) * u128::from(*lambda);
        *lambda = u64::try_from(updated / u128::from(EMA_DENOMINATOR))
            .unwrap_or(u64::MAX)
            .max(1);
    }
}

fn mul_div_ceil(value: u64, multiplier: u64, divisor: u64) -> Option<u64> {
    let product = u128::from(value).checked_mul(u128::from(multiplier))?;
    let quotient = product.checked_add(u128::from(divisor).checked_sub(1)?)? / u128::from(divisor);
    u64::try_from(quotient).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nominal_and_safe_bytes() {
        let snapshot = MemoryModelSnapshot {
            free_lambda_ppm: 2 * RATIO_SCALE,
            merge_lambda_ppm: 3 * RATIO_SCALE,
            index_lambda_ppm: 4 * RATIO_SCALE,
            free_aux_bytes_per_row: 4,
            merge_aux_bytes_per_row: 45,
            index_aux_bytes_per_row: Some(28),
            safety_numerator: NO_SAFETY_NUMERATOR,
            safety_denominator: NO_SAFETY_DENOMINATOR,
        };
        assert_eq!(
            snapshot.nominal_bytes(MemoryModelMode::MergeFree, 10, 100),
            Some(140)
        );
        assert_eq!(
            snapshot.safe_bytes(MemoryModelMode::MergeFree, 140),
            Some(280)
        );
        assert_eq!(
            snapshot.nominal_budget(MemoryModelMode::MergeFree, 280),
            140
        );
        assert_eq!(snapshot.index_nominal_bytes(10, 100), Some(Some(380)));
        assert_eq!(snapshot.index_predicted_bytes(380), Some(1_520));
        assert_eq!(
            snapshot.compute_predicted_bytes(MemoryModelMode::MergeFree, 140, Some(380)),
            Some(1_520)
        );
        assert_eq!(
            snapshot.compute_safe_bytes(MemoryModelMode::MergeFree, 140, Some(380)),
            Some(1_520)
        );
    }

    #[test]
    fn fixed_raw_uses_configured_gamma_without_structural_terms_or_extra_safety() {
        for gamma in [8, 16, 48] {
            let model = MemoryModelState {
                free_lambda_ppm: gamma * RATIO_SCALE,
                merge_lambda_ppm: gamma * RATIO_SCALE,
                index_lambda_ppm: gamma * RATIO_SCALE,
            };
            let snapshot = MemoryModelSnapshot::fixed_raw(&model, true);
            assert_eq!(
                snapshot.nominal_bytes(MemoryModelMode::MergeRequired, 100, 1_000),
                Some(1_000)
            );
            assert_eq!(snapshot.index_nominal_bytes(100, 1_000), Some(Some(1_000)));
            assert_eq!(
                snapshot.compute_predicted_bytes(
                    MemoryModelMode::MergeRequired,
                    1_000,
                    Some(1_000)
                ),
                Some(gamma * 1_000)
            );
            assert_eq!(
                snapshot.compute_safe_bytes(MemoryModelMode::MergeRequired, 1_000, Some(1_000)),
                Some(gamma * 1_000)
            );
        }
    }

    #[test]
    fn test_index_disabled_preserves_merge_prediction() {
        let snapshot = MemoryModelState::default().snapshot(4, 45, None);
        let nominal = snapshot
            .nominal_bytes(MemoryModelMode::MergeRequired, 10, 100)
            .unwrap();
        assert_eq!(snapshot.index_nominal_bytes(10, 100), Some(None));
        assert_eq!(
            snapshot.compute_predicted_bytes(MemoryModelMode::MergeRequired, nominal, None),
            snapshot.predicted_bytes(MemoryModelMode::MergeRequired, nominal)
        );
        assert_eq!(
            snapshot.compute_safe_bytes(MemoryModelMode::MergeRequired, nominal, None),
            snapshot.safe_bytes(MemoryModelMode::MergeRequired, nominal)
        );
    }

    #[test]
    fn test_asymmetric_update_allows_lambda_below_one() {
        let mut state = MemoryModelState {
            free_lambda_ppm: 500_000,
            merge_lambda_ppm: RATIO_SCALE,
            index_lambda_ppm: RATIO_SCALE,
        };
        state.observe(MemoryObservation {
            mode: MemoryModelMode::MergeFree,
            nominal_bytes: 1_000,
            actual_peak_bytes: 250,
        });
        assert_eq!(state.free_lambda_ppm, 425_000);

        state.observe(MemoryObservation {
            mode: MemoryModelMode::MergeFree,
            nominal_bytes: 1_000,
            actual_peak_bytes: 900,
        });
        assert_eq!(state.free_lambda_ppm, 900_000);
    }

    #[test]
    fn test_allocation_failure_only_raises_lambda() {
        let mut state = MemoryModelState {
            free_lambda_ppm: 2 * RATIO_SCALE,
            merge_lambda_ppm: 4 * RATIO_SCALE,
            index_lambda_ppm: 3 * RATIO_SCALE,
        };
        state.raise_from_allocation_failure(MemoryObservation {
            mode: MemoryModelMode::MergeRequired,
            nominal_bytes: 1_000,
            actual_peak_bytes: 5_000,
        });
        assert_eq!(state.merge_lambda_ppm, 5 * RATIO_SCALE);
        state.raise_from_allocation_failure(MemoryObservation {
            mode: MemoryModelMode::MergeRequired,
            nominal_bytes: 1_000,
            actual_peak_bytes: 3_000,
        });
        assert_eq!(state.merge_lambda_ppm, 5 * RATIO_SCALE);
    }

    #[test]
    fn test_index_observation_updates_only_index_lambda() {
        let mut state = MemoryModelState {
            free_lambda_ppm: 2 * RATIO_SCALE,
            merge_lambda_ppm: 4 * RATIO_SCALE,
            index_lambda_ppm: 3 * RATIO_SCALE,
        };
        state.observe_index(IndexMemoryObservation {
            nominal_bytes: 1_000,
            actual_peak_bytes: 5_000,
        });
        assert_eq!(state.free_lambda_ppm, 2 * RATIO_SCALE);
        assert_eq!(state.merge_lambda_ppm, 4 * RATIO_SCALE);
        assert_eq!(state.index_lambda_ppm, 5 * RATIO_SCALE);
        state.raise_index_from_allocation_failure(IndexMemoryObservation {
            nominal_bytes: 1_000,
            actual_peak_bytes: 6_000,
        });
        state.raise_index_from_allocation_failure(IndexMemoryObservation {
            nominal_bytes: 1_000,
            actual_peak_bytes: 4_000,
        });
        assert_eq!(state.index_lambda_ppm, 6 * RATIO_SCALE);
        assert_eq!(state.merge_lambda_ppm, 4 * RATIO_SCALE);
        assert_eq!(
            state.snapshot(4, 24, Some(2)).index_aux_bytes_per_row,
            Some(64)
        );
    }
}
