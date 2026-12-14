#!/usr/bin/env bash
set -euo pipefail

TSBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$TSBS_DIR/bin"
OUT_DIR="$TSBS_DIR/bench-data"

SEED=123
LOG_INTERVAL="10s"
START_TS="2026-01-01T00:00:00Z"
START_EPOCH="$(date -u -d "$START_TS" '+%s')"

usage() {
  cat <<USAGE
Usage:
  ./generate_data.sh --use-case=<cpu-only|devops|iot> --scale=<n> --time-range=<hours> --queries=<n>

Example:
  ./generate_data.sh --use-case=iot --scale=4000 --time-range=12 --queries=100
USAGE
}

fail() {
  echo "error: $*" >&2
  echo >&2
  usage >&2
  exit 1
}

is_positive_integer() {
  [[ "${1:-}" =~ ^[1-9][0-9]*$ ]]
}

USE_CASE=""
SCALE=""
TIME_RANGE=""
QUERIES=""

for arg in "$@"; do
  case "$arg" in
    --use-case=*) USE_CASE="${arg#*=}" ;;
    --scale=*) SCALE="${arg#*=}" ;;
    --time-range=*) TIME_RANGE="${arg#*=}" ;;
    --queries=*) QUERIES="${arg#*=}" ;;
    -h|--help) usage; exit 0 ;;
    *) fail "unknown argument: $arg" ;;
  esac
done

[[ -n "$USE_CASE" ]] || fail "missing --use-case"
[[ -n "$SCALE" ]] || fail "missing --scale"
[[ -n "$TIME_RANGE" ]] || fail "missing --time-range"
[[ -n "$QUERIES" ]] || fail "missing --queries"
is_positive_integer "$SCALE" || fail "--scale must be a positive integer"
is_positive_integer "$TIME_RANGE" || fail "--time-range must be a positive integer number of hours"
is_positive_integer "$QUERIES" || fail "--queries must be a positive integer"

case "$USE_CASE" in
  cpu-only|devops)
    QUERY_TYPES=(
      cpu-max-all-1
      cpu-max-all-8
      cpu-max-all-32-24
      double-groupby-1
      double-groupby-5
      double-groupby-all
      groupby-orderby-limit
      high-cpu-1
      high-cpu-all
      lastpoint
      single-groupby-1-1-1
      single-groupby-1-1-12
      single-groupby-1-8-1
      single-groupby-5-1-1
      single-groupby-5-1-12
      single-groupby-5-8-1
    )
    ;;
  iot)
    QUERY_TYPES=(
      high-load
      stationary-trucks
      long-driving-sessions
      avg-vs-projected-fuel-consumption
      avg-daily-driving-duration
      last-loc
      single-last-loc
      avg-daily-driving-session
      avg-load
      daily-activity
      breakdown-frequency
      low-fuel
      long-daily-sessions
    )
    ;;
  *) fail "unsupported --use-case: $USE_CASE" ;;
esac

[[ -x "$BIN_DIR/tsbs_generate_data" ]] || fail "missing executable: $BIN_DIR/tsbs_generate_data"
[[ -x "$BIN_DIR/tsbs_generate_queries" ]] || fail "missing executable: $BIN_DIR/tsbs_generate_queries"

END_EPOCH=$((START_EPOCH + TIME_RANGE * 3600))
QUERY_END_EPOCH=$((END_EPOCH + 1))
END_TS="$(date -u -d "@$END_EPOCH" '+%Y-%m-%dT%H:%M:%SZ')"
QUERY_END_TS="$(date -u -d "@$QUERY_END_EPOCH" '+%Y-%m-%dT%H:%M:%SZ')"

mkdir -p "$OUT_DIR"

BASE="greptime-${USE_CASE}-seed${SEED}-scale${SCALE}-${TIME_RANGE}h-${LOG_INTERVAL}"
DATA_FILE="$OUT_DIR/${BASE}.lp"

echo "Generating data: $DATA_FILE"
"$BIN_DIR/tsbs_generate_data" \
  --use-case="$USE_CASE" \
  --seed="$SEED" \
  --scale="$SCALE" \
  --timestamp-start="$START_TS" \
  --timestamp-end="$END_TS" \
  --log-interval="$LOG_INTERVAL" \
  --format="influx" \
  --file="$DATA_FILE"

for query_type in "${QUERY_TYPES[@]}"; do
  query_file="$OUT_DIR/${BASE}-${query_type}-q${QUERIES}.dat"
  echo "Generating queries: $query_file"
  "$BIN_DIR/tsbs_generate_queries" \
    --use-case="$USE_CASE" \
    --seed="$SEED" \
    --scale="$SCALE" \
    --timestamp-start="$START_TS" \
    --timestamp-end="$QUERY_END_TS" \
    --queries="$QUERIES" \
    --query-type="$query_type" \
    --format="greptime" \
    --file="$query_file"
done

echo "Done."
echo "Data file: $DATA_FILE"
echo "Query files prefix: $OUT_DIR/${BASE}-<query-type>-q${QUERIES}.dat"
