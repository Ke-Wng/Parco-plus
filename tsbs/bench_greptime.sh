#!/usr/bin/env bash
set -euo pipefail

TSBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$TSBS_DIR/bin"
RESULTS_DIR="$TSBS_DIR/bench-data/results"

URL="${URL:-http://localhost:4000}"
DB_NAME="${DB_NAME:-benchmark}"
BATCH_SIZE="${BATCH_SIZE:-3000}"
GZIP="${GZIP:-false}"
QUERY_START_DELAY="${QUERY_START_DELAY:-2}"

usage() {
  cat <<USAGE
Usage:
  ./bench_greptime.sh --file=<data-file> --write-workers=<n> --read-workers=<n> --query-type=<query-type>

Example:
  ./bench_greptime.sh --file=bench-data/greptime-iot-seed123-scale4000-12h-10s.lp \\
    --write-workers=6 \\
    --read-workers=1 \\
    --query-type=high-load

Environment overrides:
  URL=http://localhost:4000 DB_NAME=benchmark BATCH_SIZE=3000 GZIP=false QUERY_START_DELAY=2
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

resolve_path() {
  local path="$1"
  if [[ "$path" = /* ]]; then
    printf '%s\n' "$path"
  elif [[ -e "$PWD/$path" ]]; then
    printf '%s\n' "$PWD/$path"
  else
    printf '%s\n' "$TSBS_DIR/$path"
  fi
}

FILE=""
WRITE_WORKERS=""
READ_WORKERS=""
QUERY_TYPE=""

for arg in "$@"; do
  case "$arg" in
    --file=*) FILE="${arg#*=}" ;;
    --write-workers=*) WRITE_WORKERS="${arg#*=}" ;;
    --read-workers=*) READ_WORKERS="${arg#*=}" ;;
    --query-type=*) QUERY_TYPE="${arg#*=}" ;;
    -h|--help) usage; exit 0 ;;
    *) fail "unknown argument: $arg" ;;
  esac
done

[[ -n "$FILE" ]] || fail "missing --file"
[[ -n "$WRITE_WORKERS" ]] || fail "missing --write-workers"
[[ -n "$READ_WORKERS" ]] || fail "missing --read-workers"
[[ -n "$QUERY_TYPE" ]] || fail "missing --query-type"
is_positive_integer "$WRITE_WORKERS" || fail "--write-workers must be a positive integer"
is_positive_integer "$READ_WORKERS" || fail "--read-workers must be a positive integer"

[[ -x "$BIN_DIR/tsbs_load_greptime" ]] || fail "missing executable: $BIN_DIR/tsbs_load_greptime"
[[ -x "$BIN_DIR/tsbs_run_queries_influx" ]] || fail "missing executable: $BIN_DIR/tsbs_run_queries_influx"
DATA_FILE="$(resolve_path "$FILE")"
[[ -f "$DATA_FILE" ]] || fail "data file does not exist: $DATA_FILE"
[[ "$DATA_FILE" == *.lp ]] || fail "data file must end with .lp: $DATA_FILE"

DATA_DIR="$(cd "$(dirname "$DATA_FILE")" && pwd)"
DATA_NAME="$(basename "$DATA_FILE")"
DATA_BASE="${DATA_NAME%.lp}"
QUERY_GLOB="$DATA_DIR/${DATA_BASE}-${QUERY_TYPE}-q*.dat"

mapfile -t QUERY_FILES < <(compgen -G "$QUERY_GLOB" | sort)
if [[ "${#QUERY_FILES[@]}" -eq 0 ]]; then
  fail "query file not found for query type '$QUERY_TYPE' with pattern: $QUERY_GLOB"
fi
QUERY_FILE="${QUERY_FILES[$((${#QUERY_FILES[@]} - 1))]}"

mkdir -p "$RESULTS_DIR"
WRITE_RESULTS="$RESULTS_DIR/${DATA_BASE}-write-w${WRITE_WORKERS}.json"
WRITE_LOG="$RESULTS_DIR/${DATA_BASE}-write-w${WRITE_WORKERS}.log"
QUERY_RESULTS="$RESULTS_DIR/${DATA_BASE}-${QUERY_TYPE}-query-r${READ_WORKERS}.json"
QUERY_LOG="$RESULTS_DIR/${DATA_BASE}-${QUERY_TYPE}-query-r${READ_WORKERS}.log"

write_pid=""
query_pid=""
cleanup() {
  local pid
  for pid in ${write_pid:-} ${query_pid:-}; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
}
trap 'cleanup; exit 130' INT TERM

echo "Data file: $DATA_FILE"
echo "Query file: $QUERY_FILE"
echo "URL: $URL"
echo "DB name: $DB_NAME"
echo "Write workers: $WRITE_WORKERS"
echo "Read workers: $READ_WORKERS"
echo "Write results: $WRITE_RESULTS"
echo "Query results: $QUERY_RESULTS"
echo "Write log: $WRITE_LOG"
echo "Query log: $QUERY_LOG"

echo "Starting write workload..."
"$BIN_DIR/tsbs_load_greptime" \
  --urls="$URL" \
  --db-name="$DB_NAME" \
  --file="$DATA_FILE" \
  --batch-size="$BATCH_SIZE" \
  --gzip="$GZIP" \
  --workers="$WRITE_WORKERS" \
  --results-file="$WRITE_RESULTS" \
  >"$WRITE_LOG" 2>&1 &
write_pid=$!

sleep "$QUERY_START_DELAY"

echo "Starting query workload..."
"$BIN_DIR/tsbs_run_queries_influx" \
  --file="$QUERY_FILE" \
  --db-name="$DB_NAME" \
  --urls="$URL" \
  --workers="$READ_WORKERS" \
  --results-file="$QUERY_RESULTS" \
  >"$QUERY_LOG" 2>&1 &
query_pid=$!

write_status=0
query_status=0
wait "$write_pid" || write_status=$?
wait "$query_pid" || query_status=$?
trap - INT TERM

if [[ "$write_status" -ne 0 || "$query_status" -ne 0 ]]; then
  echo "benchmark failed: write_status=$write_status query_status=$query_status" >&2
  echo "check logs:" >&2
  echo "  $WRITE_LOG" >&2
  echo "  $QUERY_LOG" >&2
  exit 1
fi

echo "Done."
