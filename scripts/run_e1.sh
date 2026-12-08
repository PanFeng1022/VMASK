#!/usr/bin/env bash
set -euo pipefail
trap 'echo "run_e1.sh FAILED near line $LINENO (see output above)" >&2' ERR
REPO=${REPO:?set REPO to the VMASK checkout}
DIM=${DIM:-27562}
PROFILE=${PROFILE:-P80}
REPS=${REPS:-3}
SEED_BASE=${SEED_BASE:-2900000}
OUT=${OUT:-$PWD/e1_out_${PROFILE}_${DIM}}
MIN_AVAIL_GB=${MIN_AVAIL_GB:-$(python3 -c "import math;print(max(2, math.ceil($DIM*0.0026)))")}
mkdir -p "$OUT"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

avail_gb=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
cg_limit_gb=""
for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
  if [ -r "$f" ]; then v=$(cat "$f" 2>/dev/null || true)
    case "$v" in ""|max|*[!0-9]*) ;; *) cg_limit_gb=$(( v / 1073741824 )); [ "$cg_limit_gb" -gt 100000 ] && cg_limit_gb=""; break;; esac
  fi
done
if [ -n "$cg_limit_gb" ] && [ "$cg_limit_gb" -lt "$avail_gb" ]; then avail_gb=$cg_limit_gb; fi
echo "MemAvailable(host)=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo) GB  cgroup_limit=${cg_limit_gb:-none} GB  -> effective=${avail_gb} GB"
if [ "$avail_gb" -lt "$MIN_AVAIL_GB" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "Only ${avail_gb} GB available (< ${MIN_AVAIL_GB}). Use a bigger machine, or FORCE=1 for a dry run at small DIM." >&2
  exit 2
fi

{
  date -Is; uname -a; python3 --version; echo "DIM=$DIM PROFILE=$PROFILE REPS=$REPS SEED_BASE=$SEED_BASE"
  echo "INPUT: synthetic deterministic quantized updates (benchmark_native_scalability.py updates()), same dimension as the model; NOT real model updates"
  git -C "$REPO" rev-parse HEAD 2>/dev/null || echo "no git"
  git -C "$REPO" status --porcelain 2>/dev/null | head -20 || true
  lscpu | sed -n '1,25p'; free -m
  echo "cgroup memory limit (GB): ${cg_limit_gb:-none}"; echo "nproc: $(nproc)"
  if [ -r /sys/fs/cgroup/cpu.max ]; then echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max)"; fi
} > "$OUT/environment.txt" 2>&1
python3 -m pip freeze > "$OUT/pip_freeze.txt" 2>&1 || true
python3 - <<'PY' >> "$OUT/environment.txt" 2>&1
import flint, psutil
print("python-flint", getattr(flint, "__version__", "?"))
print("logical cores", psutil.cpu_count(logical=True), "physical", psutil.cpu_count(logical=False))
PY

python3 "$HERE/e1_driver.py" --repo "$REPO" --out-dir "$OUT" -- \
  --profile "$PROFILE" --dimension "$DIM" --clients 2 --kappa 2 \
  --committee-size 5 --threshold 3 --warmups 0 --repetitions "$REPS" --seed-base "$SEED_BASE" \
  --output "$OUT/native_${PROFILE}_${DIM}.json" > "$OUT/run.log" 2>&1 &
PID=$!
echo "benchmark PID=$PID  (log: $OUT/run.log, memory trace: $OUT/mem_trace.tsv)"

printf "time\trss_gb\tavail_gb\n" > "$OUT/mem_trace.tsv"
while kill -0 "$PID" 2>/dev/null; do
  rss=$(ps -p "$PID" -o rss= 2>/dev/null | awk '{printf "%.2f", $1/1048576}')
  av=$(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo)
  printf "%s\t%s\t%s\n" "$(date -Is)" "${rss:-NA}" "$av" >> "$OUT/mem_trace.tsv"
  sleep 30
done
status=0; wait "$PID" || status=$?
echo "exit status: $status" | tee -a "$OUT/run.log"
if [ "$status" -ne 0 ]; then
  echo "FAILED" >&2
  dmesg 2>/dev/null | tail -n 20 > "$OUT/dmesg_tail.txt" || true
  exit "$status"
fi
sha256sum "$OUT"/* > "$OUT/SHA256SUMS.txt"
echo "DONE"
