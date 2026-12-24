#!/usr/bin/env bash
# E9 device run (PROTOCOL_E9.md section 5). Run from the bundle root after setup:
#   bash iotj_experiments/e9/device/run_e9.sh LABEL cpu     # arm A, Raspberry Pi or Jetson
#   bash iotj_experiments/e9/device/run_e9.sh LABEL gpu     # arm B, Jetson only (exploratory)
# LABEL names the device, e.g. pi5_8gb or jetson_orin_nano_super_8gb.
# Results go to results_e9/LABEL/. No network and no ledger key are used.
set -uo pipefail
cd "$(dirname "$0")/../../.." && [ -f scripts/iotj_edge_bench.py ] || { echo "cannot find the bundle root"; exit 1; }
LABEL="${1:?usage: run_e9.sh LABEL cpu|gpu}"; ARM="${2:?usage: run_e9.sh LABEL cpu|gpu}"
case "$ARM" in
  cpu) PY="${E9_PY:-.venv-e9/bin/python}"; DEVICE=cpu ;;
  gpu) PY="${E9_PY:-.venv-e9-gpu/bin/python}"; DEVICE=cuda ;;
  *) echo "ARM must be cpu or gpu"; exit 2 ;;
esac
COOLDOWN="${E9_COOLDOWN:-60}"
OUT="results_e9/$LABEL"; mkdir -p "$OUT"
unset PURECHAIN_PRIVATE_KEY
export PYTHONDONTWRITEBYTECODE=1
[ "$DEVICE" = cpu ] && export CUDA_VISIBLE_DEVICES=

IS_PI=0; IS_JETSON=0
grep -qi "raspberry pi" /proc/device-tree/model 2>/dev/null && IS_PI=1
[ -f /etc/nv_tegra_release ] && IS_JETSON=1
NPROC=$(nproc)

# ---- system information (once per arm) ------------------------------------------
{
  echo "label: $LABEL  arm: $ARM  date_utc: $(date -u +%FT%TZ)"
  echo "--- model";   tr -d '\0' < /proc/device-tree/model 2>/dev/null; echo
  echo "--- uname";   uname -a
  echo "--- os";      cat /etc/os-release 2>/dev/null
  echo "--- lscpu";   lscpu 2>/dev/null
  echo "--- memory";  free -m
  echo "--- load";    cat /proc/loadavg
  echo "--- governor"; cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c
  if [ $IS_PI = 1 ]; then
    echo "--- vcgencmd"; vcgencmd version 2>/dev/null; vcgencmd measure_temp; vcgencmd get_throttled
    vcgencmd measure_clock arm; vcgencmd get_config arm_freq 2>/dev/null
  fi
  if [ $IS_JETSON = 1 ]; then
    echo "--- l4t"; cat /etc/nv_tegra_release
    echo "--- nvpmodel"; nvpmodel -q 2>/dev/null || sudo -n nvpmodel -q 2>/dev/null || echo "nvpmodel -q needs sudo"
  fi
  echo "--- python"; "$PY" -c "import sys,torch;print(sys.version);print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
  "$PY" -m pip freeze 2>/dev/null || uv pip freeze --python "$PY" 2>/dev/null
} > "$OUT/sysinfo_${ARM}.txt" 2>&1
echo "system info -> $OUT/sysinfo_${ARM}.txt"

thermal_snapshot() {   # $1 = tag
  if [ $IS_PI = 1 ]; then
    echo "$1 $(date -u +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled) $(vcgencmd measure_clock arm)"
  elif [ $IS_JETSON = 1 ]; then
    echo "$1 $(date -u +%T) $(cat /sys/devices/virtual/thermal/thermal_zone*/temp 2>/dev/null | tr '\n' ' ')"
  else
    echo "$1 $(date -u +%T) $(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | tr '\n' ' ')"
  fi
}

# ---- background power / temperature log ------------------------------------------
BG=""
if [ $IS_JETSON = 1 ] && command -v tegrastats >/dev/null; then
  tegrastats --interval 500 --logfile "$OUT/tegrastats_${ARM}.log" & BG=$!
elif [ $IS_PI = 1 ]; then
  ( while true; do echo "$(date -u +%T.%N | cut -c1-12) $(vcgencmd measure_temp) $(vcgencmd get_throttled) $(vcgencmd measure_clock arm)"; sleep 1; done ) \
    > "$OUT/vcgencmd_${ARM}.log" & BG=$!
fi
trap '[ -n "$BG" ] && kill $BG 2>/dev/null' EXIT

# ---- thread settings (pre-registered) ---------------------------------------------
if [ "$ARM" = gpu ]; then THREADS="$NPROC"; else
  THREADS="1 2 4"; [ "$NPROC" -ge 6 ] && THREADS="1 2 4 6"
fi

for t in $THREADS; do
  tag="${ARM}_t${t}"
  [ -f "$OUT/$tag.json" ] && { echo "exists $tag (not rerun)"; continue; }
  thermal_snapshot "before_$tag" >> "$OUT/thermal_${ARM}.txt"
  echo "$(date -u +%T) start $tag" >> "$OUT/timeline_${ARM}.txt"
  "$PY" -W ignore scripts/iotj_edge_bench.py run --sample iotj_experiments/e6/sample.json \
      --run-dir iotj_experiments/runs/cv/iotj_cv_f0_s20261124_fedavg --replay-round 5 \
      --threads "$t" --device "$DEVICE" --label "${LABEL}_${tag}" \
      --out "$OUT/$tag.json" --records-out "$OUT/${tag}_records.json" \
      > "$OUT/$tag.log" 2>&1
  rc=$?
  echo "$(date -u +%T) end $tag rc=$rc" >> "$OUT/timeline_${ARM}.txt"
  thermal_snapshot "after_$tag" >> "$OUT/thermal_${ARM}.txt"
  tail -1 "$OUT/$tag.log"
  [ $rc -ne 0 ] && echo "FAILED $tag (rc=$rc); see $OUT/$tag.log. Do not delete it; record it as a deviation."
  sleep "$COOLDOWN"
done

tar -czf "results_e9_${LABEL}_${ARM}.tar.gz" "$OUT"
echo "done. Copy results_e9_${LABEL}_${ARM}.tar.gz back to the host (iotj_experiments/e9/results/)."
