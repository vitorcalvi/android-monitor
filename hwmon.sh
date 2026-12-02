#!/bin/zsh
# Live CPU/GPU/NPU(NSP) monitor over adb. Usage: hwmon.sh [serial] [samples=0 for endless]
S=${1:-${ANDROID_SERIAL:-}}; N=${2:-0}; i=0
REMOTE='
prev=$(cat /sys/class/kgsl/kgsl-3d0/gpubusy 2>/dev/null)
echo "GPUBUSY $prev"
for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "CPU $(basename $c) $(cat $c/cpufreq/scaling_cur_freq)"; done
for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type); case "$t" in nsp*|gpuss*|cpuss*) echo "TEMP $t $(cat $z/temp)";; esac; done
'
while :; do
  if [ -n "$S" ]; then
    out=$(adb -s "$S" shell "$REMOTE")
  else
    out=$(adb shell "$REMOTE")
  fi
  g=($(echo "$out" | awk '/GPUBUSY/{print $2,$3}'))
  gp=$(awk -v b=${g[1]:-0} -v t=${g[2]:-1} 'BEGIN{printf "%.0f", t? b*100/t:0}')
  cpus=$(echo "$out" | awk '/^CPU/{printf "%s:%dMHz ", $2,$3/1000}')
  npu=$(echo "$out" | awk '/TEMP nsp/{printf "%s=%.1fC ", $2,$3/1000}')
  gpu=$(echo "$out" | awk '/TEMP gpuss/{printf "%s=%.1fC ", $2,$3/1000}')
  printf "%s | GPU busy %s%% %s| NPU(NSP) %s\n  %s\n" "$(date +%T)" "$gp" "$gpu" "$npu" "$cpus"
  i=$((i+1)); [ "$N" != 0 ] && [ $i -ge $N ] && break; sleep 1
done
