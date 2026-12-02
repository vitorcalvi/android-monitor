#!/usr/bin/env python3
"""llmtop: live CPU / GPU / NPU / memory view + bottleneck verdict for an on-device LLM (Ava, llama.rn).

Usage: llmtop.py [serial] [--pkg com.example.app] [--once] [--log out.csv] [--interval 1]
       ANDROID_SERIAL=abc123 llmtop.py --pkg com.example.app
  q quits.  --once prints a 2s snapshot.  --log appends one CSV row per sample for a run.

Everything is read as the adb `shell` user (no root), so:
  CPU   per-core util + freq + throttle ratio, cluster summary, Ava per-thread util & core   (exact)
  GPU   kgsl gpubusy busy/total  (Adreno 810 OpenCL offload in llama.rn)                    (exact, 0 when idle)
  NPU   Hexagon util is NOT readable without root: shown as proxy = cdsp glink IRQ/s + nsp temps
  MEM   MemAvailable, swap used, swap-in/out pages/s, major faults/s, alloc stalls/s        (memory-bound check)
  THERM zone temps, freq vs max (throttle check)
"""
from __future__ import annotations

import csv
import curses
import os
import re
import subprocess
import sys
import threading
import time
from typing import Any

A = sys.argv[1:]


def opt(name: str, default: str | None = None) -> str | None:
    if name in A:
        idx = A.index(name)
        if idx + 1 < len(A):
            return A[idx + 1]
    return default


def _parse_pos_args(args: list[str]) -> tuple[str, str]:
    positional: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("--pkg", "--log", "--interval"):
            i += 2
            continue
        if a.startswith("--"):
            i += 1
            continue
        positional.append(a)
        i += 1
    serial = positional[0] if positional else os.environ.get("ANDROID_SERIAL", "")
    pkg = opt("--pkg", "com.example.app") or "com.example.app"
    return serial, pkg


S, PKG = _parse_pos_args(A)
ONCE = "--once" in A
LOG = opt("--log")
try:
    INTERVAL = max(0.25, float(opt("--interval", "1") or "1"))
except ValueError:
    INTERVAL = 1.0

HZ = 100.0
HISTORY_MAX = 180

CLUSTER_EFF = (0, 1, 2, 3)
CLUSTER_PERF = (4, 5, 6)
CLUSTER_PRIME = (7,)
CLUSTER_FAST = CLUSTER_PERF + CLUSTER_PRIME

_THERMAL_CACHE: dict[str, list[str]] = {}   # serial -> cached matching thermal zone paths
_SAMPLE_LOCK: threading.Lock = threading.Lock()   # non-overlapping poll guard

REMOTE_TEMPLATE = r'''
P=$(pidof %s 2>/dev/null | awk '{print $1}')
echo "PID ${P:-none}"
head -9 /proc/stat 2>/dev/null | grep '^cpu'
echo "G $(cat /sys/class/kgsl/kgsl-3d0/gpubusy 2>/dev/null)"
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  [ -d "$c" ] || continue
  b=${c##*/}
  read cur < "$c/cpufreq/scaling_cur_freq" 2>/dev/null
  read mx < "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null
  [ -n "$cur" ] && [ -n "$mx" ] && echo "F $b $cur $mx"
done
for z in %s; do
  [ -r "$z/type" ] && [ -r "$z/temp" ] || continue
  read t < "$z/type" 2>/dev/null
  case "$t" in
    nsp*|gpuss*|cpu-*|battery|ddr)
      read raw < "$z/temp" 2>/dev/null
      [ -n "$raw" ] && echo "T $t $raw"
      ;;
  esac
done
grep -E "^(MemTotal|MemAvailable|SwapTotal|SwapFree):" /proc/meminfo 2>/dev/null
grep -E "^(pswpin|pswpout|pgmajfault|allocstall_normal|allocstall_movable) " /proc/vmstat 2>/dev/null | sed 's/^/V /'
awk '/glink-native-cdsp|smp2p-cdsp/ {s=0; for(i=2;i<=NF;i++) if($i ~ /^[0-9]+$/) s+=$i; else break; print "I", s}' /proc/interrupts 2>/dev/null
if [ -n "$P" ] && [ -r "/proc/$P/status" ]; then
  grep -E "^(VmRSS|VmSwap):" "/proc/$P/status" 2>/dev/null | sed 's/^/S /'
fi
if [ -n "$P" ] && [ -d "/proc/$P/task" ]; then
  awk '{print "K", $0}' /proc/$P/task/*/stat 2>/dev/null
fi
'''


def _discover_thermal_zones(serial: str | None = None) -> list[str]:
    """Cache the matching thermal zone paths once at connect instead of scanning all zones every tick."""
    zones: list[str] = []
    try:
        res = _adb_run(
            ["shell", "for z in /sys/class/thermal/thermal_zone*; do read t < \"$z/type\" 2>/dev/null; case \"$t\" in nsp*|gpuss*|cpu-*|battery|ddr) echo \"$z\";; esac; done"],
            timeout=8.0,
            serial=serial,
        )
    except Exception:
        return zones
    for line in (res.stdout or "").splitlines():
        z = line.strip()
        if z.startswith("/sys/class/thermal/thermal_zone"):
            zones.append(z)
    return zones


def _build_remote(serial: str, zones: list[str]) -> str:
    zone_list = " ".join(zones) if zones else "/sys/class/thermal/thermal_zone*"
    return REMOTE_TEMPLATE % (serial.replace("'", ""), zone_list)


def _safe_int(val: str, default: int = 0) -> int:
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def _safe_float(val: str, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if f == f and abs(f) != float("inf") else default
    except (ValueError, TypeError):
        return default


def _adb_run(
    args: list[str], timeout: float = 6.0, serial: str | None = None
) -> subprocess.CompletedProcess[str]:
    adb_cmd = ["adb"]
    target = serial or S
    if target:
        adb_cmd += ["-s", target]
    adb_cmd += args
    return subprocess.run(
        adb_cmd,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
    )


def check_adb_device(timeout: float = 3.0) -> tuple[bool, str]:
    try:
        res = _adb_run(["get-state"], timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "adb get-state timeout"
    except OSError as exc:
        return False, f"adb binary error: {exc}"
    state = (res.stdout or "").strip()
    if res.returncode == 0 and state == "device":
        return True, "device"
    err = (res.stderr or "").strip() or state or "offline"
    return False, err


def sample() -> dict[str, Any]:
    """Single adb shell invocation collecting all cheap counters and per-thread stats.

    Runs at most one adb shell poll at a time (non-overlapping guard) so polls
    never stack up on a slow device. Thermal zone paths are discovered once and
    cached per device serial instead of scanning all ~100+
    /sys/class/thermal/thermal_zone* every tick.

    Returns a dict that always contains ``"poll_ms"`` (exact round-trip latency
    in ms) and ``"gpu_available"`` (True only when kgsl gpubusy returned valid
    numbers). If another poll is in flight, ``"skipped"`` is True.
    """
    global _SAMPLE_LOCK
    if not _SAMPLE_LOCK.acquire(blocking=False):
        return {
            "t": time.time(),
            "pid": None,
            "stat": {},
            "F": {},
            "T": {},
            "G": (0, 0),
            "mem": {},
            "vm": {},
            "irq": 0,
            "proc": {},
            "thr": {},
            "online": True,
            "error": None,
            "gpu_available": False,
            "poll_ms": 0,
            "skipped": True,
        }

    d: dict[str, Any] = {
        "t": time.time(),
        "pid": None,
        "stat": {},
        "F": {},
        "T": {},
        "G": (0, 0),
        "mem": {},
        "vm": {},
        "irq": 0,
        "proc": {},
        "thr": {},
        "online": True,
        "error": None,
        "gpu_available": False,
        "poll_ms": 0,
        "skipped": False,
    }
    try:
        t0 = time.perf_counter()
        try:
            res = _adb_run(["get-state"], timeout=3.0)
        except subprocess.TimeoutExpired:
            d["online"] = False
            d["error"] = "adb get-state timeout"
            d["poll_ms"] = round((time.perf_counter() - t0) * 1000)
            return d
        except OSError as exc:
            d["online"] = False
            d["error"] = f"adb binary error: {exc}"
            d["poll_ms"] = round((time.perf_counter() - t0) * 1000)
            return d

        state = (res.stdout or "").strip()
        serr = (res.stderr or "").strip()
        if res.returncode != 0 or state != "device":
            if "more than one device" in serr.lower():
                d["error"] = "Multiple ADB devices connected — pass --serial or set ANDROID_SERIAL"
            elif "no devices/emulators" in serr.lower():
                d["error"] = "No ADB device connected"
            else:
                d["error"] = serr or state or "device offline"
            d["online"] = False
            d["poll_ms"] = round((time.perf_counter() - t0) * 1000)
            # forget stale thermal zones for this serial so reconnect re-discovers
            _THERMAL_CACHE.pop(S, None)
            return d

        # Discover / reuse thermal zones keyed by active serial
        try:
            zones = _THERMAL_CACHE.get(S)
            if zones is None:
                zones = _discover_thermal_zones(S)
                _THERMAL_CACHE[S] = zones
        except Exception:
            zones = []
            _THERMAL_CACHE.pop(S, None)

        remote = _build_remote(S, zones)
        try:
            res = _adb_run(["shell", remote], timeout=8.0)
        except subprocess.TimeoutExpired:
            d["online"] = False
            d["error"] = "adb shell timeout"
            d["poll_ms"] = round((time.perf_counter() - t0) * 1000)
            _THERMAL_CACHE.pop(S, None)
            return d
        except OSError as exc:
            d["online"] = False
            d["error"] = f"adb error: {exc}"
            d["poll_ms"] = round((time.perf_counter() - t0) * 1000)
            _THERMAL_CACHE.pop(S, None)
            return d
        d["poll_ms"] = round((time.perf_counter() - t0) * 1000)
    finally:
        _SAMPLE_LOCK.release()

    out = res.stdout or ""
    err = (res.stderr or "").strip()

    if res.returncode != 0 and not out.strip():
        d["online"] = False
        d["error"] = err or f"adb exit {res.returncode}"
        if "more than one device" in err.lower():
            d["error"] = "Multiple ADB devices connected — pass --serial or set ANDROID_SERIAL"
        elif "no devices/emulators" in err.lower():
            d["error"] = "No ADB device connected"
        _THERMAL_CACHE.pop(S, None)
        return d
    if "no devices/emulators found" in err.lower() or "device offline" in err.lower() or "device not found" in err.lower():
        d["online"] = False
        d["error"] = err or "device offline"
        if "more than one device" in err.lower():
            d["error"] = "Multiple ADB devices connected — pass --serial or set ANDROID_SERIAL"
        elif "no devices/emulators" in err.lower():
            d["error"] = "No ADB device connected"
        _THERMAL_CACHE.pop(S, None)
        return d
    if not out.strip():
        d["online"] = False
        d["error"] = "empty adb output"
        _THERMAL_CACHE.pop(S, None)
        return d

    gpu_valid = False
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        p = line.split()
        k = p[0]
        try:
            if k == "PID":
                pid_val = p[1] if len(p) > 1 else ""
                d["pid"] = pid_val if pid_val.isdigit() else None
            elif k.startswith("cpu") and (k == "cpu" or k[3:].isdigit()):
                if len(p) >= 8:
                    v = [_safe_int(x) for x in p[1:9]]
                    while len(v) < 8:
                        v.append(0)
                    tot = sum(v)
                    idle = v[3] + v[4]
                    d["stat"][k] = (tot, idle)
            elif k == "G" and len(p) >= 3:
                busy = _safe_int(p[1])
                total = _safe_int(p[2])
                d["G"] = (busy, total)
                gpu_valid = busy >= 0 and total > 0
            elif k == "F" and len(p) >= 4 and p[1].startswith("cpu") and p[1][3:].isdigit():
                cur_mhz = _safe_int(p[2]) // 1000
                max_mhz = max(1, _safe_int(p[3]) // 1000)
                d["F"][p[1]] = (cur_mhz, max_mhz)
            elif k == "T" and len(p) >= 3:
                zname = " ".join(p[1:-1])
                raw_t = _safe_float(p[-1], 0.0)
                temp_c = raw_t / 1000.0 if abs(raw_t) > 200.0 else raw_t
                if -20.0 <= temp_c <= 140.0:
                    d["T"].setdefault(zname, temp_c)
            elif k in ("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:") and len(p) >= 2:
                d["mem"][k[:-1]] = _safe_int(p[1]) // 1024
            elif k == "V" and len(p) >= 3:
                d["vm"][p[1]] = _safe_int(p[2])
            elif k == "I" and len(p) >= 2:
                d["irq"] += _safe_int(p[1])
            elif k == "S" and len(p) >= 3:
                d["proc"][p[1][:-1]] = _safe_int(p[2]) // 1024
            elif k == "K":
                # thread/*/stat line: comm may contain spaces/parens, so split from both ends
                r = line[2:]
                lpar = r.find("(")
                rpar = r.rfind(")")
                if lpar != -1 and rpar > lpar:
                    head = r[:lpar].strip()
                    tid = head.split()[0] if head else ""
                    name = r[lpar + 1 : rpar]
                    f = r[rpar + 2 :].split()
                    if len(f) > 36:
                        ticks = _safe_int(f[11]) + _safe_int(f[12])
                        last_core = _safe_int(f[36], -1)
                        d["thr"][tid] = (name, ticks, last_core)
        except Exception:
            continue

    d["gpu_available"] = gpu_valid
    d["online"] = True
    return d


def core_cluster(core: int) -> str:
    if core in CLUSTER_PRIME:
        return "prime"
    if core in CLUSTER_PERF:
        return "perf"
    if core in CLUSTER_EFF:
        return "eff"
    return "unknown"


def classify_thread_role(name: str) -> str:
    nl = name.lower()
    if any(tok in nl for tok in ("ggml", "llama", "htp", "opencl", "qnn", "tensor", "sched", "worker", "compute", "pool")):
        # Exclude generic system/UI workers that happen to say worker/pool if clearly UI/JS
        if any(ui in nl for ui in ("renderthread", "choreographer", "surface", "frame")):
            return "RenderThread"
        if any(js in nl for js in ("hermes", "jsc", "v8", "react", "js_")):
            return "JS"
        return "llama/ggml"
    if any(tok in nl for tok in ("hermes", "jsc", "v8", "mqt_js", "js_", "react")):
        return "JS"
    if "renderthread" in nl or "hwui" in nl or "surfaceflinger" in nl:
        return "RenderThread"
    if any(tok in nl for tok in ("onnx", "sherpa", "whisper", "tts", "audio", "dsp", "cdsp", "native", "async", "okio", "sqlite", "network", "binder", "mqt_native")):
        return "native"
    return "other"


class LogcatTokenEstimator:
    """Background reader for `adb logcat -s` parsing llama.cpp / llama.rn timing lines."""

    _RE_TPS = re.compile(r"(?:eval|prompt eval|generation|decode)[^0-9\n]*?([0-9]+(?:\.[0-9]+)?)\s*(?:tokens?/s|t/s|tok/s)", re.I)
    _RE_BARE_TPS = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:tokens?/s|t/s|tok/s)", re.I)
    _RE_MS_TOK = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ms\s*(?:per\s*token|/tok|/token)", re.I)
    _RE_EVAL_LINE = re.compile(
        r"(prompt eval|eval)\s+time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s*(?:\(\s*([0-9]+)\s*(?:tokens?|runs?)[^)]*\))?",
        re.I,
    )

    def __init__(self, serial: str = S, pkg: str = PKG) -> None:
        self.serial = serial
        self.pkg = pkg
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_update: float = 0.0
        self.gen_tps: float | None = None
        self.prompt_tps: float | None = None
        self.prefill_ms_per_tok: float | None = None
        self.decode_ms_per_tok: float | None = None
        self.last_raw: str = ""
        self.lines_seen: int = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="logcat-llm", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def parse_line(self, line: str) -> bool:
        matched = False
        now = time.time()
        with self._lock:
            for m in self._RE_EVAL_LINE.finditer(line):
                kind = m.group(1).lower()
                total_ms = _safe_float(m.group(2), -1.0)
                n_tok = _safe_int(m.group(3) or "0", 0)
                if total_ms > 0 and n_tok > 0:
                    ms_tok = total_ms / n_tok
                    tps = (n_tok * 1000.0) / total_ms
                    if "prompt" in kind:
                        self.prefill_ms_per_tok = ms_tok
                        self.prompt_tps = tps
                    else:
                        self.decode_ms_per_tok = ms_tok
                        self.gen_tps = tps
                    self.last_update = now
                    self.last_raw = line.strip()[:120]
                    self.lines_seen += 1
                    matched = True

            for m in self._RE_TPS.finditer(line):
                tps = _safe_float(m.group(1), -1.0)
                if tps > 0:
                    low = line.lower()
                    if "prompt" in low:
                        self.prompt_tps = tps
                        if self.prefill_ms_per_tok is None:
                            self.prefill_ms_per_tok = 1000.0 / tps
                    else:
                        self.gen_tps = tps
                        if self.decode_ms_per_tok is None:
                            self.decode_ms_per_tok = 1000.0 / tps
                    self.last_update = now
                    self.last_raw = line.strip()[:120]
                    self.lines_seen += 1
                    matched = True

            if not matched:
                m_bare = self._RE_BARE_TPS.search(line)
                if m_bare:
                    tps = _safe_float(m_bare.group(1), -1.0)
                    if tps > 0:
                        self.gen_tps = tps
                        self.decode_ms_per_tok = 1000.0 / tps
                        self.last_update = now
                        self.last_raw = line.strip()[:120]
                        self.lines_seen += 1
                        matched = True

            m_ms = self._RE_MS_TOK.search(line)
            if m_ms:
                ms_tok = _safe_float(m_ms.group(1), -1.0)
                if ms_tok > 0:
                    low = line.lower()
                    if "prompt" in low:
                        self.prefill_ms_per_tok = ms_tok
                        self.prompt_tps = 1000.0 / ms_tok
                    else:
                        self.decode_ms_per_tok = ms_tok
                        self.gen_tps = 1000.0 / ms_tok
                    self.last_update = now
                    self.last_raw = line.strip()[:120]
                    self.lines_seen += 1
                    matched = True

        return matched

    def snapshot(self, max_age_s: float = 15.0) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            fresh = (now - self.last_update) <= max_age_s and self.last_update > 0
            return {
                "active": fresh,
                "age_s": round(now - self.last_update, 1) if self.last_update > 0 else None,
                "gen_tps": self.gen_tps if fresh else None,
                "prompt_tps": self.prompt_tps if fresh else None,
                "prefill_ms_per_tok": self.prefill_ms_per_tok if fresh else None,
                "decode_ms_per_tok": self.decode_ms_per_tok if fresh else None,
                "last_gen_tps": self.gen_tps,
                "last_prefill_ms_per_tok": self.prefill_ms_per_tok,
                "last_decode_ms_per_tok": self.decode_ms_per_tok,
                "lines_seen": self.lines_seen,
                "last_raw": self.last_raw,
            }

    def _run(self) -> None:
        while not self._stop.is_set():
            proc: subprocess.Popen[str] | None = None
            try:
                proc = subprocess.Popen(
                    ["adb", "-s", self.serial, "logcat", "-v", "brief", "-s", "llama:V", "llama.rn:V", "ReactNativeJS:I", "*:S"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    errors="replace",
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    if self._stop.is_set():
                        break
                    if any(k in line.lower() for k in ("token", "eval", "ms", "llama", "prefill", "decode")):
                        self.parse_line(line)
            except Exception:
                time.sleep(1.5)
            finally:
                if proc is not None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=0.5)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
            if not self._stop.is_set():
                time.sleep(1.0)


def bar(p: float, w: int = 24) -> str:
    p = max(0.0, min(100.0, p))
    n = int(round(p / 100.0 * w))
    return "█" * n + "░" * (w - n)


class PhaseTracker:
    """Hysteresis-stabilized phase detector across IDLE, PREFILL, DECODE, PAGING, THROTTLED."""

    PHASES = ("IDLE", "PREFILL", "DECODE", "PAGING", "THROTTLED")

    def __init__(self, hold_samples: int = 2) -> None:
        self.hold_samples = max(1, hold_samples)
        self.current_phase: str = "IDLE"
        self._candidate: str | None = None
        self._candidate_count: int = 0
        self.history: list[str] = []

    def reset(self) -> None:
        self.current_phase = "IDLE"
        self._candidate = None
        self._candidate_count = 0
        self.history.clear()

    @staticmethod
    def raw_phase(m: dict[str, Any], cur: dict[str, Any]) -> str:
        paging_rate = m.get("swapin", 0.0) + m.get("swapout", 0.0)
        majflt = m.get("majflt", 0.0)
        stall = m.get("stall", 0.0)
        ava_cpu = m.get("ava_cpu", 0.0)
        gpu = m.get("gpu", 0.0)
        cdsp = m.get("cdsp_irq", 0.0)
        throttled_cores = m.get("throttled_cores", [])
        hot = m.get("cpu_max_c", 0.0)

        # 1. PAGING: heavy swap I/O, major faults, or memory allocation stalls
        if paging_rate > 1500.0 or majflt > 200.0 or stall > 3.0:
            return "PAGING"

        # 2. THROTTLED: active load with clock drop below 60% max under thermal pressure
        if throttled_cores and hot >= 46.0 and (ava_cpu > 35.0 or gpu > 20.0 or max(m.get("cpu", {}).values(), default=0.0) > 55.0):
            return "THROTTLED"

        # 3. PREFILL: high compute burst (high Ava CPU or GPU/NPU offload spike)
        if ava_cpu >= 220.0 or gpu >= 65.0 or cdsp >= 120.0:
            return "PREFILL"

        # 4. DECODE: sustained moderate compute / active inference threads
        if ava_cpu >= 25.0 or gpu >= 10.0 or cdsp >= 20.0 or (cur.get("pid") and ava_cpu >= 12.0):
            return "DECODE"

        return "IDLE"

    def update(self, m: dict[str, Any], cur: dict[str, Any]) -> str:
        cand = self.raw_phase(m, cur)
        if cand == self.current_phase:
            self._candidate = None
            self._candidate_count = 0
        else:
            # Urgent safety states (PAGING / THROTTLED) switch faster; compute states require hold_samples
            needed = 1 if cand in ("PAGING", "THROTTLED") and self.current_phase in ("IDLE", "DECODE", "PREFILL") else self.hold_samples
            if cand == self._candidate:
                self._candidate_count += 1
            else:
                self._candidate = cand
                self._candidate_count = 1
            if self._candidate_count >= needed:
                self.current_phase = cand
                self._candidate = None
                self._candidate_count = 0

        self.history.append(self.current_phase)
        if len(self.history) > HISTORY_MAX:
            del self.history[0 : len(self.history) - HISTORY_MAX]
        return self.current_phase


def _compute_roofline(m: dict[str, Any], cur: dict[str, Any]) -> dict[str, Any]:
    """Return 0..100 pressure scores for compute, memory, thermal, and paging + dominant axis."""
    cpu_vals = m.get("cpu", {})
    fast_max = max([cpu_vals.get(f"cpu{i}", 0.0) for i in CLUSTER_FAST] + [0.0])
    ava_cpu = m.get("ava_cpu", 0.0)
    gpu = m.get("gpu", 0.0)
    cdsp_norm = min(100.0, (m.get("cdsp_irq", 0.0) / 300.0) * 100.0)
    compute_score = min(100.0, max(fast_max, min(100.0, ava_cpu / 4.0), gpu, cdsp_norm))

    mem = cur.get("mem", {})
    mt = max(1, mem.get("MemTotal", 7400))
    ma = mem.get("MemAvailable", mt)
    ram_used_pct = max(0.0, min(100.0, 100.0 * (mt - ma) / mt))
    low_ram_pressure = 100.0 if ma < 500 else max(0.0, min(100.0, (1400.0 - ma) / 9.0))
    memory_score = min(100.0, max(low_ram_pressure, ram_used_pct * 0.85))

    hot = m.get("cpu_max_c", 0.0)
    # idle cores legitimately sit at low clocks (DVFS); only judge cores that are actually busy
    ratios = [info["ratio"] for k, info in m.get("freqs", {}).items()
              if info.get("max_mhz", 0) > 0 and cpu_vals.get(k, 0.0) > 50.0]
    min_ratio = min(ratios) if ratios else 1.0
    clock_drop_score = max(0.0, min(100.0, (1.0 - min_ratio) * 160.0)) if hot >= 42.0 else 0.0  # clock drop only counts when hot
    temp_score = max(0.0, min(100.0, ((hot - 35.0) / 30.0) * 100.0))
    thermal_score = min(100.0, max(temp_score, clock_drop_score))

    paging_rate = m.get("swapin", 0.0) + m.get("swapout", 0.0)
    majflt = m.get("majflt", 0.0)
    stall = m.get("stall", 0.0)
    paging_score = min(
        100.0,
        max(
            (paging_rate / 2500.0) * 100.0,
            (majflt / 350.0) * 100.0,
            (stall / 6.0) * 100.0,
        ),
    )

    scores = {
        "compute": round(compute_score, 1),
        "memory": round(memory_score, 1),
        "thermal": round(thermal_score, 1),
        "paging": round(paging_score, 1),
    }
    dominant = max(scores.items(), key=lambda kv: kv[1])
    # If all pressures are low, report none/idle-balanced
    dominant_name = dominant[0] if dominant[1] >= 25.0 else "balanced"
    return {
        "scores": scores,
        "dominant": dominant_name,
        "dominant_val": dominant[1],
    }


def _group_threads(threads: list[tuple[float, str, int]]) -> dict[str, dict[str, Any]]:
    roles = ("llama/ggml", "JS", "native", "RenderThread", "other")
    grouped: dict[str, dict[str, Any]] = {
        r: {
            "role": r,
            "cpu_pct": 0.0,
            "count": 0,
            "cores": set(),
            "clusters": set(),
            "on_eff_only": False,
        }
        for r in roles
    }
    for pct, name, core in threads:
        role = classify_thread_role(name)
        g = grouped[role]
        g["cpu_pct"] += pct
        g["count"] += 1
        if core >= 0:
            g["cores"].add(core)
            g["clusters"].add(core_cluster(core))

    out: dict[str, dict[str, Any]] = {}
    for r in roles:
        g = grouped[r]
        cl = sorted(g["clusters"])
        on_eff_only = bool(cl) and set(cl).issubset({"eff"}) and g["cpu_pct"] >= 15.0
        out[r] = {
            "role": r,
            "cpu_pct": round(g["cpu_pct"], 1),
            "count": g["count"],
            "cores": sorted(g["cores"]),
            "clusters": cl,
            "on_eff_only": on_eff_only,
        }
    return out


def analyse(
    cur: dict[str, Any] | None,
    prev: dict[str, Any] | None,
    phase_tracker: PhaseTracker | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Return dict of derived metrics + list of bottleneck findings."""
    m: dict[str, Any] = {
        "online": bool(cur.get("online", True)) if cur else False,
        "error": cur.get("error") if cur else None,
        "cpu": {},
        "clusters": {
            "eff": {"avg_pct": 0.0, "max_pct": 0.0, "avg_mhz": 0, "max_mhz": 0, "ratio": 1.0},
            "perf": {"avg_pct": 0.0, "max_pct": 0.0, "avg_mhz": 0, "max_mhz": 0, "ratio": 1.0},
            "prime": {"avg_pct": 0.0, "max_pct": 0.0, "avg_mhz": 0, "max_mhz": 0, "ratio": 1.0},
        },
        "freqs": {},
        "throttled_cores": [],
        "gpu": 0.0,
        "cdsp_irq": 0.0,
        "swapin": 0.0,
        "swapout": 0.0,
        "majflt": 0.0,
        "stall": 0.0,
        "ava_cpu": 0.0,
        "threads": [],
        "thread_groups": _group_threads([]),
        "cpu_max_c": 0.0,
        "phase": phase_tracker.current_phase if phase_tracker else "IDLE",
        "phase_history": list(phase_tracker.history) if phase_tracker else [],
        "roofline": {"scores": {"compute": 0.0, "memory": 0.0, "thermal": 0.0, "paging": 0.0}, "dominant": "balanced", "dominant_val": 0.0},
    }

    if not cur or not cur.get("online", True):
        return m, [f"adb offline: {cur.get('error') or 'device disconnected'}"] if cur else ["no sample"]

    # Frequency & throttle ratios are instantaneous per sample
    for i in range(8):
        k = f"cpu{i}"
        cf, mf = cur.get("F", {}).get(k, (0, 1))
        mf = max(1, mf)
        ratio = max(0.0, min(1.2, cf / mf))
        m["freqs"][k] = {"cur_mhz": cf, "max_mhz": mf, "ratio": ratio, "cluster": core_cluster(i)}

    cpu_temps = [v for k, v in cur.get("T", {}).items() if k.startswith("cpu-")]
    m["cpu_max_c"] = max(cpu_temps) if cpu_temps else 0.0

    if not prev or not prev.get("online", True):
        m["roofline"] = _compute_roofline(m, cur)
        return m, []

    dt = max(cur.get("t", 0.0) - prev.get("t", 0.0), 0.05)

    for k, (tot, idle) in cur.get("stat", {}).items():
        if k in prev.get("stat", {}):
            dtot = tot - prev["stat"][k][0]
            didle = idle - prev["stat"][k][1]
            if dtot > 0:
                busy = max(0.0, min(100.0, 100.0 * (dtot - didle) / dtot))
                m["cpu"][k] = busy

    for cname, idxs in (("eff", CLUSTER_EFF), ("perf", CLUSTER_PERF), ("prime", CLUSTER_PRIME)):
        pcts = [m["cpu"].get(f"cpu{i}", 0.0) for i in idxs]
        curs = [m["freqs"][f"cpu{i}"]["cur_mhz"] for i in idxs]
        maxs = [m["freqs"][f"cpu{i}"]["max_mhz"] for i in idxs]
        ratios = [m["freqs"][f"cpu{i}"]["ratio"] for i in idxs]
        m["clusters"][cname] = {
            "avg_pct": sum(pcts) / len(idxs),
            "max_pct": max(pcts) if pcts else 0.0,
            "avg_mhz": int(round(sum(curs) / len(idxs))),
            "max_mhz": int(round(max(maxs))) if maxs else 1,
            "ratio": min(ratios) if ratios else 1.0,
        }

    b, t = cur.get("G", (0, 0))
    m["gpu"] = max(0.0, min(100.0, 100.0 * b / t)) if t > 0 else 0.0
    m["cdsp_irq"] = max(0.0, (cur.get("irq", 0) - prev.get("irq", 0)) / dt)

    g = lambda key: max(0.0, (cur.get("vm", {}).get(key, 0) - prev.get("vm", {}).get(key, 0)) / dt)
    m["swapin"] = g("pswpin")
    m["swapout"] = g("pswpout")
    m["majflt"] = g("pgmajfault")
    m["stall"] = g("allocstall_normal") + g("allocstall_movable")

    if cur.get("pid") and cur.get("pid") == prev.get("pid"):
        for tid, (name, ticks, core) in cur.get("thr", {}).items():
            if tid in prev.get("thr", {}):
                dticks = max(0, ticks - prev["thr"][tid][1])
                pct = max(0.0, 100.0 * dticks / HZ / dt)
                m["threads"].append((pct, name, core))
        m["threads"].sort(reverse=True)
        m["ava_cpu"] = sum(x[0] for x in m["threads"])
        m["thread_groups"] = _group_threads(m["threads"])

    throttled = []
    for i in range(8):
        k = f"cpu{i}"
        u = m["cpu"].get(k, 0.0)
        info = m["freqs"][k]
        if u > 55.0 and info["ratio"] < 0.60:
            throttled.append(k)
    m["throttled_cores"] = throttled

    m["roofline"] = _compute_roofline(m, cur)
    if phase_tracker is not None:
        m["phase"] = phase_tracker.update(m, cur)
        m["phase_history"] = list(phase_tracker.history)
    else:
        m["phase"] = PhaseTracker.raw_phase(m, cur)

    # ---- verdicts ----
    f: list[str] = []
    perf = [m["cpu"].get(f"cpu{i}", 0.0) for i in CLUSTER_FAST]
    little = [m["cpu"].get(f"cpu{i}", 0.0) for i in CLUSTER_EFF]
    llama_grp = m["thread_groups"].get("llama/ggml", {})

    if m["ava_cpu"] > 300.0 or max(perf + [0.0]) > 85.0:
        f.append(
            "CPU-bound: %.0f%% of a core in %s, fast cores up to %.0f%%"
            % (m["ava_cpu"], PKG.split(".")[-1], max(perf + [0.0]))
        )
    elif llama_grp.get("on_eff_only") or (m["ava_cpu"] > 100.0 and max(perf + [0.0]) < 40.0 and (sum(little) / 4.0) > 50.0):
        f.append(
            "CPU placement: worker/load sits on efficiency cores (cpu0-3 avg %.0f%%) while perf/prime cores idle"
            % (sum(little) / 4.0)
        )

    paging_total = m["swapin"] + m["swapout"]
    if paging_total > 2000.0 or m["majflt"] > 300.0 or m["stall"] > 5.0:
        f.append(
            "MEMORY-bound: swap %.0f in/%.0f out pages/s, %.0f major faults/s, %.1f alloc stalls/s (weights paging)"
            % (m["swapin"], m["swapout"], m["majflt"], m["stall"])
        )

    mem_avail = cur.get("mem", {}).get("MemAvailable", 9_999_999)
    if mem_avail < 700:
        f.append("MEMORY low: MemAvailable %d MB: lmkd may kill the app" % mem_avail)

    if m["gpu"] > 50.0:
        f.append("GPU-active %.0f%% (Adreno 810 OpenCL offload running)" % m["gpu"])

    if m["cdsp_irq"] > 50.0:
        f.append("NPU/DSP active (cdsp %.0f IRQ/s)" % m["cdsp_irq"])

    if throttled and m["cpu_max_c"] >= 46.0:
        f.append(
            "THERMAL throttle: %s busy but below 60%% of max clock at %.1f °C"
            % (",".join(throttled), m["cpu_max_c"])
        )

    if not f:
        f.append("no bottleneck: idle or light load")

    return m, f


def render(cur: dict[str, Any], prev: dict[str, Any] | None, phase_tracker: PhaseTracker | None = None) -> tuple[list[tuple[str, int]], dict[str, Any], list[str]]:
    m, finds = analyse(cur, prev, phase_tracker=phase_tracker)
    pid_str = cur.get("pid") or ("offline" if not cur.get("online", True) else "not running")
    L: list[tuple[str, int]] = [
        ("ANDROID llmtop  %s  %s  pkg=%s pid=%s  phase=%s" % (S, time.strftime("%T"), PKG.split(".")[-1], pid_str, m["phase"]), 0)
    ]
    if not cur.get("online", True):
        L.append((f"ADB OFFLINE: {cur.get('error') or 'reconnecting...'}", 2))
        return L, m, finds

    L.append(("── CPU (cpu0-3 eff @1.8G, cpu4-6 perf @2.4G, cpu7 prime @2.7G) ──", 1))
    for i in range(8):
        k = f"cpu{i}"
        u = m["cpu"].get(k, 0.0)
        finfo = m["freqs"].get(k, {"cur_mhz": 0, "max_mhz": 1, "ratio": 1.0})
        L.append(
            (
                "%-5s %s %3.0f%%  %4d/%4d MHz (%3.0f%%)"
                % (k, bar(u), u, finfo["cur_mhz"], finfo["max_mhz"], finfo["ratio"] * 100.0),
                0,
            )
        )
    cl = m["clusters"]
    L.append(
        (
            "clusters: eff %.0f%% (%dMHz %.0f%%) | perf %.0f%% (%dMHz %.0f%%) | prime %.0f%% (%dMHz %.0f%%)"
            % (
                cl["eff"]["avg_pct"],
                cl["eff"]["avg_mhz"],
                cl["eff"]["ratio"] * 100.0,
                cl["perf"]["avg_pct"],
                cl["perf"]["avg_mhz"],
                cl["perf"]["ratio"] * 100.0,
                cl["prime"]["avg_pct"],
                cl["prime"]["avg_mhz"],
                cl["prime"]["ratio"] * 100.0,
            ),
            0,
        )
    )
    L.append(("── GPU Adreno 810 (OpenCL) ──", 1))
    L.append(("busy  %s %3.0f%%" % (bar(m["gpu"]), m["gpu"]), 0))
    L.append(("temp  gpuss " + "  ".join("%.1f°C" % v for k, v in cur.get("T", {}).items() if k.startswith("gpuss")), 0))
    L.append(("── NPU Hexagon (proxy: cdsp IRQ/s + temps; true util needs root) ──", 1))
    L.append(("cdsp  %s %5.0f IRQ/s" % (bar(min(m["cdsp_irq"], 500.0) / 5.0), m["cdsp_irq"]), 0))
    L.append(("temp  nsp   " + "  ".join("%.1f°C" % v for k, v in cur.get("T", {}).items() if k.startswith("nsp")), 0))
    L.append(("── MEMORY ──", 1))
    mt = cur.get("mem", {}).get("MemTotal", 1)
    ma = cur.get("mem", {}).get("MemAvailable", 0)
    st = cur.get("mem", {}).get("SwapTotal", 0)
    sf = cur.get("mem", {}).get("SwapFree", 0)
    L.append(("ram   %s %d/%d MB (avail %d)" % (bar(100.0 * (mt - ma) / max(mt, 1)), mt - ma, mt, ma), 0))
    L.append(("swap  %s %d/%d MB" % (bar(100.0 * (st - sf) / max(st, 1)), st - sf, st), 0))
    L.append(("paging in %.0f out %.0f pages/s | majflt %.0f/s | stalls %.1f/s" % (m["swapin"], m["swapout"], m["majflt"], m["stall"]), 0))
    L.append(("── %s ──" % PKG.split(".")[-1].upper(), 1))
    L.append(
        (
            "cpu   %.0f%% of one core (%.1f cores)   rss %s MB   swap %s MB"
            % (m["ava_cpu"], m["ava_cpu"] / 100.0, cur.get("proc", {}).get("VmRSS", "-"), cur.get("proc", {}).get("VmSwap", "-")),
            0,
        )
    )
    for pct, name, core in m["threads"][:7]:
        if pct >= 1.0:
            cl_name = core_cluster(core)
            L.append(("  %-16s %5.0f%%  on cpu%d (%s)" % (name[:16], pct, core, cl_name), 0))
    cpuT = [v for k, v in cur.get("T", {}).items() if k.startswith("cpu-")]
    L.append(("── TEMP ──", 1))
    L.append(("cpu max %.1f °C   ddr %.1f °C   batt %.1f °C" % (max(cpuT or [0.0]), cur.get("T", {}).get("ddr", 0.0), cur.get("T", {}).get("battery", 0.0)), 0))
    L.append(("── BOTTLENECK ──", 1))
    for x in finds:
        L.append(("• " + x, 2))
    return L, m, finds


def log_row(cur: dict[str, Any], m: dict[str, Any], finds: list[str], log_path: str | None = None) -> None:
    path = log_path or LOG
    if not path or not cur.get("online", True):
        return
    new = not os.path.exists(path)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow([
                "ts",
                "phase",
                "ava_cpu_pct",
                "cpu_eff_avg",
                "cpu_perf_avg",
                "cpu_prime",
                "eff_clk_ratio",
                "perf_clk_ratio",
                "prime_clk_ratio",
                "gpu_pct",
                "cdsp_irq_s",
                "ram_avail_mb",
                "swap_used_mb",
                "swapin_s",
                "swapout_s",
                "majflt_s",
                "stall_s",
                "cpu_max_c",
                "nsp_max_c",
                "rss_mb",
                "roofline_dom",
                "verdict",
            ])
        c = m.get("cpu", {})
        av = lambda ks: sum(c.get(f"cpu{i}", 0.0) for i in ks) / len(ks)
        cl = m.get("clusters", {})
        w.writerow([
            time.strftime("%FT%T"),
            m.get("phase", "IDLE"),
            round(m.get("ava_cpu", 0.0), 1),
            round(av(CLUSTER_EFF), 1),
            round(av(CLUSTER_PERF), 1),
            round(c.get("cpu7", 0.0), 1),
            round(cl.get("eff", {}).get("ratio", 1.0), 3),
            round(cl.get("perf", {}).get("ratio", 1.0), 3),
            round(cl.get("prime", {}).get("ratio", 1.0), 3),
            round(m.get("gpu", 0.0), 1),
            round(m.get("cdsp_irq", 0.0), 1),
            cur.get("mem", {}).get("MemAvailable", ""),
            cur.get("mem", {}).get("SwapTotal", 0) - cur.get("mem", {}).get("SwapFree", 0),
            round(m.get("swapin", 0.0), 1),
            round(m.get("swapout", 0.0), 1),
            round(m.get("majflt", 0.0), 1),
            round(m.get("stall", 0.0), 2),
            round(m.get("cpu_max_c", 0.0), 1),
            round(max([v for k, v in cur.get("T", {}).items() if k.startswith("nsp")] + [0.0]), 1),
            cur.get("proc", {}).get("VmRSS", ""),
            m.get("roofline", {}).get("dominant", "balanced"),
            " | ".join(finds),
        ])


def main(scr: Any) -> None:
    curses.curs_set(0)
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_CYAN, -1)
    curses.init_pair(2, curses.COLOR_YELLOW, -1)
    scr.timeout(max(100, int(INTERVAL * 1000)))
    prev: dict[str, Any] | None = None
    tracker = PhaseTracker(hold_samples=2)
    while True:
        cur = sample()
        L, m, finds = render(cur, prev, phase_tracker=tracker)
        if LOG and prev and cur.get("online", True):
            log_row(cur, m, finds, LOG)
        scr.erase()
        h, w = scr.getmaxyx()
        for i, (s_line, a) in enumerate(L[: max(0, h - 1)]):
            attr = curses.color_pair(1) | curses.A_BOLD if a == 1 else curses.color_pair(2) if a == 2 else 0
            try:
                scr.addnstr(i, 0, s_line, max(1, w - 1), attr)
            except curses.error:
                pass
        scr.refresh()
        if cur.get("online", True):
            prev = cur
        ch = scr.getch()
        if ch in (ord("q"), ord("Q"), 27):
            break


if __name__ == "__main__":
    if ONCE:
        a = sample()
        time.sleep(2)
        b = sample()
        L_out, m_out, finds_out = render(b, a)
        print("\n".join(s_line for s_line, _ in L_out))
        if LOG and b.get("online", True):
            log_row(b, m_out, finds_out, LOG)
    else:
        curses.wrapper(main)