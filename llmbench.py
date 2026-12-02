#!/usr/bin/env python3
"""llmbench: headless fixed-duration benchmark recorder for an on-device LLM (Ava, llama.rn).

  llmbench.py run --out DIR --label LABEL [--serial SERIAL] [--pkg com.example.app]
                  [--duration 300] [--interval 1] [--warmup 0] [--start-cmd "adb shell am start ..."]
                  [--clear-logcat | --no-clear-logcat]
  llmbench.py compare DIR [DIR ...] [--md OUT.md] [--json OUT.json]
  llmbench.py selftest

Examples:
  ANDROID_SERIAL=abc123 llmbench.py run --out ./runs --label test1
  llmbench.py run --out ./runs --label test1 --serial abc123 --pkg com.example.app

`run` samples system resources with llmtop.py's sampler/analyser (no curses; llmtop.sample() and
llmtop.analyse() are imported and reused, only llmtop.REMOTE is swapped for a fork-free script with the
same output format, see FAST_REMOTE_TMPL / --stock-sampler), records the app's
ReactNativeJS logcat, and afterwards parses the `[llmBench]` / `[llmEngine]` lines the app's diag
benchmark emits. Files written to DIR:
  manifest.json  label/serial/pkg/timing/preflight values (battery, model, pid, start temps, clock skew)
  monitor.csv    one row per sample (see CSV_COLUMNS)
  logcat.txt     raw `adb logcat -v epoch ReactNativeJS:I '*:S'`
  summary.json / summary.md   parsed iterations + monitor stats + health line
  start_cmd.log  stdout/stderr of --start-cmd (only if given)

Do NOT run alongside llmtop / llmdash / llmtui / hwmon.sh: kgsl gpubusy may be reset-on-read, so
concurrent readers steal each other's counters (gpu_pct comes out wrong) and contend for adb.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

VERSION = "1.0"
TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SERIAL = ""
DEFAULT_PKG = "com.example.app"

CSV_COLUMNS = [
    "run_label", "epoch", "dt", "ts", "warmup", "phase", "pid",
    "ava_cpu_pct", "cpu_eff_avg", "cpu_perf_avg", "cpu_prime",
    "eff_clk_ratio", "perf_clk_ratio", "prime_clk_ratio",
    "gpu_pct", "cdsp_irq_s",
    "ram_avail_mb", "swap_used_mb", "swapin_s", "swapout_s", "majflt_s", "stall_s",
    "cpu_max_c", "nsp_max_c", "gpu_temp_c", "batt_temp_c", "ddr_temp_c",
    "rss_mb", "throttled_cores", "roofline_dom", "verdict", "adb_ms",
]
OUT_FILES = ("monitor.csv", "logcat.txt", "manifest.json", "summary.json", "summary.md")

# thresholds (kept in one place; mirror llmtop's PAGING phase / verdict thresholds)
THROTTLE_SAMPLE_PCT = 20.0     # > this % throttled samples  -> throttling flag
DECAY_BAD_PCT = -15.0          # decode tok/s last-third vs first-third worse than this -> throttling
LOW_RAM_MB = 700.0             # min MemAvailable below this -> memory pressure
PAGING_SAMPLE_PCT = 5.0        # >= this % of samples paging -> memory pressure
PAGING_RATE = 1500.0           # swapin+swapout pages/s
PAGING_MAJFLT = 200.0
PAGING_STALL = 3.0


class RunError(Exception):
    """Clear, user-facing failure (printed without traceback)."""


# --------------------------------------------------------------------------- generic helpers

def is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def finite(v: Any) -> bool:
    return is_num(v) and math.isfinite(v)


def pctile(vals: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy default), q in 0..100."""
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def mean(vals: list[float]) -> float | None:
    return statistics.fmean(vals) if vals else None


def fmt(v: Any, nd: int = 1, suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, str):
        return v + suffix
    return f"{v:.{nd}f}{suffix}"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    cells = [[str(c) for c in r] for r in rows]
    widths = [max([len(h)] + [len(r[i]) for r in cells]) for i, h in enumerate(headers)]

    def line(vals: list[str]) -> str:
        return "| " + " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals)) + " |"

    out = [line(headers), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    out += [line(r) for r in cells]
    return "\n".join(out)


def load_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def write_json(path: str, obj: Any) -> None:
    write_text(path, json.dumps(obj, indent=2, default=str) + "\n")


def iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- adb helpers

def adb_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("ANDROID_ADB_SERVER_PORT", None)
    return env


def adb(serial: str, args: list[str], timeout: float = 10.0) -> tuple[int, str, str]:
    cmd = ["adb"]
    if serial:
        cmd += ["-s", serial]
    cmd += args
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           errors="replace", timeout=timeout, env=adb_env())
    except subprocess.TimeoutExpired:
        return 124, "", "adb timeout"
    except OSError as exc:
        return 127, "", f"adb binary error: {exc}"
    return r.returncode, r.stdout or "", r.stderr or ""


BATT_STATUS = {1: "unknown", 2: "charging", 3: "discharging", 4: "not charging", 5: "full"}


def parse_battery(text: str) -> dict[str, Any]:
    d: dict[str, str] = {}
    for line in text.splitlines():
        k, sep, v = line.strip().partition(":")
        if sep:
            d[k.strip().lower()] = v.strip()

    def i(key: str) -> int | None:
        try:
            return int(d[key])
        except (KeyError, ValueError):
            return None

    temp, status = i("temperature"), i("status")
    return {
        "level": i("level"),
        "status": status,
        "status_text": BATT_STATUS.get(status) if status is not None else None,
        "temperature_c": temp / 10.0 if temp is not None else None,
        "ac_powered": d.get("ac powered"),
        "usb_powered": d.get("usb powered"),
        "wireless_powered": d.get("wireless powered"),
        "voltage_mv": i("voltage"),
    }


def measure_clock_skew(serial: str) -> float | None:
    """device_clock - host_clock in seconds (logcat -v epoch uses device time)."""
    for fmt_arg in ("+%s.%N", "+%s"):
        t0 = time.time()
        rc, out, _ = adb(serial, ["shell", "date", fmt_arg], 5.0)
        t1 = time.time()
        out = out.strip()
        if rc == 0 and re.fullmatch(r"\d{9,}(\.\d+)?", out):
            return round(float(out) - (t0 + t1) / 2.0, 3)
    return None


def zone_temps(T: dict[str, float]) -> dict[str, float | None]:
    def mx(prefix: str) -> float | None:
        v = [x for k, x in T.items() if k.startswith(prefix)]
        return max(v) if v else None

    return {
        "cpu_max_c": mx("cpu-"),
        "nsp_max_c": mx("nsp"),
        "gpu_temp_c": mx("gpuss"),
        "batt_temp_c": T.get("battery"),
        "ddr_temp_c": T.get("ddr"),
    }


# --------------------------------------------------------------------------- llmtop reuse

# Drop-in replacement for llmtop.REMOTE with byte-identical output format (PID/cpu/G/F/T/Mem/V/I/S/K lines)
# so llmtop.sample()'s parser is reused unchanged. The stock script forks `cat` once per CPU file, thermal
# zone (66) and app thread (~110): ~4.4 s per sample on some devices AND it loads the little cores it measures.
# This version uses the shell builtin `read` (no forks) and one `cat` for all thread stats: ~0.2 s.
FAST_REMOTE_TMPL = r'''
P=$(pidof @PKG@ 2>/dev/null | awk '{print $1}')
echo "PID ${P:-none}"
head -9 /proc/stat 2>/dev/null | grep '^cpu'
echo "G $(cat /sys/class/kgsl/kgsl-3d0/gpubusy 2>/dev/null)"
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  [ -d "$c" ] || continue
  b=${c##*/}
  cur=; mx=
  { read -r cur < "$c/cpufreq/scaling_cur_freq"; } 2>/dev/null
  { read -r mx < "$c/cpufreq/cpuinfo_max_freq"; } 2>/dev/null
  [ -n "$cur" ] && [ -n "$mx" ] && echo "F $b $cur $mx"
done
for z in /sys/class/thermal/thermal_zone*; do
  t=
  { read -r t < "$z/type"; } 2>/dev/null
  case "$t" in
    nsp*|gpuss*|cpu-*|battery|ddr)
      raw=
      { read -r raw < "$z/temp"; } 2>/dev/null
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
  cat /proc/$P/task/*/stat 2>/dev/null | sed 's/^/K /'
fi
'''


def fast_remote(pkg: str) -> str:
    return FAST_REMOTE_TMPL.replace("@PKG@", pkg.replace("'", ""))


def sample_ok(s: dict[str, Any]) -> bool:
    """A usable sample has every section llmtop.analyse() needs (threads only if the app is running)."""
    return bool(s.get("online", True) and s.get("stat") and s.get("F") and s.get("T") and s.get("mem")
                and s.get("vm") and (not s.get("pid") or s.get("thr")))


def load_llmtop(serial: str, pkg: str, interval: float) -> Any:
    """llmtop parses sys.argv at import time, so fake argv for the import and restore it after."""
    if TOOL_DIR not in sys.path:
        sys.path.insert(0, TOOL_DIR)
    saved = sys.argv
    sys.argv = ["llmtop", serial, "--pkg", pkg, "--interval", str(interval)]
    try:
        import llmtop  # noqa: WPS433
    finally:
        sys.argv = saved
    if llmtop.S != serial or llmtop.PKG != pkg:
        raise RunError(f"llmtop was already imported with serial={llmtop.S} pkg={llmtop.PKG}; "
                       f"cannot rebind to {serial}/{pkg}")
    return llmtop


def r1(v: Any, nd: int = 1) -> Any:
    return round(v, nd) if is_num(v) and math.isfinite(v) else ""


def build_row(lt: Any, label: str, cur: dict[str, Any], prev: dict[str, Any], m: dict[str, Any],
              finds: list[str], warmup: int, adb_ms: float) -> dict[str, Any]:
    c = m.get("cpu", {})
    cl = m.get("clusters", {})
    mem = cur.get("mem", {})
    proc = cur.get("proc", {})
    zt = zone_temps(cur.get("T", {}))

    def avg(idxs: tuple[int, ...]) -> float:
        return sum(c.get(f"cpu{i}", 0.0) for i in idxs) / len(idxs)

    epoch = cur["t"]
    swap_total, swap_free = mem.get("SwapTotal"), mem.get("SwapFree")
    return {
        "run_label": label,
        "epoch": round(epoch, 3),
        "dt": round(max(epoch - prev["t"], 0.0), 3),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch)),
        "warmup": warmup,
        "phase": m.get("phase", "IDLE"),
        "pid": cur.get("pid") or "",
        "ava_cpu_pct": r1(m.get("ava_cpu", 0.0)),
        "cpu_eff_avg": r1(avg(lt.CLUSTER_EFF)),
        "cpu_perf_avg": r1(avg(lt.CLUSTER_PERF)),
        "cpu_prime": r1(c.get("cpu7", 0.0)),
        "eff_clk_ratio": r1(cl.get("eff", {}).get("ratio", 1.0), 3),
        "perf_clk_ratio": r1(cl.get("perf", {}).get("ratio", 1.0), 3),
        "prime_clk_ratio": r1(cl.get("prime", {}).get("ratio", 1.0), 3),
        "gpu_pct": r1(m.get("gpu", 0.0)),
        "cdsp_irq_s": r1(m.get("cdsp_irq", 0.0)),
        "ram_avail_mb": mem.get("MemAvailable", ""),
        "swap_used_mb": (swap_total - swap_free) if swap_total is not None and swap_free is not None else "",
        "swapin_s": r1(m.get("swapin", 0.0)),
        "swapout_s": r1(m.get("swapout", 0.0)),
        "majflt_s": r1(m.get("majflt", 0.0)),
        "stall_s": r1(m.get("stall", 0.0), 2),
        "cpu_max_c": r1(m.get("cpu_max_c", 0.0)) if m.get("cpu_max_c") else "",
        "nsp_max_c": r1(zt["nsp_max_c"]),
        "gpu_temp_c": r1(zt["gpu_temp_c"]),
        "batt_temp_c": r1(zt["batt_temp_c"]),
        "ddr_temp_c": r1(zt["ddr_temp_c"]),
        "rss_mb": proc.get("VmRSS", ""),
        "throttled_cores": len(m.get("throttled_cores", [])),
        "roofline_dom": m.get("roofline", {}).get("dominant", "balanced"),
        "verdict": " | ".join(finds),
        "adb_ms": int(round(adb_ms)),
    }


# --------------------------------------------------------------------------- logcat recorder

class LogcatRecorder:
    """adb logcat in its own session (Ctrl-C does not hit it), written line-buffered to a file."""

    CMD_TAIL = ["logcat", "-v", "epoch", "ReactNativeJS:I", "*:S"]

    def __init__(self, serial: str, path: str) -> None:
        self.serial, self.path = serial, path
        self.proc: subprocess.Popen[bytes] | None = None
        self.restarts = 0
        self.lines = 0
        self._stop = threading.Event()
        self._fh: Any = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._fh = open(self.path, "x", encoding="utf-8", buffering=1, newline="")
        self._thread = threading.Thread(target=self._run, name="logcat-rec", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.proc = subprocess.Popen(["adb", "-s", self.serial] + self.CMD_TAIL,
                                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                             env=adb_env(), start_new_session=True)
            except OSError:
                self._stop.wait(1.0)
                continue
            if self._stop.is_set():
                self.proc.terminate()
            assert self.proc.stdout is not None
            for raw in self.proc.stdout:
                self._fh.write(raw.decode("utf-8", "replace"))
                self._fh.flush()
                self.lines += 1
            self.proc.wait()
            if self._stop.is_set():
                break
            self.restarts += 1            # device blip: reconnect; summarizer dedupes replayed lines
            self._stop.wait(1.0)

    def stop(self) -> None:
        self._stop.set()
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=2)
        if self._thread:
            self._thread.join(timeout=3)
        if self._fh:
            self._fh.close()


# --------------------------------------------------------------------------- logcat parsing

EPOCH_RE = re.compile(r"^\s*(\d{9,}(?:\.\d+)?)\s")
MARK_RE = re.compile(r"\[(?P<tag>llmBench|llmEngine)\]\s*(?P<msg>.*)$")
KV_RE = re.compile(r"""([A-Za-z_][\w.\-]*)=("[^"]*"|'[^']*'|\S+)""")
INT_RE = re.compile(r"[+-]?\d+")
FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
SPECIAL_FLOATS = {"nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
REQUIRED_ITER_FIELDS = ("decodeTps", "prefillTps", "ttftMs", "totalMs")


def to_val(s: str) -> Any:
    if INT_RE.fullmatch(s):
        return int(s)
    if FLOAT_RE.fullmatch(s) or s.lower() in SPECIAL_FLOATS:
        return float(s)
    return s


def parse_kv(msg: str) -> tuple[str | None, dict[str, Any]]:
    """Generic, order-independent key=value parse. Returns (leading bare word or None, kv)."""
    kv: dict[str, Any] = {}
    for mt in KV_RE.finditer(msg):
        k, v = mt.group(1), mt.group(2).strip().strip(",;")
        if len(v) >= 2 and v[0] in "\"'" and v[-1] == v[0]:
            v = v[1:-1]
        else:
            v = v.strip("\"'")
        kv[k] = to_val(v)
    first = msg.split(None, 1)[0] if msg.strip() else ""
    return (first if first and "=" not in first else None), kv


def iter_problem(rec: dict[str, Any]) -> str | None:
    for k in REQUIRED_ITER_FIELDS:
        v = rec.get(k)
        if not finite(v) or v < 0:
            return f"{k}={v!r}"
    if rec["decodeTps"] <= 0:
        return f"decodeTps={rec['decodeTps']!r}"
    return None


def parse_logcat(path: str, skew: float = 0.0, drop_before: float | None = None,
                 warmup_until: float | None = None) -> dict[str, Any]:
    """epochs in results are host-aligned (device epoch - skew). drop_before/warmup_until are host epochs."""
    res: dict[str, Any] = {"iters": [], "malformed": [], "markers": [], "engine": [],
                           "lines": 0, "duplicates": 0, "stale": 0, "warmup_dropped": 0}
    if not os.path.exists(path):
        return res
    seen: set[tuple[Any, ...]] = set()
    engine_idx: dict[tuple[str, str], dict[str, Any]] = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh):
            res["lines"] += 1
            mm = MARK_RE.search(line)
            if not mm:
                continue
            em = EPOCH_RE.match(line)
            epoch = float(em.group(1)) - skew if em else None
            tag = mm.group("tag")
            msg = mm.group("msg").strip().rstrip("'\"").rstrip()
            if em:
                key = (em.group(1), tag, msg)
                if key in seen:
                    res["duplicates"] += 1
                    continue
                seen.add(key)
            if drop_before is not None and epoch is not None and epoch < drop_before:
                res["stale"] += 1
                continue
            event, kv = parse_kv(msg)
            if tag == "llmBench":
                if event is None and "iter" in kv:
                    event = "iter"
                if event == "iter":
                    rec = dict(kv)
                    rec["cfg"] = str(kv.get("cfg", "default"))
                    rec["_epoch"], rec["_idx"] = epoch, idx
                    prob = iter_problem(rec)
                    if prob:
                        res["malformed"].append({"iter": kv.get("iter"), "cfg": rec["cfg"] if "cfg" in kv else None,
                                                 "reason": prob, "epoch": epoch})
                    elif warmup_until is not None and epoch is not None and epoch < warmup_until:
                        res["warmup_dropped"] += 1
                    else:
                        res["iters"].append(rec)
                elif event in ("start", "end"):
                    res["markers"].append({"event": event, "epoch": epoch,
                                           "cfg": str(kv["cfg"]) if "cfg" in kv else None, "kv": kv})
            else:  # llmEngine
                ev = kv.get("event")
                kind = ("load_end" if ev == "load_end" else "tuned_profile" if ev == "tuned_profile"
                        else "backend" if "backend" in kv else None)
                if kind:
                    k2 = (kind, msg)
                    if k2 in engine_idx:
                        engine_idx[k2]["count"] += 1
                    else:
                        item = {"kind": kind, "epoch": epoch, "text": msg, "kv": kv, "count": 1}
                        engine_idx[k2] = item
                        res["engine"].append(item)
    return res


# --------------------------------------------------------------------------- iteration statistics

def dist(vals: list[float], full: bool = True) -> dict[str, float | None]:
    keys = ("p50", "p95", "min", "max", "mean") if full else ("p50", "p95")
    if not vals:
        return {k: None for k in keys}
    d: dict[str, float | None] = {"p50": pctile(vals, 50), "p95": pctile(vals, 95)}
    if full:
        d.update(min=min(vals), max=max(vals), mean=mean(vals))
    return d


def time_ordered(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if recs and all(r.get("_epoch") is not None for r in recs):
        return sorted(recs, key=lambda r: (r["_epoch"], r["_idx"]))
    return sorted(recs, key=lambda r: r["_idx"])


def decay_stats(recs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """decode tok/s: mean of first third vs last third of the iterations (time-ordered, by count)."""
    n = len(recs)
    if n < 3:
        return None
    ordered = time_ordered(recs)
    k = n // 3
    first = mean([r["decodeTps"] for r in ordered[:k]])
    last = mean([r["decodeTps"] for r in ordered[-k:]])
    pct = (last - first) / first * 100.0 if first and first > 0 else None
    return {"k": k, "first_third_mean": first, "last_third_mean": last, "pct_change": pct}


def iter_stats(recs: list[dict[str, Any]], with_decay: bool = True) -> dict[str, Any]:
    backends: list[str] = []
    for r in recs:
        b = r.get("backend")
        if b is not None and str(b) not in backends:
            backends.append(str(b))
    return {
        "n": len(recs),
        "backends": backends,
        "decode_tps": dist([r["decodeTps"] for r in recs]),
        "prefill_tps": dist([r["prefillTps"] for r in recs], full=False),
        "ttft_ms": dist([r["ttftMs"] for r in recs], full=False),
        "total_ms": dist([r["totalMs"] for r in recs], full=False),
        "decay": decay_stats(recs) if with_decay else None,
    }


# --------------------------------------------------------------------------- monitor statistics

def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _col(rows: list[dict[str, str]], key: str) -> list[float]:
    out = []
    for r in rows:
        x = _f(r.get(key))
        if x is not None:
            out.append(x)
    return out


def summarize_monitor(path: str, man: dict[str, Any]) -> dict[str, Any]:
    empty = {"samples": 0, "warmup_samples": 0, "gaps": man.get("gaps"), "duration_s": 0.0}
    if not os.path.exists(path):
        return empty
    with open(path, encoding="utf-8", newline="") as fh:
        all_rows = list(csv.DictReader(fh))
    rows = [r for r in all_rows if (r.get("warmup") or "0").strip() != "1"]
    if not rows:
        empty["warmup_samples"] = len(all_rows)
        return empty
    n = len(rows)
    interval = _f(man.get("interval_s"))
    dts = _col(rows, "dt")
    if man.get("gaps") is not None:
        gaps = man["gaps"]
    else:
        ref = interval if interval else (statistics.median(dts) if dts else 1.0)
        gaps = sum(1 for d in dts if d > 2.5 * ref)
    phases: dict[str, int] = {}
    for r in rows:
        ph = r.get("phase") or "?"
        phases[ph] = phases.get(ph, 0) + 1
    phase_pct = {k: round(100.0 * v / n, 1) for k, v in sorted(phases.items(), key=lambda kv: -kv[1])}

    def pct_of(pred: Any) -> float:
        return round(100.0 * sum(1 for r in rows if pred(r)) / n, 1)

    thermal_pct = pct_of(lambda r: "THERMAL" in (r.get("verdict") or ""))
    throttled_pct = pct_of(lambda r: r.get("phase") == "THROTTLED" or "THERMAL" in (r.get("verdict") or ""))

    def is_paging(r: dict[str, str]) -> bool:
        return ((_f(r.get("swapin_s")) or 0) + (_f(r.get("swapout_s")) or 0) > PAGING_RATE
                or (_f(r.get("majflt_s")) or 0) > PAGING_MAJFLT or (_f(r.get("stall_s")) or 0) > PAGING_STALL)

    paging_pct = pct_of(is_paging)

    def vmax(key: str) -> float | None:
        v = _col(rows, key)
        return max(v) if v else None

    def vmin(key: str) -> float | None:
        v = _col(rows, key)
        return min(v) if v else None

    # temperatures: 0/blank means "no sensor"; start temp comes from the first row incl. warmup rows
    cpu_all = [x for x in _col(all_rows, "cpu_max_c") if x > 0]
    cpu_run = [x for x in _col(rows, "cpu_max_c") if x > 0]
    batt = [x for x in _col(rows, "batt_temp_c") if x > 0]
    pids = [r.get("pid") for r in rows if r.get("pid")]
    pid_changes = sum(1 for a, b in zip(pids, pids[1:]) if a != b)
    eps = _col(rows, "epoch")
    ava, gpu = _col(rows, "ava_cpu_pct"), _col(rows, "gpu_pct")
    return {
        "samples": n,
        "warmup_samples": len(all_rows) - n,
        "gaps": gaps,
        "duration_s": round(max(eps) - min(eps), 1) if eps else 0.0,
        "phase_pct": phase_pct,
        "thermal_verdict_pct": thermal_pct,
        "throttled_pct": throttled_pct,
        "paging_pct": paging_pct,
        "ava_cpu_pct": {"mean": mean(ava), "p95": pctile(ava, 95)},
        "gpu_pct": {"mean": mean(gpu), "p95": pctile(gpu, 95)},
        "cpu_max_c": {"start": cpu_all[0] if cpu_all else None, "end": cpu_run[-1] if cpu_run else None,
                      "max": max(cpu_run) if cpu_run else None},
        "nsp_max_c": {"max": vmax("nsp_max_c")},
        "gpu_temp_c": {"max": vmax("gpu_temp_c")},
        "batt_temp_c": {"start": batt[0] if batt else None, "end": batt[-1] if batt else None,
                        "max": max(batt) if batt else None},
        "ram_avail_mb": {"min": vmin("ram_avail_mb")},
        "rss_mb": {"peak": vmax("rss_mb")},
        "swap_used_mb": {"peak": vmax("swap_used_mb")},
        "majflt_s": {"max": vmax("majflt_s")},
        "pid_changes": pid_changes,
    }


# --------------------------------------------------------------------------- health + summary

FLAG_TITLES = {
    "throttling": "THROTTLING",
    "memory_pressure": "MEMORY PRESSURE",
    "no_iterations": "NO ITERATIONS PARSED",
    "no_monitor_samples": "NO MONITOR SAMPLES",
    "app_restart": "APP RESTARTED",
}
FLAG_SHORT = {"throttling": "throttle", "memory_pressure": "mem", "no_iterations": "no-iters",
              "no_monitor_samples": "no-mon", "app_restart": "restart"}


def build_health(n_ok: int, per_cfg: dict[str, dict[str, Any]], mon: dict[str, Any]) -> dict[str, Any]:
    flags: dict[str, list[str]] = {}

    def add(flag: str, why: str) -> None:
        flags.setdefault(flag, []).append(why)

    have_mon = mon.get("samples", 0) > 0
    if have_mon and mon["throttled_pct"] > THROTTLE_SAMPLE_PCT:
        add("throttling", f"{mon['throttled_pct']:.0f}% of samples throttled")
    for cfg, st in per_cfg.items():
        dc = st.get("decay")
        if dc and dc.get("pct_change") is not None and dc["pct_change"] < DECAY_BAD_PCT:
            add("throttling", f"decode decay {dc['pct_change']:.1f}% (cfg {cfg})")
    if have_mon:
        mr = mon["ram_avail_mb"]["min"]
        if mr is not None and mr < LOW_RAM_MB:
            add("memory_pressure", f"min MemAvailable {mr:.0f} MB")
        if mon["paging_pct"] >= PAGING_SAMPLE_PCT:
            add("memory_pressure", f"paging in {mon['paging_pct']:.0f}% of samples")
        if mon.get("pid_changes", 0) > 0:
            add("app_restart", f"app pid changed {mon['pid_changes']}x during run")
    else:
        add("no_monitor_samples", "monitor.csv missing or empty")
    if n_ok == 0:
        add("no_iterations", "no valid [llmBench] iter lines in logcat.txt")
    if not flags:
        text = "OK"
    else:
        text = "; ".join(f"{FLAG_TITLES[f]} ({', '.join(w)})" for f, w in flags.items())
    return {"ok": not flags, "flags": list(flags), "details": flags, "text": text}


def build_summary(d: str) -> dict[str, Any]:
    d = os.path.abspath(d)
    man = load_json(os.path.join(d, "manifest.json")) or {}
    pre = man.get("preflight") or {}
    skew = pre.get("clock_skew_s") or 0.0
    loop_start = man.get("loop_start_epoch")
    warm = float(man.get("warmup_s") or 0)
    drop_before = (man["start_epoch"] - 1.0) if man.get("clear_logcat") is False and man.get("start_epoch") else None
    warm_until = loop_start + warm if loop_start and warm > 0 else None
    lc = parse_logcat(os.path.join(d, "logcat.txt"), skew, drop_before, warm_until)

    cfgs: dict[str, list[dict[str, Any]]] = {}
    for r in lc["iters"]:
        cfgs.setdefault(r["cfg"], []).append(r)
    per_cfg = {c: iter_stats(rs) for c, rs in cfgs.items()}
    for c, st in per_cfg.items():
        starts = [mk for mk in lc["markers"] if mk["event"] == "start" and mk["cfg"] == c]
        ends = [mk for mk in lc["markers"] if mk["event"] == "end" and mk["cfg"] == c]
        st["start_duration_ms"] = starts[0]["kv"].get("durationMs") if starts else None
        st["end_iters"] = ends[-1]["kv"].get("iters") if ends else None
        st["malformed"] = sum(1 for mf in lc["malformed"] if mf["cfg"] == c)
    overall = iter_stats(lc["iters"], with_decay=len(per_cfg) <= 1)
    mon = summarize_monitor(os.path.join(d, "monitor.csv"), man)
    health = build_health(len(lc["iters"]), per_cfg, mon)
    engine_summary = {
        "backends": sorted({str(e["kv"]["backend"]) for e in lc["engine"] if "backend" in e["kv"]}),
        "load_ms": [e["kv"]["loadMs"] for e in lc["engine"] if e["kind"] == "load_end" and "loadMs" in e["kv"]],
    }
    return {
        "label": man.get("label") or os.path.basename(d.rstrip(os.sep)),
        "dir": d,
        "generated": iso(time.time()),
        "manifest": man,
        "iterations": {"ok": len(lc["iters"]), "malformed": len(lc["malformed"]),
                       "duplicates_dropped": lc["duplicates"], "stale_dropped": lc["stale"],
                       "warmup_dropped": lc["warmup_dropped"], "logcat_lines": lc["lines"],
                       "malformed_detail": lc["malformed"][:20]},
        "overall": overall,
        "per_cfg": per_cfg,
        "markers": [{k: v for k, v in mk.items()} for mk in lc["markers"]],
        "engine": lc["engine"][:30],
        "engine_summary": engine_summary,
        "monitor": mon,
        "health": health,
    }


def render_summary_md(s: dict[str, Any]) -> str:
    man, pre = s["manifest"], s["manifest"].get("preflight") or {}
    batt = pre.get("battery") or {}
    it, mon = s["iterations"], s["monitor"]
    L: list[str] = [f"# llmbench: {s['label']}", ""]
    L.append(f"**Health: {s['health']['text']}**")
    L.append("")
    dev = f"{pre.get('model') or '?'} ({man.get('serial', '?')})"
    if pre.get("android_release"):
        dev += f", Android {pre['android_release']}"
    L.append(f"- Device: {dev}; pkg {man.get('pkg', '?')}")
    L.append(f"- Run: start {man.get('start_iso', '?')}, duration {man.get('duration_s', '?')}s, interval "
             f"{man.get('interval_s', '?')}s, warmup {man.get('warmup_s', 0)}s, ended by {man.get('ended_by', '?')}")
    if batt:
        L.append(f"- Battery at start: {fmt(batt.get('level'), 0)}% {batt.get('status_text') or '?'}, "
                 f"{fmt(batt.get('temperature_c'), 1)} C; app pid at start: {pre.get('app_pid') or 'none'}")
    if man.get("start_cmd"):
        L.append(f"- Start command: `{man['start_cmd']}` (rc {man.get('start_cmd_rc')})")
    L += ["", "## Iterations", ""]
    extra = []
    if it["duplicates_dropped"]:
        extra.append(f"{it['duplicates_dropped']} duplicate lines dropped")
    if it["stale_dropped"]:
        extra.append(f"{it['stale_dropped']} pre-run lines ignored")
    if it["warmup_dropped"]:
        extra.append(f"{it['warmup_dropped']} warmup iterations excluded")
    L.append(f"ok: {it['ok']}, malformed: {it['malformed']}" + (f" ({'; '.join(extra)})" if extra else ""))
    if it["malformed_detail"]:
        L.append("malformed: " + ", ".join(f"iter={m.get('iter')} {m['reason']}" for m in it["malformed_detail"][:5]))
    if s["per_cfg"]:
        hdr = ["cfg", "backend", "n", "dec p50", "dec p95", "dec min", "dec max", "dec mean", "pre p50", "pre p95",
               "ttft p50", "ttft p95", "total p50", "decay %"]
        rows = []

        def srow(name: str, st: dict[str, Any]) -> list[Any]:
            dd, pp, tt = st["decode_tps"], st["prefill_tps"], st["ttft_ms"]
            dc = (st.get("decay") or {}).get("pct_change")
            return [name, ",".join(st["backends"]) or "-", st["n"], fmt(dd["p50"]), fmt(dd["p95"]), fmt(dd["min"]),
                    fmt(dd["max"]), fmt(dd["mean"]), fmt(pp["p50"]), fmt(pp["p95"]), fmt(tt["p50"], 0),
                    fmt(tt["p95"], 0), fmt(st["total_ms"]["p50"], 0), fmt(dc, 1)]

        for c, st in s["per_cfg"].items():
            rows.append(srow(c, st))
        if len(s["per_cfg"]) > 1:
            rows.append(srow("ALL", s["overall"]))
        L += ["", "tok/s columns: dec = decode, pre = prefill; ttft/total in ms", "", md_table(hdr, rows), ""]
        for c, st in s["per_cfg"].items():
            dc = st.get("decay")
            if dc and dc["pct_change"] is not None:
                L.append(f"- Thermal decay [{c}]: decode first third {dc['first_third_mean']:.2f} tok/s -> last third "
                         f"{dc['last_third_mean']:.2f} tok/s ({dc['pct_change']:+.1f}%, {dc['k']} iters each)")
            else:
                L.append(f"- Thermal decay [{c}]: n/a (needs >= 3 iterations)")
            ei = st.get("end_iters")
            if is_num(ei) and ei != st["n"] + st.get("malformed", 0):
                L.append(f"- Note [{c}]: end marker says iters={ei}, parsed {st['n']} ok + {st.get('malformed', 0)} malformed")
    else:
        L.append("")
        L.append("No iterations parsed.")
    L += ["", "## Monitor", ""]
    if mon.get("samples", 0) == 0:
        L.append("No monitor samples.")
    else:
        L.append(f"- Samples: {mon['samples']} over {fmt(mon['duration_s'], 0)}s, gaps (offline/slow): {mon['gaps']}"
                 + (f", warmup samples excluded: {mon['warmup_samples']}" if mon["warmup_samples"] else ""))
        L.append("- Phase: " + ", ".join(f"{k} {v:.0f}%" for k, v in mon["phase_pct"].items()))
        L.append(f"- THERMAL verdicts: {mon['thermal_verdict_pct']:.1f}% of samples; throttled samples: "
                 f"{mon['throttled_pct']:.1f}%; paging samples: {mon['paging_pct']:.1f}%")
        L.append(f"- ava_cpu_pct: mean {fmt(mon['ava_cpu_pct']['mean'])} / p95 {fmt(mon['ava_cpu_pct']['p95'])}; "
                 f"gpu_pct: mean {fmt(mon['gpu_pct']['mean'])} / p95 {fmt(mon['gpu_pct']['p95'])}")
        cm = mon["cpu_max_c"]
        L.append(f"- cpu_max_c: start {fmt(cm['start'])} / end {fmt(cm['end'])} / max {fmt(cm['max'])}; "
                 f"nsp max {fmt(mon['nsp_max_c']['max'])}; gpu max {fmt(mon['gpu_temp_c']['max'])}; "
                 f"battery start/end/max {fmt(mon['batt_temp_c']['start'])}/{fmt(mon['batt_temp_c']['end'])}/"
                 f"{fmt(mon['batt_temp_c']['max'])}")
        L.append(f"- Memory: min ram_avail {fmt(mon['ram_avail_mb']['min'], 0)} MB, peak rss {fmt(mon['rss_mb']['peak'], 0)} MB, "
                 f"peak swap used {fmt(mon['swap_used_mb']['peak'], 0)} MB, max majflt {fmt(mon['majflt_s']['max'])}/s")
        if mon.get("pid_changes"):
            L.append(f"- App pid changed {mon['pid_changes']}x during the run (restart / lmkd kill?)")
    L += ["", "## Engine context", ""]
    if s["engine"]:
        for e in s["engine"][:20]:
            L.append(f"- [{e['kind']}] {e['text'][:220]}" + (f" (x{e['count']})" if e["count"] > 1 else ""))
    else:
        L.append("No [llmEngine] lines captured.")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- compare

def compare_rows(s: dict[str, Any]) -> list[dict[str, Any]]:
    mon = s["monitor"]
    flags = ",".join(FLAG_SHORT[f] for f in s["health"]["flags"]) or "-"
    base = {
        "label": s["label"], "dir": s["dir"], "flags": flags,
        "max_cpu_c": (mon.get("cpu_max_c") or {}).get("max"),
        "min_ram_mb": (mon.get("ram_avail_mb") or {}).get("min"),
    }
    out = []
    for cfg, st in s["per_cfg"].items():
        out.append({**base, "cfg": cfg, "iters": st["n"], "decode_p50": st["decode_tps"]["p50"],
                    "decode_p95": st["decode_tps"]["p95"], "prefill_p50": st["prefill_tps"]["p50"],
                    "ttft_p50": st["ttft_ms"]["p50"], "decay_pct": (st.get("decay") or {}).get("pct_change")})
    if not out:
        out.append({**base, "cfg": "-", "iters": 0, "decode_p50": None, "decode_p95": None,
                    "prefill_p50": None, "ttft_p50": None, "decay_pct": None})
    return out


def sort_compare(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: (r["decode_p50"] is None, -(r["decode_p50"] or 0.0)))


def render_compare_md(rows: list[dict[str, Any]]) -> str:
    hdr = ["#", "label", "cfg", "iters", "decode p50", "decode p95", "prefill p50", "ttft p50 ms", "decay %",
           "max cpu C", "min RAM MB", "flags"]
    body = [[i + 1, r["label"], r["cfg"], r["iters"], fmt(r["decode_p50"]), fmt(r["decode_p95"]),
             fmt(r["prefill_p50"]), fmt(r["ttft_p50"], 0), fmt(r["decay_pct"]), fmt(r["max_cpu_c"]),
             fmt(r["min_ram_mb"], 0), r["flags"]] for i, r in enumerate(rows)]
    return ("# llmbench compare (sorted by decode tok/s p50, desc)\n\n" + md_table(hdr, body)
            + "\n\ntok/s columns: decode/prefill; flags: throttle, mem, no-iters, no-mon, restart\n")


def load_or_build_summary(d: str) -> dict[str, Any]:
    if os.path.exists(os.path.join(d, "logcat.txt")) or os.path.exists(os.path.join(d, "monitor.csv")):
        return build_summary(d)
    s = load_json(os.path.join(d, "summary.json"))
    if isinstance(s, dict) and "per_cfg" in s:
        s.setdefault("dir", os.path.abspath(d))
        return s
    raise RunError(f"{d}: no logcat.txt / monitor.csv / summary.json found")


def cmd_compare(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    for d in args.dirs:
        rows.extend(compare_rows(load_or_build_summary(d)))
    rows = sort_compare(rows)
    md = render_compare_md(rows)
    print(md)
    json_path = args.json or os.path.join(os.path.dirname(os.path.abspath(args.md)) if args.md else os.getcwd(),
                                          "compare.json")
    if args.md:
        write_text(args.md, md)
        print(f"wrote {args.md}", file=sys.stderr)
    write_json(json_path, {"generated": iso(time.time()), "sort": "decode_p50 desc", "runs": rows})
    print(f"wrote {json_path}", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------- run

def check_out_dir(out: str) -> None:
    if os.path.exists(out) and not os.path.isdir(out):
        raise RunError(f"--out {out} exists and is not a directory")
    for name in OUT_FILES:
        if os.path.exists(os.path.join(out, name)):
            raise RunError(f"{out} already contains {name}; refusing to overwrite/append. "
                           f"Use a fresh --out directory.")


def finalize(out: str, manifest: dict[str, Any]) -> None:
    write_json(os.path.join(out, "manifest.json"), manifest)
    summary = build_summary(out)
    write_json(os.path.join(out, "summary.json"), summary)
    md = render_summary_md(summary)
    write_text(os.path.join(out, "summary.md"), md)
    print(md)


def cmd_run(args: argparse.Namespace) -> int:
    os.environ.pop("ANDROID_ADB_SERVER_PORT", None)
    serial, pkg, label = args.serial, args.pkg, args.label
    if args.duration <= 0:
        raise RunError("--duration must be > 0")
    if args.interval < 0.25:
        raise RunError("--interval must be >= 0.25 (llmtop clamps to this)")
    if args.warmup < 0 or args.warmup >= args.duration:
        raise RunError("--warmup must be >= 0 and < --duration")
    out = os.path.abspath(args.out)
    check_out_dir(out)

    # ---- pre-flight
    rc, st, er = adb(serial, ["get-state"], 6.0)
    if rc != 0 or st.strip() != "device":
        raise RunError(f"adb -s {serial} get-state -> {st.strip() or er.strip() or 'no output'!r} (expected 'device')")
    pre: dict[str, Any] = {"device_state": "device"}
    pre["model"] = adb(serial, ["shell", "getprop", "ro.product.model"], 6.0)[1].strip() or None
    pre["android_release"] = adb(serial, ["shell", "getprop", "ro.build.version.release"], 6.0)[1].strip() or None
    rc, bo, _ = adb(serial, ["shell", "dumpsys", "battery"], 8.0)
    pre["battery"] = parse_battery(bo) if rc == 0 else {}
    rc, po, _ = adb(serial, ["shell", "pidof", pkg], 6.0)
    pids = po.split() if rc == 0 else []
    pre["app_pid"] = pids[0] if pids else None
    pre["clock_skew_s"] = measure_clock_skew(serial)
    lt = load_llmtop(serial, pkg, args.interval)
    stock_remote = lt.REMOTE
    sampler = "stock"
    if not args.stock_sampler:
        lt.REMOTE = fast_remote(pkg)          # llmtop.sample() looks REMOTE up at call time
        sampler = "fast"
    t_s = time.time()
    s0 = lt.sample()
    if sampler == "fast" and not sample_ok(s0):
        print("llmbench: warning: fast sampler script returned an incomplete sample "
              f"({s0.get('error') or 'missing sections'}); falling back to llmtop's stock script", file=sys.stderr)
        lt.REMOTE, sampler = stock_remote, "stock"
        t_s = time.time()
        s0 = lt.sample()
    pre["sampler"] = sampler
    pre["preflight_sample_ms"] = int((time.time() - t_s) * 1000)
    pre["start_temps"] = zone_temps(s0.get("T", {})) if s0.get("online", True) else {}
    if not s0.get("online", True):
        print(f"llmbench: warning: preflight sample offline ({s0.get('error')})", file=sys.stderr)
    elif pre["preflight_sample_ms"] > 0.8 * args.interval * 1000:
        print(f"llmbench: warning: one sample takes {pre['preflight_sample_ms']} ms (> 80% of --interval "
              f"{args.interval:g}s); rows will be spaced by the sample time", file=sys.stderr)

    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    manifest: dict[str, Any] = {
        "tool": "llmbench", "version": VERSION, "label": label, "serial": serial, "pkg": pkg,
        "start_epoch": t_start, "start_iso": iso(t_start), "duration_s": args.duration,
        "interval_s": args.interval, "warmup_s": args.warmup, "start_cmd": args.start_cmd,
        "clear_logcat": args.clear_logcat, "preflight": pre,
    }
    write_json(os.path.join(out, "manifest.json"), manifest)

    # ---- logcat
    if args.clear_logcat:
        rc, _, er = adb(serial, ["logcat", "-c"], 8.0)
        if rc != 0:
            print(f"llmbench: warning: logcat -c failed: {er.strip()}", file=sys.stderr)
    rec = LogcatRecorder(serial, os.path.join(out, "logcat.txt"))
    rec.start()

    # ---- start command (non-blocking; its output goes to start_cmd.log)
    start_proc: subprocess.Popen[bytes] | None = None
    start_log = None
    if args.start_cmd:
        env = adb_env()
        env["ANDROID_SERIAL"] = serial
        start_log = open(os.path.join(out, "start_cmd.log"), "wb")
        start_proc = subprocess.Popen(args.start_cmd, shell=True, env=env, stdout=start_log,
                                      stderr=subprocess.STDOUT, start_new_session=True)

    stats: dict[str, Any] = {"samples": 0, "gaps": 0, "errors": {}, "analyse_errors": 0}
    ended_by = "duration"
    def _on_sigterm(_sig: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    csv_fh = open(os.path.join(out, "monitor.csv"), "x", newline="", encoding="utf-8")
    t0 = time.time()
    manifest["loop_start_epoch"] = t0
    write_json(os.path.join(out, "manifest.json"), manifest)
    print(f"llmbench: '{label}' sampling {serial} ({pkg}) for {args.duration:g}s every {args.interval:g}s -> {out}",
          file=sys.stderr, flush=True)
    try:
        writer = csv.DictWriter(csv_fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        csv_fh.flush()
        sample_loop(lt, label, writer, csv_fh, t0, args, stats)
        time.sleep(1.0)  # let trailing log lines (end marker) arrive
    except KeyboardInterrupt:
        ended_by = "interrupted"
        print("\nllmbench: interrupted, finalizing...", file=sys.stderr, flush=True)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        csv_fh.close()
        try:
            rec.stop()
        except KeyboardInterrupt:
            pass
        if start_proc is not None:
            rc_start = start_proc.poll()
            if rc_start is None:
                manifest["start_cmd_note"] = "still running at end of run; terminated"
                start_proc.terminate()
            manifest["start_cmd_rc"] = rc_start
        if start_log:
            start_log.close()
        manifest.update({"end_epoch": time.time(), "ended_by": ended_by, "samples": stats["samples"],
                         "gaps": stats["gaps"], "offline_errors": stats["errors"],
                         "analyse_errors": stats["analyse_errors"], "logcat_lines": rec.lines,
                         "logcat_restarts": rec.restarts})
    finalize(out, manifest)
    return 0


def sample_loop(lt: Any, label: str, writer: csv.DictWriter, fh: Any, t0: float, args: argparse.Namespace,
                stats: dict[str, Any]) -> None:
    tracker = lt.PhaseTracker(2)
    prev: dict[str, Any] | None = None
    t_end = t0 + args.duration
    interval = args.interval
    tick = 0
    next_report = t0 + 10.0
    while time.time() < t_end:
        a0 = time.time()
        cur = lt.sample()
        adb_ms = (time.time() - a0) * 1000.0
        if not cur.get("online", True):
            stats["gaps"] += 1
            err = str(cur.get("error") or "offline")[:120]
            if err in stats["errors"] or len(stats["errors"]) < 10:
                stats["errors"][err] = stats["errors"].get(err, 0) + 1
        elif prev is None:
            prev = cur            # first good sample only primes the deltas
        else:
            try:
                m, finds = lt.analyse(cur, prev, tracker)
                warm = 1 if cur["t"] - t0 < args.warmup else 0
                row = build_row(lt, label, cur, prev, m, finds, warm, adb_ms)
                writer.writerow(row)
                fh.flush()
                stats["samples"] += 1
                if time.time() >= next_report:
                    next_report += 10.0
                    print(f"llmbench: t+{time.time() - t0:5.0f}s phase={row['phase']:<9} ava_cpu={row['ava_cpu_pct']}% "
                          f"gpu={row['gpu_pct']}% cpu_max={row['cpu_max_c']}C ram_avail={row['ram_avail_mb']}MB",
                          file=sys.stderr, flush=True)
            except Exception as exc:  # a bad sample must not kill a long run
                stats["analyse_errors"] += 1
                print(f"llmbench: analyse error: {exc!r}", file=sys.stderr)
            prev = cur
        tick += 1
        now = time.time()
        next_t = t0 + tick * interval
        if next_t <= now:         # adb was slow: skip missed ticks instead of bursting
            tick = int((now - t0) / interval) + 1
            next_t = t0 + tick * interval
        time.sleep(max(0.0, min(next_t, t_end) - time.time()))


# --------------------------------------------------------------------------- selftest

def selftest() -> int:
    checks = 0

    def check(cond: Any, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            raise AssertionError(msg)

    def approx(a: Any, b: float, msg: str, tol: float = 1e-6) -> None:
        check(a is not None and abs(a - b) <= tol, f"{msg}: got {a!r}, expected {b!r}")

    E0 = 1764432000.0

    def ll(t: float, msg: str, quote: bool = True) -> str:
        body = f"'{msg}'" if quote else msg
        return f"{t:9.3f}  1111  2222 I ReactNativeJS: {body}\n"

    def it(i: int, cfg: str, dec: float, pre: float, ttft: float, tot: float, backend: str = "opencl") -> str:
        return (f"[llmBench] iter={i} cfg={cfg} backend={backend} promptTokens=64 prefillMs=200.5 prefillTps={pre} "
                f"genTokens=64 decodeMs=2000.0 decodeTps={dec} ttftMs={ttft} totalMs={tot}")

    def write_rows(path: str, rows: list[dict[str, Any]]) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in CSV_COLUMNS})

    def mk_run(d: str, label: str, logcat: list[str], rows: list[dict[str, Any]], gaps: int = 0) -> None:
        os.makedirs(d)
        write_text(os.path.join(d, "logcat.txt"), "".join(logcat))
        write_rows(os.path.join(d, "monitor.csv"), rows)
        write_json(os.path.join(d, "manifest.json"), {
            "label": label, "serial": "TESTSERIAL", "pkg": "com.test", "start_epoch": E0 - 5, "start_iso": iso(E0),
            "duration_s": 30, "interval_s": 1.0, "warmup_s": 0, "clear_logcat": True, "loop_start_epoch": E0,
            "gaps": gaps, "ended_by": "duration",
            "preflight": {"model": "TestPhone", "android_release": "16", "clock_skew_s": 0.0,
                          "battery": {"level": 80, "status_text": "discharging", "temperature_c": 31.0}}})

    with tempfile.TemporaryDirectory(prefix="llmbench-selftest-") as tmp:
        # ---------------- run "fast": cfgA, decaying decode tok/s, throttled + low RAM monitor
        decs = [40.0, 38.0, 36.0, 32.0, 30.0, 28.0]
        pres = [300.0, 310.0, 290.0, 320.0, 280.0, 300.0]
        ttfts = [250.0, 240.0, 260.0, 255.0, 265.0, 270.0]
        tots = [2300.0, 2400.0, 2500.0, 2600.0, 2700.0, 2800.0]
        lc = ["--------- beginning of main\n",
              "12-01 10:00:00.000  999  999 I OtherTag: not for us [llmBench] nope\n",
              ll(E0 + 1.0, "[llmEngine] backend=opencl gpuLayers=99 device=Adreno810"),
              ll(E0 + 2.0, "[llmEngine] model=foo.gguf event=load_end loadMs=4321"),
              ll(E0 + 2.5, "[llmEngine] event=tuned_profile threads=5 batch=512 ubatch=256"),
              ll(E0 + 2.7, "[llmEngine] event=something_else x=1"),
              ll(E0 + 3.0, "[llmBench] start cfg=cfgA durationMs=60000 model=foo.gguf threads=5")]
        for i in range(6):
            lc.append(ll(E0 + 5 + 10 * i, it(i + 1, "cfgA", decs[i], pres[i], ttfts[i], tots[i]), quote=(i % 2 == 0)))
        lc.append(ll(E0 + 5, it(1, "cfgA", decs[0], pres[0], ttfts[0], tots[0]), quote=True))      # exact duplicate of iter 1
        lc.append(ll(E0 + 65, "[llmBench] iter=7 cfg=cfgA backend=opencl promptTokens=64 prefillMs=200 prefillTps=300 "
                              "genTokens=0 decodeMs=0 decodeTps=NaN ttftMs=250 totalMs=2300"))
        lc.append(ll(E0 + 66, "[llmBench] iter=8 cfg=cfgA backend=opencl decodeTps=30"))
        lc.append("random junk line without markers\n")
        lc.append(ll(E0 + 67, "[llmBench] summary something=else"))
        lc.append(ll(E0 + 68, "[llmBench] end cfg=cfgA iters=8 totalMs=61000"))
        rows = []
        for i in range(30):
            phase = "IDLE" if i < 2 else "PREFILL" if i < 4 else "DECODE" if i < 21 else "THROTTLED"
            rows.append({
                "run_label": "fast", "epoch": E0 + i + 0.5, "dt": 1.0, "ts": "x", "warmup": 0, "phase": phase,
                "pid": "4242", "ava_cpu_pct": 100 + 10 * i, "gpu_pct": i, "cpu_max_c": 40 + 0.5 * i,
                "nsp_max_c": 38 + (i % 5), "gpu_temp_c": 41, "batt_temp_c": 33 + i * 0.1,
                "ram_avail_mb": 2000 - 45 * i, "rss_mb": 3000 + 10 * i, "swap_used_mb": 100 + i,
                "majflt_s": 12.5 if i == 10 else 5, "swapin_s": 0, "swapout_s": 0, "stall_s": 0,
                "verdict": ("THERMAL throttle: cpu4 busy but below 60% of max clock at 52.0 °C"
                            if phase == "THROTTLED" else "no bottleneck: idle or light load")})
        mk_run(os.path.join(tmp, "fast"), "fast", lc, rows, gaps=1)

        # ---------------- run "slow": two cfgs, healthy monitor
        lc2 = [ll(E0 + 3, "[llmBench] start cfg=cfgS1 durationMs=30000")]
        for i in range(4):
            lc2.append(ll(E0 + 5 + 5 * i, it(i + 1, "cfgS1", 20.0, 100.0, 500.0, 4000.0, backend="cpu")))
        lc2.append(ll(E0 + 30, "[llmBench] end cfg=cfgS1 iters=4"))
        lc2.append(ll(E0 + 31, "[llmBench] start cfg=cfgS2 durationMs=30000"))
        for i in range(3):
            lc2.append(ll(E0 + 35 + 5 * i, it(i + 1, "cfgS2", 25.0, 120.0, 450.0, 3500.0, backend="cpu")))
        rows2 = [{"run_label": "slow", "epoch": E0 + i + 0.5, "dt": 1.0, "warmup": 0, "phase": "DECODE", "pid": "77",
                  "ava_cpu_pct": 200, "gpu_pct": 10, "cpu_max_c": 40 + i * 0.25, "ram_avail_mb": 3000, "rss_mb": 2500,
                  "swap_used_mb": 50, "majflt_s": 1, "verdict": "no bottleneck: idle or light load"} for i in range(20)]
        mk_run(os.path.join(tmp, "slow"), "slow", lc2, rows2)

        # ---------------- run "empty": nothing parsed
        rows3 = [{"run_label": "empty", "epoch": E0 + i, "dt": 1.0, "warmup": 0, "phase": "IDLE", "pid": "",
                  "ava_cpu_pct": 0, "gpu_pct": 0, "cpu_max_c": 38, "ram_avail_mb": 3500, "verdict": "no bottleneck"}
                 for i in range(5)]
        mk_run(os.path.join(tmp, "empty"), "empty", ["junk\n", "--------- beginning of main\n"], rows3)

        # ---------------- summarizer assertions: fast
        s = build_summary(os.path.join(tmp, "fast"))
        check(s["label"] == "fast", "label")
        check(s["iterations"]["ok"] == 6 and s["iterations"]["malformed"] == 2, f"ok/malformed {s['iterations']}")
        check(s["iterations"]["duplicates_dropped"] == 1, "duplicate dropped")
        check(list(s["per_cfg"]) == ["cfgA"], "cfg list")
        a = s["per_cfg"]["cfgA"]
        d_ = a["decode_tps"]
        approx(d_["p50"], 34.0, "decode p50")
        approx(d_["p95"], 39.5, "decode p95")
        approx(d_["min"], 28.0, "decode min")
        approx(d_["max"], 40.0, "decode max")
        approx(d_["mean"], 34.0, "decode mean")
        approx(a["prefill_tps"]["p50"], 300.0, "prefill p50")
        approx(a["prefill_tps"]["p95"], 317.5, "prefill p95")
        approx(a["ttft_ms"]["p50"], 257.5, "ttft p50")
        approx(a["ttft_ms"]["p95"], 268.75, "ttft p95")
        approx(a["total_ms"]["p50"], 2550.0, "total p50")
        approx(a["decay"]["first_third_mean"], 39.0, "decay first")
        approx(a["decay"]["last_third_mean"], 29.0, "decay last")
        approx(a["decay"]["pct_change"], -100.0 * 10 / 39.0, "decay pct", 1e-9)
        check(a["end_iters"] == 8 and a["start_duration_ms"] == 60000, "start/end markers")
        check(a["backends"] == ["opencl"], "backends")
        check(len(s["markers"]) == 2, "markers")
        kinds = sorted(e["kind"] for e in s["engine"])
        check(kinds == ["backend", "load_end", "tuned_profile"], f"engine kinds {kinds}")
        check(s["engine_summary"]["load_ms"] == [4321], "load ms")
        m = s["monitor"]
        check(m["samples"] == 30 and m["gaps"] == 1, "monitor samples/gaps")
        approx(m["phase_pct"]["DECODE"], round(100 * 17 / 30, 1), "phase DECODE %")
        approx(m["phase_pct"]["THROTTLED"], 30.0, "phase THROTTLED %")
        approx(m["thermal_verdict_pct"], 30.0, "thermal verdict %")
        approx(m["throttled_pct"], 30.0, "throttled %")
        approx(m["ava_cpu_pct"]["mean"], 245.0, "ava mean")
        approx(m["ava_cpu_pct"]["p95"], 375.5, "ava p95")
        approx(m["gpu_pct"]["mean"], 14.5, "gpu mean")
        approx(m["gpu_pct"]["p95"], 27.55, "gpu p95")
        approx(m["cpu_max_c"]["start"], 40.0, "cpu start")
        approx(m["cpu_max_c"]["end"], 54.5, "cpu end")
        approx(m["cpu_max_c"]["max"], 54.5, "cpu max")
        approx(m["nsp_max_c"]["max"], 42.0, "nsp max")
        approx(m["ram_avail_mb"]["min"], 695.0, "ram min")
        approx(m["rss_mb"]["peak"], 3290.0, "rss peak")
        approx(m["swap_used_mb"]["peak"], 129.0, "swap peak")
        approx(m["majflt_s"]["max"], 12.5, "majflt max")
        check(m["pid_changes"] == 0, "pid changes")
        h = s["health"]
        check(set(h["flags"]) == {"throttling", "memory_pressure"}, f"fast health flags {h['flags']}")
        check("THROTTLING" in h["text"] and "MEMORY PRESSURE" in h["text"], "health text")
        md = render_summary_md(s)
        check("Health: THROTTLING" in md and "cfgA" in md and "Thermal decay [cfgA]" in md, "summary md content")
        check("-25.6%" in md, "decay % in md")

        # ---------------- slow (multi-cfg)
        s2 = build_summary(os.path.join(tmp, "slow"))
        check(s2["iterations"]["ok"] == 7 and s2["iterations"]["malformed"] == 0, "slow iters")
        check(set(s2["per_cfg"]) == {"cfgS1", "cfgS2"}, "slow cfgs")
        approx(s2["per_cfg"]["cfgS2"]["decode_tps"]["p50"], 25.0, "S2 p50")
        approx(s2["overall"]["decode_tps"]["p50"], 20.0, "overall p50 (4x20 + 3x25)")
        check(s2["overall"]["decay"] is None, "overall decay suppressed for multi-cfg")
        approx(s2["per_cfg"]["cfgS1"]["decay"]["pct_change"], 0.0, "S1 decay")
        check(s2["health"]["ok"], f"slow healthy: {s2['health']['text']}")
        md2 = render_summary_md(s2)
        check("ALL" in md2 and "Health: OK" in md2, "multi-cfg md has ALL row")

        # ---------------- empty
        s3 = build_summary(os.path.join(tmp, "empty"))
        check(s3["iterations"]["ok"] == 0 and s3["health"]["flags"] == ["no_iterations"], f"empty health {s3['health']}")
        check("NO ITERATIONS PARSED" in render_summary_md(s3), "empty md")

        # ---------------- warmup/stale filters
        lcw = parse_logcat(os.path.join(tmp, "fast", "logcat.txt"), warmup_until=E0 + 6)
        check(len(lcw["iters"]) == 5 and lcw["warmup_dropped"] == 1, "warmup filter")
        lcs = parse_logcat(os.path.join(tmp, "fast", "logcat.txt"), skew=2.0, drop_before=E0 + 2.5)
        check(lcs["stale"] >= 2, "stale filter uses skew-aligned epochs")
        row_w = os.path.join(tmp, "w.csv")
        write_rows(row_w, [{"epoch": 1, "dt": 1, "warmup": 1, "phase": "DECODE", "cpu_max_c": 30, "ram_avail_mb": 100},
                           {"epoch": 2, "dt": 1, "warmup": 0, "phase": "IDLE", "cpu_max_c": 40, "ram_avail_mb": 900}])
        mw = summarize_monitor(row_w, {})
        check(mw["samples"] == 1 and mw["warmup_samples"] == 1, "warmup rows excluded")
        approx(mw["ram_avail_mb"]["min"], 900.0, "warmup ram excluded")
        approx(mw["cpu_max_c"]["start"], 30.0, "cpu start uses first row incl. warmup")

        # ---------------- tolerance of odd formats
        t_lc = os.path.join(tmp, "odd.txt")
        write_text(t_lc, "  1764432000.5   1  2 I ReactNativeJS: [llmBench] iter=1 decodeTps=10 prefillTps=20 ttftMs=5 "
                         "totalMs=9 note=\"hello world\" extra=7\n"
                         "[llmBench] iter=2 cfg=x decodeTps=11 prefillTps=21 ttftMs=6 totalMs=10\n"
                         "1764432001.5  1  2 I ReactNativeJS: '[llmBench] iter=3 cfg=x decodeTps=Infinity prefillTps=21 ttftMs=6 totalMs=10'\n")
        lo = parse_logcat(t_lc)
        check(len(lo["iters"]) == 2 and len(lo["malformed"]) == 1, "odd formats")
        check(lo["iters"][0]["note"] == "hello world" and lo["iters"][0]["extra"] == 7, "unknown keys kept")
        check(lo["iters"][0]["cfg"] == "default", "default cfg")

        # ---------------- compare
        rs = []
        for name in ("empty", "slow", "fast"):
            rs.extend(compare_rows(build_summary(os.path.join(tmp, name))))
        rs = sort_compare(rs)
        order = [(r["label"], r["cfg"]) for r in rs]
        check(order == [("fast", "cfgA"), ("slow", "cfgS2"), ("slow", "cfgS1"), ("empty", "-")], f"compare order {order}")
        check("throttle" in rs[0]["flags"] and "mem" in rs[0]["flags"] and rs[3]["flags"] == "no-iters", "compare flags")
        approx(rs[0]["max_cpu_c"], 54.5, "compare max cpu")
        approx(rs[0]["min_ram_mb"], 695.0, "compare min ram")
        out_md = os.path.join(tmp, "cmp", "out.md")
        os.makedirs(os.path.dirname(out_md))
        ns = argparse.Namespace(dirs=[os.path.join(tmp, n) for n in ("slow", "fast", "empty")], md=out_md, json=None)
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            cmd_compare(ns)
        cj = load_json(os.path.join(tmp, "cmp", "compare.json"))
        check(cj and [r["label"] for r in cj["runs"]] == ["fast", "slow", "slow", "empty"], "compare.json")
        check(os.path.exists(out_md) and "fast" in buf.getvalue(), "compare md written + printed")

        # ---------------- full finalize() path writes summary files
        fin = os.path.join(tmp, "fin")
        mk_run(fin, "fin", lc, rows)
        with contextlib.redirect_stdout(io.StringIO()):
            finalize(fin, load_json(os.path.join(fin, "manifest.json")))
        check(os.path.exists(os.path.join(fin, "summary.json")) and os.path.exists(os.path.join(fin, "summary.md")),
              "finalize writes summary.*")
        check(load_json(os.path.join(fin, "summary.json"))["iterations"]["ok"] == 6, "summary.json readable")

        # ---------------- refuse to append
        try:
            check_out_dir(os.path.join(tmp, "fast"))
            check(False, "check_out_dir should refuse existing monitor.csv")
        except RunError as exc:
            check("monitor.csv" in str(exc), "refusal message")
        check_out_dir(os.path.join(tmp, "does-not-exist"))

        # ---------------- CLI parsing
        ap = build_parser()
        pa = ap.parse_args(["run", "--out", "x", "--label", "y", "--no-clear-logcat", "--duration", "15"])
        check(pa.clear_logcat is False and pa.duration == 15 and pa.serial == DEFAULT_SERIAL, "cli run args")
        check(ap.parse_args(["run", "--out", "x", "--label", "y"]).clear_logcat is True, "cli default clear")

        # ---------------- llmtop integration: analyse() + build_row() on synthetic samples (no adb)
        lt = load_llmtop(DEFAULT_SERIAL, DEFAULT_PKG, 1.0)

        def synth(t: float, k: int) -> dict[str, Any]:
            stat = {"cpu": (1000 + 800 * k, 900 + 100 * k)}
            for c in range(8):
                busy = 90 if c == 4 else 5       # cpu4 is 90% busy
                stat[f"cpu{c}"] = (1000 + 100 * k, 900 + (100 - busy) * k)
            F = {f"cpu{c}": ((1800, 1800) if c < 4 else (1200, 2400) if c < 7 else (2700, 2700)) for c in range(8)}
            return {"t": t, "pid": "4242", "stat": stat, "F": F,
                    "T": {"cpu-0-0-0": 50.0, "cpu-1-0-0": 48.0, "nsp-0": 41.0, "gpuss-0": 44.0, "battery": 33.5, "ddr": 39.0},
                    "G": (50, 100), "mem": {"MemTotal": 7400, "MemAvailable": 3000, "SwapTotal": 2048, "SwapFree": 1948},
                    "vm": {"pswpin": 10 * k, "pswpout": 0, "pgmajfault": 5 * k, "allocstall_normal": 0},
                    "irq": 100 * k, "proc": {"VmRSS": 3200, "VmSwap": 20},
                    "thr": {"1": ("ggml-worker", 300 * k, 5)}, "online": True, "error": None}

        pv, cu = synth(1000.0, 0), synth(1001.0, 1)
        tr = lt.PhaseTracker(2)
        m_, f_ = lt.analyse(cu, pv, tr)
        row = build_row(lt, "t", cu, pv, m_, f_, 0, 123.4)
        check(list(row) == CSV_COLUMNS, "row keys match CSV_COLUMNS")
        check(row["phase"] == "THROTTLED" and "THERMAL" in row["verdict"], f"row phase/verdict {row['phase']} {row['verdict']}")
        approx(row["gpu_pct"], 50.0, "row gpu")
        approx(row["ava_cpu_pct"], 300.0, "row ava_cpu", 0.5)
        approx(row["cpu_max_c"], 50.0, "row cpu_max")
        approx(row["nsp_max_c"], 41.0, "row nsp")
        approx(row["gpu_temp_c"], 44.0, "row gpu temp")
        approx(row["batt_temp_c"], 33.5, "row batt temp")
        approx(row["perf_clk_ratio"], 0.5, "row perf ratio")
        approx(row["cdsp_irq_s"], 100.0, "row cdsp")
        check(row["ram_avail_mb"] == 3000 and row["swap_used_mb"] == 100 and row["rss_mb"] == 3200, "row mem")
        check(row["throttled_cores"] == 1 and row["dt"] == 1.0 and row["adb_ms"] == 123, "row misc")
        approx(row["swapin_s"], 10.0, "row swapin")

        # ---------------- fast sampler script: valid shell, same section markers as llmtop.REMOTE
        fr = fast_remote("com.test'x")
        check("pidof com.testx" in fr, "pkg substituted and quote stripped")
        chk = subprocess.run(["sh", "-n", "-c", fr], capture_output=True, text=True)
        check(chk.returncode == 0, f"fast remote script syntax: {chk.stderr}")
        for tok in ('echo "PID', "grep '^cpu'", 'echo "G ', "sed 's/^/V /'", "sed 's/^/S /'", "glink-native-cdsp"):
            check(tok in fr and tok in lt.REMOTE, f"remote marker {tok!r} in both scripts")
        for tok in ('echo "F $b $cur $mx"', 'echo "T $t $raw"', "sed 's/^/K /'"):
            check(tok in fr, f"fast remote emits {tok!r}")
        check(sample_ok(cu) and not sample_ok({**cu, "thr": {}}) and not sample_ok({**cu, "online": False})
              and sample_ok({**cu, "pid": None, "thr": {}}), "sample_ok")
        check(ap.parse_args(["run", "--out", "x", "--label", "y", "--stock-sampler"]).stock_sampler is True, "cli stock flag")

    print(f"selftest OK ({checks} checks)")
    return 0


# --------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="llmbench.py",
        description="Headless fixed-duration benchmark recorder for an on-device LLM (llama.rn). "
                    "Records system resources (llmtop sampler) + app logcat, writes summary.json/md.",
        epilog="WARNING: do not run alongside llmtop/llmdash/llmtui/hwmon.sh. kgsl gpubusy may be "
               "reset-on-read, so concurrent readers corrupt each other's gpu_pct (and contend for adb).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="record a benchmark run", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                       description="Pre-flight, start logcat capture, optionally run --start-cmd, sample for "
                                   "--duration seconds, then summarize. Ctrl-C stops early and still summarizes. "
                                   "Do not run alongside llmtop/llmdash/hwmon (kgsl gpubusy may be reset-on-read).")
    r.add_argument("--out", required=True, help="output directory (must not already contain monitor.csv etc.)")
    r.add_argument("--label", required=True, help="run label (appears in CSV, summary, compare)")
    r.add_argument("--serial", default=DEFAULT_SERIAL)
    r.add_argument("--pkg", default=DEFAULT_PKG)
    r.add_argument("--duration", type=float, default=300.0, help="seconds of sampling")
    r.add_argument("--interval", type=float, default=1.0, help="sampling interval in seconds (min 0.25)")
    r.add_argument("--warmup", type=float, default=0.0,
                   help="first N seconds (inside --duration) are recorded with warmup=1 but excluded from "
                        "summary statistics (monitor rows and iterations)")
    r.add_argument("--start-cmd", default=None,
                   help="shell command run (non-blocking) right after logcat starts; ANDROID_SERIAL is set; "
                        "output goes to DIR/start_cmd.log")
    r.add_argument("--clear-logcat", action=argparse.BooleanOptionalAction, default=True,
                   help="run `adb logcat -c` before recording")
    r.add_argument("--stock-sampler", action="store_true",
                   help="use llmtop's original REMOTE script instead of the fork-free equivalent "
                        "(stock takes ~4.4 s per sample on some devices, so --interval 1 cannot be honored)")
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("compare", help="rank several runs by decode tok/s p50")
    c.add_argument("dirs", nargs="+", metavar="DIR")
    c.add_argument("--md", default=None, help="also write the table to this markdown file")
    c.add_argument("--json", default=None, help="compare.json path (default: next to --md, else ./compare.json)")
    c.set_defaults(fn=cmd_compare)

    t = sub.add_parser("selftest", help="run the offline self-test")
    t.set_defaults(fn=lambda _a: selftest())
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except RunError as exc:
        print(f"llmbench: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
