#!/usr/bin/env python3
"""llmtui — curses live dashboard for an on-device LLM run.

Top pane: current CPU%/RSS for the tracked package, CPU/GPU/NPU (Hexagon
HVX/HMX) thermal zone temps, battery temp, max CPU scaling frequency, each
with a small scrolling history sparkline. Bottom pane: a live scrolling
tail of logcat lines matching a tag regex (e.g. [npuSoak]/[llmBenchmark]),
so a backend soak test's per-iteration tok/s shows up next to the thermal
curve that produced it.

Read-only: every device call is `adb shell dumpsys|top|cat ...` or
`adb logcat`. Never writes to the device.

Usage:
    python3 llmtui.py [-s SERIAL] [-p PKG] [-i SECONDS] [-t TAG_REGEX]
    ANDROID_SERIAL=abc123 llmtui.py -p com.example.app

Keys: q to quit.
"""

from __future__ import annotations

import argparse
import curses
import os
import re
import subprocess
import threading
import time
from collections import deque
from typing import Any

import llmtop as L

HISTORY_LEN = 60
SPARK_CHARS = " .:-=+*#%@"


def sparkline(values: deque[float], lo: float, hi: float) -> str:
    if not values:
        return ""
    span = max(hi - lo, 1e-6)
    out = []
    for v in values:
        frac = max(0.0, min(1.0, (v - lo) / span))
        idx = int(frac * (len(SPARK_CHARS) - 1))
        out.append(SPARK_CHARS[idx])
    return "".join(out)


class LogTailThread(threading.Thread):
    """Background `adb logcat` reader feeding a bounded deque of matches."""

    def __init__(self, serial: str, pattern: re.Pattern, maxlen: int = 500) -> None:
        super().__init__(daemon=True)
        self.serial = serial
        self.pattern = pattern
        self.lines: deque[str] = deque(maxlen=maxlen)
        self._stop = threading.Event()
        self._proc = None

    def run(self) -> None:
        adb_cmd = ["adb"]
        if self.serial:
            adb_cmd += ["-s", self.serial]
        subprocess.run(adb_cmd + ["logcat", "-c"])
        self._proc = subprocess.Popen(
            adb_cmd + ["logcat", "-v", "time"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            if self.pattern.search(line):
                self.lines.append(line.rstrip())

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            self._proc.terminate()


class Metrics:
    """Shared, lock-protected latest sample + bounded history per series."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cpu_pct: deque[float] = deque(maxlen=HISTORY_LEN)
        self.rss_mb: deque[float] = deque(maxlen=HISTORY_LEN)
        self.cpu_c: deque[float] = deque(maxlen=HISTORY_LEN)
        self.gpu_c: deque[float] = deque(maxlen=HISTORY_LEN)
        self.npu_c: deque[float] = deque(maxlen=HISTORY_LEN)
        self.batt_c: deque[float] = deque(maxlen=HISTORY_LEN)
        self.freq_mhz: deque[float] = deque(maxlen=HISTORY_LEN)
        self.last_update = 0.0

    def push(
        self,
        app_cpu_pct: float | None,
        app_rss_mb: float | None,
        therm: dict[str, float],
        batt: float | None,
        freq: int | None,
    ) -> None:
        with self.lock:
            if app_cpu_pct is not None:
                self.cpu_pct.append(app_cpu_pct)
            if app_rss_mb is not None:
                self.rss_mb.append(app_rss_mb)
            if therm.get("cpu_max_c") is not None:
                self.cpu_c.append(therm["cpu_max_c"])
            if therm.get("gpu_max_c") is not None:
                self.gpu_c.append(therm["gpu_max_c"])
            if therm.get("npu_max_c") is not None:
                self.npu_c.append(therm["npu_max_c"])
            if batt is not None:
                self.batt_c.append(batt)
            if freq is not None:
                self.freq_mhz.append(float(freq))
            self.last_update = time.time()


class PollThread(threading.Thread):
    def __init__(self, serial: str, pkg: str, interval: float, metrics: Metrics) -> None:
        super().__init__(daemon=True)
        self.serial = serial
        self.pkg = pkg
        self.interval = interval
        self.metrics = metrics
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            t0 = time.time()
            cur = L.sample()
            app_cpu_pct = None
            app_rss_mb = None
            if cur.get("pid"):
                proc = cur.get("proc", {})
                vmrss = proc.get("VmRSS")
                if vmrss and vmrss != "-":
                    app_rss_mb = int(vmrss) / 1024
                # CPU % for the main thread from the thread stats
                thr = cur.get("thr", {})
                if thr:
                    # Sum up all thread CPU time for this process
                    total_cpu = sum(v[0] for v in thr.values()) if thr else 0
                    # This is approximate - we use the main thread CPU as the app CPU
                    main_tid = str(cur.get("pid"))
                    if main_tid in thr:
                        app_cpu_pct = thr[main_tid][0] * 100.0  # convert to percent
            
            # Extract thermal info
            therm = {
                "cpu_max_c": max([v for k, v in cur.get("T", {}).items() if k.startswith("cpu-")], default=None),
                "gpu_max_c": max([v for k, v in cur.get("T", {}).items() if k.startswith("gpuss")], default=None),
                "npu_max_c": max([v for k, v in cur.get("T", {}).items() if k.startswith("nsp")], default=None),
            }
            
            batt = cur.get("T", {}).get("battery")
            freq = cur.get("F", {}).get("cpu0", (0, 0))[0]  # current freq of cpu0
            
            self.metrics.push(app_cpu_pct, app_rss_mb, therm, batt, freq)
            elapsed = time.time() - t0
            self._stop.wait(max(0.0, self.interval - elapsed))

    def stop(self) -> None:
        self._stop.set()


def last(dq: deque[float]) -> float | None:
    return dq[-1] if dq else None


def safe_addnstr(stdscr, y: int, x: int, s: str, n: int) -> None:
    try:
        stdscr.addnstr(y, x, s, n)
    except curses.error:
        pass


def draw(stdscr, metrics: Metrics, tailer: LogTailThread, serial: str, pkg: str) -> None:
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(300)

    rows = [
        ("CPU %", metrics.cpu_pct, 0.0, 100.0, "{:5.1f}%"),
        ("RSS MB", metrics.rss_mb, 0.0, 2000.0, "{:6.0f}"),
        ("CPU °C", metrics.cpu_c, 30.0, 90.0, "{:5.1f}°C"),
        ("GPU °C", metrics.gpu_c, 30.0, 90.0, "{:5.1f}°C"),
        ("NPU °C", metrics.npu_c, 30.0, 90.0, "{:5.1f}°C"),
        ("Batt °C", metrics.batt_c, 25.0, 45.0, "{:5.1f}°C"),
        ("Max MHz", metrics.freq_mhz, 300.0, 3000.0, "{:6.0f}"),
    ]

    while True:
        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q")):
            return

        stdscr.erase()
        h, w = stdscr.getmaxyx()
        serial_disp = serial if serial else "(auto)"
        title = f" llmtui  device={serial_disp}  pkg={pkg}  (q to quit) "
        safe_addnstr(stdscr, 0, 0, title.center(w, "="), w)

        label_w = 10
        spark_w = min(HISTORY_LEN, max(10, w - label_w - 14))
        with metrics.lock:
            for i, (label, series, lo, hi, fmt) in enumerate(rows):
                y = 2 + i
                if y >= h - 2:
                    break
                cur = last(series)
                cur_s = fmt.format(cur) if cur is not None else "   -"
                spark = sparkline(deque(list(series)[-spark_w:]), lo, hi)
                line = f"{label:<{label_w}}{cur_s:>8}  {spark}"
                safe_addnstr(stdscr, y, 0, line, w)

        log_top = 2 + len(rows) + 1
        if log_top < h - 1:
            safe_addnstr(stdscr, log_top, 0, "-- recent log --".ljust(w, "-"), w)
            avail = h - log_top - 2
            recent = list(tailer.lines)[-max(avail, 0):]
            for j, line in enumerate(recent):
                y = log_top + 1 + j
                if y >= h - 1:
                    break
                safe_addnstr(stdscr, y, 0, line, w)

        age = time.time() - metrics.last_update if metrics.last_update else 0.0
        status = f" last sample {age:4.1f}s ago "
        safe_addnstr(stdscr, h - 1, 0, status.ljust(max(w - 1, 0)), max(w - 1, 0))
        stdscr.refresh()


def pick_serial() -> str:
    """Get first available adb device serial, or empty string for auto."""
    try:
        res = subprocess.run(
            ["adb", "devices"],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        for line in (res.stdout or "").splitlines():
            if "\tdevice" in line:
                return line.split("\t")[0]
    except Exception:
        pass
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-s", "--serial", default=None, help="adb device serial (default: first attached)")
    ap.add_argument("-p", "--pkg", default="com.example.app", help="package name to track")
    ap.add_argument("-i", "--interval", type=float, default=2.0, help="poll interval seconds")
    ap.add_argument("-t", "--tag", default="npuSoak|llmBenchmark", help="logcat line regex to surface")
    args = ap.parse_args()

    serial = args.serial or os.environ.get("ANDROID_SERIAL", "") or pick_serial()

    metrics = Metrics()
    poller = PollThread(serial, args.pkg, args.interval, metrics)
    tailer = LogTailThread(serial, re.compile(args.tag))
    poller.start()
    tailer.start()

    try:
        curses.wrapper(draw, metrics, tailer, serial, args.pkg)
    finally:
        poller.stop()
        tailer.stop()


if __name__ == "__main__":
    main()
