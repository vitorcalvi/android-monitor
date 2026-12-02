#!/usr/bin/env python3
"""llmdash: Textual terminal dashboard on top of llmtop.py (same sampler, phase tracker and roofline).

Run:  llmdash [serial] [--pkg com.example.app] [--interval 1]     keys: q quit, r reset history
      ANDROID_SERIAL=abc123 llmdash --pkg com.example.app
Shows: phase badge + timeline, 'what limits you' meters (compute/memory/thermal/paging), per-core bars with
clock ratio, GPU/NPU(proxy)/paging sparklines, Ava thread groups, memory, and plain-language advice.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import llmtop as L
from collections import deque
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Grid, Vertical
from textual.widgets import Header, Footer, Static, Sparkline, DataTable

N = L.HISTORY_MAX
PHASE_COL = {"IDLE": "grey50", "PREFILL": "orange3", "DECODE": "green", "PAGING": "red", "THROTTLED": "red"}
PHASE_WHY = {
    "IDLE": "Nothing running.",
    "PREFILL": "Reading the prompt: compute-bound. CPU/GPU high is expected.",
    "DECODE": "Generating tokens: limited by memory bandwidth, so CPU stays moderate.",
    "PAGING": "Weights are being swapped in from storage: big slowdown. Use a smaller/more quantized model or free RAM.",
    "THROTTLED": "Busy cores run below 60% clock because of heat: let the phone cool or lower the load.",
}
ADVICE = {
    "CPU-bound": ("red", "Compute-limited on CPU: fewer threads fighting, a smaller/quantized model, or GPU/NPU offload."),
    "CPU placement": ("yellow", "Work sits on efficiency cores while fast cores idle: use 3-4 threads or pin to cpu4-7."),
    "MEMORY-bound": ("red", "Weights do not fit in free RAM, so Android pages them per token: smaller model/context."),
    "MEMORY low": ("red", "Very little free RAM: the low-memory killer may close the app mid-generation."),
    "GPU-active": ("green", "GPU (OpenCL) is working: frees the CPU."),
    "NPU/DSP active": ("green", "Hexagon DSP is receiving work (interrupt proxy)."),
    "THERMAL": ("red", "Hot and clocks dropped: cool down or reduce sustained load."),
    "no bottleneck": ("green", "Nothing limiting (idle or light load)."),
}


def col(p):
    return "green" if p < 60 else "yellow" if p < 85 else "red"


def bar(label, p, right="", w=24, c=None):
    p = max(0.0, min(100.0, p)); n = int(round(p / 100 * w))
    t = Text("%-8s" % label)
    t.append("█" * n, style=c or col(p)); t.append("░" * (w - n), style="grey37")
    t.append(" %3.0f%% " % p, style="bold"); t.append(right, style="dim")
    return t


class Panel(Static):
    pass


class Dash(App):
    CSS = """
    Grid { grid-size: 2; grid-gutter: 1; padding: 0 1; height: auto; grid-rows: auto; }
    Vertical, Static { height: auto; }
    Panel { border: round $primary; padding: 0 1; }
    Sparkline { height: 2; }
    #badge { margin: 0 1; padding: 0 1; border: heavy $primary; }
    #threads { height: 8; margin: 0 1; }
    #verdict { border: heavy $primary; padding: 0 1; margin: 0 1; }
    """
    BINDINGS = [("q", "quit", "Quit"), ("r", "reset", "Reset history")]

    def __init__(self):
        super().__init__()
        self.prev = None; self.pt = L.PhaseTracker()
        self.h = {k: deque([0.0] * N, maxlen=N) for k in ("ava", "gpu", "npu", "page", "temp")}

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(id="badge")
        with Grid():
            with Vertical():
                yield Panel(id="cpu"); yield Sparkline(list(self.h["ava"]), id="s_ava")
            with Vertical():
                yield Panel(id="limits")
                yield Panel(id="gpu"); yield Sparkline(list(self.h["gpu"]), id="s_gpu")
                yield Panel(id="npu"); yield Sparkline(list(self.h["npu"]), id="s_npu")
            with Vertical():
                yield Panel(id="mem"); yield Sparkline(list(self.h["page"]), id="s_page")
            with Vertical():
                yield Panel(id="temp"); yield Sparkline(list(self.h["temp"]), id="s_temp")
        yield DataTable(id="threads")
        yield Static(id="verdict")
        yield Footer()

    def on_mount(self):
        self.title = "llmdash  %s  %s" % (L.S, L.PKG)
        for i, t in (("cpu", "CPU  eff 0-3 | perf 4-6 | prime 7   (%) clock-vs-max"), ("limits", "WHAT LIMITS YOU (pressure 0-100)"),
                     ("gpu", "GPU Adreno 810 (OpenCL)"), ("npu", "NPU Hexagon (proxy: cdsp IRQ/s)"),
                     ("mem", "MEMORY + paging history"), ("temp", "TEMPERATURE + max-CPU history")):
            self.query_one("#" + i).border_title = t
        tb = self.query_one("#threads", DataTable)
        tb.add_columns("thread group", "cpu %", "cores used", "on")
        tb.border_title = "Ava thread groups"
        self.query_one("#verdict").border_title = "BOTTLENECK advice"
        self.set_interval(L.INTERVAL, lambda: self.run_worker(self._work, thread=True, exclusive=True))

    def action_reset(self):
        for d in self.h.values():
            d.clear(); d.extend([0.0] * N)
        self.pt.reset()

    def _work(self):
        cur = L.sample()
        if not cur.get("online", True):
            self.call_from_thread(self.query_one("#badge").update, Text("device offline: %s (retrying)" % cur.get("error"), style="bold red"))
            return
        m, finds = L.analyse(cur, self.prev, self.pt)
        prev, self.prev = self.prev, cur
        if prev:
            self.call_from_thread(self.show, cur, m, finds)

    def show(self, cur, m, finds):
        h = self.h; sg = lambda q: self.query_one(q)
        h["ava"].append(min(m["ava_cpu"], 800)); h["gpu"].append(m["gpu"]); h["npu"].append(min(m["cdsp_irq"], 500))
        h["page"].append(m["swapin"] + m["swapout"]); h["temp"].append(m.get("cpu_max_c", 0))
        ph = m.get("phase", "IDLE")
        b = Text(" %s " % ph, style="bold white on " + PHASE_COL.get(ph, "grey50")); b.append("  " + PHASE_WHY.get(ph, ""), style="bold")
        b.append("\n")
        for p in (m.get("phase_history") or [])[-90:]:
            b.append("▇", style=PHASE_COL.get(p, "grey50"))
        b.append("  timeline: grey idle, orange prefill, green decode, red paging/throttled", style="dim")
        sg("#badge").update(b)
        t = Text()
        for i in range(8):
            k = "cpu%d" % i; fi = m["freqs"].get(k, {})
            t.append_text(bar(k, m["cpu"].get(k, 0), "%d/%d MHz (%d%%)" % (fi.get("cur_mhz", 0), fi.get("max_mhz", 0), 100 * fi.get("ratio", 0)))); t.append("\n")
        t.append("Ava %.0f%% of a core (%.1f cores)  rss %s MB  swapped %s MB" %
                 (m["ava_cpu"], m["ava_cpu"] / 100, cur["proc"].get("VmRSS", "-"), cur["proc"].get("VmSwap", "-")), style="bold")
        sg("#cpu").update(t)
        rf = m.get("roofline", {}); sc = rf.get("scores", {}); dom = rf.get("dominant", "balanced")
        lt = Text()
        for k in ("compute", "memory", "thermal", "paging"):
            lt.append_text(bar(k + (" ◀" if k == dom else ""), sc.get(k, 0), c=("bold " + col(sc.get(k, 0))) if k == dom else col(sc.get(k, 0)))); lt.append("\n")
        lt.append("dominant: %s" % dom, style="bold")
        sg("#limits").update(lt)
        sg("#gpu").update(bar("busy", m["gpu"], "  " + "  ".join("%.0f°C" % v for k, v in cur["T"].items() if k.startswith("gpuss"))))
        sg("#npu").update(Text.assemble(bar("cdsp", min(m["cdsp_irq"], 500) / 5, "%.0f IRQ/s" % m["cdsp_irq"]), "\n",
                                        ("true NPU util is root-only; nsp: " + "  ".join("%.0f°C" % v for k, v in cur["T"].items() if k.startswith("nsp")), "dim")))
        mt = cur["mem"].get("MemTotal", 1); ma = cur["mem"].get("MemAvailable", 0)
        st = cur["mem"].get("SwapTotal", 0); sf = cur["mem"].get("SwapFree", 0)
        pg = m["swapin"] + m["swapout"]
        mem = Text(); mem.append_text(bar("ram", 100 * (mt - ma) / mt, "%d/%d MB  avail %d" % (mt - ma, mt, ma))); mem.append("\n")
        mem.append_text(bar("swap", 100 * (st - sf) / max(st, 1), "%d/%d MB" % (st - sf, st))); mem.append("\n")
        mem.append("paging in %.0f out %.0f pg/s  majflt %.0f/s  stalls %.1f/s" % (m["swapin"], m["swapout"], m["majflt"], m["stall"]),
                   style="red" if pg > 1500 else "")
        sg("#mem").update(mem)
        mx = m.get("cpu_max_c", 0); tw = list(h["temp"])[-N:]
        tx = Text.assemble(bar("cpu max", min(mx, 100), "%.1f °C (window %.0f-%.0f)" % (mx, min(tw), max(tw))), "\n",
                           bar("ddr", min(cur["T"].get("ddr", 0), 100), "%.1f °C" % cur["T"].get("ddr", 0)), "\n",
                           bar("batt", min(cur["T"].get("battery", 0), 100), "%.1f °C" % cur["T"].get("battery", 0)))
        sg("#temp").update(tx)
        for sid, key in (("s_ava", "ava"), ("s_gpu", "gpu"), ("s_npu", "npu"), ("s_page", "page"), ("s_temp", "temp")):
            sg("#" + sid).data = list(h[key])
        tb = sg("#threads"); tb.clear()
        for name, g in sorted((m.get("thread_groups") or {}).items(), key=lambda kv: -kv[1].get("cpu_pct", 0)):
            if g.get("cpu_pct", 0) >= 1:
                cores = g.get("cores", [])
                flag = "  ◀ eff cores only" if g.get("on_eff_only") else ""
                tb.add_row("%s (%d thr)" % (name, g.get("count", 0)), "%.0f" % g["cpu_pct"],
                           ",".join("cpu%d" % c for c in cores[:6]), "/".join(g.get("clusters", [])) + flag)
        v = Text(); worst = "green"
        for f in finds:
            key = next((k for k in ADVICE if f.startswith(k)), "no bottleneck"); c, why = ADVICE[key]
            if c == "red" or (c == "yellow" and worst == "green"):
                worst = c
            v.append("● %s\n" % f, style="bold " + c); v.append("   → %s\n" % why, style="dim")
        box = sg("#verdict"); box.update(v); box.styles.border = ("heavy", worst)


if __name__ == "__main__":
    Dash().run()
