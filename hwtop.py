#!/usr/bin/env python3
"""btop-style live CPU/GPU/NPU(NSP) view for an Android phone over adb. q to quit.
Usage: hwtop.py [serial] [--once]
Example: ANDROID_SERIAL=abc123 hwtop.py --once"""
import subprocess, sys, time, curses, os
S = next((a for a in sys.argv[1:] if not a.startswith("--")), os.environ.get("ANDROID_SERIAL", ""))
ONCE = "--once" in sys.argv
REMOTE = r'''
head -9 /proc/stat | grep ^cpu
echo "G $(cat /sys/class/kgsl/kgsl-3d0/gpubusy 2>/dev/null)"
for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "F $(basename $c) $(cat $c/cpufreq/scaling_cur_freq) $(cat $c/cpufreq/cpuinfo_max_freq)"; done
for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type); case "$t" in nsp*|gpuss*|cpu-*|battery) echo "T $t $(cat $z/temp)";; esac; done
grep -E "^(MemTotal|MemAvailable)" /proc/meminfo
'''
def sample():
    adb_cmd = ["adb"]
    if S:
        adb_cmd += ["-s", S]
    adb_cmd += ["shell", REMOTE]
    o = subprocess.run(adb_cmd,capture_output=True,text=True,timeout=8).stdout
    d = {"stat":{}, "F":{}, "T":{}, "G":(0,1), "mem":{}}
    for l in o.splitlines():
        p = l.split()
        if not p: continue
        if p[0].startswith("cpu") and p[0]!="cpu" or p[0]=="cpu":
            v=list(map(int,p[1:9])); d["stat"][p[0]]=(sum(v), v[3]+v[4])
        elif p[0]=="G" and len(p)==3: d["G"]=(int(p[1]),max(int(p[2]),1))
        elif p[0]=="F": d["F"][p[1]]=(int(p[2])//1000,int(p[3])//1000)
        elif p[0]=="T": d["T"][p[1]]=int(p[2])/1000
        elif p[0] in("MemTotal:","MemAvailable:"): d["mem"][p[0]]=int(p[1])//1024
    return d
def bar(p,w=24):
    n=int(round(p/100*w)); return "█"*n+"░"*(w-n)
def lines(cur,prev):
    L=[]
    L.append(("ANDROID hwtop  %s   %s"%(S,time.strftime("%T")),0))
    tot=cur["stat"].get("cpu"); L.append(("── CPU ─────────────────────────────",1))
    for k in sorted([k for k in cur["stat"] if k!="cpu"],key=lambda x:int(x[3:])):
        u=0
        if prev and k in prev["stat"]:
            dt=cur["stat"][k][0]-prev["stat"][k][0]; di=cur["stat"][k][1]-prev["stat"][k][1]
            u=100*(dt-di)/dt if dt>0 else 0
        f,m=cur["F"].get(k,(0,1))
        L.append(("%-5s %s %3.0f%%  %4d/%d MHz"%(k,bar(u),u,f,m),0))
    L.append(("── GPU Adreno 810 ──────────────────",1))
    b,t=cur["G"]; g=100*b/t
    L.append(("busy  %s %3.0f%%"%(bar(g),g),0))
    for k,v in cur["T"].items():
        if k.startswith("gpuss"): L.append(("%-9s %5.1f °C"%(k,v),0))
    L.append(("── NPU Hexagon NSP (temp only) ─────",1))
    for k,v in cur["T"].items():
        if k.startswith("nsp"): L.append(("%-9s %s %5.1f °C"%(k,bar(min(v,100),16),v),0))
    L.append(("── MEM / TEMP ──────────────────────",1))
    mt=cur["mem"].get("MemTotal:",1); ma=cur["mem"].get("MemAvailable:",0)
    L.append(("mem   %s %d/%d MB"%(bar(100*(mt-ma)/mt),mt-ma,mt),0))
    cpuT=[v for k,v in cur["T"].items() if k.startswith("cpu-")]
    if cpuT: L.append(("cpu max %.1f °C   batt %.1f °C"%(max(cpuT),cur["T"].get("battery",0)),0))
    return L
def main(scr):
    curses.curs_set(0); curses.start_color(); curses.use_default_colors()
    curses.init_pair(1,curses.COLOR_CYAN,-1); scr.timeout(1000)
    prev=None
    while True:
        try: cur=sample()
        except Exception as e: scr.erase(); scr.addstr(0,0,"adb error: %s"%e); scr.refresh(); 
        else:
            scr.erase(); h,w=scr.getmaxyx()
            for i,(s,a) in enumerate(lines(cur,prev)[:h-1]):
                scr.addnstr(i,0,s,w-1,curses.color_pair(1)|curses.A_BOLD if a else 0)
            scr.refresh(); prev=cur
        if scr.getch() in (ord('q'),27): break
if ONCE:
    a=sample(); time.sleep(1); b=sample()
    print("\n".join(s for s,_ in lines(b,a)))
else: curses.wrapper(main)
