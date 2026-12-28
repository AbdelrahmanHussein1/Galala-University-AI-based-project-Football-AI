"""Writes the laptop's load to health.csv every 10 s, flushed to disk, so that a freeze leaves its last seconds behind."""
import csv, ctypes, os, subprocess, sys, time
from pathlib import Path
import psutil

OUT = Path(__file__).with_name("health.csv")
NAMES = ("time", "cpu_pct", "free_gb", "commit_pct", "gpu_temp", "gpu_util", "gpu_w", "gpu_mb", "players", "unity", "python", "biggest")


class Memory(ctypes.Structure):                              # MEMORYSTATUSEX
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("phys", "phys_free", "commit", "commit_free", "virt", "virt_free", "ext")]


def commit_pct():
    m = Memory(length=ctypes.sizeof(Memory))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(100 * (1 - m.commit_free / m.commit), 1)


def row():
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().split(", ")
    except Exception as e:                                   # the GPU not answering is itself worth a line
        gpu = [type(e).__name__, "", "", ""]
    players = unity = python = 0
    big = (0, "")
    for p in psutil.process_iter(["name", "memory_info"]):
        n, m = p.info["name"] or "", p.info["memory_info"]
        players += n.startswith(("Motor", "MatchEval", "HumanoidMatch"))
        unity += n == "Unity.exe"
        python += n == "python.exe"
        if m and m.rss > big[0]:
            big = (m.rss, n)
    v = psutil.virtual_memory()
    return [time.strftime("%Y-%m-%d %H:%M:%S"), psutil.cpu_percent(), round(v.available / 2**30, 2), commit_pct(), *(gpu + [""] * 4)[:4],
            players, unity, python, f"{big[1]} {big[0] / 2**30:.1f}"]


psutil.cpu_percent()
end = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else float("inf")
while time.time() < end:
    time.sleep(10)
    if OUT.exists() and OUT.stat().st_size > 20e6:
        OUT.replace(OUT.with_suffix(".old.csv"))
    new = not OUT.exists()
    with OUT.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(NAMES)
        w.writerow(row())
        f.flush()
        os.fsync(f.fileno())
