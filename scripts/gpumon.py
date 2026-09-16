#!/usr/bin/env python3
"""gpumon.py - Task-Manager-style CPU / RAM / GPU monitor for Linux training boxes.

Works WITHOUT working NVML/nvidia-smi:
  CPU/RAM/disk/net/top-processes via psutil,
  GPU temps via driver sysfs (hwmon),
  training-process VRAM + progress tailed from the notebook's train-log CSVs.
If NVML is healthy (or `pip install nvidia-ml-py` after the reboot),
per-GPU utilization / VRAM / power show up automatically.

Usage:
    pip install psutil                # once  (conda: conda install -c conda-forge psutil)
    python gpumon.py [outputs_dir]    # default: ./outputs_clip4clip_3080ti
Ctrl+C to quit.
"""
import csv
import glob
import os
import subprocess
import sys
import time
from datetime import datetime

try:
    import psutil
except ImportError:
    sys.exit("Need psutil first:  pip install psutil")

REFRESH = 1.0
BAR_W = 28
ARGS = [a for a in sys.argv[1:] if not a.startswith("-")]
if any(a in ("-h", "--help") for a in sys.argv[1:]):
    sys.exit("Usage: python gpumon.py [outputs_dir] [--once]\n"
             "  outputs_dir default: ./outputs_clip4clip_3080ti   --once: print one screen and exit")
ONCE = "--once" in sys.argv[1:]
OUTDIR = ARGS[0] if ARGS else os.path.join(os.getcwd(), "outputs_clip4clip_3080ti")


def bar(pct, w=BAR_W):
    try:
        pct = float(pct)
    except (TypeError, ValueError):
        return "[" + "?" * w + "]"
    pct = max(0.0, min(100.0, pct))
    f = int(pct / 100.0 * w)
    return "[" + "#" * f + "-" * (w - f) + "] %5.1f%%" % pct


def read(path, default=None):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except Exception:
        return default


def fmt_gb(b):
    return "%.1fG" % (b / 1e9)


# ---------- GPUs (NVML-free discovery) ----------
def nvidia_gpus():
    """Return [{'pci': addr, 'name': str}] for NVIDIA display controllers."""
    names = {}
    try:
        out = subprocess.run(["lspci", "-mm", "-d", "10de:"],
                             capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            parts = [p.strip('"') for p in line.split('"') if p.strip()]
            # lspci -mm: Slot<TAB>"Class"<TAB>"Vendor"<TAB>"Device"...
            if len(parts) >= 4 and "VGA" in parts[1]:
                names[parts[0]] = parts[3]
    except Exception:
        pass
    gpus = []
    for d in sorted(glob.glob("/sys/bus/pci/devices/*")):
        if read(os.path.join(d, "vendor")) == "0x10de" and \
                (read(os.path.join(d, "class"), "") or "").startswith("0x03"):
            addr = os.path.basename(d)
            # lspci slot may omit the domain (01:00.0 vs 0000:01:00.0): match by suffix
            name = next((v for k, v in names.items()
                         if addr.endswith(k) or k.endswith(addr)), "NVIDIA GPU")
            gpus.append({"pci": addr, "name": name})
    return gpus


def hwmon_temps():
    """Return {pci_addr: temp_c} from driver sysfs (no NVML needed)."""
    out = {}
    # primary: per-GPU hwmon directly under its PCI device
    for d in sorted(glob.glob("/sys/bus/pci/devices/*")):
        addr = os.path.basename(d)
        for tf in sorted(glob.glob(os.path.join(d, "hwmon", "hwmon*", "temp1_input"))):
            t = read(tf)
            try:
                out[addr] = int(t) / 1000.0
                break
            except (TypeError, ValueError):
                pass
    # backup: class-level scan for name == nvidia
    for hm in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        if (read(os.path.join(hm, "name")) or "").lower() != "nvidia":
            continue
        dev = os.path.join(hm, "device")
        key = os.path.basename(os.path.realpath(dev)) if os.path.exists(dev) else hm
        t = read(os.path.join(hm, "temp1_input"))
        try:
            out.setdefault(key, int(t) / 1000.0)
        except (TypeError, ValueError):
            pass
    return out


def nvml_snapshot(n):
    """Full per-GPU stats if NVML works, else None (never raises)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        if pynvml.nvmlDeviceGetCount() < n:
            return None
        snap = []
        for i in range(n):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
            except Exception:
                util = None
            try:
                temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:
                temp = None
            snap.append({"util": util, "temp": temp,
                         "mem_used": mem.used, "mem_total": mem.total})
        return snap
    except Exception:
        return None


def sys_temps():
    """Board (acpitz) + hottest CPU core (coretemp) from sysfs. Never raises."""
    board, pkg = None, None
    try:
        for hm in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
            nm = (read(os.path.join(hm, "name")) or "").lower()
            if nm == "acpitz" and board is None:
                for tf in sorted(glob.glob(os.path.join(hm, "temp1_input"))):
                    try:
                        board = int(read(tf)) / 1000.0
                        break
                    except (TypeError, ValueError):
                        pass
            elif nm == "coretemp":
                for tf in sorted(glob.glob(os.path.join(hm, "temp*_input"))):
                    try:
                        t = int(read(tf)) / 1000.0
                        pkg = t if pkg is None else max(pkg, t)
                    except (TypeError, ValueError):
                        pass
    except Exception:
        pass
    return board, pkg


# ---------- training progress from notebook CSVs ----------
def training_status(outdir):
    """Tail newest *_train_log.csv. Returns dict or None. Never raises."""
    try:
        logs = sorted(glob.glob(os.path.join(outdir, "*_train_log.csv")), key=os.path.getmtime)
        if not logs:
            return None
        latest = logs[-1]
        with open(latest) as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            return None
        r = rows[-1]
        gpus = {}
        for k, v in r.items():
            if k.startswith("gpu") and k.endswith("_mem_gb"):
                gpus.setdefault(k.split("_")[0], {})["mem"] = v
            elif k.startswith("gpu") and k.endswith("_temp_c"):
                gpus.setdefault(k.split("_")[0], {})["temp"] = v
        return {"run": r.get("run", os.path.basename(latest)),
                "epoch": r.get("epoch", "?"), "loss": r.get("loss", "?"),
                "age_s": time.time() - os.path.getmtime(latest), "gpus": gpus}
    except Exception:
        return None


def main():
    gpus = nvidia_gpus()
    print("gpumon: %d NVIDIA GPU(s), outputs: %s (Ctrl+C quits)" % (len(gpus), OUTDIR))
    time.sleep(1.2)
    # prime per-process cpu readings
    for p in psutil.process_iter(["pid", "name"]):
        try:
            p.cpu_percent()
        except Exception:
            pass
    net0 = psutil.net_io_counters()
    t0 = time.time()
    while True:
        time.sleep(REFRESH)
        now = datetime.now().strftime("%H:%M:%S")
        cpu_all = psutil.cpu_percent()
        cores = psutil.cpu_percent(percpu=True)
        try:
            freq = psutil.cpu_freq().current / 1000.0
        except Exception:
            freq = 0.0
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        du = psutil.disk_usage("/")
        net1 = psutil.net_io_counters()
        dt = max(0.1, time.time() - t0)
        dn = (net1.bytes_recv - net0.bytes_recv) / dt / 1e6
        up = (net1.bytes_sent - net0.bytes_sent) / dt / 1e6
        net0, t0 = net1, time.time()

        temps = hwmon_temps()
        board_t, pkg_t = sys_temps()
        nvml = nvml_snapshot(len(gpus)) if gpus else None
        train = training_status(OUTDIR)
        tmem = (train or {}).get("gpus", {})

        L = []
        L.append("=== gpumon  %s  |  %s CPUs @ %.2fGHz%s  |  %d GPU(s) ==="
                 % (now, psutil.cpu_count(), freq,
                    "".join(x for x in [
                        " pkg %sC" % pkg_t if pkg_t is not None else "",
                        " board %sC" % board_t if board_t is not None else ""]),
                    len(gpus)))
        L.append("CPU  %s" % bar(cpu_all))
        per = " ".join("%2d:%s" % (i, "#" * int(c / 12.5)) for i, c in enumerate(cores))
        L.append("core %s   (each # ~= 12%%)" % per)
        L.append("RAM  %s  %s/%s  |  Swap %s"
                 % (bar(vm.percent), fmt_gb(vm.used), fmt_gb(vm.total), bar(sw.percent)))
        L.append("Disk %s  %s/%s  |  Net dn %.1f MB/s up %.1f MB/s"
                 % (bar(du.percent), fmt_gb(du.used), fmt_gb(du.total), dn, up))
        L.append("-" * 78)
        if not gpus:
            L.append("No NVIDIA GPUs found in PCI sysfs.")
        for i, g in enumerate(gpus):
            if nvml and i < len(nvml) and nvml[i]["util"] is not None:
                n = nvml[i]
                L.append("GPU%d %-22.22s util %s temp %sC  VRAM %s/%s"
                         % (i, g["name"], bar(n["util"], 14),
                            n["temp"] if n["temp"] is not None else "?",
                            fmt_gb(n["mem_used"]), fmt_gb(n["mem_total"])))
            else:
                t = next((v for k, v in temps.items()
                          if k.endswith(g["pci"]) or g["pci"].endswith(k)), None)
                if t is None:
                    t = tmem.get("gpu%d" % i, {}).get("temp")
                m = tmem.get("gpu%d" % i, {}).get("mem")
                extra = ""
                if train and m:
                    extra = " | train %s ep%s loss %s (%ds ago)" % (
                        train["run"], train["epoch"], train["loss"], int(train["age_s"]))
                L.append("GPU%d %-22.22s temp %sC  train-proc VRAM %sG%s  [NVML down: no util%%]"
                         % (i, g["name"], t if t is not None else "?",
                            m if m else "?", extra))
        L.append("-" * 78)
        procs = []
        for p in psutil.process_iter(["pid", "name", "memory_percent"]):
            try:
                procs.append((p.cpu_percent(), p.info["memory_percent"] or 0,
                              p.info["pid"], (p.info["name"] or "?")[:28]))
            except Exception:
                pass
        procs.sort(reverse=True)
        L.append("  %CPU  %MEM  PID      NAME")
        for c, m, pid, name in procs[:8]:
            L.append("  %5.1f %5.1f  %-8d %s" % (c, m, pid, name))
        sys.stdout.write("\033[2J\033[H" + "\n".join(L) + "\n")
        sys.stdout.flush()
        if ONCE:
            break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ngpumon stopped.")
