"""Run a FUNWAVE case in restartable segments, so a long run survives a machine restart or sleep.

Usage:
    python -m models.funwave.run_segments runs/funwave/gate/ebb_d290_t14_h3 --ends 400 800 1300 \
        --exe ~/funwave/build/funwave--mpif90-parallel-single --np 8

Each segment runs from the previous end to its own end in seg_<k>/. Between segments the full state
(surface, velocities, wet/dry mask) is written and read back with FUNWAVE's INI_UVZ hot start, so the
run continues where it stopped. The last segment carries the wave statistics and the animation frames
(set in input.txt by setup_spot.py) and is linked to <run>/output for pipeline/pack_web.py.
Re-running the command skips finished segments and restarts an interrupted one from its beginning.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess


def set_keys(text: str, kv: dict) -> str:
    for k, v in kv.items():
        pat = re.compile(rf"^\s*{k}\s*=.*$", re.M)
        line = f"{k} = {v}"
        text = pat.sub(line, text) if pat.search(text) else text + line + "\n"
    return text


def done(seg: pathlib.Path) -> bool:
    log = seg / "log.txt"
    return log.exists() and "Normal Termination" in log.read_text(errors="ignore")


def saved_time(seg: pathlib.Path) -> float:
    """Model time of the last field FUNWAVE wrote (a time step past the nominal end)."""
    t = re.findall(r"PRINTING FILE NO\.\s+\d+\s+TIME/TOTAL:\s+([\d.]+)", (seg / "log.txt").read_text(errors="ignore"))
    return float(t[-1])


def last(seg: pathlib.Path, var: str) -> pathlib.Path:
    files = sorted((seg / "output").glob(f"{var}_[0-9]*"))
    if not files:
        raise SystemExit(f"{seg}: no {var} output to restart from")
    return files[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ends", type=float, nargs="+", required=True, help="segment end times, s; last = TOTAL_TIME")
    ap.add_argument("--exe", default=shutil.which("funwave--mpif90-parallel-single") or "funwave")
    ap.add_argument("--np", type=int, default=4)
    ap.add_argument("--mpirun", default=shutil.which("mpirun") or "mpirun")
    a = ap.parse_args()

    rd = pathlib.Path(a.run).resolve()
    base = (rd / "input.txt").read_text()
    start = 0.0
    for k, end in enumerate(a.ends):
        seg = rd / f"seg_{k}"
        final = k == len(a.ends) - 1
        if done(seg):
            print(f"segment {k} ({start:.0f}-{end:.0f} s) done already")
            start = end
            continue
        if seg.exists():
            shutil.rmtree(seg)
        (seg / "output").mkdir(parents=True)
        os.symlink(rd / "depth.txt", seg / "depth.txt")
        kv = {"TOTAL_TIME": f"{end:.1f}", "RESULT_FOLDER": "output/"}
        if not final:  # only write the state at the end of the segment
            kv.update(PLOT_START_TIME=f"{end - 0.5:.1f}", PLOT_INTV=f"{end:.1f}", U="T", V="T", MASK="T",
                      WaveHeight="F", Umean="F", Vmean="F", ETAmean="F")
        else:
            kv.update(U="T", V="T")
        if k > 0:
            prev = rd / f"seg_{k - 1}"
            for var, key in (("eta", "ETA_FILE"), ("u", "U_FILE"), ("v", "V_FILE"), ("mask", "MASK_FILE")):
                shutil.copy(last(prev, var), seg / f"init_{var}.txt")
                kv[key] = f"init_{var}.txt"
            start = saved_time(prev)
            kv.update(INI_UVZ="T", HotStartTime=f"{start:.3f}")
        (seg / "input.txt").write_text(set_keys(base, kv))
        print(f"segment {k}: {start:.0f}-{end:.0f} s", flush=True)
        with open(seg / "log.txt", "w") as log:
            subprocess.run([a.mpirun, "--oversubscribe", "-np", str(a.np), a.exe, "input.txt"], cwd=seg,
                           stdout=log, stderr=subprocess.STDOUT)
        if not done(seg):
            raise SystemExit(f"segment {k} failed, see {seg / 'log.txt'}")
        start = end
    out = rd / "output"
    if out.is_symlink() or out.exists():
        out.unlink() if out.is_symlink() else shutil.rmtree(out)
    out.symlink_to(rd / f"seg_{len(a.ends) - 1}" / "output")
    print("all segments done ->", out)


if __name__ == "__main__":
    main()
