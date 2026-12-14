"""
Runs the whole extrapolation pipeline from start to end:

  1. extrapolation_study.py    -- trains and selects the models (stages 1-5), predicts 7-10 wt%,
                                  writes results_extrapolation/run_<timestamp>/ (about 1.5 h)
  2. real_vs_extrapolation.py  -- real data vs. extrapolation, best composition of each, comparison
                                  (reads that run, a few seconds)

pytorch_ablation_study.py is not run on its own: extrapolation_study.py imports it as a library.

Usage (Python 3.12, which has torch and numpy):
  py -3.12 run_all.py                         full run
  py -3.12 run_all.py --reuse-stage1 <run>    skip stage 1, reuse it from an earlier run folder
  py -3.12 run_all.py --quick                 5-epoch pipeline check (numbers are meaningless)
  py -3.12 run_all.py --only-compare [<run>]  step 2 only, on <run> or the newest run
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_extrapolation")


PYTHON_312 = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Python\Python312\python.exe")


def check_python():
    """If this Python lacks a needed package (e.g. VS Code started Anaconda's Python),
    restart this script with Python 3.12, which has them all."""
    missing = []
    for mod in ("numpy", "pandas", "matplotlib", "sklearn", "torch"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if not missing:
        return
    candidates = [PYTHON_312]
    try:
        candidates.insert(0, subprocess.check_output(["py", "-3.12", "-c", "import sys; print(sys.executable)"],
                                                     text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    for exe in candidates:
        if os.path.isfile(exe) and os.path.normcase(exe) != os.path.normcase(sys.executable):
            print(f"{sys.executable} is missing {', '.join(missing)}; restarting with {exe}", flush=True)
            sys.exit(subprocess.call([exe, os.path.abspath(__file__), *sys.argv[1:]], cwd=HERE))
    sys.exit(f"This Python ({sys.executable}) is missing: {', '.join(missing)}, and Python 3.12 was not found.\n"
             "Run with Python 3.12 instead:  py -3.12 run_all.py")


def runs():
    """Run folders; --quick runs are named quick_<timestamp> so they never pass for real runs."""
    if not os.path.isdir(RESULTS):
        return set()
    return set(d for d in os.listdir(RESULTS) if d.startswith(("run_", "quick_")))


def step(title, args, env=None):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)
    t0 = time.time()
    code = subprocess.call([sys.executable, *args], cwd=HERE, env=env)
    if code != 0:
        sys.exit(f"\nStopped: '{' '.join(args)}' failed with exit code {code}.")
    print(f"-- done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser(description="Run the extrapolation pipeline from start to end.")
    p.add_argument("--reuse-stage1", metavar="RUN", help="earlier run folder whose stage 1 is reused")
    p.add_argument("--quick", action="store_true", help="5-epoch pipeline check; numbers are meaningless")
    p.add_argument("--only-compare", nargs="?", const="", metavar="RUN",
                   help="only real data vs. extrapolation, on RUN (default: newest run)")
    a = p.parse_args()
    check_python()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    if a.only_compare is not None:
        step("Real data vs. extrapolation", ["real_vs_extrapolation.py"] + ([a.only_compare] if a.only_compare else []))
        return

    env = dict(os.environ)
    env.pop("EXTRAP_REUSE_STAGE1", None)
    env.pop("EXTRAP_QUICK", None)
    if a.reuse_stage1:
        path = a.reuse_stage1 if os.path.isabs(a.reuse_stage1) else os.path.join(RESULTS, a.reuse_stage1)
        if not os.path.isfile(os.path.join(path, "stage1_architecture_activation.csv")):
            sys.exit(f"No stage1_architecture_activation.csv in {path}")
        env["EXTRAP_REUSE_STAGE1"] = path
    if a.quick:
        env["EXTRAP_QUICK"] = "1"

    before = runs()
    step("Step 1 of 2: model selection and predictions (extrapolation_study.py)", ["extrapolation_study.py"], env)
    new = sorted(runs() - before)
    if not new:
        sys.exit("Stopped: extrapolation_study.py did not create a new run folder.")
    run = new[-1]
    step(f"Step 2 of 2: real data vs. extrapolation on {run} (real_vs_extrapolation.py)",
         ["real_vs_extrapolation.py", run])
    out = os.path.join(RESULTS, run)
    print(f"\nAll done. Results: {out}\n"
          f"  Model study report      : {os.path.join(out, 'extrapolation_results.md')}\n"
          f"  Real vs. extrapolation  : {os.path.join(out, 'real_vs_extrapolation', 'real_vs_extrapolation.md')}")


if __name__ == "__main__":
    main()
