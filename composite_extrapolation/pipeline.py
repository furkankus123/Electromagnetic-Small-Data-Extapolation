"""
Started by run_pipeline.bat. Without an argument it does everything by itself:
  * if the model queue is already running: shows its progress;
  * otherwise starts (or resumes) it in the background -- models 0-4 one after another on
    the GPU, each saving a checkpoint every 30 min, then the comparison -- and shows progress.
Closing the window does not stop the queue. When the queue has finished, the window prints the
result and where the comparison is.

Optional commands (run_pipeline.bat <command>): status, compare, predict, stop.
retrain_all.bat (= pipeline.py retrain): retrain every model from scratch, e.g. after the data changed.
"""
import json
import os
import re
import subprocess
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_extrapolation")
STATE = os.path.join(RESULTS, "queue_state.json")
LOG = os.path.join(HERE, "queue.log")
PIDFILE = os.path.join(HERE, "queue.pid")
COMPARISON = os.path.join(RESULTS, "model_comparison", "model_comparison.md")
PY = sys.executable
sys.path.insert(0, HERE)
from model_configs import MODEL_CONFIGS      # noqa: E402

SEC_PER_CONFIG = 63          # measured on this PC (RTX 4070), one seed
STAGE1, STAGE2, STAGE3 = 42, 56, 4


# ---------------------------------------------------------------------------
def queue_pid():
    try:
        pid = int(open(PIDFILE).read().strip())
    except (OSError, ValueError):
        return None
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
    return pid if "python" in out.lower() else None


def state():
    try:
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def all_done():
    st = state()
    return all(st.get(m, {}).get("status") == "done" for m in MODEL_CONFIGS)


def start():
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    log = open(LOG, "a", encoding="utf-8")
    log.write(f"\n===== queue started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    log.flush()
    p = subprocess.Popen([PY, "-u", "run_queue.py"], cwd=HERE, env=env, stdout=log,
                         stderr=open(os.path.join(HERE, "queue.err"), "a"), creationflags=flags)
    open(PIDFILE, "w").write(str(p.pid))
    return p.pid


def status():
    st, pid = state(), queue_pid()
    log = open(LOG, encoding="utf-8", errors="replace").read() if os.path.isfile(LOG) else ""
    current = None
    for m in re.findall(r"\] (model_\S+): (?:started|resumed)", log):
        current = m
    left_s = 0.0
    lines = []
    for name, cfg in MODEL_CONFIGS.items():
        s = st.get(name, {})
        if s.get("status") == "done":
            lines.append(f"  done     {name:32s} {s.get('minutes', '?'):>6} min")
            continue
        if name == "model_0_baseline":
            lines.append(f"  waiting  {name}")
            continue
        n_act, n_arch, n_grp = 7, 3, len(cfg.get("groups", [0, 0]))
        n_loss = len(cfg.get("losses", [0, 0, 0, 0]))
        n_exp = n_grp * ((0 if cfg.get("reuse_stage1_from") else n_arch * n_act) + n_act * n_loss)
        sec = SEC_PER_CONFIG * cfg["seeds"] * (5 if cfg.get("per_property") else 1)   # per printed line
        if pid and name == current:
            part = log[max(log.rfind(f"] {name}: started"), log.rfind(f"] {name}: resumed")):]
            times = [int(t) for t in re.findall(r"\((\d+)s\)\n", part)]
            resumed = re.findall(r"Resuming from checkpoint: (\d+) configurations", part)
            done = len(times) + (int(resumed[-1]) if resumed else 0)
            per = sum(times[-10:]) / len(times[-10:]) if times else sec
            left = max(n_exp - done, 0) * per + 2 * n_grp * per + 300
            left_s += left
            lines.append(f"  RUNNING  {name:32s} {min(done, n_exp)}/{n_exp} configurations, ~{left / 60:.0f} min left")
        else:
            est = 600 if cfg.get("script") else (n_exp + 2 * n_grp) * sec + 300
            left_s += est
            tag = "FAILED  " if s.get("status") == "failed" else "waiting "
            lines.append(f"  {tag} {name:32s} ~{est / 60:.0f} min")
    print(f"Queue: {'RUNNING (process %d)' % pid if pid else 'not running'}")
    print("\n".join(lines))
    if pid:
        eta = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + left_s))
        print(f"Estimated time left: {left_s / 3600:.1f} h (finishes about {eta}).")


def watch(pid):
    """Shows the log live until the queue process ends."""
    print(f"\nLive progress (closing this window does NOT stop the queue):\n{'-' * 78}")
    while not os.path.isfile(LOG):
        time.sleep(1)
    with open(LOG, encoding="utf-8", errors="replace") as f:
        print("".join(f.readlines()[-15:]), end="", flush=True)
        last_status = time.time()
        while True:
            line = f.readline()
            if line:
                print(line, end="", flush=True)
                continue
            if queue_pid() != pid:
                break
            if time.time() - last_status > 1800:          # a short summary every 30 min
                print("-" * 78)
                status()
                print("-" * 78, flush=True)
                last_status = time.time()
            time.sleep(2)
    print("-" * 78)
    finish_message()


def finish_message():
    status()
    if all_done():
        print("\nALL MODELS FINISHED.")
    if os.path.isfile(COMPARISON):
        print(f"Comparison of all models: {COMPARISON}")


def auto():
    pid = queue_pid()
    if pid:
        print("The queue is already running.")
    elif all_done():
        print("Every model is already finished; nothing to do.")
        print("(To run everything again, delete results_extrapolation\\queue_state.json.)")
        finish_message()
        return
    else:
        st = state()
        todo = [m for m in MODEL_CONFIGS if st.get(m, {}).get("status") != "done"]
        pid = start()
        print(f"Queue started in the background (process {pid}): {', '.join(todo)}.")
        print("Unfinished models continue from their last checkpoint (saved every 30 min).")
        time.sleep(3)
    status()
    watch(pid)


def retrain():
    """Retrain every model from scratch (e.g. after the data file changed), then all reports.
    Earlier results are kept: the old queue_state.json is archived and older run folders are
    ignored, not deleted. Resumable like 'auto': start it again after an interruption."""
    pid = queue_pid()
    if pid:
        print("The queue is already running; showing its progress.")
        status()
        watch(pid)
        return
    st = state()
    if "_since" in st and not all_done():
        print(f"A retraining started on {st['_since']} is unfinished: continuing it.")
    else:
        print("This retrains ALL models from scratch on the current composite_dataset_extended.csv,")
        print("one after another on the GPU: about 17-18 hours. Earlier results are kept, not overwritten.")
        print("With unchanged data the results will be identical to the existing ones.")
        if input("Start? [y/N] ").strip().lower() != "y":
            print("Not started.")
            return
        if os.path.isfile(STATE):
            arch = os.path.join(RESULTS, f"queue_state_before_{time.strftime('%Y-%m-%d_%H-%M-%S')}.json")
            os.replace(STATE, arch)
            print(f"Previous queue state archived to {os.path.basename(arch)}")
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump({"_since": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    pid = start()
    print(f"Retraining started in the background (process {pid}). Checkpoints every 30 min; closing this "
          "window does not stop it. If the PC restarts, run retrain_all.bat again to continue.")
    time.sleep(3)
    status()
    watch(pid)


def compare():
    subprocess.call([PY, "compare_models.py", "--state", STATE], cwd=HERE)


def _weights_folders():
    out = []
    for root, dirs, files in os.walk(HERE):
        if "manifest.json" in files and os.path.basename(os.path.dirname(root)) == "weights":
            out.append(root)
    return sorted(out)


def predict():
    import load_saved_model as lsm
    folders = _weights_folders()
    if not folders:
        print("No saved models found.")
        return
    for k, f in enumerate(folders, 1):
        print(f"  {k:2d}. {os.path.relpath(f, HERE)}")
    try:
        f = folders[int(input("Model number: ")) - 1]
        phase = input("Magnetic phase (Fe / FeMnSi / FeNiCo / none) [Fe]: ").strip() or "Fe"
        cnt = float(input("CNT wt% [0]: ").strip() or 0)
        gra = float(input("Graphene wt% [0]: ").strip() or 0)
    except (ValueError, IndexError, EOFError):
        print("Invalid input.")
        return
    ens = lsm.SavedEnsemble(f)
    mean, sd = ens.predict_composition(phase, cnt, gra)
    m = ens.meta
    print(f"\n{m['model']} | {m['group']} | {m['pair']}: {m['architecture']} + {m['activation']}, loss {m['loss']}")
    print(f"Composition: epoxy + {phase} 1 wt% + CNT {cnt:g} wt% + graphene {gra:g} wt%")
    for t, mu, s in zip(ens.targets, mean, sd):
        print(f"  {lsm.ab.pretty(t):24s} {mu:8.2f}  [{mu - 1.96 * s:.2f}, {mu + 1.96 * s:.2f}]")
    if max(cnt, gra) > 7:
        print("  (beyond 7 wt%: a prediction outside the tested range)")


def stop():
    pid = queue_pid()
    if not pid:
        print("The queue is not running.")
        return
    if input(f"Stop the queue (process {pid})? Progress since the last checkpoint is lost. [y/N] ") \
            .strip().lower() != "y":
        print("Not stopped.")
        return
    subprocess.call(["taskkill", "/PID", str(pid), "/T", "/F"])


COMMANDS = {"auto": auto, "retrain": retrain, "status": status, "compare": compare, "predict": predict, "stop": stop}

if __name__ == "__main__":
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else "auto"
    if cmd not in COMMANDS:
        sys.exit(__doc__)
    COMMANDS[cmd]()
