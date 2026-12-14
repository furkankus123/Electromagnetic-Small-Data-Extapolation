"""
Runs every model version one after another on the GPU, then compares them -- by itself.

  0. model_0_baseline  -- not retrained: its final networks are rebuilt from the finished run
                          (same code and seeds), saved to saved_models/model_0_baseline/weights
                          and checked against that run's saved predictions (a few minutes)
  1-4. model_1 ... model_4 (model_configs.py) -- full study each, then real data vs. extrapolation
  5. compare_models.py  -- one comparison of all models

Nothing is lost when the PC restarts or the queue stops:
  * every model saves its progress (checkpoint.pkl in its run folder) every 30 minutes and at the
    end of every stage; started again, an unfinished model continues in the same folder from its
    last checkpoint (fixed seeds -> the same result as an uninterrupted run);
  * finished models are recorded in results_extrapolation/queue_state.json and skipped;
  * a model that fails is retried from its checkpoint (up to 3 attempts), then the queue moves on.
While it runs, the PC is kept from idle-sleeping (no power setting is changed).

  py -3.12 run_queue.py            (run_pipeline.bat starts it in the background)
  py -3.12 run_queue.py --quick    5-epoch pipeline check of every step (numbers meaningless)
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time

from model_configs import MODEL_CONFIGS

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_extrapolation")
BASELINE_RUN = os.path.join(RESULTS, "run_2026-10-14_22-34-59")
BASELINE_DIR = os.path.join(HERE, "saved_models", "model_0_baseline")
ATTEMPTS = 3


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def keep_awake():
    """Asks Windows not to idle-sleep while this process lives (renewed every minute)."""
    def loop():
        while True:
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
            except (AttributeError, OSError):
                return
            time.sleep(60)
    threading.Thread(target=loop, daemon=True).start()


def load_state(path):
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def run(args, env):
    # stdout/stderr passed explicitly: a queue started in the background has no console, and
    # without them the training output would not reach queue.log
    sys.stdout.flush()
    return subprocess.call([sys.executable, "-u", *args], cwd=HERE, env=env, stdout=sys.stdout, stderr=sys.stderr)


SINCE = None      # retraining from scratch: ignore run folders created before this time (state["_since"])


def _created(d):
    try:
        return time.mktime(time.strptime(os.path.basename(d)[-19:], "%Y-%m-%d_%H-%M-%S"))
    except ValueError:
        return os.path.getmtime(d)


def model_folders(prefix):
    if not os.path.isdir(RESULTS):
        return []
    out = [os.path.join(RESULTS, d) for d in os.listdir(RESULTS)
           if d.startswith(prefix) and os.path.isdir(os.path.join(RESULTS, d))]
    if SINCE is not None:
        out = [d for d in out if _created(d) >= SINCE]
    return sorted(out, key=os.path.getmtime)


def finished(run_dir):
    return run_dir and os.path.isfile(os.path.join(run_dir, "complete.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(HERE, "queue.pid"), "w") as f:
        f.write(str(os.getpid()))
    keep_awake()
    state_path = os.path.join(RESULTS, "queue_state_quick.json" if a.quick else "queue_state.json")
    state = load_state(state_path)
    global SINCE
    if "_since" in state:      # a retraining from scratch: older run folders are not reused
        SINCE = time.mktime(time.strptime(state["_since"], "%Y-%m-%d %H:%M:%S"))
        log(f"Retraining from scratch since {state['_since']}: earlier results are kept but not reused")
    base_env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for k in ("EXTRAP_MODEL", "EXTRAP_REUSE_STAGE1", "EXTRAP_QUICK", "EXTRAP_EXPORT_FROM", "EXTRAP_EXPORT_TO",
              "EXTRAP_OUT_DIR"):
        base_env.pop(k, None)
    if a.quick:
        base_env["EXTRAP_QUICK"] = "1"
    t_queue = time.time()

    # ---- 0: baseline weights -------------------------------------------------
    name = "model_0_baseline"
    if state.get(name, {}).get("status") == "done":
        log(f"{name}: already done, skipped")
    else:
        log(f"{name}: rebuilding and saving the final networks of {os.path.basename(BASELINE_RUN)}")
        t0 = time.time()
        out = BASELINE_DIR if not a.quick else os.path.join(RESULTS, "quick_model_0_export")
        env = dict(base_env, EXTRAP_MODEL=name, EXTRAP_EXPORT_FROM=BASELINE_RUN, EXTRAP_EXPORT_TO=out)
        env.pop("EXTRAP_QUICK", None)        # always the real networks: they must match the saved run
        code = run(["extrapolation_study.py"], env)
        state[name] = {"status": "done" if code == 0 else "failed", "run": BASELINE_RUN, "weights": out,
                       "minutes": round((time.time() - t0) / 60, 1)}
        save_state(state_path, state)
        log(f"{name}: {state[name]['status']} ({state[name]['minutes']} min)")

    # ---- 1-4: new models -------------------------------------------------------
    for name, cfg in MODEL_CONFIGS.items():
        if name == "model_0_baseline":
            continue
        st = state.get(name, {})
        if st.get("status") == "done":
            log(f"{name}: already done ({os.path.basename(st['run'])}), skipped")
            continue
        prefix = ("quick_" if a.quick else "") + name + "_"
        unfinished = [d for d in model_folders(prefix) if not finished(d)]
        done_dirs = [d for d in model_folders(prefix) if finished(d)]
        t0 = time.time()
        if done_dirs and not unfinished:          # trained, but the last step did not finish
            run_dir, ok = done_dirs[-1], True
            log(f"{name}: training already complete in {os.path.basename(run_dir)}")
        else:
            run_dir = unfinished[-1] if unfinished else os.path.join(
                RESULTS, prefix + time.strftime("%Y-%m-%d_%H-%M-%S"))
            env = dict(base_env, EXTRAP_MODEL=name, EXTRAP_OUT_DIR=run_dir)
            src = cfg.get("reuse_stage1_from")
            if src and state.get(src, {}).get("status") == "done" and not a.quick:
                env["EXTRAP_REUSE_STAGE1"] = state[src]["run"]
                log(f"{name}: stage 1 reused from {os.path.basename(state[src]['run'])} (identical stage 1)")
            ok = False
            for attempt in range(1, ATTEMPTS + 1):
                resuming = os.path.isfile(os.path.join(run_dir, "checkpoint.pkl"))
                log(f"{name}: {'resumed from its checkpoint' if resuming else 'started'} (attempt {attempt}) "
                    f"in {os.path.basename(run_dir)} -- {cfg['fix']}")
                state[name] = {"status": "running", "run": run_dir, "attempt": attempt}
                save_state(state_path, state)
                code = run([cfg.get("script", "extrapolation_study.py")], env)
                ok = code == 0 and finished(run_dir)
                if ok:
                    break
                log(f"{name}: stopped with exit code {code}" + (", retrying from its checkpoint"
                                                                 if attempt < ATTEMPTS else ", giving up"))
                time.sleep(30)
        if ok:
            log(f"{name}: training done, real data vs. extrapolation")
            ok = run(["real_vs_extrapolation.py", run_dir], base_env) == 0
        state[name] = {"status": "done" if ok else "failed", "run": run_dir,
                       "minutes": round((time.time() - t0) / 60, 1)}
        save_state(state_path, state)
        log(f"{name}: {state[name]['status']} in {state[name]['minutes']} min -> {run_dir}")

    # ---- final networks of further pairs (e.g. the 3rd electromagnetic pair for the article) ----
    for name, cfg in MODEL_CONFIGS.items():
        st = state.get(name, {})
        if not cfg.get("extra_ranks") or st.get("status") != "done" or st.get("extra_ranks") == "done":
            continue
        log(f"{name}: final networks of the extra pairs {cfg['extra_ranks']}")
        code = run(["extrapolation_study.py"], dict(base_env, EXTRAP_MODEL=name, EXTRAP_EXTRA_RANKS_RUN=st["run"]))
        st["extra_ranks"] = "done" if code == 0 else "failed"
        save_state(state_path, state)
        log(f"{name}: extra pairs {st['extra_ranks']}")

    # ---- 5: comparison ----------------------------------------------------------
    log("Comparing all models")
    code = run(["compare_models.py", "--state", state_path], base_env)
    if not a.quick:
        log("Ridge regression + DFT modulus (mechanical example M4, seconds on the CPU)")
        run(["dft_multifidelity.py"], base_env)
    log("Article selection (3 electromagnetic + 4 mechanical examples)")
    run(["article_selection.py", "--state", state_path], base_env)
    log("Series-wise forward validation: every candidate, new top 3 per group")
    run(["series_forward_report.py", "--state", state_path], base_env)
    if not a.quick:
        log("Score and fault table of every model")
        run(["model_scorecard.py"], base_env)
        log("Comparison with published data")
        run(["literature_comparison.py"], base_env)
    n_done = sum(isinstance(v, dict) and v.get("status") == "done" for v in state.values())
    log(f"QUEUE FINISHED in {(time.time() - t_queue) / 3600:.1f} h: {n_done} of {len(MODEL_CONFIGS)} models done "
        f"(comparison exit code {code}). Comparison: "
        f"{os.path.join(RESULTS, 'model_comparison' + ('_quick' if a.quick else ''), 'model_comparison.md')}")


if __name__ == "__main__":
    main()
