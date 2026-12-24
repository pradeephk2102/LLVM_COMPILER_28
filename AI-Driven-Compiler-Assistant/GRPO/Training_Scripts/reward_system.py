
import re
import os
import json
import time
import atexit
import subprocess
import tempfile
import multiprocessing as mp

import compiler_gym

LLVM_10_OPT_BIN = os.path.expanduser("~/rlc-project/llvm-10-toolchain/bin/opt")
OPT_TIMEOUT_SECONDS = 30.0
MAX_PASSES = 55
TALLY_FILE = "tally_state.json"

_OZ_EPS = 1e-6

N_REWARD_WORKERS = int(os.environ.get("REWARD_WORKERS", "0"))

with open("grand_spellbook.json", "r") as f:
    _SPELLBOOK = set(json.load(f))
_SPELLBOOK_LOOKUP = {p.lower().lstrip("-"): p for p in _SPELLBOOK}

_ENV = None

def _get_env():
    global _ENV
    if _ENV is None:
        _ENV = compiler_gym.make("llvm-v0")
    return _ENV

def _restart_env():
    global _ENV
    try:
        if _ENV is not None:
            _ENV.close()
    except Exception:
        pass
    _ENV = None
    return _get_env()

def _count_instructions(ll_path: str) -> int:
    try:
        env = _get_env()
        env.reset(benchmark=env.make_benchmark(ll_path))
        return int(env.observation["IrInstructionCount"])
    except Exception:
        env = _restart_env()
        env.reset(benchmark=env.make_benchmark(ll_path))
        return int(env.observation["IrInstructionCount"])

_TALLY = {
    "no_answer": 0, "hallucinated": 0, "too_many_passes": 0,
    "opt_crash": 0, "opt_timeout": 0, "infra": 0,
    "no_headroom": 0, "no_baseline": 0, "scored": 0,
    "beat_oz": 0, "worse_than_oz": 0, "matched_oz": 0,
    "trivial_oz_only": 0, "unique_oz_beating": 0
}
_BEATEN_IR_PATHS = set()

def load_tally():
    global _TALLY, _BEATEN_IR_PATHS
    if os.path.exists(TALLY_FILE):
        try:
            with open(TALLY_FILE, "r") as f:
                data = json.load(f)
                _TALLY.update(data.get("tally", {}))
                _BEATEN_IR_PATHS = set(data.get("beaten_ir_paths", []))
                _TALLY["unique_oz_beating"] = len(_BEATEN_IR_PATHS)
        except Exception:
            pass

def save_tally():
    try:
        with open(TALLY_FILE, "w") as f:
            json.dump({"tally": _TALLY, "beaten_ir_paths": list(_BEATEN_IR_PATHS)}, f)
    except Exception:
        pass

load_tally()
THINK_CLOSE_TAG = "</think>"
ANSWER_PATTERN = re.compile(r"<answer\s*>\s*(.*?)\s*</answer\s*>",
                            re.DOTALL | re.IGNORECASE)
_STRAY_WRAPPER_CHARS = "[]'\"`() "

def extract_passes(text: str):
    idx = text.rfind(THINK_CLOSE_TAG)
    if idx == -1:
        return None
    post_think = text[idx + len(THINK_CLOSE_TAG):]

    matches = ANSWER_PATTERN.findall(post_think)
    if not matches:
        return None
    raw = matches[-1]
    if "<" in raw or ">" in raw:
        return None

    tokens = re.split(r"[,\n]", raw)
    names = [t.strip().strip(_STRAY_WRAPPER_CHARS).strip() for t in tokens]
    names = [n for n in names if n]
    return names

def validate_passes(names):
    canonical = []
    hallucinated = []
    for n in names:
        c = _SPELLBOOK_LOOKUP.get(n.lower().lstrip("-"))
        if c is None:
            hallucinated.append(n)
        else:
            canonical.append(c)
    return canonical, hallucinated

def apply_and_count(ir_path: str, passes):
    fd, out_ll = tempfile.mkstemp(suffix=".ll")
    os.close(fd)
    try:
        flags = [f"-{p.lstrip('-')}" for p in passes]
        cmd = [LLVM_10_OPT_BIN] + flags + [ir_path, "-S", "-o", out_ll]
        try:
            result = subprocess.run(cmd, capture_output=True,
                                    timeout=OPT_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            return None, "timeout"
        if result.returncode != 0:
            return None, "crash"
        try:
            return _count_instructions(out_ll), "ok"
        except Exception:
            return None, "infra"
    finally:
        if os.path.exists(out_ll):
            os.remove(out_ll)

def _eval_job(job):
    ir, passes = job
    try:
        count, status = apply_and_count(ir, list(passes))
    except Exception:
        count, status = None, "infra"
    return job, count, status

_POOL = None

def _get_pool():
    global _POOL
    if _POOL is None:
        ctx = mp.get_context("spawn")
        _POOL = ctx.Pool(N_REWARD_WORKERS)
    return _POOL

def _shutdown_pool():
    global _POOL
    if _POOL is not None:
        _POOL.terminate()
        _POOL = None

atexit.register(_shutdown_pool)

def evaluate_format(text: str) -> float:
    idx = text.rfind(THINK_CLOSE_TAG)
    if idx == -1:
        return -2.0

    post_think = text[idx + len(THINK_CLOSE_TAG):]
    matches = ANSWER_PATTERN.findall(post_think)
    if not matches:
        return -2.0

    raw = matches[-1].strip()
    try:
        names = json.loads(raw)
        if not isinstance(names, list):
            return -1.75
        return 0.0
    except json.JSONDecodeError:
        return -1.75

def format_reward_func(completions, **kwargs) -> list[float]:
    prompts = kwargs.get("prompts", kwargs.get("prompt", ["<PROMPT NOT FOUND>"] * len(completions)))

    rewards = []
    for i, (p, output) in enumerate(zip(prompts, completions)):
        text = output[0]["content"] if isinstance(output, list) else str(output)

        if _CALL_N.get("n", 0) == 0 and i == 0:
            print("\n" + "=" * 80)
            print("DEBUG: FULL PROMPT SEEN BY THE MODEL (INPUT):")
            print(p)
            print("-" * 80)
            print("DEBUG: EXACT TEXT GENERATED BY THE MODEL (OUTPUT):")
            print(text)
            print("=" * 80 + "\n")

        rewards.append(evaluate_format(text))
    return rewards

_CALL_N = {"n": 0}
_TIME = {"total": 0.0}
_PRINT_EVERY = 1

_PROGRESS_STATS = {"sum": 0.0, "n": 0, "min": None, "max": None}
_SOURCE_STATS = {}

def _score(count, status, orig, gap, source, is_oz_only, ir_path, step_tally) -> float:
    if status == "timeout":
        _TALLY["opt_timeout"] += 1
        step_tally["opt_timeout"] += 1
        return 0.0
    if status == "crash":
        _TALLY["opt_crash"] += 1
        step_tally["opt_crash"] += 1
        return -0.5
    if status == "infra":
        _TALLY["infra"] += 1
        step_tally["infra"] += 1
        return 0.0

    _TALLY["scored"] += 1
    step_tally["scored"] += 1
    progress = (orig - count) / gap

    if progress < 1.0 - _OZ_EPS:
        final_reward = max(-1.0, float(progress) - 1.0)
    elif progress > 1.0 + _OZ_EPS:
        final_reward = min(float(progress), 1.5)
    else:
        final_reward = 0.0

    if progress > 1.0 + _OZ_EPS:
        _TALLY["beat_oz"] += 1
        step_tally["beat_oz"] += 1

        if ir_path not in _BEATEN_IR_PATHS:
            _BEATEN_IR_PATHS.add(ir_path)
            _TALLY["unique_oz_beating"] = len(_BEATEN_IR_PATHS)
            step_tally["unique_oz_beating"] += 1

    elif progress < 1.0 - _OZ_EPS:
        _TALLY["worse_than_oz"] += 1
        step_tally["worse_than_oz"] += 1
    else:
        _TALLY["matched_oz"] += 1
        step_tally["matched_oz"] += 1
    if is_oz_only:
        _TALLY["trivial_oz_only"] += 1
        step_tally["trivial_oz_only"] += 1

    _PROGRESS_STATS["sum"] += progress
    _PROGRESS_STATS["n"] += 1
    _PROGRESS_STATS["min"] = progress if _PROGRESS_STATS["min"] is None else min(_PROGRESS_STATS["min"], progress)
    _PROGRESS_STATS["max"] = progress if _PROGRESS_STATS["max"] is None else max(_PROGRESS_STATS["max"], progress)

    src_stats = _SOURCE_STATS.setdefault(source, {"n": 0, "sum_progress": 0.0})
    src_stats["n"] += 1
    src_stats["sum_progress"] += progress

    return final_reward

def performance_reward_func(completions, ir_path, initial_count, oz_count,
                            **kwargs) -> list[float]:
    t0 = time.time()
    n = len(completions)
    rewards = [None] * n
    source = kwargs.get("source")

    step_tally = {k: 0 for k in _TALLY.keys()}

    jobs = {}
    meta = {}

    for idx, output in enumerate(completions):
        text = output[0]["content"] if isinstance(output, list) else str(output)

        names = extract_passes(text)
        if names is None:
            _TALLY["no_answer"] += 1
            step_tally["no_answer"] += 1
            rewards[idx] = 0.0
            continue

        if len(names) > MAX_PASSES:
            _TALLY["too_many_passes"] += 1
            step_tally["too_many_passes"] += 1
            rewards[idx] = -0.5
            continue

        passes, hallucinated_passes = validate_passes(names)
        num_hallucinated = len(hallucinated_passes)

        if num_hallucinated > 0:
            _TALLY["hallucinated"] += 1
            step_tally["hallucinated"] += 1

            raw_penalty = -0.5 + (num_hallucinated * -0.125)

            final_reward = max(-1.5, raw_penalty)

            print(f"[perf] {num_hallucinated} hallucinations {hallucinated_passes} -> {final_reward} (Sequence dropped)")

            rewards[idx] = final_reward
            continue


        orig = initial_count[idx]
        oz = oz_count[idx]

        if oz is None or orig is None or orig <= 0:
            _TALLY["no_baseline"] += 1
            step_tally["no_baseline"] += 1
            rewards[idx] = 0.0
            continue

        gap = orig - oz
        if gap < 1:
            _TALLY["no_headroom"] += 1
            step_tally["no_headroom"] += 1
            rewards[idx] = 0.0
            continue

        is_oz_only = (len(passes) == 1 and passes[0].lower().lstrip("-") == "oz")
        src_label = source[idx] if source is not None else "unknown"

        key = (ir_path[idx], tuple(passes))
        jobs.setdefault(key, []).append(idx)

        meta[idx] = (orig, gap, src_label, is_oz_only, ir_path[idx])

    if jobs:
        job_list = list(jobs.keys())
        if N_REWARD_WORKERS > 1:
            results = _get_pool().map(_eval_job, job_list)
        else:
            results = [_eval_job(j) for j in job_list]

        for key, count, status in results:
            for idx in jobs[key]:
                rewards[idx] = _score(count, status, *meta[idx], step_tally)


    save_tally()
    dt = time.time() - t0
    _CALL_N["n"] += 1
    _TIME["total"] += dt
    if _CALL_N["n"] % _PRINT_EVERY == 0:
        avg = _TIME["total"] / _CALL_N["n"]
        
        active_step_tally = {k: v for k, v in step_tally.items() if v > 0}
        
        msg = (f"\n\n{'='*80}\n"
               f"===== STEP {_CALL_N['n']} RESULTS (Batch of {n}): {active_step_tally}\n"
               f"===== GLOBAL TALLY (All Time): {_TALLY}\n"
               f"===== last call {dt:.1f}s, avg {avg:.1f}s, "
               f"{len(jobs)} unique seqs this call =====\n"
               f"{'='*80}\n\n")
        
        print(msg, flush=True)

    return rewards