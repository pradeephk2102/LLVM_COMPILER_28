# AI-Driven Compiler Assistant

A two-stage LLM training pipeline (**SFT → GRPO**) that fine-tunes [`unsloth/DeepSeek-R1-0528-Qwen3-8B`](https://huggingface.co/unsloth/DeepSeek-R1-0528-Qwen3-8B) to predict custom LLVM 10 optimization pass sequences from AutoPhase IR features, aiming to reduce IR instruction count (`IrInstructionCount`) further than LLVM's `-Oz` optimization level.

```mermaid
flowchart LR
    A["Experiment_1_2.csv + CompilerGym"] --> B["create_sft_dataset_bedrock.py (AWS Bedrock CoT)"]
    B --> C["sft_script_v2.py (SFT LoRA)"]
    C --> D["export_to_huggingface.txt (Merge + Push)"]
    E["grand_spellbook.txt + sft_trained_names.json"] --> F["prepare_dataset_cpu_v3.py (GRPO Dataset)"]
    D --> G["run_phase4_old.py (GRPO + vLLM)"]
    F --> G
    H["reward_system.py (LLVM 10 opt + CompilerGym)"] <--> G
    G --> I["base_model_test.py / lora_model_test.py"]
    I --> J["compare_passes_working___.py"]
```

---

## Repository Structure

```text
AI-Driven-Compiler-Assistant/
├── .gitignore
├── README.md
├── SFT/
│   ├── create_sft_dataset_bedrock.py   # Synthesize balanced CoT SFT data via AWS Bedrock + CompilerGym
│   ├── sft_script_v2.py                # LoRA SFT training script (Unsloth + TRL SFTTrainer)
│   ├── export_to_huggingface.txt       # Notebook snippet to merge LoRA checkpoint and push to HF Hub
│   └── sft_trained_names.json          # 4,000 benchmark keys consumed during SFT (used to prevent leakage)
└── GRPO/
    ├── Scripts/
    │   ├── full_running_script_uv.txt       # Linux/uv environment setup notes & recorded check output
    │   ├── auto_run.sh                      # Auto-restart wrapper for GRPO training (Lightning AI)
    │   └── checkpoint_saving_daemon_aws.py  # AWS Spot interruption watcher -> SIGINT + HF upload
    ├── Training_Scripts/
    │   ├── grand_spellbook.txt         # JSON array of 125 allowed LLVM passes (124 passes + -Oz)
    │   ├── prepare_dataset_cpu_v3.py   # CPU-only GRPO dataset builder with -Oz baseline precomputation
    │   ├── reward_system.py            # Format & normalized -Oz progress rewards (LLVM 10 opt + CompilerGym)
    │   └── run_phase4_old.py           # GRPO training script (Unsloth + vLLM + TRL GRPOTrainer)
    └── evaluation_code/
        └── evaluation_code (modal_gpu_provider)/
            ├── base_model_test.py           # Inference on the merged SFT model (GRPO baseline)
            ├── lora_model_test.py           # Inference on the merged SFT model + GRPO LoRA adapter
            ├── compare_passes_working___.py # Strict head-to-head LLVM 10 opt evaluation & summary
            ├── result_sft_trained(1662).json   # Saved SFT outputs (1,662 benchmarks, gitignored)
            └── results_grpo_trained(1662).json # Saved GRPO outputs (1,662 benchmarks, gitignored)
```

---

## Stage 1: Supervised Fine-Tuning (SFT)

### 1. Synthetic Chain-of-Thought Dataset (`SFT/create_sft_dataset_bedrock.py`)

- Loads `Experiment_1_2.csv`, keeps rows with `OverOz > 0.0`, and filters filenames matching `[train/]<dataset>/<dataset>_<id>.ll` for `poj104-v1`, `github-v0`, `linux-v0`, `tensorflow-v0`, `blas-v0`, and `opencv-v0`.
- Runs a deterministic greedy balancing pass (`random.Random(42)`) to pick up to 4,000 rows (`balanced_4000_checkpoints.csv`) with broader coverage across passes (excluding `-Oz` from target sequences).
- Fetches `AutophaseDict` features from CompilerGym (`llvm-v0`), prompts an Anthropic Claude model via AWS Bedrock (`thinking` enabled, `budget_tokens=4000`, `max_tokens=8000`) to generate grounded reasoning traces, checks that all target passes appear in the trace (`len >= 500`, up to 5 retries), and appends JSONL examples both with and without the spellbook in the system prompt:
  - `dataset_4000_balanced_with_spellbook_2.jsonl`
  - `dataset_4000_balanced_without_spellbook_2.jsonl`
- Requires AWS credentials (via environment / standard `boto3` chain) and prompts interactively for the number of already-processed rows to skip when resuming.

`SFT/sft_trained_names.json` records the 4,000 unique benchmark keys used for SFT:

| Source | Count |
| --- | ---: |
| `poj104-v1` | 2,082 |
| `linux-v0` | 899 |
| `github-v0` | 780 |
| `tensorflow-v0` | 142 |
| `opencv-v0` | 55 |
| `blas-v0` | 42 |
| **Total** | **4,000** |

### 2. Training (`SFT/sft_script_v2.py`)

- **Model:** `unsloth/DeepSeek-R1-0528-Qwen3-8B` (`load_in_4bit=False`, `max_seq_length=10000`)
- **Dataset:** `sft_combined_balanced_dataset_4000.jsonl` (expected in the working directory; rename/merge from step 1 output)
- **LoRA:** `r=32`, `lora_alpha=32`, `lora_dropout=0`, targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `use_gradient_checkpointing="unsloth"`, `random_state=3407`
- **Training args (`SFTConfig`):** 2 epochs, `per_device_train_batch_size=2`, `gradient_accumulation_steps=4` (effective batch 8), `learning_rate=2e-4`, `linear` scheduler, `warmup_steps=5`, `weight_decay=0.01`, `optim="adamw_8bit"`, `save_strategy="epoch"`, `output_dir="outputs_sft"`
- **Loss masking:** Uses `train_on_responses_only` with tags derived dynamically from `tokenizer.apply_chat_template`, asserting `<think>`, `</think>`, and `<answer>` are present in the unmasked labels.
- Saves the final adapter to `compiler_r1_sft_lora/`.

### 3. Export (`SFT/export_to_huggingface.txt`)

Notebook/Colab snippet (contains `!pip` / `!huggingface-cli` magics) that loads `outputs_sft/checkpoint-500`, merges to 16-bit (`save_method="merged_16bit"`), and pushes to Hugging Face Hub (`bcoding/deepseek-llvm-sft-merged-8b`). Note that it contains two duplicated export blocks and loads the base with `load_in_4bit=True`.

---

## Stage 2: GRPO Reinforcement Learning

### 1. Environment Setup (`GRPO/Scripts/full_running_script_uv.txt`)

Commands target Linux (Ubuntu 22.04) with Python 3.10 managed by `uv` (`~/env2`):

1. Install legacy `libtinfo5` and `libncurses5` (required by CompilerGym / `gym==0.21.0`).
2. Install PyTorch `2.11.0` (`cu130`), `unsloth[colab-new]==2026.8.13`, `unsloth-zoo==2026.8.10 --no-deps`, `trl==0.24.0 --no-deps`, `transformers==4.57.6`, `datasets==4.3.0`, `peft==0.20.0`, `accelerate==1.14.0`, and `vllm==0.22.0`.
3. Install legacy `pip==23.3.1`, `setuptools==65.5.0`, `wheel==0.38.4` and build `gym==0.21.0 --no-build-isolation`.
4. Patch the malformed `opencv-python (>=3.)` requirement inside `gym-0.21.0.dist-info/METADATA` to `opencv-python (>=3.0)`, then install `compiler_gym==0.2.5`, `llvmlite==0.47.0`, and `numpy==1.26.4`.
5. Download and extract LLVM 10 prebuilt binaries to `~/rlc-project/llvm-10-toolchain`.
6. Download and extract the prebuilt GRPO dataset archive from Hugging Face (`bcoding/grpo_data_2`, file `grpo_data_2.tgz`):
   ```bash
   hf download bcoding/grpo_data_2 grpo_data_2.tgz --repo-type dataset --local-dir .
   tar xzf grpo_data_2.tgz
   ```
   This extracts `ir_cache/`, `compiler_dataset_train/`, `oz_baselines.json`, and `grand_spellbook.json`.

> **Dependency note:** The recorded `uv pip check` output in `full_running_script_uv.txt` lists 6 incompatibilities (`protobuf==3.20.3`, `grpcio==1.43.0`, `numpy==1.26.4`, and `wheel==0.38.4` conflict with newer version ranges declared by `vllm`, `opentelemetry-*`, `googleapis-common-protos`, `opencv-python-headless`, and `unsloth-zoo`).

### 2. GRPO Dataset Builder (`GRPO/Training_Scripts/prepare_dataset_cpu_v3.py`)

Builds `./compiler_dataset_train/`, `./ir_cache/*.ll`, and `./oz_baselines.json` on CPU (requires `grand_spellbook.json` and `sft_trained_names.json` in the working directory; supports `SMOKE=1` for 20 examples per source):

- **Instruction filter:** `200 <= initial_count <= 10,000` and `initial_count - oz_count >= 1`
- **Baseline:** Runs `~/rlc-project/llvm-10-toolchain/bin/opt -Oz` and counts instructions with CompilerGym (`llvm-v0`)
- **Exclusions:** Keys in `sft_trained_names.json`, plus held-out evaluation suites (`cbench-v1`, `chstone-v0`, `mibench-v1`, `npb-v0`)
- **Targets (19,000 total):** `github-v0` (5,429), `linux-v0` (5,429), `poj104-v1` (5,428), `anghabench-v1` (2,714)

### 3. Spellbook (`GRPO/Training_Scripts/grand_spellbook.txt`)

JSON list of **125** LLVM pass flags (124 passes + `-Oz`). The same 125-entry `PASS_DESCRIPTIONS` dictionary is duplicated across `create_sft_dataset_bedrock.py`, `prepare_dataset_cpu_v3.py`, `base_model_test.py`, and `lora_model_test.py` and matches `grand_spellbook.txt`.

> Rename or copy `grand_spellbook.txt` to `grand_spellbook.json` in the working directory before running `prepare_dataset_cpu_v3.py` or `reward_system.py`.

### 4. Reward System (`GRPO/Training_Scripts/reward_system.py`)

Reads `grand_spellbook.json` from the current working directory (also re-imported inside spawned workers), applies valid sequences with `~/rlc-project/llvm-10-toolchain/bin/opt` (30s timeout, `MAX_PASSES=55`), counts instructions with CompilerGym, deduplicates `(ir_path, passes)` per batch, and persists running tallies to `tally_state.json`. Set `REWARD_WORKERS` (`0`/`1` = serial, `>1` = spawn worker pool).

**`format_reward_func` (`evaluate_format`):**

| Outcome | Reward |
| --- | ---: |
| Missing `</think>` or missing `<answer>` after last `</think>` | `-2.0` |
| `<answer>` content is invalid JSON or not a JSON list | `-1.75` |
| Valid JSON list inside `<answer>...</answer>` | `0.0` |

**`performance_reward_func`:**

With `gap = initial_count - oz_count` and `progress = (initial_count - opt_count) / gap`:

| Outcome | Reward |
| --- | ---: |
| `progress > 1.0 + 1e-6` (beats `-Oz`) | `min(progress, 1.5)` |
| `abs(progress - 1.0) <= 1e-6` (matches `-Oz`) | `0.0` |
| `progress < 1.0 - 1e-6` (worse than `-Oz`) | `max(-1.0, progress - 1.0)` |
| Hallucinated pass name(s) (skips `opt`) | `max(-1.5, -0.5 - 0.125 * num_hallucinated)` |
| `opt` crash or `> 55` passes | `-0.5` |
| No answer / timeout / infra error / no baseline / no headroom | `0.0` |

### 5. GRPO Training (`GRPO/Training_Scripts/run_phase4_old.py`)

- **Starting model:** `bcoding/deepseek-R1-0528-Qwen3-8b-base-16-llvm-sft-trained-16bit-epoch-2-merged` (`load_in_4bit=False`, `bfloat16`, `fast_inference=True`, `gpu_memory_utilization=0.5`)
- **Fresh LoRA adapter:** `r=32`, `lora_alpha=32`, same 7 linear target modules, `use_gradient_checkpointing="unsloth"`
- **GRPOConfig:** `max_prompt_length=2600`, `max_completion_length=3400` (`max_seq_length=6000`), `num_generations=8`, `generation_batch_size=8`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `learning_rate=1e-5`, `optim="adamw_8bit"`, `temperature=0.8`, `top_p=0.95`, `num_train_epochs=1`, `save_steps=10`, `save_total_limit=3`, `use_vllm=True`, `vllm_gpu_memory_utilization=0.25`, `report_to="none"`
- **Checkpointing & logging:** Resumes automatically via `get_last_checkpoint`, logs metrics to `training_metrics.txt`, and queues background uploads of checkpoints, `tally_state.json` snapshots, and `~/logs/train_capture.log` to `bcoding/compiler-llvm-deepseek-8b-grpo-checkpoints` and `bcoding/compiler-llvm-deepseek-8b-grpo-logs`. Saves the final LoRA to `compiler_r1_final_grpo_lora/`.

Run from the directory containing `compiler_dataset_train/`, `ir_cache/`, `grand_spellbook.json`, and `reward_system.py`:

```bash
REWARD_WORKERS=4 python GRPO/Training_Scripts/run_phase4_old.py
```

**Helper scripts (`GRPO/Scripts/`):**

- `auto_run.sh`: Activates `~/env2` and restarts `REWARD_WORKERS=4 python ~/run_phase4.py` every 20 seconds until exit code `0`.
- `checkpoint_saving_daemon_aws.py <PID>`: Polls AWS EC2 IMDSv2 Spot interruption metadata every 5 seconds; on interruption sends `SIGINT` to the training PID, waits 10 seconds, and uploads the latest checkpoint folder under `compiler-llvm-deepseek-8b-grpo-checkpoints` to Hugging Face Hub.

---

## Evaluation

Scripts live under `GRPO/evaluation_code/evaluation_code (modal_gpu_provider)/`:

1. `base_model_test.py` — Runs vLLM generation (`temperature=0.8`, `top_p=0.95`, `max_tokens=3048`) on the merged SFT model (`...-epoch-2-merged`) across up to 500 unseen benchmarks each from `poj104-v1`, `npb-v0`, `linux-v0`, `github-v0`, and `mibench-v1`, excluding `sft_trained_names.json` and `ir_cache/`.
2. `lora_model_test.py` — Same flow with the GRPO LoRA adapter (`checkpoint-1550`) loaded on top (`enable_lora=True`, `max_lora_rank=32`, plus `top_k=50`).
3. `compare_passes_working___.py` — Re-applies both models' predicted pass sequences using LLVM 10 `opt` (default `~/BigStorage/rlc-project/llvm-10-toolchain/bin/opt`), counts resulting instructions via CompilerGym, writes a per-benchmark CSV, and prints a summary. Supports `--lenient` and `--limit`.

```bash
uv run python compare_passes_working___.py \
  -a "result_sft_trained(1662).json" \
  -b "results_grpo_trained(1662).json" \
  --name-a SFT --name-b GRPO \
  -o comparison_2.csv
```

### Recorded Evaluation Results

From the saved run output embedded at the bottom of `compare_passes_working___.py` (strict parsing, 1,661 common benchmarks out of 1,662 in each file, `oz_count` mismatches: `0`, zero overlap with `sft_trained_names.json`). The 1,662-entry files cover `poj104-v1` (500), `linux-v0` (500), `github-v0` (500), `npb-v0` (122), and `mibench-v1` (40).

| Metric | SFT | GRPO |
| --- | ---: | ---: |
| Valid compilations | 1,640 / 1,661 | 1,648 / 1,661 |
| Beat `-Oz` | 374 / 1,661 | 783 / 1,661 |
| Worse than unoptimized | 149 | 30 |
| Geomean `count / Oz` (lower is better) | `1.0518` | `0.9726` |
| Crashes | 19 | 8 |
| `unclosed_answer` | 1 | 3 |
| `no_think_close` | 1 | 2 |
| Head-to-head wins (valid beats failure) | 91 | 806 |

Ties: **764** | Both failed: **0** | Winner (head-to-head): **GRPO**

---

## Things to Verify Before Re-Running

- **`lora_model_test.py` exclusion bug:** `SFT_TRAINED_NAMES_FILE` is set to `"results_grpo_lora_model.json"` (same as `OUTPUT_FILE`) instead of `"sft_trained_names.json"`.
- **Script / filename mismatches:** `auto_run.sh` invokes `~/run_phase4.py` (repo has `run_phase4_old.py`); `prepare_dataset_cpu_v3.py` and `reward_system.py` expect `grand_spellbook.json` (repo has `grand_spellbook.txt`); `compare_passes_working___.py` defaults to `~/BigStorage/rlc-project/llvm-10-toolchain/bin/opt` while training scripts use `~/rlc-project/llvm-10-toolchain/bin/opt`.
- **Bedrock model ID:** `SFT/create_sft_dataset_bedrock.py` uses `us.anthropic.claude-4-5-sonnet-20250219-v1:0` — confirm this matches a valid Bedrock inference profile ID before running.
- **Double `<think>` risk in SFT:** `sft_script_v2.py`'s `ASSISTANT_TAG` already ends with `<think>\n`, while `create_sft_dataset_bedrock.py` also wraps assistant replies in `<think>\n...\n</think>`.
- **GRPO pool cap:** `prepare_dataset_cpu_v3.py` slices `50,000` raw URIs before exclusions, below `github-v0`'s configured `scan` count of `51,207`.
- **Evaluation parity:** `base_model_test.py` omits `top_k`, whereas `lora_model_test.py` sets `top_k=50`; both also set environment variables (`PYTORCH_ALLOC_CONF`, `UNSLOTH_VLLM_NO_FLASHINFER`, `VLLM_USE_FLASHINFER_SAMPLER`) after importing `torch`, `unsloth`, and `vllm`.
- **Spot daemon TTL:** `checkpoint_saving_daemon_aws.py` fetches its IMDSv2 token once (6-hour TTL) and does not refresh it.
- **Checkpoint / repo mismatch:** `export_to_huggingface.txt` pushes `checkpoint-500` (epoch 1) to `bcoding/deepseek-llvm-sft-merged-8b`, while GRPO and eval load `bcoding/deepseek-R1-0528-Qwen3-8b-base-16-llvm-sft-trained-16bit-epoch-2-merged`.
- **Reward cliff at `-Oz`:** `reward_system.py` jumps from just below `0.0` (slightly worse than `-Oz`) / `0.0` (exact match) to `> 1.0` when beating `-Oz` by even 1 instruction.

