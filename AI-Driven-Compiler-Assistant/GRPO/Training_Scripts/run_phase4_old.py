import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["UNSLOTH_VLLM_NO_FLASHINFER"] = "1"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

import shutil
import tempfile
import torch
import multiprocessing as mp
from datasets import load_from_disk
from unsloth import FastLanguageModel, PatchFastRL
PatchFastRL("GRPO", FastLanguageModel)

from trl import GRPOConfig, GRPOTrainer
from peft import PeftModel
from reward_system import format_reward_func, performance_reward_func
from transformers.trainer_utils import get_last_checkpoint

from transformers import TrainerCallback
import json
from huggingface_hub import HfApi

LORA_RANK = 32
SFT_MODEL_PATH = "bcoding/deepseek-R1-0528-Qwen3-8b-base-16-llvm-sft-trained-16bit-epoch-2-merged"


if __name__ == "__main__":
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=SFT_MODEL_PATH,
        max_seq_length=6000, 
        load_in_4bit=False,
        dtype=torch.bfloat16,
        fast_inference=True,
        max_lora_rank=LORA_RANK,
        gpu_memory_utilization=0.5,
    )

    if not isinstance(model, PeftModel):
        model = FastLanguageModel.get_peft_model(
            model,
            r=LORA_RANK,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_alpha=32,
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )

    dataset = load_from_disk("./compiler_dataset_train")
    dataset = dataset.map(
        lambda r: {"ir_path": os.path.abspath(r["ir_relpath"])},
        desc="resolving absolute IR paths",
    )

    class LogToFileCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None:
                with open("training_metrics.txt", "a") as f:
                    f.write(f"Step {state.global_step}: {json.dumps(logs)}\n")


    class UploadToHFCallback(TrainerCallback):

        def __init__(self):
            self.futures = []
            self.api = HfApi()
            self._tmp_files = []

        def on_save(self, args, state, control, **kwargs):
            try:
                ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")

                model_repo_id = "bcoding/compiler-llvm-deepseek-8b-grpo-checkpoints"
                dataset_repo_id = "bcoding/compiler-llvm-deepseek-8b-grpo-logs"

                if not self.api.repo_exists(repo_id=model_repo_id, repo_type="model"):
                    self.api.create_repo(repo_id=model_repo_id, repo_type="model", private=True)

                if os.path.exists(ckpt_dir):
                    print(f"\n[Callback] Queuing model step {state.global_step} for background upload...")
                    future_model = self.api.upload_folder(
                        folder_path=ckpt_dir,
                        repo_id=model_repo_id,
                        repo_type="model",
                        path_in_repo=f"checkpoint-{state.global_step}",
                        run_as_future=True,
                    )
                    self.futures.append((f"Model step {state.global_step}", future_model))

                if not self.api.repo_exists(repo_id=dataset_repo_id, repo_type="dataset"):
                    self.api.create_repo(repo_id=dataset_repo_id, repo_type="dataset", private=True)

                tally_file = "tally_state.json"
                log_file = os.path.expanduser("~/logs/train_capture.log")

                if os.path.exists(tally_file):
                    tally_snapshot = os.path.join(
                        tempfile.gettempdir(), f"tally_state_{state.global_step}.json"
                    )
                    shutil.copy2(tally_file, tally_snapshot)
                    self._tmp_files.append(tally_snapshot)

                    future_tally = self.api.upload_file(
                        path_or_fileobj=tally_snapshot,
                        path_in_repo=f"checkpoint-{state.global_step}/tally_state.json",
                        repo_id=dataset_repo_id,
                        repo_type="dataset",
                        run_as_future=True,
                    )
                    self.futures.append((f"Tally step {state.global_step}", future_tally))

                if os.path.exists(log_file):
                    future_log = self.api.upload_file(
                        path_or_fileobj=log_file,
                        path_in_repo=f"checkpoint-{state.global_step}/train_capture.log",
                        repo_id=dataset_repo_id,
                        repo_type="dataset",
                        run_as_future=True,
                    )
                    self.futures.append((f"Log step {state.global_step}", future_log))

            except Exception as e:
                print(f"❌ [Callback] Failed to queue upload: {e}")

        def on_train_end(self, args, state, control, **kwargs):
            for name, future in self.futures:
                try:
                    future.result()
                    print(f"✅ {name} upload confirmed.")
                except Exception as e:
                    print(f"❌ {name} upload failed: {e}")

            for f in self._tmp_files:
                try:
                    if os.path.exists(f):
                        os.remove(f)
                except Exception as e:
                    print(f"⚠️ Could not remove temp file {f}: {e}")
    

    training_args = GRPOConfig(
        output_dir="compiler-llvm-deepseek-8b-grpo-checkpoints",
        learning_rate=1e-5,
        optim = "adamw_8bit",
        save_steps=10,
        save_total_limit=3,
        temperature=0.8,
        top_p=0.95,  
        logging_steps = 1,
        num_train_epochs=1,
        num_generations=8,
        generation_batch_size=8,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8, 
        max_prompt_length=2600,
        max_completion_length=3400,
        report_to="none",
        use_vllm=True,
        vllm_gpu_memory_utilization=0.25,
        remove_unused_columns=False,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            format_reward_func,
            performance_reward_func
        ],
        args=training_args,
        train_dataset=dataset,
        callbacks=[LogToFileCallback(), UploadToHFCallback()]
    )

    print("Igniting Compiler-R1 GRPO Phase...")

    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint:
            print(f"Resuming from {last_checkpoint}")
            trainer.train(resume_from_checkpoint=last_checkpoint)
        else:
            print("Output directory exists but no checkpoints found. Starting fresh.")
            trainer.train()
    else:
        print("Output directory not found. Starting fresh.")
        trainer.train()

    model.save_lora("compiler_r1_final_grpo_lora")
