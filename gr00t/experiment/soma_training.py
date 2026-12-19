# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared model setup, trainer settings and local launch for SOMA fine-tuning."""

import os
import subprocess
import sys
from pathlib import Path


def _adapt_action_head(model, config, data_action_horizon):
    """Rebuild the head only when the task predicts a different number of actions."""
    if data_action_horizon == model.action_head.config.action_horizon:
        return
    print(
        f"Recreating action head with action_horizon {data_action_horizon} (was {model.action_head.config.action_horizon})"
    )

    new_action_head_config = model.action_head.config
    new_action_head_config.action_horizon = data_action_horizon

    from gr00t.model.action_head.flow_matching_action_head import (
        FlowmatchingActionHead,
    )

    new_action_head = FlowmatchingActionHead(new_action_head_config)

    new_action_head.load_state_dict(model.action_head.state_dict(), strict=False)

    model.action_head = new_action_head

    # Keep the live horizon and both serialized values in sync across checkpoint reloads.
    model.config.action_horizon = data_action_horizon
    model.action_horizon = data_action_horizon
    model.config.action_head_cfg["action_horizon"] = data_action_horizon

    model.action_head.set_trainable_parameters(
        tune_projector=config.tune_projector, tune_diffusion_model=config.tune_diffusion_model
    )


def _load_model(config, data_action_horizon):
    """Restore the saved ablation on resume and initialize new runs from the base model."""
    from gr00t.model.soma import SOMA
    from gr00t.utils.peft import get_lora_model

    base_path = config.base_model_path
    if config.resume:
        from transformers.trainer_utils import get_last_checkpoint

        base_path = get_last_checkpoint(config.output_dir)
        if not base_path:
            raise FileNotFoundError(f"No training checkpoint under {config.output_dir}")
    model = SOMA.from_pretrained(
        pretrained_model_name_or_path=base_path,
        tune_llm=config.tune_llm,
        tune_visual=config.tune_visual,
        tune_projector=config.tune_projector,
        tune_diffusion_model=config.tune_diffusion_model,
    )

    if not config.resume:
        model.config.soma_ablation = config.ablation
    _adapt_action_head(model, config, data_action_horizon)
    model.compute_dtype = "bfloat16"
    model.config.compute_dtype = "bfloat16"

    if config.lora_rank > 0:
        model = get_lora_model(
            model,
            rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            action_head_only=not config.lora_full_model,
        )
    return model


def train(config, train_dataset, data_action_horizon):
    """Use the same optimizer, checkpoint and data loader settings across tasks."""
    from transformers import TrainingArguments

    from gr00t.experiment.runner import TrainRunner

    model = _load_model(config, data_action_horizon)
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        run_name=None,
        remove_unused_columns=False,
        deepspeed="",
        gradient_checkpointing=False,
        bf16=True,
        tf32=True,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=1,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_pin_memory=False,
        dataloader_prefetch_factor=config.dataloader_prefetch_factor if config.dataloader_num_workers else None,
        dataloader_persistent_workers=config.dataloader_num_workers > 0,
        optim="adamw_torch",
        adam_beta1=0.95,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=10.0,
        num_train_epochs=300,
        max_steps=config.max_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=5,
        report_to=config.report_to,
        seed=42,
        do_eval=False,
        ddp_find_unused_parameters=True,
        ddp_bucket_cap_mb=100,
        torch_compile_mode=None,
    )

    experiment = TrainRunner(
        train_dataset=train_dataset,
        model=model,
        training_args=training_args,
        resume_from_checkpoint=config.resume,
    )

    experiment.train()


def launch(config, main, script):
    """Run the task in this process or start one local worker per GPU."""
    print("\n" + "=" * 50)
    print("SOMA FINE-TUNING CONFIGURATION:")
    print("=" * 50)
    for key, value in vars(config).items():
        print(f"{key}: {value}")
    print("=" * 50 + "\n")

    import torch

    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1

    assert config.num_gpus <= available_gpus or "LOCAL_RANK" in os.environ, (
        f"Number of GPUs requested ({config.num_gpus}) is greater than the available GPUs ({available_gpus})"
    )
    assert config.num_gpus > 0, "Number of GPUs must be greater than 0"
    print(f"Using {config.num_gpus} GPUs")

    # Workers spawned by torchrun must not launch another process group.
    if config.num_gpus == 1 or "LOCAL_RANK" in os.environ or os.environ.get("IS_TORCHRUN", "0") == "1":
        main(config)
        return

    cmd = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={config.num_gpus}",
        "--nnodes=1",
        str(Path(script).absolute()),
        *sys.argv[1:],
    ]
    print("Running torchrun command: ", cmd)
    env = os.environ.copy()
    env["IS_TORCHRUN"] = "1"
    sys.exit(subprocess.run(cmd, env=env, check=False).returncode)
