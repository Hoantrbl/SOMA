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

import os
from dataclasses import dataclass, field
from typing import List, Literal

import tyro

from gr00t.data.embodiment_tags import EMBODIMENT_TAG_MAPPING, EmbodimentTag
from gr00t.experiment.soma_training import launch, train
from gr00t.soma_paths import DATA, WEIGHTS


@dataclass
class ArgsConfig:
    """SOMA fine-tuning configuration."""

    sampling_interval: int = 20
    ablation: Literal["full", "no_update", "no_geometry", "no_appearance", "similarity_only", "gate_only"] = "full"

    # Dataset parameters
    dataset_path: List[str] = field(
        default_factory=lambda: [str(p) for p in sorted((DATA / "outofvision").glob("task*-lerobot"))]
    )
    """Dataset directories that share a single data configuration."""

    output_dir: str = "./checkpoints/realworld"
    """Directory to save model checkpoints."""

    # Number of episodes per task. Set to zero to use all episodes.
    few_shot_num: int = 0

    data_config: str = "alphabot2_head_left_arms"
    """
    Data configuration to use for training.
    Options:
    - Built-in configs: Use predefined config names like 'so100', 'fourier_gr1_arms_only', 'unitree_g1'.
    - External configs: Use 'module:ClassName' format to load custom configs from external files. e.g. 'my_dir.my_configs:RobotConfig'
    See gr00t/experiment/data_config.py for more details.
    """

    # Training parameters
    batch_size: int = 60
    """Batch size per GPU for training."""

    max_steps: int = 30000
    """Maximum number of training steps."""

    num_gpus: int = 32
    """Number of GPUs to use for training."""

    save_steps: int = 5000
    """Number of steps between saving checkpoints."""

    # Model parameters
    base_model_path: str = str(WEIGHTS / "GR00T-N1.5-3B")
    """Path or HuggingFace model ID for the base model."""

    tune_llm: bool = False
    """Whether to fine-tune the language model backbone."""

    tune_visual: bool = True
    """Whether to fine-tune the vision tower."""

    tune_projector: bool = True
    """Whether to fine-tune the projector."""

    tune_diffusion_model: bool = True
    """Whether to fine-tune the diffusion model."""

    resume: bool = False
    """Whether to resume from a checkpoint."""

    # Advanced training parameters
    learning_rate: float = 3e-5
    """Learning rate for training."""

    weight_decay: float = 1e-5
    """Weight decay for AdamW optimizer."""

    warmup_ratio: float = 0.05
    """Ratio of total training steps used for warmup."""

    lora_rank: int = 0
    """Rank for the LoRA model. If 0, no LoRA will be used."""

    lora_alpha: int = 16
    """Alpha value for the LoRA model."""

    lora_dropout: float = 0.1
    """Dropout rate for the LoRA model."""

    lora_full_model: bool = False
    """Whether to use the full model for LoRA. If False, only the action head will be trained."""

    dataloader_num_workers: int = 10
    """Number of workers for data loading per GPU."""

    dataloader_prefetch_factor: int = 4
    """Prefetch factor for data loading."""

    report_to: Literal["wandb", "tensorboard", "azure_ml"] = "tensorboard"
    """Where to report training metrics (e.g., 'wandb', 'tensorboard', 'azure_ml')."""

    # Data loading parameters
    embodiment_tag: Literal[tuple(EMBODIMENT_TAG_MAPPING.keys())] = "new_embodiment"
    """Embodiment tag to use for training. e.g. 'new_embodiment', 'gr1'"""

    video_backend: Literal["decord", "torchvision_av"] = "decord"
    """Video backend to use for training. [decord, torchvision_av]"""

    # Mixture dataset parameters
    balance_dataset_weights: bool = True
    """Scale each dataset weight by the number of steps in that dataset."""

    balance_trajectory_weights: bool = True
    """Sample trajectories in proportion to their length. Disable for uniform sampling."""


def main(config: ArgsConfig):
    """Build the task dataset and derive the action horizon from its modality configuration."""
    from gr00t.data.dataset import LeRobotMixtureDatasetPrior, LeRobotPriorDatasetV2
    from gr00t.experiment.data_config import load_data_config

    embodiment_tag = EmbodimentTag(config.embodiment_tag)

    data_config_cls = load_data_config(config.data_config)
    modality_configs = data_config_cls.modality_config()
    transforms = data_config_cls.transform()

    # Load one dataset directly or combine multiple tasks into a mixture.
    if not config.dataset_path:
        raise ValueError("Specify one or more tasks with --dataset-path")
    if len(config.dataset_path) == 1:
        train_dataset = LeRobotPriorDatasetV2(
            sampling_interval=config.sampling_interval,
            dataset_path=config.dataset_path[0],
            modality_configs=modality_configs,
            transforms=transforms,
            embodiment_tag=embodiment_tag,  # This will override the dataset's embodiment tag to "new_embodiment"
            video_backend=config.video_backend,
            few_shot_num=config.few_shot_num,
        )
    else:
        single_datasets = []
        for p in config.dataset_path:
            assert os.path.exists(p), f"Dataset path {p} does not exist"
            dataset = LeRobotPriorDatasetV2(
                sampling_interval=config.sampling_interval,
                dataset_path=p,
                modality_configs=modality_configs,
                transforms=transforms,
                embodiment_tag=embodiment_tag,
                video_backend=config.video_backend,
                few_shot_num=config.few_shot_num,
            )
            single_datasets.append(dataset)

        train_dataset = LeRobotMixtureDatasetPrior(
            data_mixture=[(dataset, 1.0) for dataset in single_datasets],
            mode="train",
            balance_dataset_weights=config.balance_dataset_weights,
            balance_trajectory_weights=config.balance_trajectory_weights,
            seed=42,
            metadata_config={
                "percentile_mixing_method": "weighted_average",
            },
        )
        print(f"Loaded {len(single_datasets)} datasets, with {config.dataset_path} ")

    train(config, train_dataset, len(data_config_cls.action_indices))


if __name__ == "__main__":
    launch(tyro.cli(ArgsConfig), main, __file__)
