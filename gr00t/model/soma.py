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

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import tree
from huggingface_hub import snapshot_download
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

from .action_head.flow_matching_action_head import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)
from .backbone import EagleBackbone

BACKBONE_FEATURE_KEY = "backbone_features"
ACTION_KEY = "action_pred"
LOSS_KEY = "loss"
ERROR_MSG = "Error: unexpected input/output"
N_COLOR_CHANNELS = 3


@dataclass
class SOMAConfig(PretrainedConfig):
    model_type = "soma"
    backbone_cfg: dict = field(init=False, metadata={"help": "Backbone configuration."})

    action_head_cfg: dict = field(init=False, metadata={"help": "Action head configuration."})

    action_horizon: int = field(init=False, metadata={"help": "Action horizon."})

    action_dim: int = field(init=False, metadata={"help": "Action dimension."})
    compute_dtype: str = field(default="float32", metadata={"help": "Compute dtype."})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


class SOMA(PreTrainedModel):
    """Condition action prediction on vision, language, and object-level spatial memory.

    The backbone produces a variable-length feature sequence per example.
    During inference, action_pred has shape (batch, horizon, action_dim).
    """

    supports_gradient_checkpointing = True
    config_class = SOMAConfig

    def __init__(
        self,
        config: SOMAConfig,
        local_model_path: str = "",
    ):
        assert isinstance(config.backbone_cfg, dict)
        assert isinstance(config.action_head_cfg, dict)

        super().__init__(config)
        self.local_model_path = local_model_path

        self.backbone = EagleBackbone(**config.backbone_cfg)
        action_head_cfg = FlowmatchingActionHeadConfig(**config.action_head_cfg)
        self.action_head = FlowmatchingActionHead(action_head_cfg)

        self.action_horizon = config.action_horizon
        self.action_dim = config.action_dim
        self.compute_dtype = config.compute_dtype

        self.n_layer = None
        self.perception_head = None
        self.geometry_head = None
        self.det_head = None

        # Encode 3D box coordinates in the same feature space as object appearance.
        self.memory_mlp_hidden_dim = 384

        self.bbox_embedding_mlp = torch.nn.Sequential(
            nn.LayerNorm(8 * 3),
            nn.Linear(8 * 3, self.memory_mlp_hidden_dim * 2),
            nn.GELU(),
            nn.Linear(self.memory_mlp_hidden_dim * 2, self.memory_mlp_hidden_dim * 2),
            nn.GELU(),
            nn.Linear(self.memory_mlp_hidden_dim * 2, self.memory_mlp_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.memory_mlp_hidden_dim),
        )
        self.spatial_pos_mlp = torch.nn.Sequential(
            nn.LayerNorm(self.memory_mlp_hidden_dim),
            nn.Linear(self.memory_mlp_hidden_dim, self.memory_mlp_hidden_dim * 2),
            nn.GELU(),
            nn.Linear(self.memory_mlp_hidden_dim * 2, self.memory_mlp_hidden_dim * 2),
            nn.GELU(),
            nn.Linear(self.memory_mlp_hidden_dim * 2, self.memory_mlp_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.memory_mlp_hidden_dim),
        )

        self.memory_mlp = torch.nn.Sequential(
            nn.LayerNorm(self.memory_mlp_hidden_dim),
            nn.Linear(self.memory_mlp_hidden_dim, self.memory_mlp_hidden_dim * 2),
            nn.GELU(),
            nn.Linear(self.memory_mlp_hidden_dim * 2, self.memory_mlp_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.memory_mlp_hidden_dim),
        )

        # Prefer the checkpoint tensor width. Fall back to old architecture metadata.
        legacy = any(name.upper().startswith(("MAP", "GAP", "SOMA")) for name in (config.architectures or []))
        config.soma_similarity_inputs = getattr(config, "soma_similarity_inputs", 3 if legacy else 1)
        similarity_width = self.memory_mlp_hidden_dim * config.soma_similarity_inputs
        self.sim_mlp = torch.nn.Sequential(
            nn.LayerNorm(similarity_width),
            nn.Linear(similarity_width, self.memory_mlp_hidden_dim * 2),
            nn.GELU(),
            nn.Linear(self.memory_mlp_hidden_dim * 2, self.memory_mlp_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.memory_mlp_hidden_dim),
        )
        self.fusion_mlp = torch.nn.Sequential(
            nn.LayerNorm(self.memory_mlp_hidden_dim * 2),
            nn.Linear(self.memory_mlp_hidden_dim * 2, self.memory_mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(self.memory_mlp_hidden_dim, self.memory_mlp_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.memory_mlp_hidden_dim),
        )

        from .action_head.cross_attention_dit import SelfAttentionTransformerMaskQuery

        attn_cfg = {
            "attention_head_dim": 64,
            "dropout": 0.2,
            "final_dropout": True,
            "num_attention_heads": 32,
            "num_layers": 3,
            "positional_embeddings": None,
        }
        self.boosting_transformer = SelfAttentionTransformerMaskQuery(**attn_cfg)

        self.memory_alignment_mlp = torch.nn.Sequential(
            nn.LayerNorm(self.memory_mlp_hidden_dim),
            nn.Linear(self.memory_mlp_hidden_dim, self.memory_mlp_hidden_dim * 2),
            nn.GELU(),
            nn.Linear(self.memory_mlp_hidden_dim * 2, action_head_cfg.backbone_embedding_dim),
            nn.GELU(),
            nn.LayerNorm(action_head_cfg.backbone_embedding_dim),
        )

    def initialize_memory(self):
        """Initialize the memory projections and retrieval layers for a fresh backbone."""
        self.bbox_embedding_mlp.apply(self._init_layer_weight)
        self.spatial_pos_mlp.apply(self._init_layer_weight)
        self.memory_mlp.apply(self._init_layer_weight)
        self.sim_mlp.apply(self._init_layer_weight)
        self.fusion_mlp.apply(self._init_layer_weight)
        self.memory_alignment_mlp.apply(self._init_layer_weight)
        self.boosting_transformer.apply(self._init_layer_weight)

    def _init_layer_weight(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
            if m.bias is not None:
                fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(m.weight)
                bound = 1 / math.sqrt(fan_in)
                torch.nn.init.uniform_(m.bias, -bound, bound)

        elif isinstance(m, torch.nn.Embedding):
            torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)

        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.ones_(m.weight)
            torch.nn.init.zeros_(m.bias)

    def process_spatial_memory(self, inputs):
        from gr00t.spatial_memory import training_memory

        return training_memory(self, inputs)

    def filtering_keys(self, input):
        """Remove cached observations after building the memory tokens."""

        if "overview" in input:
            del input["overview"]

        if "current_obs" in input:
            del input["current_obs"]

        return input

    def validate_inputs(self, inputs):

        detected_error = False
        error_msg = ERROR_MSG
        if "action" in inputs:
            action = inputs["action"]
            type_ok = isinstance(action, torch.Tensor)
            shape_ok = (
                len(action.shape) == 3
                and action.shape[1] == self.action_horizon
                and action.shape[2] == self.action_dim
            )
            if not type_ok:
                error_msg += f"\n{action.dtype=}"
                detected_error = True
            if not shape_ok:
                error_msg += f"\n{action.shape=}"
                detected_error = True

        if "video" in inputs:
            video = inputs["video"]
            type_ok = isinstance(video, np.ndarray)
            dtype_ok = video.dtype == np.uint8
            shape_ok = len(video.shape) == 6 and video.shape[3] == N_COLOR_CHANNELS
            if not type_ok:
                error_msg += f"\n{type(video)=}"
                detected_error = True
            if not dtype_ok:
                error_msg += f"\n{video.dtype=}"
                detected_error = True
            if not shape_ok:
                error_msg += f"\n{video.shape=}"
                detected_error = True

        if detected_error:
            raise ValueError(error_msg)

    def validate_data(self, action_head_outputs, backbone_outputs, is_training):
        fail_backbone = (
            not isinstance(backbone_outputs, BatchFeature) or BACKBONE_FEATURE_KEY not in backbone_outputs
        )

        if fail_backbone:
            error_msg = ERROR_MSG
            error_msg += f"\n{isinstance(backbone_outputs, BatchFeature)=}"
            error_msg += f"\n{BACKBONE_FEATURE_KEY in backbone_outputs=}"
            error_msg += f"\n{backbone_outputs[BACKBONE_FEATURE_KEY].shape=}"
            raise ValueError(error_msg)

        fail_action_head = (not isinstance(action_head_outputs, BatchFeature)) or not (
            (
                LOSS_KEY in action_head_outputs and is_training
            )  # there might not be an action prediction during training
            or (
                ACTION_KEY in action_head_outputs
                and action_head_outputs[ACTION_KEY].shape[1] == self.action_horizon
                and action_head_outputs[ACTION_KEY].shape[2] == self.action_dim
            )
        )

        if fail_action_head:
            error_msg = ERROR_MSG
            error_msg += f"\n{isinstance(action_head_outputs, BatchFeature)=}"
            error_msg += f"\n{LOSS_KEY in action_head_outputs=}"
            error_msg += f"\n{action_head_outputs[ACTION_KEY].shape=}"
            error_msg += f"\n{self.action_horizon=}"
            error_msg += f"\n{self.action_dim=}"
            raise ValueError(error_msg)

    def boost_backbone_outputs_spatial(self, backbone_outputs, memories):
        """Let backbone tokens attend to the valid object tokens of each sample."""
        backbone_features = backbone_outputs["backbone_features"]  # (B, T, D)
        total_memory = pad_sequence(memories, batch_first=True)

        # True marks valid objects. Padding must never contribute to retrieval.
        lengths = torch.tensor([m.size(0) for m in memories], device=total_memory.device)
        max_len = total_memory.size(1)
        memory_mask = torch.arange(max_len, device=total_memory.device)[None, :] < lengths[:, None]

        total_memory_expand = self.memory_alignment_mlp(total_memory)  # (B, M, D)
        boosted_backbone_features = self.boosting_transformer(
            backbone_features,
            attention_mask=None,
            encoder_hidden_states=total_memory_expand,
            encoder_attention_mask=memory_mask,
        )

        backbone_outputs["backbone_features"] = boosted_backbone_features
        return backbone_outputs

    def forward(
        self,
        inputs: dict,
    ) -> BatchFeature:

        final_obs_memory = self.process_spatial_memory(inputs)

        inputs = self.filtering_keys(dict(inputs))
        backbone_inputs, action_inputs = self.prepare_input(inputs)

        backbone_outputs = self.backbone(backbone_inputs)

        # Retrieve spatial context before predicting the action sequence.
        backbone_outputs = self.boost_backbone_outputs_spatial(backbone_outputs, final_obs_memory)

        action_head_outputs = self.action_head(backbone_outputs, action_inputs)

        self.validate_data(action_head_outputs, backbone_outputs, is_training=True)

        return action_head_outputs

    def get_action(
        self,
        inputs: dict,
    ) -> BatchFeature:
        """Predict without online memory. Use SOMAInfer.get_action_prior for stateful rollout."""
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        action_head_outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        self.validate_data(action_head_outputs, backbone_outputs, is_training=False)
        return action_head_outputs

    def prepare_input(self, inputs) -> Tuple[BatchFeature, BatchFeature]:
        self.validate_inputs(inputs)
        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        def to_device_with_maybe_dtype(x):
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x)
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.action_head.dtype)
            else:
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_maybe_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_maybe_dtype, action_inputs)
        return backbone_inputs, action_inputs

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        tune_visual = kwargs.pop("tune_visual", True)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)

        print(f"Loading pretrained policy from {pretrained_model_name_or_path}")
        print(f"Tune backbone vision tower: {tune_visual}")
        print(f"Tune backbone LLM: {tune_llm}")
        print(f"Tune action head projector: {tune_projector}")
        print(f"Tune action head DiT: {tune_diffusion_model}")

        from gr00t.spatial_memory import checkpoint_width, validate_weights

        local_model_path = str(pretrained_model_name_or_path)
        if not Path(local_model_path).is_dir():
            local_model_path = snapshot_download(local_model_path, repo_type="model")
        cfg = kwargs.pop("config", None)
        if cfg is None:
            metadata, _ = cls.config_class.get_config_dict(local_model_path)
            # Legacy exports stored the base model ID. Preserve the tensor layout.
            if metadata.get("model_type") == "gr00t_n1_5":
                metadata["model_type"] = cls.config_class.model_type
            cfg = cls.config_class.from_dict(metadata)
        width = checkpoint_width(local_model_path)
        if width is not None:
            cfg.soma_similarity_inputs = width
        kwargs["config"] = cfg
        return_info = kwargs.pop("output_loading_info", False)
        pretrained_model, info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True, **kwargs
        )

        validate_weights(pretrained_model, info, allow_base=cls is SOMA)

        pretrained_model.backbone.set_trainable_parameters(tune_visual=tune_visual, tune_llm=tune_llm)
        pretrained_model.action_head.set_trainable_parameters(
            tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
        )

        return (pretrained_model, info) if return_info else pretrained_model


# Register SOMA with the Transformers auto classes.
AutoConfig.register("soma", SOMAConfig)

AutoModel.register(SOMAConfig, SOMA)
