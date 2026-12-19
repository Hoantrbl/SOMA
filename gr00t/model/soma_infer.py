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

import torch

from gr00t.episode_memory import reset_overviews
from gr00t.perception import observe_images
from gr00t.soma_paths import WEIGHTS, load_dino
from gr00t.spatial_memory import refine, tokens

from .soma import SOMA


class SOMAInfer(SOMA):
    """Run SOMA with shared model weights and a separate memory bank per environment."""

    def __init__(self, config, local_model_path=""):
        super().__init__(config, local_model_path)
        self.overview_memory = None

    def set_memory_size(
        self,
        memory_size: int,
    ) -> int:
        self.memory_size = memory_size
        print(f"Set memory size to {memory_size}")
        self.overview_memory = {i: None for i in range(memory_size)}
        return 1

    @torch.inference_mode()
    def get_action_prior(self, inputs):
        """Reset only environments at step zero, then refine each bank before predicting actions."""
        inputs = dict(inputs)
        lengths = inputs.pop("current_lengths")
        images = inputs.pop("obs_imgs")
        scans = inputs.pop("overview_frames", None)
        if len(images) != len(lengths):
            raise ValueError("One episode length is required per observation")
        banks = reset_overviews(self.overview_memory, lengths)
        memories = []
        for i, image in enumerate(images):
            bank = banks[i] or []
            if lengths[i] == 0 and scans is not None and scans[i] is not None:
                from PIL import Image

                frames = [Image.fromarray(frame).convert("RGB") for frame in scans[i]]
                overview = observe_images(
                    frames, self.geometry_head, self.det_head, self.perception_head, self.device
                )
                bank = refine(self, [], overview)
            record = observe_images([image], self.geometry_head, self.det_head, self.perception_head, self.device)
            banks[i] = refine(self, bank, record)
            memories.append(tokens(self, banks[i]))

        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.boost_backbone_outputs_spatial(self.backbone(backbone_inputs), memories)
        outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        self.validate_data(outputs, backbone_outputs, is_training=False)
        self.overview_memory = banks
        return outputs

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        from ultralytics import YOLO
        from vggt.models.vggt import VGGT

        return_info = kwargs.pop("output_loading_info", False)
        pretrained_model, info = super().from_pretrained(
            pretrained_model_name_or_path, output_loading_info=True, **kwargs
        )
        pretrained_model.n_layers = 12  # DINOv3 ViT-S+
        pretrained_model.perception_head = load_dino()
        pretrained_model.det_head = YOLO(str(WEIGHTS / "yolov8x-worldv2.pt"))

        pretrained_model.det_head.overrides["verbose"] = False
        pretrained_model.det_head.overrides["show"] = False

        def frozen_train(*args, **kwargs):
            pretrained_model.det_head.model.eval()
            return pretrained_model.det_head

        pretrained_model.det_head.train = frozen_train

        pretrained_model.geometry_head = VGGT.from_pretrained(str(WEIGHTS / "VGGT-1B"))

        pretrained_model.geometry_head.eval()
        pretrained_model.geometry_head.requires_grad_(False)
        pretrained_model.det_head.eval()
        pretrained_model.det_head.model.requires_grad_(False)
        pretrained_model.perception_head.eval()
        pretrained_model.perception_head.requires_grad_(False)

        return (pretrained_model, info) if return_info else pretrained_model
