"""Exercise HF saving/loading with small substitutes for the external backbone and DiT."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from gr00t.model import soma as implementation
from gr00t.spatial_memory import Instance, aggregate, checkpoint_width, training_memory


class SmallModule(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(4, 4)

    def set_trainable_parameters(self, **kwargs):
        pass


class CheckpointTests(unittest.TestCase):
    def test_memory_roundtrip(self):
        for width in (1, 3):
            with (
                self.subTest(width=width),
                tempfile.TemporaryDirectory() as root,
                patch.object(implementation, "EagleBackbone", SmallModule),
                patch.object(implementation, "FlowmatchingActionHead", SmallModule),
                patch(
                    "gr00t.model.action_head.cross_attention_dit.SelfAttentionTransformerMaskQuery", SmallModule
                ),
            ):
                config = implementation.SOMAConfig(
                    backbone_cfg={},
                    action_head_cfg={"backbone_embedding_dim": 4},
                    action_horizon=2,
                    action_dim=4,
                    soma_similarity_inputs=width,
                )
                model = implementation.SOMA(config, root).eval()
                record = aggregate([[Instance("cup", torch.ones(384).numpy(), None)]])
                inputs = {"overview": [record], "current_obs": [record]}
                before = training_memory(model, inputs)[0]
                model.save_pretrained(root)
                path = Path(root, "config.json")
                cfg = json.loads(path.read_text())
                if width == 3:
                    del cfg["soma_similarity_inputs"]
                    cfg["architectures"] = ["MAP"]
                    cfg["model_type"] = "gr00t_n1_5"
                    path.write_text(json.dumps(cfg))
                self.assertEqual(checkpoint_width(root), width)
                restored = implementation.SOMA.from_pretrained(root).eval()
                torch.testing.assert_close(before, training_memory(restored, inputs)[0])
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, restored.state_dict()[key])
