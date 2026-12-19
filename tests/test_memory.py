"""Numerical CPU regression tests. No pretrained artifacts are required."""

import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from gr00t.preprocess import build_cache
from gr00t.spatial_memory import (
    Instance,
    aggregate,
    refine,
    tokens,
    training_memory,
    validate_weights,
)


def detection(position=0, value=1, label="cup"):
    corners = np.indices((2, 2, 2)).reshape(3, -1).T + position
    return Instance(label, np.full(4, value, dtype=np.float32), corners)


class TinyModel(nn.Module):
    memory_mlp_hidden_dim = 4
    config = None

    def __init__(self, legacy=False):
        super().__init__()
        self.memory_mlp = nn.Linear(4, 4, bias=False)
        nn.init.eye_(self.memory_mlp.weight)
        self.bbox_embedding_mlp = nn.Linear(24, 4, bias=False)
        nn.init.zeros_(self.bbox_embedding_mlp.weight)
        self.spatial_pos_mlp = nn.Identity()
        width = 12 if legacy else 4
        self.sim_mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))
        self.fusion_mlp = nn.Linear(8, 4)
        for layer in (self.sim_mlp[-1], self.fusion_mlp):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)


class MemoryTests(unittest.TestCase):
    def test_multiview(self):
        record = aggregate([[detection(), detection(10)], [detection(10, 3), detection(0, 5)]])
        self.assertEqual(record["overview_labels"], ["cup", "cup"])
        np.testing.assert_allclose(record["overview_memory"][:, 0], [3, 2])

    def test_ema_and_gradients(self):
        for legacy in (True, False):
            model = TinyModel(legacy)
            a, b = [aggregate([[detection(value=v)]]) for v in (1, 5)]
            bank = refine(model, refine(model, [], a), b)
            expected = torch.full((1, 4), 2.0)
            torch.testing.assert_close(tokens(model, bank), expected)
            out = training_memory(model, dict(overview=[a], current_obs=[b]))
            torch.testing.assert_close(out[0], expected)
            out[0].sum().backward()
            self.assertGreater(model.sim_mlp[-1].bias.grad.abs().sum().item(), 0)
            torch.testing.assert_close(tokens(model, refine(model, bank, b)), expected + 0.75)

    def test_occlusion_and_new_object(self):
        model = TinyModel()
        empty = aggregate([[]])
        bank = refine(model, [], empty)
        self.assertTrue(tokens(model, bank).isfinite().all())
        bank = refine(model, bank, aggregate([[detection()]]))
        self.assertIs(refine(model, bank, empty), bank)
        self.assertEqual(len(refine(model, bank, aggregate([[detection(), detection()]]))), 2)

    def test_loading_guard(self):
        model = TinyModel(True)
        copy = TinyModel(True)
        copy.load_state_dict(model.state_dict(), strict=True)
        info = dict(missing_keys=[], unexpected_keys=[])
        validate_weights(copy, info, False)
        info["missing_keys"] = ["sim_mlp.1.weight"]
        with self.assertRaises(ValueError):
            validate_weights(copy, info, True)

    def test_padding_invariance(self):
        path = Path(__file__).resolve().parents[1] / "gr00t/model/action_head/cross_attention_dit.py"
        layer = runpy.run_path(str(path))["SelfAttentionTransformerMaskQuery"]
        attention = layer(
            num_layers=1, num_attention_heads=2, attention_head_dim=4, positional_embeddings=None
        ).eval()
        q = torch.randn(2, 3, 8)
        kv = torch.randn(2, 2, 8)
        mask = torch.tensor([[True, False], [True, True]])
        before = attention(q, encoder_hidden_states=kv, encoder_attention_mask=mask)
        kv[0, 1] += 1000
        after = attention(q, encoder_hidden_states=kv, encoder_attention_mask=mask)
        torch.testing.assert_close(before, after)

    def test_no_future_leakage(self):
        class Dataset:
            trajectory_ids, trajectory_lengths = [7], [5]
            dataset_path = "."

            def get_episode_chunk(self, i):
                return 0

            def get_trajectory_data(self, i):
                return []

            def get_video(self, i, camera, t):
                return np.full((1, 2, 2, 3), t, np.uint8)

        def observe(images):
            return int(np.asarray(images[0])[0, 0, 0])

        with patch("gr00t.preprocess.scan", return_value=[np.full((1, 1, 3), 9)]):
            for real in (True, False):
                cache = build_cache(Dataset(), 2, "camera", observe, real)["7"]
                self.assertEqual(cache["overview"], 9 if real else 0)
                self.assertEqual([cache[str(i)] for i in range(5)], [0, 0, 2, 2, 4])

    def test_dit_training_and_rollout(self):
        from transformers.feature_extraction_utils import BatchFeature

        from gr00t.model.action_head.flow_matching_action_head import (
            FlowmatchingActionHead,
            FlowmatchingActionHeadConfig,
        )

        args = dict(
            num_attention_heads=2, attention_head_dim=4, num_layers=1, dropout=0.0, positional_embeddings=None
        )
        config = FlowmatchingActionHeadConfig(
            hidden_size=8,
            input_embedding_dim=8,
            action_dim=3,
            action_horizon=2,
            backbone_embedding_dim=8,
            max_state_dim=4,
            max_num_embodiments=2,
            num_target_vision_tokens=1,
            num_inference_timesteps=2,
            diffusion_model_cfg=dict(args, output_dim=8, cross_attention_dim=8),
            vl_self_attention_cfg=args,
            use_vlln=True,
        )
        head = FlowmatchingActionHead(config)
        inputs = BatchFeature(
            data=dict(
                state=torch.ones(2, 1, 4),
                action=torch.ones(2, 2, 3),
                action_mask=torch.ones(2, 2, 3),
                embodiment_id=torch.tensor([0, 1]),
            )
        )

        def context():
            return BatchFeature(
                data=dict(
                    backbone_features=torch.randn(2, 3, 8),
                    backbone_attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
                )
            )

        loss = head(context(), inputs).loss
        self.assertTrue(loss.isfinite())
        loss.backward()
        actions = head.eval().get_action(context(), inputs).action_pred
        self.assertEqual(actions.shape, (2, 2, 3))
        self.assertTrue(actions.isfinite().all())

    def test_online_bank_reset_and_occlusion(self):
        from types import SimpleNamespace

        from gr00t.model.soma_infer import SOMAInfer

        model = TinyModel()
        model.overview_memory = None
        model.geometry_head = model.det_head = model.perception_head = None
        model.device = "cpu"
        model.prepare_input = lambda x: (x, x)
        model.backbone = lambda x: x
        model.boost_backbone_outputs_spatial = lambda _, memories: memories
        model.action_head = SimpleNamespace(get_action=lambda x, _: x)
        model.validate_data = lambda *a, **kw: None

        def step(lengths):
            return SOMAInfer.get_action_prior(model, {"current_lengths": lengths, "obs_imgs": [None, None]})

        first = aggregate([[detection()]])
        later = aggregate([[detection(value=5)]])
        empty = aggregate([[]])
        with patch(
            "gr00t.model.soma_infer.observe_images", side_effect=[first, first, later, empty, later, later]
        ):
            step([0, 0])
            a, b = step([1, 1])
            self.assertEqual((a.mean().item(), b.mean().item()), (2, 1))
            a, b = step([2, 0])
            self.assertEqual((a.mean().item(), b.mean().item()), (2.75, 5))

    def test_ablation_modes(self):
        from types import SimpleNamespace

        model = TinyModel()
        a, b = [aggregate([[detection(value=v)]]) for v in (1, 5)]
        for mode, value in (
            ("no_update", 1),
            ("no_geometry", 2),
            ("no_appearance", 0),
            ("similarity_only", 3),
            ("gate_only", 3),
        ):
            model.config = SimpleNamespace(soma_ablation=mode)
            out = training_memory(model, dict(overview=[a], current_obs=[b]))
            self.assertEqual(out[0].mean().item(), value)
