"""Check shared fine-tuning behavior without loading weights or starting workers."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from gr00t.experiment.soma_training import _adapt_action_head, launch


class TrainingSetupTests(unittest.TestCase):
    def test_matching_horizon_preserves_head(self):
        head = SimpleNamespace(config=SimpleNamespace(action_horizon=8))
        model = SimpleNamespace(action_head=head)
        _adapt_action_head(model, None, 8)
        self.assertIs(model.action_head, head)

    def test_changed_horizon_updates_checkpoint_config(self):
        old = Mock()
        old.config.action_horizon = 8
        model = SimpleNamespace(action_head=old, config=SimpleNamespace(action_head_cfg={}))
        config = SimpleNamespace(tune_projector=True, tune_diffusion_model=False)
        factory = Mock()
        module = SimpleNamespace(FlowmatchingActionHead=factory)
        with patch.dict(sys.modules, {"gr00t.model.action_head.flow_matching_action_head": module}):
            _adapt_action_head(model, config, 16)
        factory.assert_called_once_with(old.config)
        self.assertIs(model.action_head, factory.return_value)
        model.action_head.load_state_dict.assert_called_once_with(old.state_dict(), strict=False)
        model.action_head.set_trainable_parameters.assert_called_once_with(
            tune_projector=True, tune_diffusion_model=False
        )
        self.assertEqual(old.config.action_horizon, 16)
        self.assertEqual(model.action_horizon, 16)
        self.assertEqual(model.config.action_horizon, 16)
        self.assertEqual(model.config.action_head_cfg["action_horizon"], 16)

    @patch("torch.cuda.is_available", return_value=False)
    @patch.dict(os.environ, {"LOCAL_RANK": "0"}, clear=True)
    def test_worker_does_not_spawn_more_workers(self, _available):
        main = Mock()
        config = SimpleNamespace(num_gpus=2)
        with patch("gr00t.experiment.soma_training.subprocess.run") as run:
            launch(config, main, "task.py")
        run.assert_not_called()
        main.assert_called_once_with(config)

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.device_count", return_value=2)
    @patch.dict(os.environ, {}, clear=True)
    def test_parent_preserves_arguments_and_exit_code(self, _count, _available):
        args = ["--output-dir", "run directory"]
        with (
            patch.object(sys, "argv", ["task.py", *args]),
            patch(
                "gr00t.experiment.soma_training.subprocess.run", return_value=SimpleNamespace(returncode=3)
            ) as run,
            self.assertRaises(SystemExit) as result,
        ):
            launch(SimpleNamespace(num_gpus=2), Mock(), "task.py")
        self.assertEqual(result.exception.code, 3)
        self.assertEqual(
            run.call_args.args[0],
            [
                "torchrun",
                "--standalone",
                "--nproc_per_node=2",
                "--nnodes=1",
                str(Path("task.py").absolute()),
                *args,
            ],
        )
        self.assertEqual(run.call_args.kwargs["env"]["IS_TORCHRUN"], "1")
