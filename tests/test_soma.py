"""Lightweight checks that run without CUDA or downloaded models."""

import ast
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from gr00t import soma_paths as paths


class ReleaseTests(unittest.TestCase):
    def test_task_paths(self):
        with patch.object(paths, "DATA", Path("/example data")):
            tasks = paths.robocasa_paths()
            self.assertEqual(len(set(tasks)), 24)
            self.assertTrue(all(task.startswith("/example data/") for task in tasks))
            self.assertTrue(tasks[0].endswith("gr1_arms_waist.CanToDrawer"))

    def test_episode_selection(self):
        ids, lengths = [8, 5, 2], [10, 30, 20]
        self.assertEqual(paths.select_trajectories(ids, lengths, 2), ([8, 2], [10, 20]))
        for limit in (0, 5):
            self.assertEqual(paths.select_trajectories(ids, lengths, limit), (ids, lengths))
        with self.assertRaises(ValueError):
            paths.select_trajectories(ids, lengths, -1)

    def test_local_dino_weights(self):
        torch = Mock()
        with patch.dict("sys.modules", torch=torch), patch.dict(os.environ, SOMA_DINO_WEIGHTS="model.pth"):
            paths.load_dino()
        torch.hub.load.assert_called_once_with(
            str(paths.ROOT / "dinov3"),
            "dinov3_vits16plus",
            source="local",
            weights=str(Path("model.pth").resolve()),
        )

    def test_training_dataset_arguments(self):
        source = ast.parse((paths.ROOT / "gr00t/data/dataset.py").read_text())
        cls = next(n for n in source.body if getattr(n, "name", "") == "LeRobotPriorDatasetV2")
        init = next(n for n in cls.body if getattr(n, "name", "") == "__init__")
        accepted = {arg.arg for arg in init.args.args}
        scripts = list((paths.ROOT / "scripts").glob("soma_finetune*.py"))
        self.assertEqual(len(scripts), 4)
        for script in scripts:
            calls = [
                n
                for n in ast.walk(ast.parse(script.read_text()))
                if isinstance(n, ast.Call) and getattr(n.func, "id", "") == cls.name
            ]
            self.assertTrue(calls, script.name)
            for call in calls:
                self.assertFalse({k.arg for k in call.keywords} - accepted, script.name)

    def test_independent_episode_resets(self):
        from gr00t.episode_memory import reset_overviews

        self.assertEqual(reset_overviews(None, [0]), {0: None})
        memory = {0: "cup", 1: "drawer"}
        self.assertEqual(reset_overviews(memory, [0, 4]), {0: None, 1: "drawer"})
        self.assertEqual(reset_overviews(memory, [2]), {0: None})
