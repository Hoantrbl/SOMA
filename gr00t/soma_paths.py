"""Shared dataset and model locations for SOMA."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("SOMA_DATA", ROOT / "data")).expanduser()
WEIGHTS = Path(os.getenv("SOMA_WEIGHTS", ROOT / "checkpoint")).expanduser()
ROBOCASA_TASKS = (
    "gr1_arms_waist.CanToDrawer",
    "gr1_arms_waist.CupToDrawer",
    "gr1_arms_waist.CuttingboardToBasket",
    "gr1_arms_waist.CuttingboardToCardboardBox",
    "gr1_arms_waist.CuttingboardToPan",
    "gr1_arms_waist.CuttingboardToPot",
    "gr1_arms_waist.CuttingboardToTieredBasket",
    "gr1_arms_waist.PlaceBottleToCabinet",
    "gr1_arms_waist.PlacematToBasket",
    "gr1_arms_waist.PlacematToBowl",
    "gr1_arms_waist.PlacematToPlate",
    "gr1_arms_waist.PlacematToTieredShelf",
    "gr1_arms_waist.PlaceMilkToMicrowave",
    "gr1_arms_waist.PlateToBowl",
    "gr1_arms_waist.PlateToCardboardBox",
    "gr1_arms_waist.PlateToPan",
    "gr1_arms_waist.PlateToPlate",
    "gr1_arms_waist.PotatoToMicrowave",
    "gr1_arms_waist.TrayToCardboardBox",
    "gr1_arms_waist.TrayToPlate",
    "gr1_arms_waist.TrayToPot",
    "gr1_arms_waist.TrayToTieredBasket",
    "gr1_arms_waist.TrayToTieredShelf",
    "gr1_arms_waist.WineToCabinet",
)


def robocasa_paths() -> list[str]:
    root = DATA / "PhysicalAI-Robotics-GR00T-X-Embodiment-Sim"
    return [str(root / task) for task in ROBOCASA_TASKS]


def load_dino():
    """Use the pinned checkout with optional local ViT-S+ weights."""
    import torch

    weights = os.getenv("SOMA_DINO_WEIGHTS")
    options = {"weights": str(Path(weights).expanduser().resolve())} if weights else {}
    return torch.hub.load(str(ROOT / "dinov3"), "dinov3_vits16plus", source="local", **options)


def select_trajectories(ids, lengths, limit, seed=42):
    """Sample N episodes without replacement, consistently across ranks. Zero keeps every episode."""
    if limit < 0:
        raise ValueError("few_shot_num must be non-negative")
    if len(ids) != len(lengths):
        raise ValueError("Episode IDs and lengths must have equal sizes")
    if not limit or limit >= len(ids):
        return ids, lengths
    import random

    indices = sorted(random.Random(seed).sample(range(len(ids)), limit))
    if isinstance(ids, list):
        return [ids[i] for i in indices], [lengths[i] for i in indices]
    return ids[indices], lengths[indices]
