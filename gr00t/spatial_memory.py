"""Instance association and recurrent refinement shared by training and rollout."""

import os
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Instance:
    label: str
    feature: np.ndarray
    box: np.ndarray | None
    token: torch.Tensor | None = None
    count: int = 1


def similarity(a, b, mode="full"):
    if a.label != b.label:
        return -1.0
    norm = np.linalg.norm(a.feature) * np.linalg.norm(b.feature)
    cosine = float(a.feature @ b.feature) / max(float(norm), 1e-8)
    if mode == "no_geometry" or a.box is None or b.box is None:
        if mode == "no_appearance":
            return -1.0
        return cosine
    scale = max(np.linalg.norm(np.ptp(box, axis=0)) for box in (a.box, b.box))
    distance = np.linalg.norm(a.box.mean(0) - b.box.mean(0))
    geometry = np.exp(-distance / max(scale, 1e-6))
    return geometry if mode == "no_appearance" else 0.5 * (cosine + geometry)


def associate(previous, observations, mode="full"):
    """Greedy maximum-score matching, with each endpoint used at most once."""
    threshold = float(os.getenv("SOMA_MATCH_THRESHOLD", "0.7"))
    if not 0 < threshold <= 1:
        raise ValueError("SOMA_MATCH_THRESHOLD must be in (0, 1]")
    edges = [
        (similarity(old, new, mode), i, j)
        for i, old in enumerate(previous)
        for j, new in enumerate(observations)
        if old.label == new.label
    ]
    matches, used = {}, set()
    for score, i, j in sorted(edges, reverse=True):
        if score >= threshold and i not in used and j not in matches:
            matches[j] = i
            used.add(i)
    return matches


def aggregate(frames):
    """Fuse across views only. Distinct detections in one view stay distinct."""
    bank = []
    for frame in frames:
        matches = associate(bank, frame)
        for j, item in enumerate(frame):
            if j not in matches:
                bank.append(item)
                continue
            old = bank[matches[j]]
            n = old.count
            feature = (old.feature * n + item.feature) / (n + 1)
            box = old.box if item.box is None else item.box
            if old.box is not None and item.box is not None:
                box = (old.box * n + item.box) / (n + 1)
            bank[matches[j]] = Instance(item.label, feature, box, count=n + 1)
    return {
        "overview_labels": [x.label for x in bank],
        "overview_memory": np.asarray([x.feature for x in bank], dtype=np.float32),
        "instance_boxes": [x.box for x in bank],
    }


def array(value):
    if torch.is_tensor(value):
        return value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def unpack(record):
    labels = record["overview_labels"]
    features = array(record["overview_memory"])
    boxes = record.get("instance_boxes")
    if boxes is None:
        # Earlier caches kept a separate list of boxes, indexed by class.
        groups = {}
        for label, box in zip(record["bbox_3d_labels"], record["bbox_3d_corners"]):
            groups.setdefault(label, []).append(array(box))
        boxes = [np.mean(groups[k], axis=0) if k in groups else None for k in labels]
    if len(labels) != len(features) or len(labels) != len(boxes):
        raise ValueError("Inconsistent feature, class and box counts in memory cache")
    return [
        Instance(k, f, None if b is None else array(b))
        for k, f, b in zip(labels, features, boxes)
        if k != "no_object"
    ]


def encode(model, items):
    """Project appearance and geometry into the memory token space."""
    ref = next(model.memory_mlp.parameters())
    features = np.stack([x.feature for x in items])
    boxes = np.stack([x.box if x.box is not None else np.zeros((8, 3)) for x in items])
    appearance = model.memory_mlp(torch.as_tensor(features, device=ref.device, dtype=ref.dtype))
    positions = model.bbox_embedding_mlp(
        torch.as_tensor(boxes, device=ref.device, dtype=ref.dtype).reshape(-1, 24)
    )
    geometry = model.spatial_pos_mlp(positions)
    mode = getattr(model.config, "soma_ablation", "full")
    if mode == "no_geometry":
        return appearance
    if mode == "no_appearance":
        return geometry
    return appearance + geometry


def refine(model, bank, record):
    """Update matched instances, retain occluded objects, and append new detections."""
    items = unpack(record)
    if not items:
        return bank
    mode = getattr(model.config, "soma_ablation", "full")
    if mode == "no_update" and bank:
        return bank
    matches = associate(bank, items, mode)
    updated = list(bank)
    for j, (item, token) in enumerate(zip(items, encode(model, items))):
        if j in matches:
            old = bank[matches[j]].token
            pair = torch.cat((old, token))
            delta = old - token
            # Appendix checkpoints use a three-part input. New models use Eq. 1.
            inputs = torch.cat((pair, delta)) if model.sim_mlp[0].normalized_shape[0] == 3 * len(delta) else delta
            sim = model.sim_mlp(inputs).sigmoid()
            gate = model.fusion_mlp(pair).sigmoid()
            alpha = {"similarity_only": sim, "gate_only": gate}.get(mode, sim * gate)
            item.token = old + alpha * (token - old)
            updated[matches[j]] = item
        else:
            item.token = token
            updated.append(item)
    return updated


def tokens(model, bank):
    """Stack object tokens or encode a null observation for an empty bank."""
    if bank:
        return torch.stack([x.token for x in bank])
    # Learned response of the same projections to a null feature and pseudo box.
    return encode(model, [Instance("no_object", np.zeros(model.memory_mlp_hidden_dim), None)])


def training_memory(model, inputs):
    """Build each training example independently from its overview and current observation."""
    output = []
    for overview, current in zip(inputs["overview"], inputs["current_obs"]):
        bank = refine(model, [], overview)
        bank = refine(model, bank, current)
        output.append(tokens(model, bank))
    return output


def validate_weights(model, info, allow_base):
    """Initialize only on a fresh backbone. Refuse silent partial memory loads."""
    prefixes = (
        "bbox_embedding_mlp.",
        "spatial_pos_mlp.",
        "memory_mlp.",
        "sim_mlp.",
        "fusion_mlp.",
        "memory_alignment_mlp.",
        "boosting_transformer.",
    )
    expected = {k for k in model.state_dict() if k.startswith(prefixes)}
    missing = expected.intersection(info["missing_keys"])
    unexpected = [k for k in info["unexpected_keys"] if k.startswith(prefixes)]
    if unexpected or info.get("mismatched_keys"):
        raise ValueError(f"Incompatible checkpoint: {unexpected}, {info.get('mismatched_keys')}")
    if missing and allow_base and missing == expected:
        model.initialize_memory()
    elif missing:
        raise ValueError(f"Missing spatial memory parameters: {sorted(missing)}")


def checkpoint_width(directory):
    """Read just the tensor header, including for sharded legacy checkpoints."""
    from pathlib import Path

    from safetensors import safe_open

    for file in sorted(Path(directory).glob("model*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as weights:
            key = "sim_mlp.1.weight"
            if key in weights.keys():
                width = weights.get_slice(key).get_shape()[1]
                if width not in (384, 1152):
                    raise ValueError(f"Unexpected similarity input width: {width}")
                return width // 384
    return None
