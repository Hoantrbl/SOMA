"""Offline SOMA preprocessing. One process per GPU, one task at a time."""

import pickle
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from gr00t.soma_paths import DATA, WEIGHTS, load_dino, robocasa_paths


@dataclass
class Options:
    dataset_path: str = ""
    sampling_interval: int = 20
    video_backend: str = "decord"
    device: int = 0
    classes: tuple[str, ...] = ()


def scan(path, interval):
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(path))
    images = []
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % max(1, interval // 3) == 0:
                images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            index += 1
    finally:
        capture.release()
    if not images:
        raise ValueError(f"Missing or unreadable overview video: {path}")
    return images


def build_cache(dataset, interval, camera, observe, real_world):
    from PIL import Image

    if interval < 1:
        raise ValueError("sampling_interval must be positive")
    result = {}
    for episode, length in zip(dataset.trajectory_ids, dataset.trajectory_lengths):
        dataset.curr_traj_data = dataset.get_trajectory_data(episode)
        dataset.curr_traj_id = episode
        record = {}
        if real_world:
            chunk = dataset.get_episode_chunk(episode)
            path = (
                Path(dataset.dataset_path)
                / "videos_overview"
                / f"chunk-{chunk:03d}"
                / "observation.images.ego_view"
                / f"episode_{episode:06d}_overview.mp4"
            )
            record["overview"] = observe(scan(path, interval))
        for t in range(int(length)):
            if t % interval == 0:
                image = Image.fromarray(dataset.get_video(episode, camera, t)[0])
                record[str(t)] = observe([image.resize((224, 224), Image.Resampling.BILINEAR)])
            else:
                record[str(t)] = record[str(t // interval * interval)]
        if not real_world:
            record["overview"] = record["0"]
        result[str(episode)] = record
    return result


def main(name):
    import torch
    import tyro
    from ultralytics import YOLO
    from vggt.models.vggt import VGGT

    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.data.schema import EmbodimentTag
    from gr00t.experiment.data_config import load_data_config
    from gr00t.perception import observe_images

    opts = tyro.cli(Options)
    real = name == "alphabot2_head_left_arms"
    roots = {
        "fourier_gr1_arms_waist": robocasa_paths(),
        "bridge": [DATA / "bridge_orig_lerobot"],
        "fractal": [DATA / "fractal20220817_data_lerobot"],
        "alphabot2_head_left_arms": sorted((DATA / "outofvision").glob("task*-lerobot")),
    }
    tasks = [Path(opts.dataset_path)] if opts.dataset_path else list(map(Path, roots[name]))
    if not tasks or any(not p.is_dir() for p in tasks):
        raise FileNotFoundError("Set --dataset-path to a LeRobot task directory")
    device = torch.device("cuda", opts.device)
    torch.cuda.set_device(device)
    geometry = VGGT.from_pretrained(str(WEIGHTS / "VGGT-1B")).to(device).eval()
    detector = YOLO(str(WEIGHTS / "yolov8x-worldv2.pt"))
    if opts.classes:
        detector.set_classes(list(opts.classes))
    detector.to(device)
    encoder = load_dino().to(device).eval()

    def observe(images):
        return observe_images(images, geometry, detector, encoder, device)

    config = load_data_config(name)
    for task in tasks:
        dataset = LeRobotSingleDataset(
            dataset_path=str(task),
            modality_configs=config.modality_config(),
            transforms=config.transform(),
            video_backend=opts.video_backend,
            embodiment_tag=EmbodimentTag("gr1" if name == "fourier_gr1_arms_waist" else "new_embodiment"),
        )
        cache = build_cache(dataset, opts.sampling_interval, config.video_keys[0], observe, real)
        if not cache:
            raise ValueError(f"Empty dataset: {task}")
        dest = task / "meta" / f"scene_understanding_memory_traj_sampled_{opts.sampling_interval}_mapped.pkl"
        with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            pickle.dump(cache, tmp, protocol=pickle.HIGHEST_PROTOCOL)
        Path(tmp.name).replace(dest)
        print(f"Wrote {len(cache)} episodes to {dest}")
