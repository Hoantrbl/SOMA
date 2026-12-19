"""Pair each YOLO detection with its own DINO crop and VGGT points."""

import numpy as np

from gr00t.spatial_memory import Instance, aggregate


def region(box, source_size, target_size):
    h, w = target_size
    sy, sx = np.array(target_size) / np.array(source_size)
    x1, y1, x2, y2 = box * np.array([sx, sy, sx, sy])
    return (
        slice(max(0, int(y1)), min(h, max(0, int(np.ceil(y2))))),
        slice(max(0, int(x1)), min(w, max(0, int(np.ceil(x2))))),
    )


def lift(points, transform):
    points = points.reshape(-1, 3)
    points = points[np.isfinite(points).all(1) & np.any(points != 0, axis=1)]
    if len(points) < 20:
        return None
    points = points @ transform[:3, :3].T + transform[:3, 3]
    lo, hi = points.min(0), points.max(0)
    return np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=np.float32
    )


def extract_frames(predictions, results, features, images):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    points = predictions["world_points"][0].detach().float().cpu().numpy()
    poses, _ = pose_encoding_to_extri_intri(predictions["pose_enc"].detach().float().cpu(), points.shape[1:3])
    extrinsics = poses[0].numpy()
    if not len(points) == len(results) == len(features) == len(images):
        raise ValueError("Expected VGGT predictions shaped [1, views, height, width, 3]")
    # VGGT points share a world frame. Express them in the central camera frame.
    centers = -np.einsum("nji,nj->ni", extrinsics[:, :, :3], extrinsics[:, :, 3])
    ref = np.linalg.norm(centers - centers.mean(0), axis=1).argmin()
    transform = np.diag([1, -1, -1]) @ extrinsics[ref]
    frames = []
    for result, feat, image, xyz in zip(results, features, images, points):
        frame = []
        frames.append(frame)
        boxes = result.boxes
        if boxes is None:
            continue
        keep = boxes.conf > 0.2
        for rect, cls in zip(boxes.xyxy[keep].cpu().numpy(), boxes.cls[keep].tolist()):
            y, x = region(rect, image.shape[:2], feat.shape[-2:])
            crop = feat[:, y, x]
            if not crop.numel():
                continue
            pixels = xyz[region(rect, image.shape[:2], xyz.shape[:2])]
            vector = crop.detach().float().mean((1, 2)).cpu().numpy()
            frame.append(Instance(result.names[int(cls)], vector, lift(pixels, transform)))
    return frames


def observe(*outputs):
    return aggregate(extract_frames(*outputs))


def observe_images(images, geometry, detector, encoder, device):
    """Process the entire scan in a common VGGT frame, or one manipulation frame."""
    import torch
    import torchvision.transforms.functional as TF

    with torch.inference_mode():
        width, height = images[0].size
        size = [max(14, round(n / 14) * 14) for n in (height, width)]
        rgb = [np.asarray(im.convert("RGB")) for im in images]
        vggt_input = torch.stack([TF.to_tensor(TF.resize(im, size)) for im in images])
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast("cuda", dtype=dtype):
            predictions = geometry(vggt_input.to(device))
        results = detector([im[:, :, ::-1].copy() for im in rgb], device=device, verbose=False)
        shape = [768, max(16, int(width * 768 / height / 16) * 16)]
        batch = torch.stack([TF.to_tensor(TF.resize(im, shape)) for im in images])
        batch = TF.normalize(batch, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        features = encoder.get_intermediate_layers(batch.to(device), n=1, reshape=True, norm=True)[-1]
        return observe(predictions, results, features.cpu(), rgb)
