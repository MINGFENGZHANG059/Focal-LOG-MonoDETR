# -*- coding: utf-8 -*-
"""
od_prior.py

Preprocess KITTI Velodyne point clouds into three-state occupancy depth priors for
OD (Occupancy Depth-prior) supervision.

Label definition in od_prior[D, H, W]:
    0: free      - bins before the first LiDAR hit along the ray
    1: occupied  - the bin containing the nearest projected LiDAR hit
    2: unknown   - bins after the first hit or pixels without LiDAR observation

Example on Windows:
python od_prior.py \
    --velodyne_dir "F:\\code\\Complex-YOLOv3\\Complex-YOLOv3-master\\data\\KITTI\\object\\training\\velodyne" \
    --num_depth_bins 80 \
    --depth_min 1.0 \
    --depth_max 80.0 \
    --out_h 24 \
    --out_w 80
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    from PIL import Image
except ImportError:  # keep preprocessing usable without PIL, image size will use default
    Image = None


DEFAULT_VELODYNE_DIR = (
    r"F:\code\Complex-YOLOv3\Complex-YOLOv3-master\data\KITTI\object\training\velodyne"
)


def read_calib(calib_file: Path) -> Dict[str, np.ndarray]:
    """Read KITTI object-format calibration file."""
    data: Dict[str, np.ndarray] = {}
    with calib_file.open("r", encoding="utf-8") as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            values = value.strip().split()
            if len(values) == 0:
                continue
            try:
                data[key] = np.asarray([float(x) for x in values], dtype=np.float32)
            except ValueError:
                continue

    if "P2" not in data:
        raise KeyError(f"P2 not found in calibration file: {calib_file}")
    if "Tr_velo_to_cam" not in data and "Tr_velo_cam" not in data:
        raise KeyError(f"Tr_velo_to_cam not found in calibration file: {calib_file}")

    P2 = data["P2"].reshape(3, 4)

    if "R0_rect" in data:
        R0 = data["R0_rect"].reshape(3, 3)
    elif "R_rect" in data:
        R0 = data["R_rect"].reshape(3, 3)
    else:
        R0 = np.eye(3, dtype=np.float32)

    tr_key = "Tr_velo_to_cam" if "Tr_velo_to_cam" in data else "Tr_velo_cam"
    Tr = data[tr_key].reshape(3, 4)

    return {"P2": P2, "R0_rect": R0, "Tr_velo_to_cam": Tr}


def make_depth_bin_values(
    num_depth_bins: int,
    depth_min: float,
    depth_max: float,
) -> np.ndarray:
    """Use the same quadratic depth-bin centers as depth_predictor.py."""
    bin_size = 2.0 * (depth_max - depth_min) / (num_depth_bins * (1 + num_depth_bins))
    bin_indice = np.linspace(0, num_depth_bins - 1, num_depth_bins, dtype=np.float32)
    bin_value = ((bin_indice + 0.5) ** 2) * bin_size / 2.0 - bin_size / 8.0 + depth_min
    bin_value = np.concatenate([bin_value, np.asarray([depth_max], dtype=np.float32)], axis=0)
    return bin_value.astype(np.float32)


def project_velodyne_to_image(
    points_velo: np.ndarray,
    calib: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project Velodyne points to KITTI image_2 plane.

    Returns:
        uv:    [N, 2] projected image coordinates
        depth: [N] rectified camera z-depth
        xyz_rect: [N, 3] rectified camera coordinates
    """
    if points_velo.shape[1] < 3:
        raise ValueError(f"Velodyne points must have at least 3 columns, got {points_velo.shape}")

    xyz = points_velo[:, :3].astype(np.float32)
    n = xyz.shape[0]
    xyz_h = np.concatenate([xyz, np.ones((n, 1), dtype=np.float32)], axis=1)  # [N, 4]

    Tr = calib["Tr_velo_to_cam"]  # [3, 4]
    R0 = calib["R0_rect"]          # [3, 3]
    P2 = calib["P2"]               # [3, 4]

    xyz_cam = (Tr @ xyz_h.T).T              # [N, 3]
    xyz_rect = (R0 @ xyz_cam.T).T           # [N, 3]
    depth = xyz_rect[:, 2]

    xyz_rect_h = np.concatenate([xyz_rect, np.ones((n, 1), dtype=np.float32)], axis=1)
    img_hom = (P2 @ xyz_rect_h.T).T         # [N, 3]

    eps = 1e-6
    uv = img_hom[:, :2] / np.maximum(img_hom[:, 2:3], eps)
    return uv.astype(np.float32), depth.astype(np.float32), xyz_rect.astype(np.float32)


def infer_sibling_dir(velodyne_dir: Path, name: str) -> Path:
    """Infer sibling KITTI training directory, e.g. velodyne -> calib/image_2/od_prior."""
    return velodyne_dir.parent / name


def get_image_size(image_file: Optional[Path], default_size: Tuple[int, int]) -> Tuple[int, int]:
    """Return image size as (width, height)."""
    if image_file is not None and image_file.exists() and Image is not None:
        with Image.open(image_file) as img:
            return img.size
    return default_size


def build_od_prior_for_sample(
    bin_file: Path,
    calib_file: Path,
    image_file: Optional[Path],
    output_file: Path,
    depth_bin_values: np.ndarray,
    depth_min: float,
    depth_max: float,
    out_h: int,
    out_w: int,
    default_img_w: int = 1242,
    default_img_h: int = 375,
) -> None:
    """Build and save one sample's OD prior."""
    points = np.fromfile(str(bin_file), dtype=np.float32)
    if points.size % 4 != 0:
        raise ValueError(f"Invalid KITTI .bin point cloud: {bin_file}")
    points = points.reshape(-1, 4)

    calib = read_calib(calib_file)
    img_w, img_h = get_image_size(image_file, (default_img_w, default_img_h))

    uv, depth, _ = project_velodyne_to_image(points, calib)

    valid = (
        (depth >= depth_min)
        & (depth <= depth_max)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < img_w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < img_h)
    )

    uv = uv[valid]
    depth = depth[valid]

    d_bins = len(depth_bin_values)
    od_prior = np.full((d_bins, out_h, out_w), 2, dtype=np.uint8)  # default unknown
    sparse_depth = np.zeros((out_h, out_w), dtype=np.float32)
    valid_mask = np.zeros((out_h, out_w), dtype=np.bool_)

    if depth.shape[0] > 0:
        xs = np.floor(uv[:, 0] / float(img_w) * out_w).astype(np.int64)
        ys = np.floor(uv[:, 1] / float(img_h) * out_h).astype(np.int64)
        xs = np.clip(xs, 0, out_w - 1)
        ys = np.clip(ys, 0, out_h - 1)

        # keep the nearest LiDAR hit for each low-resolution frustum ray
        for x, y, z in zip(xs, ys, depth):
            if (not valid_mask[y, x]) or z < sparse_depth[y, x]:
                sparse_depth[y, x] = z
                valid_mask[y, x] = True

        hit_y, hit_x = np.where(valid_mask)
        for y, x in zip(hit_y.tolist(), hit_x.tolist()):
            z = sparse_depth[y, x]
            occ_idx = int(np.argmin(np.abs(depth_bin_values - z)))
            occ_idx = max(0, min(occ_idx, d_bins - 1))

            if occ_idx > 0:
                od_prior[:occ_idx, y, x] = 0      # free before hit
            od_prior[occ_idx, y, x] = 1           # occupied at first hit
            if occ_idx + 1 < d_bins:
                od_prior[occ_idx + 1 :, y, x] = 2 # unknown behind hit

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_file),
        od_prior=od_prior,
        sparse_depth=sparse_depth,
        valid_mask=valid_mask,
        depth_bin_values=depth_bin_values,
        image_size=np.asarray([img_w, img_h], dtype=np.int32),
    )


def load_sample_ids(split_file: Optional[Path], velodyne_dir: Path) -> List[str]:
    if split_file is not None and split_file.exists():
        with split_file.open("r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return sorted([p.stem for p in velodyne_dir.glob("*.bin")])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build KITTI OD three-state occupancy prior")
    parser.add_argument("--velodyne_dir", type=str, default=DEFAULT_VELODYNE_DIR)
    parser.add_argument("--calib_dir", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--split_file", type=str, default=None)
    parser.add_argument("--num_depth_bins", type=int, default=80)
    parser.add_argument("--depth_min", type=float, default=1.0)
    parser.add_argument("--depth_max", type=float, default=80.0)
    parser.add_argument("--out_h", type=int, default=24)
    parser.add_argument("--out_w", type=int, default=80)
    parser.add_argument("--default_img_w", type=int, default=1242)
    parser.add_argument("--default_img_h", type=int, default=375)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    velodyne_dir = Path(args.velodyne_dir)
    calib_dir = Path(args.calib_dir) if args.calib_dir else infer_sibling_dir(velodyne_dir, "calib")
    image_dir = Path(args.image_dir) if args.image_dir else infer_sibling_dir(velodyne_dir, "image_2")
    output_dir = Path(args.output_dir) if args.output_dir else infer_sibling_dir(velodyne_dir, "od_prior")
    split_file = Path(args.split_file) if args.split_file else None

    sample_ids = load_sample_ids(split_file, velodyne_dir)
    depth_bin_values = make_depth_bin_values(args.num_depth_bins, args.depth_min, args.depth_max)

    print(f"velodyne_dir: {velodyne_dir}")
    print(f"calib_dir:    {calib_dir}")
    print(f"image_dir:    {image_dir}")
    print(f"output_dir:   {output_dir}")
    print(f"samples:      {len(sample_ids)}")

    failed: List[Tuple[str, str]] = []
    for i, sample_id in enumerate(sample_ids):
        bin_file = velodyne_dir / f"{sample_id}.bin"
        calib_file = calib_dir / f"{sample_id}.txt"
        image_file = image_dir / f"{sample_id}.png"
        output_file = output_dir / f"{sample_id}.npz"

        if not bin_file.exists():
            failed.append((sample_id, f"missing bin: {bin_file}"))
            continue
        if not calib_file.exists():
            failed.append((sample_id, f"missing calib: {calib_file}"))
            continue

        build_od_prior_for_sample(
            bin_file=bin_file,
            calib_file=calib_file,
            image_file=image_file if image_file.exists() else None,
            output_file=output_file,
            depth_bin_values=depth_bin_values,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
            out_h=args.out_h,
            out_w=args.out_w,
            default_img_w=args.default_img_w,
            default_img_h=args.default_img_h,
        )

        if (i + 1) % 100 == 0 or (i + 1) == len(sample_ids):
            print(f"processed {i + 1}/{len(sample_ids)}")

    if failed:
        print("\nFailed samples:")
        for sid, reason in failed[:20]:
            print(f"  {sid}: {reason}")
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more")


if __name__ == "__main__":
    main()
