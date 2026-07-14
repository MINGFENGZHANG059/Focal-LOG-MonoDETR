# -*- coding: utf-8 -*-
# 指定源文件编码为 UTF-8，支持中文注释

"""
od_prior.py

Preprocess KITTI Velodyne point clouds into soft occupancy depth priors for
ASOD (Adaptive Soft Occupancy Depth) supervision.

支持两种模式：
    --mode hard:  原始三态硬标签 (free=0, occupied=1, unknown=2)
    --mode soft:  高斯软占用标签 + 前景/背景分离 (默认)

软标签公式：
    Y_d = exp(-(c_d - z*)^2 / (2 * sigma^2))
    sigma = 0.5 + 0.02 * depth  (距离自适应)

Example:
python od_prior.py \
    --velodyne_dir "F:\\code\\...\\velodyne" \
    --label_dir "F:\\code\\...\\label_2" \
    --mode soft \
    --num_depth_bins 80 \
    --depth_min 1.0 \
    --depth_max 80.0 \
    --out_h 24 \
    --out_w 80
"""

from __future__ import annotations  # 启用延迟注解求值，允许在类型注解中使用尚未定义的类名

import argparse  # 命令行参数解析库
from pathlib import Path  # 面向对象的文件系统路径操作
from typing import Dict, Iterable, List, Optional, Tuple  # 类型注解支持

import numpy as np  # 数值计算库

try:
    from PIL import Image  # 图像处理库，用于读取图片尺寸
except ImportError:  # 如果 PIL 未安装，设置 Image 为 None，预处理仍可正常工作
    Image = None


DEFAULT_VELODYNE_DIR = (  # 默认的 Velodyne 点云数据目录
    r"F:\code\Complex-YOLOv3\Complex-YOLOv3-master\data\KITTI\object\training\velodyne"
)


def read_calib(calib_file: Path) -> Dict[str, np.ndarray]:
    """Read KITTI object-format calibration file."""
    # 读取 KITTI 目标检测格式的标定文件
    data: Dict[str, np.ndarray] = {}  # 存储标定数据的字典
    with calib_file.open("r", encoding="utf-8") as f:  # 以 UTF-8 编码打开标定文件
        for line in f:  # 逐行读取
            if ":" not in line:  # 跳过不包含冒号的行（非键值对行）
                continue
            key, value = line.split(":", 1)  # 将行按第一个冒号分割为键和值
            values = value.strip().split()  # 去除首尾空格后按空白字符分割
            if len(values) == 0:  # 如果值为空则跳过
                continue
            try:
                data[key] = np.asarray([float(x) for x in values], dtype=np.float32)  # 将值转换为 float32 数组
            except ValueError:  # 如果转换失败则跳过该行
                continue

    if "P2" not in data:  # 检查是否包含 P2 投影矩阵（左彩色相机内参矩阵）
        raise KeyError(f"P2 not found in calibration file: {calib_file}")
    if "Tr_velo_to_cam" not in data and "Tr_velo_cam" not in data:  # 检查是否包含 Velodyne 到相机的变换矩阵
        raise KeyError(f"Tr_velo_to_cam not found in calibration file: {calib_file}")

    P2 = data["P2"].reshape(3, 4)  # 将 P2 重塑为 3x4 投影矩阵

    if "R0_rect" in data:  # 优先使用 R0_rect 矫正旋转矩阵
        R0 = data["R0_rect"].reshape(3, 3)
    elif "R_rect" in data:  # 其次使用 R_rect
        R0 = data["R_rect"].reshape(3, 3)
    else:  # 如果都没有，使用单位矩阵
        R0 = np.eye(3, dtype=np.float32)

    tr_key = "Tr_velo_to_cam" if "Tr_velo_to_cam" in data else "Tr_velo_cam"  # 确定变换矩阵的键名
    Tr = data[tr_key].reshape(3, 4)  # 将变换矩阵重塑为 3x4

    return {"P2": P2, "R0_rect": R0, "Tr_velo_to_cam": Tr}  # 返回包含三个矩阵的字典


def make_depth_bin_values(
    num_depth_bins: int,  # 深度 bin 的数量
    depth_min: float,  # 最小深度值
    depth_max: float,  # 最大深度值
) -> np.ndarray:
    """Use the same quadratic depth-bin centers as depth_predictor.py."""
    # 使用与 depth_predictor.py 相同的二次深度 bin 中心计算方式
    bin_size = 2.0 * (depth_max - depth_min) / (num_depth_bins * (1 + num_depth_bins))  # 计算每个 bin 的基础大小（二次增长公式）
    bin_indice = np.linspace(0, num_depth_bins - 1, num_depth_bins, dtype=np.float32)  # 生成 bin 索引 [0, 1, ..., num_depth_bins-1]
    bin_value = ((bin_indice + 0.5) ** 2) * bin_size / 2.0 - bin_size / 8.0 + depth_min  # 二次函数计算每个 bin 的中心深度值
    bin_value = np.concatenate([bin_value, np.asarray([depth_max], dtype=np.float32)], axis=0)  # 在末尾追加最大深度值作为边界
    return bin_value.astype(np.float32)  # 返回 float32 类型的深度 bin 值数组


def project_velodyne_to_image(
    points_velo: np.ndarray,  # Velodyne 坐标系下的点云 [N, >=3]
    calib: Dict[str, np.ndarray],  # 标定参数字典
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project Velodyne points to KITTI image_2 plane.

    Returns:
        uv:    [N, 2] projected image coordinates
        depth: [N] rectified camera z-depth
        xyz_rect: [N, 3] rectified camera coordinates
    """
    # 将 Velodyne 点云投影到 KITTI image_2 图像平面
    if points_velo.shape[1] < 3:  # 检查点云是否至少包含 x, y, z 三列
        raise ValueError(f"Velodyne points must have at least 3 columns, got {points_velo.shape}")

    xyz = points_velo[:, :3].astype(np.float32)  # 提取前 3 列 (x, y, z)
    n = xyz.shape[0]  # 点云数量
    xyz_h = np.concatenate([xyz, np.ones((n, 1), dtype=np.float32)], axis=1)  # 构建齐次坐标 [N, 4]，添加 w=1

    Tr = calib["Tr_velo_to_cam"]  # Velodyne 到相机坐标系的变换矩阵 [3, 4]
    R0 = calib["R0_rect"]          # 矫正旋转矩阵 [3, 3]
    P2 = calib["P2"]               # 左彩色相机投影矩阵 [3, 4]

    xyz_cam = (Tr @ xyz_h.T).T              # 将点从 Velodyne 坐标系变换到相机坐标系 [N, 3]
    xyz_rect = (R0 @ xyz_cam.T).T           # 应用矫正旋转，得到矫正后的相机坐标 [N, 3]
    depth = xyz_rect[:, 2]                  # 提取 z 分量作为深度值

    xyz_rect_h = np.concatenate([xyz_rect, np.ones((n, 1), dtype=np.float32)], axis=1)  # 构建矫正坐标的齐次表示 [N, 4]
    img_hom = (P2 @ xyz_rect_h.T).T         # 通过投影矩阵投影到图像平面 [N, 3]

    eps = 1e-6  # 防止除零的小常数
    uv = img_hom[:, :2] / np.maximum(img_hom[:, 2:3], eps)  # 齐次除法：将齐次坐标转换为像素坐标 (u, v)
    return uv.astype(np.float32), depth.astype(np.float32), xyz_rect.astype(np.float32)  # 返回像素坐标、深度和矫正坐标


def infer_sibling_dir(velodyne_dir: Path, name: str) -> Path:
    """Infer sibling KITTI training directory, e.g. velodyne -> calib/image_2/od_prior."""
    # 推断同级 KITTI 训练目录，例如从 velodyne 目录推断出 calib、image_2、od_prior 目录
    return velodyne_dir.parent / name  # 返回 velodyne_dir 的父目录下的 name 子目录


def get_image_size(image_file: Optional[Path], default_size: Tuple[int, int]) -> Tuple[int, int]:
    """Return image size as (width, height)."""
    # 返回图像尺寸 (宽度, 高度)
    if image_file is not None and image_file.exists() and Image is not None:  # 如果图像文件存在且 PIL 可用
        with Image.open(image_file) as img:  # 打开图像文件
            return img.size  # 返回 (width, height)
    return default_size  # 否则返回默认尺寸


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
    mode: str = "soft",
    label_file: Optional[Path] = None,
) -> None:
    """Build and save one sample's OD prior (hard or soft mode)."""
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
    sparse_depth = np.zeros((out_h, out_w), dtype=np.float32)
    valid_mask = np.zeros((out_h, out_w), dtype=np.bool_)

    # 低分辨率网格映射
    if depth.shape[0] > 0:
        xs = np.floor(uv[:, 0] / float(img_w) * out_w).astype(np.int64)
        ys = np.floor(uv[:, 1] / float(img_h) * out_h).astype(np.int64)
        xs = np.clip(xs, 0, out_w - 1)
        ys = np.clip(ys, 0, out_h - 1)

        for x, y, z in zip(xs, ys, depth):
            if (not valid_mask[y, x]) or z < sparse_depth[y, x]:
                sparse_depth[y, x] = z
                valid_mask[y, x] = True

    # ================= 构建软/硬标签 =================
    if mode == "soft":
        # ----- 软占用标签 (高斯平滑) -----
        occ_soft = np.zeros((d_bins, out_h, out_w), dtype=np.float32)

        hit_y, hit_x = np.where(valid_mask)
        for y, x in zip(hit_y.tolist(), hit_x.tolist()):
            z = sparse_depth[y, x]
            # 距离自适应 sigma
            sigma = 0.5 + 0.02 * z
            depth_diff = depth_bin_values - z
            soft_label = np.exp(-0.5 * (depth_diff / sigma) ** 2)
            # 归一化
            soft_label = soft_label / (soft_label.sum() + 1e-8)
            # 自由空间抑制（命中点之前的 bin 降低权重但不置零）
            free_mask = depth_bin_values < z
            soft_label[free_mask] *= 0.1
            occ_soft[:, y, x] = soft_label.astype(np.float32)

        # ----- 前景掩码 (从 2D box 标签) -----
        fg_mask = np.zeros((d_bins, out_h, out_w), dtype=np.bool_)

        if label_file is not None and label_file.exists():
            try:
                objects = _load_kitti_labels(label_file)
                for obj in objects:
                    x1, y1, x2, y2 = obj.box2d
                    # 映射到低分辨率网格
                    lx = int(np.floor(x1 / img_w * out_w))
                    ly = int(np.floor(y1 / img_h * out_h))
                    rx = int(np.ceil(x2 / img_w * out_w))
                    ry = int(np.ceil(y2 / img_h * out_h))
                    lx = max(0, min(lx, out_w - 1))
                    rx = max(lx + 1, min(rx, out_w))
                    ly = max(0, min(ly, out_h - 1))
                    ry = max(ly + 1, min(ry, out_h))
                    # 物体所在的深度 bin 范围
                    obj_depth = float(obj.pos[-1])
                    occ_idx = int(np.argmin(np.abs(depth_bin_values - obj_depth)))
                    # 前景掩码: 物体周围 ±3 bins
                    d_start = max(0, occ_idx - 3)
                    d_end = min(d_bins, occ_idx + 4)
                    fg_mask[d_start:d_end, ly:ry, lx:rx] = True
            except Exception:
                pass  # 标签文件读取失败时忽略 FG 掩码

        # ----- 自由空间掩码 (LiDAR 投影像素的所有深度) -----
        free_space = np.zeros((d_bins, out_h, out_w), dtype=np.bool_)
        for y, x in zip(hit_y.tolist(), hit_x.tolist()):
            z = sparse_depth[y, x]
            occ_idx = int(np.argmin(np.abs(depth_bin_values - z)))
            free_space[:max(0, occ_idx), y, x] = True

        output_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(output_file),
            mode=np.array(["soft"], dtype="U10"),
            occ_soft=occ_soft,
            fg_mask=fg_mask,
            valid_mask=np.tile(valid_mask[np.newaxis, :, :], (d_bins, 1, 1)),
            sparse_depth=sparse_depth,
            depth_bin_values=depth_bin_values,
            image_size=np.asarray([img_w, img_h], dtype=np.int32),
        )

    else:
        # ----- 硬标签 (原始逻辑) -----
        od_prior = np.full((d_bins, out_h, out_w), 2, dtype=np.uint8)

        hit_y, hit_x = np.where(valid_mask)
        for y, x in zip(hit_y.tolist(), hit_x.tolist()):
            z = sparse_depth[y, x]
            occ_idx = int(np.argmin(np.abs(depth_bin_values - z)))
            occ_idx = max(0, min(occ_idx, d_bins - 1))

            if occ_idx > 0:
                od_prior[:occ_idx, y, x] = 0
            od_prior[occ_idx, y, x] = 1
            if occ_idx + 1 < d_bins:
                od_prior[occ_idx + 1:, y, x] = 2

        output_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(output_file),
            mode=np.array(["hard"], dtype="U10"),
            od_prior=od_prior,
            sparse_depth=sparse_depth,
            valid_mask=valid_mask,
            depth_bin_values=depth_bin_values,
            image_size=np.asarray([img_w, img_h], dtype=np.int32),
        )


def _load_kitti_labels(label_file: Path) -> List:
    """Minimal KITTI label parser for extracting 2D boxes and 3D positions."""
    from collections import namedtuple
    KittiObj = namedtuple("KittiObj", ["box2d", "pos", "cls_type", "depth"])
    objects = []
    with label_file.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            cls_type = parts[0]
            if cls_type == "DontCare":
                continue
            try:
                x1 = float(parts[4])
                y1 = float(parts[5])
                x2 = float(parts[6])
                y2 = float(parts[7])
                z = float(parts[13])
            except (ValueError, IndexError):
                continue
            objects.append(KittiObj(
                box2d=[x1, y1, x2, y2],
                pos=[0.0, 0.0, z],
                cls_type=cls_type,
                depth=z,
            ))
    return objects


def load_sample_ids(split_file: Optional[Path], velodyne_dir: Path) -> List[str]:
    # 加载样本 ID 列表
    if split_file is not None and split_file.exists():
        with split_file.open("r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return sorted([p.stem for p in velodyne_dir.glob("*.bin")])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build KITTI OD/ASOD occupancy prior")
    parser.add_argument("--velodyne_dir", type=str, default=DEFAULT_VELODYNE_DIR)
    parser.add_argument("--calib_dir", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--label_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--split_file", type=str, default=None)
    parser.add_argument("--mode", type=str, default="soft",
                        choices=["soft", "hard"],
                        help="soft: Gaussian soft labels + FG/BG; hard: tri-state 0/1/2")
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
    label_dir = Path(args.label_dir) if args.label_dir else infer_sibling_dir(velodyne_dir, "label_2")
    output_dir = Path(args.output_dir) if args.output_dir else infer_sibling_dir(velodyne_dir, "od_prior")
    split_file = Path(args.split_file) if args.split_file else None

    sample_ids = load_sample_ids(split_file, velodyne_dir)
    depth_bin_values = make_depth_bin_values(args.num_depth_bins, args.depth_min, args.depth_max)

    print(f"velodyne_dir: {velodyne_dir}")
    print(f"calib_dir:    {calib_dir}")
    print(f"image_dir:    {image_dir}")
    print(f"label_dir:    {label_dir}")
    print(f"output_dir:   {output_dir}")
    print(f"mode:         {args.mode}")
    print(f"samples:      {len(sample_ids)}")

    failed: List[Tuple[str, str]] = []
    for i, sample_id in enumerate(sample_ids):
        bin_file = velodyne_dir / f"{sample_id}.bin"
        calib_file = calib_dir / f"{sample_id}.txt"
        image_file = image_dir / f"{sample_id}.png"
        label_file = label_dir / f"{sample_id}.txt"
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
            mode=args.mode,
            label_file=label_file if label_file.exists() else None,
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
    main()  # 当脚本直接运行时执行 main 函数