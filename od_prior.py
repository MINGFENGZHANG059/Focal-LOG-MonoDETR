# -*- coding: utf-8 -*-
# 指定源文件编码为 UTF-8，支持中文注释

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
    bin_file: Path,  # KITTI .bin 格式的点云文件路径
    calib_file: Path,  # 标定文件路径
    image_file: Optional[Path],  # 图像文件路径（可选，用于获取图像尺寸）
    output_file: Path,  # 输出 .npz 文件路径
    depth_bin_values: np.ndarray,  # 深度 bin 中心值数组
    depth_min: float,  # 最小有效深度
    depth_max: float,  # 最大有效深度
    out_h: int,  # 输出 OD prior 的高度
    out_w: int,  # 输出 OD prior 的宽度
    default_img_w: int = 1242,  # 默认图像宽度（KITTI 标准）
    default_img_h: int = 375,  # 默认图像高度（KITTI 标准）
) -> None:
    """Build and save one sample's OD prior."""
    # 构建并保存单个样本的 OD（Occupancy Depth）先验
    points = np.fromfile(str(bin_file), dtype=np.float32)  # 从二进制文件读取点云数据（float32 格式）
    if points.size % 4 != 0:  # 检查点云数据是否能被 4 整除（KITTI 点云格式为 [x, y, z, reflectance]）
        raise ValueError(f"Invalid KITTI .bin point cloud: {bin_file}")
    points = points.reshape(-1, 4)  # 重塑为 [N, 4] 形状，每行包含 (x, y, z, reflectance)

    calib = read_calib(calib_file)  # 读取标定参数
    img_w, img_h = get_image_size(image_file, (default_img_w, default_img_h))  # 获取图像尺寸

    uv, depth, _ = project_velodyne_to_image(points, calib)  # 将点云投影到图像平面，得到像素坐标和深度

    valid = (  # 筛选有效投影点：深度在范围内、像素坐标在图像边界内
        (depth >= depth_min)
        & (depth <= depth_max)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < img_w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < img_h)
    )

    uv = uv[valid]  # 只保留有效投影点的像素坐标
    depth = depth[valid]  # 只保留有效投影点的深度值

    d_bins = len(depth_bin_values)  # 深度 bin 的总数量
    od_prior = np.full((d_bins, out_h, out_w), 2, dtype=np.uint8)  # 初始化 OD prior 为全 2（unknown），形状 [D, H, W]
    sparse_depth = np.zeros((out_h, out_w), dtype=np.float32)  # 稀疏深度图，用于记录每个像素的最近 LiDAR 点深度
    valid_mask = np.zeros((out_h, out_w), dtype=np.bool_)  # 有效掩码，标记哪些像素有 LiDAR 点投影

    if depth.shape[0] > 0:  # 如果有有效的投影点
        xs = np.floor(uv[:, 0] / float(img_w) * out_w).astype(np.int64)  # 将图像 x 坐标映射到低分辨率网格的列索引
        ys = np.floor(uv[:, 1] / float(img_h) * out_h).astype(np.int64)  # 将图像 y 坐标映射到低分辨率网格的行索引
        xs = np.clip(xs, 0, out_w - 1)  # 将列索引裁剪到有效范围
        ys = np.clip(ys, 0, out_h - 1)  # 将行索引裁剪到有效范围

        # 对于每个低分辨率 frustum 射线，保留最近的 LiDAR 命中点
        for x, y, z in zip(xs, ys, depth):
            if (not valid_mask[y, x]) or z < sparse_depth[y, x]:  # 如果该像素尚未被标记，或当前深度更近
                sparse_depth[y, x] = z  # 更新该像素的最近深度
                valid_mask[y, x] = True  # 标记该像素为有效

        hit_y, hit_x = np.where(valid_mask)  # 获取所有有效像素的坐标
        for y, x in zip(hit_y.tolist(), hit_x.tolist()):  # 遍历每个有效像素
            z = sparse_depth[y, x]  # 获取该像素的最近 LiDAR 深度
            occ_idx = int(np.argmin(np.abs(depth_bin_values - z)))  # 找到与深度 z 最接近的 bin 索引
            occ_idx = max(0, min(occ_idx, d_bins - 1))  # 将 bin 索引裁剪到有效范围 [0, d_bins-1]

            if occ_idx > 0:  # 如果占据 bin 索引大于 0
                od_prior[:occ_idx, y, x] = 0      # 占据 bin 之前的所有 bin 标记为 free（自由空间）
            od_prior[occ_idx, y, x] = 1           # 占据 bin 标记为 occupied（被占据）
            if occ_idx + 1 < d_bins:  # 如果占据 bin 之后还有 bin
                od_prior[occ_idx + 1 :, y, x] = 2  # 占据 bin 之后的所有 bin 标记为 unknown（被遮挡/未知）

    output_file.parent.mkdir(parents=True, exist_ok=True)  # 创建输出目录（如果不存在）
    np.savez_compressed(  # 以压缩格式保存 NumPy 数组
        str(output_file),
        od_prior=od_prior,  # 三态占据先验 [D, H, W]
        sparse_depth=sparse_depth,  # 稀疏深度图 [H, W]
        valid_mask=valid_mask,  # 有效像素掩码 [H, W]
        depth_bin_values=depth_bin_values,  # 深度 bin 值
        image_size=np.asarray([img_w, img_h], dtype=np.int32),  # 原始图像尺寸
    )


def load_sample_ids(split_file: Optional[Path], velodyne_dir: Path) -> List[str]:
    # 加载样本 ID 列表
    if split_file is not None and split_file.exists():  # 如果提供了分割文件且存在
        with split_file.open("r", encoding="utf-8") as f:  # 打开分割文件（每行一个样本 ID）
            return [line.strip() for line in f if line.strip()]  # 返回非空行列表
    return sorted([p.stem for p in velodyne_dir.glob("*.bin")])  # 否则扫描 velodyne 目录，按文件名排序


def parse_args() -> argparse.Namespace:
    # 解析命令行参数
    parser = argparse.ArgumentParser("Build KITTI OD three-state occupancy prior")  # 创建参数解析器
    parser.add_argument("--velodyne_dir", type=str, default=DEFAULT_VELODYNE_DIR)  # Velodyne 点云目录
    parser.add_argument("--calib_dir", type=str, default=None)  # 标定文件目录（默认从 velodyne_dir 推断）
    parser.add_argument("--image_dir", type=str, default=None)  # 图像目录（默认从 velodyne_dir 推断）
    parser.add_argument("--output_dir", type=str, default=None)  # 输出目录（默认从 velodyne_dir 推断）
    parser.add_argument("--split_file", type=str, default=None)  # 样本分割文件（可选）
    parser.add_argument("--num_depth_bins", type=int, default=80)  # 深度 bin 数量
    parser.add_argument("--depth_min", type=float, default=1.0)  # 最小深度
    parser.add_argument("--depth_max", type=float, default=80.0)  # 最大深度
    parser.add_argument("--out_h", type=int, default=24)  # 输出 OD prior 高度
    parser.add_argument("--out_w", type=int, default=80)  # 输出 OD prior 宽度
    parser.add_argument("--default_img_w", type=int, default=1242)  # 默认图像宽度
    parser.add_argument("--default_img_h", type=int, default=375)  # 默认图像高度
    return parser.parse_args()  # 解析并返回命令行参数


def main() -> None:
    args = parse_args()  # 解析命令行参数

    velodyne_dir = Path(args.velodyne_dir)  # 转换为 Path 对象
    calib_dir = Path(args.calib_dir) if args.calib_dir else infer_sibling_dir(velodyne_dir, "calib")  # 标定目录，未指定则推断
    image_dir = Path(args.image_dir) if args.image_dir else infer_sibling_dir(velodyne_dir, "image_2")  # 图像目录，未指定则推断
    output_dir = Path(args.output_dir) if args.output_dir else infer_sibling_dir(velodyne_dir, "od_prior")  # 输出目录，未指定则推断
    split_file = Path(args.split_file) if args.split_file else None  # 分割文件，未指定则为 None

    sample_ids = load_sample_ids(split_file, velodyne_dir)  # 加载所有样本 ID
    depth_bin_values = make_depth_bin_values(args.num_depth_bins, args.depth_min, args.depth_max)  # 计算深度 bin 值

    print(f"velodyne_dir: {velodyne_dir}")  # 打印 Velodyne 目录
    print(f"calib_dir:    {calib_dir}")  # 打印标定目录
    print(f"image_dir:    {image_dir}")  # 打印图像目录
    print(f"output_dir:   {output_dir}")  # 打印输出目录
    print(f"samples:      {len(sample_ids)}")  # 打印样本总数

    failed: List[Tuple[str, str]] = []  # 记录处理失败的样本及其原因
    for i, sample_id in enumerate(sample_ids):  # 遍历每个样本
        bin_file = velodyne_dir / f"{sample_id}.bin"  # 构建点云文件路径
        calib_file = calib_dir / f"{sample_id}.txt"  # 构建标定文件路径
        image_file = image_dir / f"{sample_id}.png"  # 构建图像文件路径
        output_file = output_dir / f"{sample_id}.npz"  # 构建输出文件路径

        if not bin_file.exists():  # 检查点云文件是否存在
            failed.append((sample_id, f"missing bin: {bin_file}"))  # 记录失败原因
            continue  # 跳过该样本
        if not calib_file.exists():  # 检查标定文件是否存在
            failed.append((sample_id, f"missing calib: {calib_file}"))  # 记录失败原因
            continue  # 跳过该样本

        build_od_prior_for_sample(  # 构建该样本的 OD prior
            bin_file=bin_file,
            calib_file=calib_file,
            image_file=image_file if image_file.exists() else None,  # 图像文件不存在则传 None
            output_file=output_file,
            depth_bin_values=depth_bin_values,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
            out_h=args.out_h,
            out_w=args.out_w,
            default_img_w=args.default_img_w,
            default_img_h=args.default_img_h,
        )

        if (i + 1) % 100 == 0 or (i + 1) == len(sample_ids):  # 每处理 100 个样本或处理完最后一个时打印进度
            print(f"processed {i + 1}/{len(sample_ids)}")

    if failed:  # 如果有处理失败的样本
        print("\nFailed samples:")  # 打印失败样本标题
        for sid, reason in failed[:20]:  # 最多打印前 20 个失败样本
            print(f"  {sid}: {reason}")
        if len(failed) > 20:  # 如果失败样本超过 20 个，提示还有更多
            print(f"  ... and {len(failed) - 20} more")


if __name__ == "__main__":
    main()  # 当脚本直接运行时执行 main 函数