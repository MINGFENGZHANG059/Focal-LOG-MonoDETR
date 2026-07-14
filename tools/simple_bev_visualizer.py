#!/usr/bin/env python3
"""
基于点云数据的KITTI BEV可视化工具
使用点云数据生成BEV鸟瞰图，绿色框为真实标签，红色框为预测结果
"""

from __future__ import print_function

import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
from PIL import Image
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'mayavi'))
from kitti_util import *


class SimpleBEVVisualizer:
    """基于点云数据的BEV可视化器"""
    
    def __init__(self, data_root="data/kitti"):
        self.data_root = data_root
        self.dataset = kitti_object(data_root, split='training')
        
        # 颜色方案 - 根据用户要求：绿色为真实，红色为预测
        self.gt_color = 'green'
        self.pred_color = 'red'
        
        # BEV参数 - 根据核心代码设置
        self.side_range = (-30, 30)  # 左右距离
        self.fwd_range = (0, 80)     # 前后距离
        self.res = 0.1               # 分辨率
        self.height_range = (-3, 1.0)  # 高度范围
        
    def load_point_cloud(self, data_idx):
        """加载点云数据"""
        velo_file = os.path.join(self.data_root, 'training', 'velodyne', f'{data_idx:06d}.bin')
        if not os.path.exists(velo_file):
            print(f"❌ 点云文件不存在: {velo_file}")
            return None
        
        # 读取点云数据
        pc_velo = np.fromfile(velo_file, dtype=np.float32).reshape(-1, 4)
        return pc_velo
    
    def show_lidar_topview(self, pc_velo):
        """生成点云BEV鸟瞰图"""
        # 1-设置鸟瞰图范围 - 调整坐标系，将图像横过来
        side_range = (-30, 30)  # 左右距离
        fwd_range = (0, 80)     # 前后距离
        
        x_points = pc_velo[:, 0]
        y_points = pc_velo[:, 1]
        z_points = pc_velo[:, 2]
        
        # 2-获得区域内的点
        f_filt = np.logical_and(x_points > fwd_range[0], x_points < fwd_range[1])
        s_filt = np.logical_and(y_points > side_range[0], y_points < side_range[1])
        filter = np.logical_and(f_filt, s_filt)
        indices = np.argwhere(filter).flatten() 
        x_points = x_points[indices]
        y_points = y_points[indices]
        z_points = z_points[indices]
        
        # 定义了鸟瞰图中每个像素代表的距离
        res = 0.1
        # 3-1将点云坐标系 转到 BEV坐标系 - 调整坐标系
        x_img = (x_points / res).astype(np.int32)  # 前后距离
        y_img = (y_points / res).astype(np.int32)  # 左右距离
        # 3-2调整坐标原点
        x_img -= int(np.floor(fwd_range[0]) / res)
        y_img -= int(np.floor(side_range[0]) / res)
        
        # 4-填充像素值, 将点云数据的高度信息（Z坐标）映射到像素值
        height_range = (-3, 1.0)
        pixel_value = np.clip(a=z_points, a_max=height_range[1], a_min=height_range[0])
        
        def scale_to_255(a, min, max, dtype=np.uint8):
            return ((a - min) / float(max - min) * 255).astype(dtype)
        
        pixel_value = scale_to_255(pixel_value, height_range[0], height_range[1])
        
        # 创建图像数组 - 调整尺寸
        x_max = 1 + int((fwd_range[1] - fwd_range[0]) / res)
        y_max = 1 + int((side_range[1] - side_range[0]) / res)
        im = np.zeros([x_max, y_max], dtype=np.uint8)
        im[x_img, y_img] = pixel_value
        
        return im
    
    def bbox3d_to_velo(self, obj, calib):
        """将3D框从相机坐标系转换到激光雷达坐标系"""
        try:
            box3d_pts_2d, box3d_pts_3d = compute_box_3d(obj, calib.P)
            if box3d_pts_3d is None:
                return None
            # 将相机坐标系的框转到激光雷达坐标系
            box3d_pts_3d_velo = calib.project_rect_to_velo(box3d_pts_3d)
            return box3d_pts_3d_velo
        except:
            return None
    
    def draw_bev_box(self, ax, bev_points, color, label=None, alpha=0.7):
        """在BEV图上绘制3D框"""
        if bev_points is None or len(bev_points) < 4:
            return
        
        # 计算BEV边界框
        x_coords = bev_points[:, 0]
        y_coords = bev_points[:, 1]
        
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        y_min, y_max = np.min(y_coords), np.max(y_coords)
        
        # 绘制矩形框
        width = x_max - x_min
        height = y_max - y_min
        
        # 创建矩形
        rect = Rectangle((x_min, y_min), width, height, 
                        linewidth=2, edgecolor=color, facecolor=color, 
                        alpha=alpha)
        ax.add_patch(rect)
        
        # 添加标签
        if label:
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            ax.text(center_x, center_y, label, 
                   ha='center', va='center', fontsize=8, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    def create_bev_visualization(self, data_idx, pred_objects, gt_objects, calib, save_path):
        """创建基于点云数据的BEV可视化"""
        # 加载点云数据
        pc_velo = self.load_point_cloud(data_idx)
        if pc_velo is None:
            print("❌ 无法加载点云数据")
            return
        
        # 生成点云BEV图像
        bev_img = self.show_lidar_topview(pc_velo)
        
        # 创建3个子图
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f'KITTI BEV Visualization with Point Cloud - Frame {data_idx:06d}', fontsize=16, fontweight='bold')
        
        # 设置BEV范围 - 调整坐标系，将图像横过来
        x_range = (0, 80)    # 前后距离 (Y轴)
        y_range = (-30, 30) # 左右距离 (X轴)
        
        for i, (ax, title, objects, color) in enumerate([
            (axes[0], 'Ground Truth BEV (Green)', gt_objects, self.gt_color),
            (axes[1], 'Predictions BEV (Red)', pred_objects, self.pred_color),
            (axes[2], 'GT + Pred BEV Overlay', None, None)
        ]):
            # 显示点云BEV图像作为背景
            ax.imshow(bev_img, cmap='gray', extent=[x_range[0], x_range[1], y_range[0], y_range[1]], origin='lower')
            
            ax.set_xlim(x_range)
            ax.set_ylim(y_range)
            ax.set_xlabel('Forward Distance (meters)')
            ax.set_ylabel('Lateral Distance (meters)')
            ax.set_title(title, fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')
            
            if i == 2:  # 叠加图
                # 先绘制真实标签（绿色）
                for obj in gt_objects:
                    if obj.type == 'DontCare':
                        continue
                    box3d_velo = self.bbox3d_to_velo(obj, calib)
                    if box3d_velo is not None:
                        self.draw_3d_box_on_bev(ax, box3d_velo, self.gt_color, alpha=0.7)
                
                # 再绘制预测结果（红色）
                for obj in pred_objects:
                    if obj.type == 'DontCare':
                        continue
                    box3d_velo = self.bbox3d_to_velo(obj, calib)
                    if box3d_velo is not None:
                        self.draw_3d_box_on_bev(ax, box3d_velo, self.pred_color, alpha=0.7)
            else:
                # 单独显示
                for obj in objects:
                    if obj.type == 'DontCare':
                        continue
                    box3d_velo = self.bbox3d_to_velo(obj, calib)
                    if box3d_velo is not None:
                        self.draw_3d_box_on_bev(ax, box3d_velo, color, alpha=0.7)
        
        # 添加图例
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color=self.gt_color, lw=3, label='Ground Truth (Green)'),
            Line2D([0], [0], color=self.pred_color, lw=3, label='Predictions (Red)')
        ]
        axes[2].legend(handles=legend_elements, loc='upper right')
        
        # 添加统计信息
        stats_text = f"GT Objects: {len(gt_objects)} | Pred Objects: {len(pred_objects)}"
        fig.text(0.5, 0.02, stats_text, ha='center', fontsize=12, style='italic')
        
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.1)
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    
    def draw_3d_box_on_bev(self, ax, box3d_velo, color, label=None, alpha=0.7):
        """在BEV图上绘制3D框"""
        if box3d_velo is None or len(box3d_velo) < 8:
            return
        
        # 提取x, y坐标
        x_coords = box3d_velo[:, 0]
        y_coords = box3d_velo[:, 1]
        
        # 检查是否在显示范围内 - 调整坐标系
        if (np.max(x_coords) < 0 or np.min(x_coords) > 80 or 
            np.max(y_coords) < -30 or np.min(y_coords) > 30):
            return  # 不在显示范围内，跳过
        
        # 绘制3D框的轮廓 - 只绘制底面，更简洁
        # 底面4个点
        bottom_indices = [0, 1, 2, 3, 0]
        ax.plot(x_coords[bottom_indices], y_coords[bottom_indices], 
               color=color, linewidth=2, alpha=alpha)
        
        # 不添加标签，保持简洁


def find_valid_prediction_file(data_idx, pred_dir="outputs/monodgp/outputs/data/"):
    """查找有效的预测文件"""
    # 尝试不同的文件名格式
    possible_files = [
        f"{data_idx:06d}.txt",
        f"{data_idx:04d}.txt",
        f"{data_idx}.txt"
    ]
    
    for filename in possible_files:
        filepath = os.path.join(pred_dir, filename)
        if os.path.exists(filepath):
            return filepath
    
    # 如果没找到，列出可用的预测文件
    if os.path.exists(pred_dir):
        available_files = [f for f in os.listdir(pred_dir) if f.endswith('.txt')]
        if available_files:
            print(f"📁 可用的预测文件:")
            for f in available_files[:10]:  # 只显示前10个
                print(f"  - {f}")
            if len(available_files) > 10:
                print(f"  ... 还有 {len(available_files) - 10} 个文件")
        else:
            print(f"❌ 预测目录 {pred_dir} 中没有找到任何 .txt 文件")
    else:
        print(f"❌ 预测目录不存在: {pred_dir}")
    
    return None

def read_prediction_file(pred_filename):
    """读取预测结果文件"""
    if not os.path.exists(pred_filename):
        print(f"❌ 预测文件不存在: {pred_filename}")
        return []
    
    lines = [line.rstrip() for line in open(pred_filename)]
    objects = []
    for line in lines:
        if line.strip():
            try:
                obj = Object3d(line)
                objects.append(obj)
            except Exception as e:
                print(f"⚠️  解析预测行失败: {line}, 错误: {e}")
                continue
    
    return objects


def create_bev_visualization(data_idx=521, pred_file_path=None, output_dir="./bev_results/", data_root="data/kitti"):
    """创建BEV可视化"""
    print(f"🎯 开始创建BEV可视化...")
    print(f"数据索引: {data_idx}")
    print(f"预测文件: {pred_file_path}")
    print(f"输出目录: {output_dir}")
    print(f"数据根目录: {data_root}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化BEV可视化器
    bev_vis = SimpleBEVVisualizer(data_root)
    
    # 检查数据索引是否有效
    try:
        # 尝试获取数据集信息
        print(f"📊 数据集信息:")
        print(f"  - 分割: {bev_vis.dataset.split}")
        print(f"  - 样本数量: {bev_vis.dataset.num_samples}")
        print(f"  - 有效索引范围: 0 到 {bev_vis.dataset.num_samples - 1}")
        
        if data_idx >= bev_vis.dataset.num_samples:
            print(f"❌ 数据索引 {data_idx} 超出范围，数据集只有 {bev_vis.dataset.num_samples} 个样本")
            print(f"💡 建议使用有效的索引，例如: 0, 1, 2, ..., {bev_vis.dataset.num_samples - 1}")
            return
    except Exception as e:
        print(f"❌ 无法获取数据集信息: {e}")
        return
    
    # 检查预测文件是否存在，如果不存在则尝试自动查找
    if not os.path.exists(pred_file_path):
        print(f"⚠️  指定的预测文件不存在: {pred_file_path}")
        print(f"🔍 尝试自动查找预测文件...")
        pred_file_path = find_valid_prediction_file(data_idx)
        if pred_file_path is None:
            print(f"❌ 无法找到数据索引 {data_idx} 对应的预测文件")
            return
        else:
            print(f"✅ 找到预测文件: {pred_file_path}")
    
    try:
        # 加载数据
        img = bev_vis.dataset.get_image(data_idx)
        calib = bev_vis.dataset.get_calibration(data_idx)
        gt_objects = bev_vis.dataset.get_label_objects(data_idx)
        pred_objects = read_prediction_file(pred_file_path)
        
        print(f"✅ 数据加载成功")
        print(f"真实标签数量: {len(gt_objects)}")
        print(f"预测结果数量: {len(pred_objects)}")
        
        # 创建输出路径
        save_path_bev = os.path.join(output_dir, f"{data_idx:06d}_bev.png")
        
        # 生成BEV可视化
        bev_vis.create_bev_visualization(data_idx, pred_objects, gt_objects, calib, save_path_bev)
        print(f"✅ BEV可视化保存到: {save_path_bev}")
        
    except Exception as e:
        print(f"❌ 处理失败: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description='基于点云数据的KITTI BEV可视化工具')
    parser.add_argument('--data_idx', type=int, default=0, help='数据索引（默认0）')
    parser.add_argument('--pred_file', help='预测结果文件路径（可选，会自动查找）')
    parser.add_argument('--output_dir', default='./bev_results/', help='输出目录')
    parser.add_argument('--data_root', default='data/kitti', help='KITTI数据根目录')
    
    args = parser.parse_args()
    
    # 设置默认预测文件路径
    if args.pred_file is None:
        args.pred_file = f"outputs/monodgp/outputs/data/{args.data_idx:06d}.txt"
    
    print(f"🎯 启动基于点云数据的KITTI BEV可视化工具")
    print(f"数据索引: {args.data_idx}")
    print(f"预测文件: {args.pred_file}")
    print(f"输出目录: {args.output_dir}")
    print(f"数据根目录: {args.data_root}")
    
    # 运行BEV可视化
    create_bev_visualization(
        data_idx=args.data_idx,
        pred_file_path=args.pred_file,
        output_dir=args.output_dir,
        data_root=args.data_root
    )


if __name__ == '__main__':
    main()
