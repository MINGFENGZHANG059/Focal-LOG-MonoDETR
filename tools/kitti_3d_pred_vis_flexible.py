#!/usr/bin/env python3
"""
KITTI 3D预测结果可视化工具 - 灵活版本
可以处理不同格式的预测结果文件
"""

from __future__ import print_function

import os
import sys
import cv2
import random
import os.path
import shutil
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'mayavi'))
from kitti_util import *


class PredictionObject3d:
    """预测结果3D对象"""
    
    def __init__(self, pred_line):
        """解析预测结果行"""
        data = pred_line.split(' ')
        data[1:] = [float(x) for x in data[1:]]
        
        # 提取标签信息
        self.type = data[0]  # 'Car', 'Pedestrian', 'Cyclist'
        self.truncation = data[1]  # 截断比例
        self.occlusion = int(data[2])  # 遮挡程度
        self.alpha = data[3]  # 观察角度
        
        # 提取2D边界框
        self.xmin = data[4]
        self.ymin = data[5]
        self.xmax = data[6]
        self.ymax = data[7]
        self.box2d = np.array([self.xmin, self.ymin, self.xmax, self.ymax])
        
        # 提取3D边界框信息
        self.h = data[8]  # 高度
        self.w = data[9]  # 宽度
        self.l = data[10]  # 长度
        self.t = (data[11], data[12], data[13])  # 位置 (x,y,z)
        self.ry = data[14]  # 偏航角
        
        # 置信度（如果有的话）
        if len(data) > 15:
            self.confidence = data[15]
        else:
            self.confidence = 1.0
    
    def print_object(self):
        print('Type, truncation, occlusion, alpha: %s, %d, %d, %f' % \
              (self.type, self.truncation, self.occlusion, self.alpha))
        print('2d bbox (x0,y0,x1,y1): %f, %f, %f, %f' % \
              (self.xmin, self.ymin, self.xmax, self.ymax))
        print('3d bbox h,w,l: %f, %f, %f' % \
              (self.h, self.w, self.l))
        print('3d bbox location, ry: (%f, %f, %f), %f' % \
              (self.t[0], self.t[1], self.t[2], self.ry))
        print('Confidence: %f' % self.confidence)


def read_prediction_file(pred_filename):
    """读取预测结果文件"""
    if not os.path.exists(pred_filename):
        print(f"❌ 预测文件不存在: {pred_filename}")
        return []
    
    lines = [line.rstrip() for line in open(pred_filename)]
    objects = []
    for line in lines:
        if line.strip():  # 跳过空行
            try:
                obj = PredictionObject3d(line)
                objects.append(obj)
            except Exception as e:
                print(f"⚠️  解析预测行失败: {line}, 错误: {e}")
                continue
    
    return objects


def show_image_with_pred_boxes(img, pred_objects, calib, save_path, show3d=True):
    """显示带有预测框的图片"""
    img1 = np.copy(img)  # 用于2D框
    img2 = np.copy(img)  # 用于3D框
    
    # 定义颜色
    class_colors = {'Car': (0, 255, 0), 'Pedestrian': (255, 0, 0), 'Cyclist': (0, 0, 255)}
    
    for obj in pred_objects:
        if obj.type == 'DontCare':
            continue
            
        # 获取颜色
        color = class_colors.get(obj.type, (255, 255, 0))
        
        # 绘制2D框
        cv2.rectangle(img1, (int(obj.xmin), int(obj.ymin)), 
                     (int(obj.xmax), int(obj.ymax)), color, 2)
        
        # 添加标签和置信度
        label = f"{obj.type}: {obj.confidence:.2f}"
        cv2.putText(img1, label, (int(obj.xmin), int(obj.ymin)-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # 绘制3D框
        try:
            box3d_pts_2d, box3d_pts_3d = compute_box_3d(obj, calib.P)
            if box3d_pts_2d is not None:
                img2 = draw_projected_box3d(img2, box3d_pts_2d, color=color, thickness=2)
        except Exception as e:
            print(f"绘制3D框失败: {e}")
            continue
    
    if show3d:
        Image.fromarray(img2).save(save_path)
    else:
        Image.fromarray(img1).save(save_path)


def create_comparison_visualization(img, gt_objects, pred_objects, calib, save_path):
    """创建对比可视化"""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('KITTI 3D Detection Results Comparison', fontsize=16, fontweight='bold')
    
    # 原图
    axes[0, 0].imshow(img)
    axes[0, 0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # 真实标签2D框
    img_gt_2d = img.copy()
    for obj in gt_objects:
        if obj.type == 'DontCare':
            continue
        cv2.rectangle(img_gt_2d, (int(obj.xmin), int(obj.ymin)), 
                     (int(obj.xmax), int(obj.ymax)), (0, 255, 0), 2)  # 绿色
        cv2.putText(img_gt_2d, obj.type, (int(obj.xmin), int(obj.ymin)-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)  # 绿色
    axes[0, 1].imshow(img_gt_2d)
    axes[0, 1].set_title('Ground Truth (2D Boxes)', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # 真实标签3D框
    img_gt_3d = img.copy()
    for obj in gt_objects:
        if obj.type == 'DontCare':
            continue
        try:
            box3d_pts_2d, box3d_pts_3d = compute_box_3d(obj, calib.P)
            if box3d_pts_2d is not None:
                img_gt_3d = draw_projected_box3d(img_gt_3d, box3d_pts_2d, color=(0, 255, 0), thickness=2)  # 绿色
        except Exception as e:
            print(f"绘制真实3D框失败: {e}")
            continue
    axes[0, 2].imshow(img_gt_3d)
    axes[0, 2].set_title('Ground Truth (3D Boxes)', fontsize=14, fontweight='bold')
    axes[0, 2].axis('off')
    
    # 预测结果2D框
    img_pred_2d = img.copy()
    # 统一使用红色表示预测结果（RGB格式）
    pred_color = (255, 0, 0)  # 红色
    for obj in pred_objects:
        if obj.type == 'DontCare':
            continue
        cv2.rectangle(img_pred_2d, (int(obj.xmin), int(obj.ymin)), 
                     (int(obj.xmax), int(obj.ymax)), pred_color, 2)
        label = f"{obj.type}: {obj.confidence:.2f}"
        cv2.putText(img_pred_2d, label, (int(obj.xmin), int(obj.ymin)-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, pred_color, 1)
    axes[1, 0].imshow(img_pred_2d)
    axes[1, 0].set_title('Predictions (2D Boxes)', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    
    # 预测结果3D框
    img_pred_3d = img.copy()
    for obj in pred_objects:
        if obj.type == 'DontCare':
            continue
        try:
            box3d_pts_2d, box3d_pts_3d = compute_box_3d(obj, calib.P)
            if box3d_pts_2d is not None:
                img_pred_3d = draw_projected_box3d(img_pred_3d, box3d_pts_2d, color=pred_color, thickness=2)  # 红色
        except Exception as e:
            print(f"绘制预测3D框失败: {e}")
            continue
    axes[1, 1].imshow(img_pred_3d)
    axes[1, 1].set_title('Predictions (3D Boxes)', fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')
    
    # 真实标签和预测结果3D框叠加
    img_overlay_3d = img.copy()
    # 先绘制真实标签3D框（绿色）
    for obj in gt_objects:
        if obj.type == 'DontCare':
            continue
        try:
            box3d_pts_2d, box3d_pts_3d = compute_box_3d(obj, calib.P)
            if box3d_pts_2d is not None:
                img_overlay_3d = draw_projected_box3d(img_overlay_3d, box3d_pts_2d, color=(0, 255, 0), thickness=2)  # 绿色
        except Exception as e:
            continue
    # 再绘制预测结果3D框（红色）
    for obj in pred_objects:
        if obj.type == 'DontCare':
            continue
        try:
            box3d_pts_2d, box3d_pts_3d = compute_box_3d(obj, calib.P)
            if box3d_pts_2d is not None:
                img_overlay_3d = draw_projected_box3d(img_overlay_3d, box3d_pts_2d, color=pred_color, thickness=2)  # 红色
        except Exception as e:
            continue
    axes[1, 2].imshow(img_overlay_3d)
    axes[1, 2].set_title('GT + Pred (3D Boxes)', fontsize=14, fontweight='bold')
    axes[1, 2].axis('off')
    
    # 添加统计信息
    stats_text = f"GT Objects: {len(gt_objects)} | Pred Objects: {len(pred_objects)}"
    fig.text(0.5, 0.02, stats_text, ha='center', fontsize=12, style='italic')
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.05)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def visualization_prediction(data_idx=521, pred_file_path=None, output_dir="./pred_vis_results/", data_root="data/kitti"):
    """可视化预测结果"""
    print(f"🎯 开始可视化预测结果...")
    print(f"数据索引: {data_idx}")
    print(f"预测文件: {pred_file_path}")
    print(f"输出目录: {output_dir}")
    print(f"数据根目录: {data_root}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化数据集
    try:
        dataset = kitti_object(data_root, split='training')
    except Exception as e:
        print(f"❌ 初始化数据集失败: {e}")
        return
    
    # 检查预测文件是否存在
    if not os.path.exists(pred_file_path):
        print(f"❌ 预测文件不存在: {pred_file_path}")
        return
    
    # 加载数据
    try:
        # 加载图片
        img = dataset.get_image(data_idx)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 加载校准信息
        calib = dataset.get_calibration(data_idx)
        
        # 加载真实标签
        gt_objects = dataset.get_label_objects(data_idx)
        
        # 加载预测结果
        pred_objects = read_prediction_file(pred_file_path)
        
        print(f"✅ 数据加载成功")
        print(f"真实标签数量: {len(gt_objects)}")
        print(f"预测结果数量: {len(pred_objects)}")
        
        # 创建输出路径
        save_path_2d = os.path.join(output_dir, f"{data_idx:06d}_2d.png")
        save_path_3d = os.path.join(output_dir, f"{data_idx:06d}_3d.png")
        save_path_comparison = os.path.join(output_dir, f"{data_idx:06d}_comparison.png")
        
        # 生成2D框可视化
        show_image_with_pred_boxes(img, pred_objects, calib, save_path_2d, show3d=False)
        print(f"✅ 2D框可视化保存到: {save_path_2d}")
        
        # 生成3D框可视化
        show_image_with_pred_boxes(img, pred_objects, calib, save_path_3d, show3d=True)
        print(f"✅ 3D框可视化保存到: {save_path_3d}")
        
        # 生成对比可视化
        create_comparison_visualization(img, gt_objects, pred_objects, calib, save_path_comparison)
        print(f"✅ 对比可视化保存到: {save_path_comparison}")
        
    except Exception as e:
        print(f"❌ 处理失败: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description='KITTI 3D预测结果可视化工具')
    parser.add_argument('--data_idx', type=int, default=521, help='数据索引')
    parser.add_argument('--pred_file', help='预测结果文件路径')
    parser.add_argument('--output_dir', default='./pred_vis_results/', help='输出目录')
    parser.add_argument('--data_root', default='data/kitti', help='KITTI数据根目录')
    
    args = parser.parse_args()
    
    # 设置默认预测文件路径
    if args.pred_file is None:
        args.pred_file = f"outputs/monodgp/outputs/data/{args.data_idx:06d}.txt"
    
    # 运行可视化
    visualization_prediction(
        data_idx=args.data_idx,
        pred_file_path=args.pred_file,
        output_dir=args.output_dir,
        data_root=args.data_root
    )


if __name__ == '__main__':
    main()
