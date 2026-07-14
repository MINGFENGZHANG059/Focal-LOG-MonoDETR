#!/usr/bin/env python3
"""
MonoDGP项目热力图可视化工具
适配自RT-DETR的GradCAM实现

使用方法:
    python tools/monodgp_heatmap.py \
        --config configs/monodgp.yaml \
        --checkpoint outputs/monodgp/checkpoint_best.pth \
        --image data/kitti/training/image_2/000521.png \
        --calib data/kitti/training/calib/000521.txt \
        --output ./heatmap_results/ \
        --device cuda:0 \
        --method GradCAMPlusPlus \
        --show_box

安装依赖:
    pip install grad-cam==1.5.4 pytorch-grad-cam opencv-python pillow
"""
import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

import torch
import torch.nn.functional as F
import yaml
import cv2
import os
import sys
import numpy as np
np.random.seed(0)
import matplotlib.pyplot as plt
from tqdm import trange
from PIL import Image
from pytorch_grad_cam import GradCAMPlusPlus, GradCAM, XGradCAM, EigenCAM, HiResCAM, LayerCAM, RandomCAM, EigenGradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, scale_cam_image
from pytorch_grad_cam.activations_and_gradients import ActivationsAndGradients

# 添加项目路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from lib.helpers.model_helper import build_model

def letterbox(im, new_shape=(1280, 384), color=(114, 114, 114), auto=False, scaleFill=True, scaleup=True, stride=32):
    """调整图像大小并填充，符合KITTI数据集"""
    shape = im.shape[:2]  # 当前形状 [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # 计算缩放比例 (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # 只缩小，不放大
        r = min(r, 1.0)

    # 计算padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # 最小矩形
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleFill:  # 拉伸
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # 将padding分到两边
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (dw, dh)


class MonoDGPActivationsAndGradients:
    """为MonoDGP提取激活和梯度"""

    def __init__(self, model, target_layers, reshape_transform):
        self.model = model
        self.gradients = []
        self.activations = []
        self.reshape_transform = reshape_transform
        self.handles = []
        self.calib = None  # 保存calib用于前向传播
        for target_layer in target_layers:
            self.handles.append(
                target_layer.register_forward_hook(self.save_activation))
            self.handles.append(
                target_layer.register_forward_hook(self.save_gradient))

    def save_activation(self, module, input, output):
        activation = output
        if self.reshape_transform is not None:
            activation = self.reshape_transform(activation)
        self.activations.append(activation.cpu().detach())

    def save_gradient(self, module, input, output):
        if not hasattr(output, "requires_grad") or not output.requires_grad:
            return

        def _store_grad(grad):
            if self.reshape_transform is not None:
                grad = self.reshape_transform(grad)
            self.gradients = [grad.cpu().detach()] + self.gradients

        output.register_hook(_store_grad)

    def post_process(self, outputs):
        """处理MonoDGP模型输出"""
        # MonoDGP输出格式: pred_logits, pred_boxes, pred_3d等
        pred_logits = outputs['pred_logits']  # [batch, num_queries, num_classes]
        pred_boxes = outputs['pred_boxes']    # [batch, num_queries, 4]
        
        # 获取置信度分数
        scores = pred_logits.sigmoid().max(dim=-1)[0]  # [batch, num_queries]
        
        # 排序
        sorted_indices = torch.argsort(scores[0], descending=True)
        
        return pred_logits[0][sorted_indices], pred_boxes[0][sorted_indices]
  
    def __call__(self, x, calib=None):
        self.gradients = []
        self.activations = []
        
        # 如果没有传calib，使用保存的calib
        if calib is None:
            calib = self.calib
        
        # MonoDGP前向传播需要: images, calibs, targets, img_sizes
        # 推理时targets=None, img_sizes是图像尺寸
        batch_size = x.shape[0]
        img_h, img_w = x.shape[2], x.shape[3]
        img_sizes = torch.tensor([[img_h, img_w]] * batch_size).to(x.device)
        
        model_output = self.model(x, calib, targets=None, img_sizes=img_sizes)
        post_logits, post_boxes = self.post_process(model_output)
        
        return [[post_logits, post_boxes]]

    def release(self):
        for handle in self.handles:
            handle.remove()


class MonoDGPTarget(torch.nn.Module):
    """MonoDGP目标函数"""
    def __init__(self, output_type, conf, ratio):
        super().__init__()
        self.output_type = output_type
        self.conf = conf
        self.ratio = ratio
    
    def forward(self, data):
        post_logits, post_boxes = data
        result = []
        
        # 计算要处理的检测数量
        num_detections = int(post_logits.size(0) * self.ratio)
        
        for i in trange(num_detections):
            # 获取最大置信度
            max_score = float(post_logits[i].sigmoid().max())
            if max_score < self.conf:
                break
                
            if self.output_type == 'class' or self.output_type == 'all':
                result.append(post_logits[i].sigmoid().max())
            if self.output_type == 'box' or self.output_type == 'all':
                for j in range(4):
                    result.append(post_boxes[i, j])
        
        return sum(result) if result else torch.tensor(0.0)


class MonoDGPHeatmap:
    """MonoDGP热力图生成器"""
    
    def __init__(self, config_path, weight, device, method, layer_names, 
                 backward_type, conf_threshold, ratio, show_box, renormalize):
        # 加载配置
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
        
        # build_model需要model配置部分（参考train_val.py第48行）
        if 'model' in cfg:
            model_cfg = cfg['model']  # 提取model配置
            self.full_cfg = cfg  # 保存完整配置供其他用途
        else:
            model_cfg = cfg  # 如果已经是model配置则直接使用
            self.full_cfg = cfg
        
        self.cfg = model_cfg
        
        # 设备
        device = torch.device(device)
        self.device = device
        
        # 构建模型 - 只传递model配置
        print("🔧 正在加载MonoDGP模型...")
        model, _ = build_model(model_cfg)  # 返回 model, criterion
        model = model.to(device)
        
        # 加载权重
        if os.path.exists(weight):
            print(f"📦 正在加载权重: {weight}")
            # 直接加载权重，避免logger问题
            checkpoint = torch.load(weight, map_location=device)
            if 'model_state' in checkpoint:
                model.load_state_dict(checkpoint['model_state'])
            else:
                model.load_state_dict(checkpoint)
            print("✅ 权重加载完成")
        else:
            print(f"⚠️  权重文件不存在: {weight}")
        
        # 设置为评估模式并启用梯度
        for p in model.parameters():
            p.requires_grad_(True)
        model.eval()
        
        # 构建目标层
        target_layers = []
        for layer_name in layer_names:
            try:
                # 根据层名称获取层
                if 'backbone' in layer_name:
                    # 例如: 'backbone.body.layer4'
                    # 注意：model.backbone是Joiner，实际backbone在索引0
                    parts = layer_name.split('.')
                    layer = model.backbone[0]  # 从backbone[0]开始
                    for part in parts[1:]:  # 跳过'backbone'
                        if part.isdigit():
                            layer = layer[int(part)]
                        else:
                            layer = getattr(layer, part)
                    target_layers.append(layer)
                else:
                    # 其他层
                    target_layers.append(getattr(model, layer_name))
            except (AttributeError, IndexError) as e:
                print(f"⚠️  找不到层: {layer_name}, 错误: {e}")
        
        if not target_layers:
            print("⚠️  没有找到有效的目标层，使用backbone最后一层")
            # model.backbone是Joiner(Sequential)，backbone在索引0，body.layer4是ResNet的最后一层
            target_layers = [model.backbone[0].body.layer4]
        
        # 构建target和method
        target = MonoDGPTarget(backward_type, conf_threshold, ratio)
        
        # 初始化GradCAM方法
        method = eval(method)(model, target_layers)
        method.activations_and_grads = MonoDGPActivationsAndGradients(
            model, target_layers, None)
        
        # 类别名称
        model_names = ['Car', 'Pedestrian', 'Cyclist']
        colors = np.random.uniform(0, 255, size=(len(model_names), 3)).astype(np.int32)
        
        self.__dict__.update(locals())
    
    def post_process(self, outputs, shape, conf_threshold=0.2):
        """后处理MonoDGP输出"""
        pred_logits = outputs['pred_logits'][0]  # [num_queries, num_classes]
        pred_boxes = outputs['pred_boxes'][0]    # [num_queries, 4 or more]
        
        # 获取置信度和类别
        scores = pred_logits.sigmoid()
        max_scores, labels = scores.max(dim=-1)
        
        # 过滤低置信度
        keep = max_scores > conf_threshold
        boxes = pred_boxes[keep]
        scores = max_scores[keep]
        labels = labels[keep]
        
        # 检查boxes的维度，只取前4个(cx, cy, w, h)
        if boxes.shape[-1] > 4:
            boxes = boxes[..., :4]  # 只取前4维
        
        # 转换框格式 (cx, cy, w, h) -> (x1, y1, x2, y2)
        h, w = shape
        if boxes.numel() > 0:  # 确保有检测结果
            cx, cy, bw, bh = boxes.unbind(-1)
            boxes = torch.stack([
                (cx - 0.5 * bw) * w,
                (cy - 0.5 * bh) * h,
                (cx + 0.5 * bw) * w,
                (cy + 0.5 * bh) * h
            ], dim=-1)
        
        return boxes, scores, labels
    
    def draw_detections(self, box, color, name, img):
        """绘制检测框"""
        xmin, ymin, xmax, ymax = list(map(int, list(box)))
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), 
                     tuple(int(x) for x in color), 2)
        cv2.putText(img, str(name), (xmin, ymin - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, 
                   tuple(int(x) for x in color), 2, lineType=cv2.LINE_AA)
        return img

    def renormalize_cam_in_bounding_boxes(self, boxes, image_float_np, grayscale_cam):
        """在边界框内归一化CAM"""
        h, w, _ = image_float_np.shape
        renormalized_cam = np.zeros(grayscale_cam.shape, dtype=np.float32)
        
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            x2, y2 = min(int(x2), grayscale_cam.shape[1] - 1), \
                     min(int(y2), grayscale_cam.shape[0] - 1)
            renormalized_cam[y1:y2, x1:x2] = scale_cam_image(
                grayscale_cam[y1:y2, x1:x2].copy())
        
        renormalized_cam = scale_cam_image(renormalized_cam)
        cam_image = show_cam_on_image(image_float_np, renormalized_cam, use_rgb=True)
        return cam_image
    
    def load_calib(self, calib_file):
        """加载KITTI标定文件"""
        with open(calib_file, 'r') as f:
            lines = f.readlines()
        
        P2 = np.array([float(x) for x in lines[2].strip().split()[1:]]).reshape(3, 4)
        return torch.from_numpy(P2).float().unsqueeze(0).to(self.device)
    
    def process(self, img_path, calib_path, save_path):
        """处理单张图像"""
        # 读取图像
        img = cv2.imread(img_path)
        if img is None:
            print(f"❌ 无法读取图像: {img_path}")
            return
        
        ori_h, ori_w = img.shape[:2]
        
        # 图像预处理 - KITTI尺寸
        img_resized = letterbox(img, new_shape=(384, 1280), auto=False, scaleFill=True)[0]
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_float = np.float32(img_rgb) / 255.0
        
        # 转换为tensor
        tensor = torch.from_numpy(np.transpose(img_float, axes=[2, 0, 1])).unsqueeze(0).to(self.device)
        
        # 加载标定
        calib = self.load_calib(calib_path)
        
        # 保存calib到activations_and_grads，以便GradCAM调用时使用
        self.method.activations_and_grads.calib = calib
        
        try:
            # 生成热力图
            print("🔥 正在生成热力图...")
            grayscale_cam = self.method(tensor, [self.target])
            grayscale_cam = grayscale_cam[0, :]
            cam_image = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)
            
            # 注释掉检测框绘制，保持热力图纯净
            # # 获取预测结果
            # with torch.no_grad():
            #     img_h, img_w = tensor.shape[2], tensor.shape[3]
            #     img_sizes = torch.tensor([[img_h, img_w]]).to(self.device)
            #     outputs = self.model(tensor, calib, targets=None, img_sizes=img_sizes)
            # 
            # boxes, scores, labels = self.post_process(outputs, img_float.shape[:2], 
            #                                          self.conf_threshold)
            # 
            # # 归一化热力图
            # if self.renormalize and len(boxes) > 0:
            #     cam_image = self.renormalize_cam_in_bounding_boxes(
            #         boxes.cpu().numpy(), img_float, grayscale_cam)
            # 
            # # 绘制检测框
            # if self.show_box:
            #     for box, score, label in zip(boxes, scores, labels):
            #         box_np = box.cpu().numpy()
            #         score_val = float(score.cpu())
            #         label_val = int(label.cpu())
            #         name = f'{self.model_names[label_val]} {score_val:.2f}'
            #         cam_image = self.draw_detections(
            #             box_np, self.colors[label_val], name, cam_image)
            
            # 调整回原始尺寸
            cam_image = cv2.resize(cam_image, (ori_w, ori_h))
            cam_image = Image.fromarray(cam_image)
            cam_image.save(save_path)
            print(f"✅ 热力图已保存: {save_path}")
            
        except Exception as e:
            print(f"❌ 生成热力图失败: {e}")
            import traceback
            traceback.print_exc()
    
    def __call__(self, img_path, calib_path, save_path):
        """主函数"""
        # 创建保存目录
        os.makedirs(save_path, exist_ok=True)

        if os.path.isdir(img_path):
            # 批量处理
            img_files = sorted([f for f in os.listdir(img_path) if f.endswith('.png')])
            for img_file in img_files:
                img_file_path = os.path.join(img_path, img_file)
                calib_file_path = os.path.join(calib_path, img_file.replace('.png', '.txt'))
                save_file_path = os.path.join(save_path, img_file)
                
                if os.path.exists(calib_file_path):
                    print(f"\n📸 处理: {img_file}")
                    self.process(img_file_path, calib_file_path, save_file_path)
                else:
                    print(f"⚠️  找不到标定文件: {calib_file_path}")
        else:
            # 单张图像
            self.process(img_path, calib_path, f'{save_path}/heatmap_result.png')


def get_params():
    """获取默认参数"""
    params = {
        'config_path': 'configs/monodgp.yaml',
        'weight': 'outputs/monodgp/checkpoint_best.pth',
        'device': 'cuda:0',
        'method': 'GradCAMPlusPlus',  # GradCAMPlusPlus, GradCAM, XGradCAM, EigenCAM, HiResCAM, LayerCAM, RandomCAM, EigenGradCAM
        'layer_names': ['backbone.body.layer4'],  # 可以尝试不同的层
        'backward_type': 'all',  # class, box, all
        'conf_threshold': 0.2,
        'ratio': 1.0,  # 0.02-1.0
        'show_box': True,  # 是否绘制检测框
        'renormalize': False  # 是否将热力图限制在框内
    }
    return params


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='MonoDGP Heatmap Visualization')
    parser.add_argument('--config', type=str, default='configs/monodgp.yaml',
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, 
                       default='outputs/monodgp/checkpoint_best.pth',
                       help='Path to checkpoint')
    parser.add_argument('--image', type=str, 
                       default='data/kitti/training/image_2/000521.png',
                       help='Path to image or image directory')
    parser.add_argument('--calib', type=str,
                       default='data/kitti/training/calib/000521.txt',
                       help='Path to calib file or calib directory')
    parser.add_argument('--output', type=str, default='heatmap_results/',
                       help='Output directory')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device to use')
    parser.add_argument('--method', type=str, default='GradCAMPlusPlus',
                       choices=['GradCAMPlusPlus', 'GradCAM', 'XGradCAM', 
                               'EigenCAM', 'HiResCAM', 'LayerCAM', 
                               'RandomCAM', 'EigenGradCAM'],
                       help='GradCAM method')
    parser.add_argument('--show_box', action='store_true',
                       help='Show detection boxes')
    parser.add_argument('--renormalize', action='store_true',
                       help='Renormalize CAM in bounding boxes')
    
    args = parser.parse_args()
    
    # 创建热力图生成器
    model = MonoDGPHeatmap(
        config_path=args.config,
        weight=args.checkpoint,
        device=args.device,
        method=args.method,
        layer_names=['backbone.body.layer4'],  # 可以修改为其他层
        backward_type='all',
        conf_threshold=0.2,
        ratio=1.0,
        show_box=args.show_box,
        renormalize=args.renormalize
    )
    
    # 生成热力图
    model(args.image, args.calib, args.output)
    
    print("\n✅ 所有热力图生成完成！")