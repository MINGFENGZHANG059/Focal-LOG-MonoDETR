"""
GED (Geometry-Consistent Encoder Distillation) Module

论文公式:
    公式 (4.15): T̃_l = proj(T_l)  — 教师特征对齐投影
    公式 (4.16): L_GED = Σ_{l∈S} ||S_l - T̃_l||²  — 逐层 MSE 蒸馏损失

结构:
    教师分支 (训练时启用): LiDAR 点云 → 雷达几何编码器 → 教师几何特征
    学生分支:              视觉编码特征 + OD 结构化深度特征 → 深度编码器 → 学生几何特征
    投影头:                将教师/学生特征映射到统一蒸馏空间
    损失:                  MSE(学生特征, 对齐后教师特征)

推理阶段仅保留学生分支，不增加部署成本。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LiDARGeometryEncoder(nn.Module):
    """
    雷达几何编码器 (教师分支)

    以投影到图像平面的稀疏 LiDAR 深度图为输入，提取具有真实空间结构
    信息的几何特征。采用逐级下采样结构，与视觉编码器特征分辨率对齐。
    """

    def __init__(self, d_model=256):
        super().__init__()
        self.d_model = d_model

        self.encoder = nn.Sequential(
            nn.Conv2d(1, d_model // 4, 3, 2, 1),
            nn.GroupNorm(d_model // 32, d_model // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 4, d_model // 2, 3, 2, 1),
            nn.GroupNorm(d_model // 16, d_model // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 2, d_model, 3, 2, 1),
            nn.GroupNorm(32, d_model),
            nn.ReLU(inplace=True),
        )

    def forward(self, lidar_depth):
        """
        Args:
            lidar_depth: [B, 1, H_img, W_img] 稀疏 LiDAR 深度图

        Returns:
            teacher_feat: [B, d_model, H/8, W/8] 教师几何特征
        """
        return self.encoder(lidar_depth)


class DepthEncoder(nn.Module):
    """
    深度编码器 (学生分支)

    以视觉编码特征和 OD 模块输出的结构化深度特征为输入，
    生成学生几何特征表示。
    """

    def __init__(self, d_model=256):
        super().__init__()
        self.d_model = d_model

        self.depth_proj = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, 1, 1),
            nn.GroupNorm(32, d_model),
            nn.ReLU(inplace=True),
        )

        self.encoder = nn.Sequential(
            nn.Conv2d(d_model * 2, d_model, 3, 1, 1),
            nn.GroupNorm(32, d_model),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model, d_model, 3, 1, 1),
            nn.GroupNorm(32, d_model),
            nn.ReLU(inplace=True),
        )

    def forward(self, visual_feat, od_depth_feat):
        """
        Args:
            visual_feat:   [B, d_model, H, W] 视觉编码特征
            od_depth_feat: [B, d_model, H_d, W_d] OD 结构化深度特征

        Returns:
            student_feat: [B, d_model, H, W] 学生几何特征
        """
        if od_depth_feat.shape[-2:] != visual_feat.shape[-2:]:
            od_depth_feat = F.interpolate(
                od_depth_feat,
                size=visual_feat.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )

        od_proj = self.depth_proj(od_depth_feat)
        fused = torch.cat([visual_feat, od_proj], dim=1)
        return self.encoder(fused)


class ProjectionHead(nn.Module):
    """
    投影头 — 公式 (4.15)

    将教师/学生特征映射到统一的蒸馏空间，消除模态差异带来的表示偏移。
    """

    def __init__(self, d_model=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x):
        """
        Args:
            x: [B, N, C] 待投影特征序列

        Returns:
            aligned: [B, N, C] 对齐后特征
        """
        return self.proj(x)


class GEDModule(nn.Module):
    """
    GED: Geometry-Consistent Encoder Distillation

    教师分支 (训练时):  LiDAR 深度图 → LiDARGeometryEncoder → ProjectionHead → 对齐特征
    学生分支:           视觉特征 + OD 深度特征 → DepthEncoder → ProjectionHead → 对齐特征

    蒸馏损失: MSE(学生对齐特征, 教师对齐特征)  — 公式 (4.16)
    """

    def __init__(self, d_model=256):
        super().__init__()
        self.d_model = d_model

        self.teacher_encoder = LiDARGeometryEncoder(d_model)
        self.student_encoder = DepthEncoder(d_model)

        self.teacher_proj = ProjectionHead(d_model)
        self.student_proj = ProjectionHead(d_model)

    def forward(self, lidar_depth, visual_feat, od_depth_feat):
        """
        Args:
            lidar_depth:   [B, 1, H_img, W_img] 稀疏 LiDAR 深度图
            visual_feat:   [B, d_model, H, W] 视觉编码特征 (如 srcs[0])
            od_depth_feat: [B, d_model, H_d, W_d] OD 结构化深度特征 (如 depth_embed)

        Returns:
            distill_loss: 标量 MSE 蒸馏损失
        """
        if not self.training:
            return torch.tensor(0.0, device=lidar_depth.device)

        teacher_feat = self.teacher_encoder(lidar_depth)
        student_feat = self.student_encoder(visual_feat, od_depth_feat)

        if student_feat.shape[-2:] != teacher_feat.shape[-2:]:
            student_feat = F.interpolate(
                student_feat,
                size=teacher_feat.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )

        B, C, H, W = teacher_feat.shape
        teacher_feat = teacher_feat.flatten(2).transpose(1, 2)
        student_feat = student_feat.flatten(2).transpose(1, 2)

        teacher_aligned = self.teacher_proj(teacher_feat)
        student_aligned = self.student_proj(student_feat)

        distill_loss = F.mse_loss(student_aligned, teacher_aligned)

        return distill_loss