import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .transformer import TransformerEncoder, TransformerEncoderLayer
from .attention import AttentionFusion,EnhancedDepthHead
from scipy.ndimage import gaussian_filter


#################
class ODModule(nn.Module):
    """
    OD: Occupancy Depth-prior Module

    三态标签定义：
        0: free      点云命中点之前的自由空间
        1: occupied  点云首个命中深度 bin
        2: unknown   命中点之后或没有 LiDAR 观测的区域
    """

    def __init__(self, channels, depth_channels, refine_weight=0.3):
        super().__init__()
        self.depth_channels = int(depth_channels)
        self.refine_weight = float(refine_weight)

        self.occ_encoder = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, channels),
            nn.ReLU(inplace=True),
        )

        # 输出 D * 3 个通道，reshape 为 [B, 3, D, H, W]
        self.occ_classifier = nn.Conv2d(
            channels,
            self.depth_channels * 3,
            kernel_size=1
        )

    def forward(self, src, depth_logits):
        """
        Args:
            src:          [B, C, H, W]
            depth_logits: [B, D, H, W]

        Returns:
            refined_depth_logits: [B, D, H, W]
            od_logits:            [B, 3, D, H, W]
        """
        b, _, h, w = src.shape
        d = depth_logits.shape[1]

        od_logits = self.occ_classifier(self.occ_encoder(src))
        od_logits = od_logits.view(b, 3, self.depth_channels, h, w)

        if self.depth_channels != d:
            od_logits = F.interpolate(
                od_logits,
                size=(d, h, w),
                mode="trilinear",
                align_corners=False,
            )

        # occupied 概率作为深度先验，补充深度分类 logits
        occ_log_prob = F.log_softmax(od_logits, dim=1)[:, 1]  # [B, D, H, W]
        refined_depth_logits = depth_logits + self.refine_weight * occ_log_prob

        return refined_depth_logits, od_logits
#################

class DepthPredictor(nn.Module):

    def __init__(self, model_cfg):
        """
        Initialize depth predictor and depth encoder
        Args:
            model_cfg [EasyDict]: Depth classification network config
        """
        super().__init__()
        depth_num_bins = int(model_cfg["num_depth_bins"])
        depth_min = float(model_cfg["depth_min"])
        depth_max = float(model_cfg["depth_max"])
        self.depth_max = depth_max

        bin_size = 2 * (depth_max - depth_min) / (depth_num_bins * (1 + depth_num_bins))
        bin_indice = torch.linspace(0, depth_num_bins - 1, depth_num_bins)
        bin_value = (bin_indice + 0.5).pow(2) * bin_size / 2 - bin_size / 8 + depth_min
        bin_value = torch.cat([bin_value, torch.tensor([depth_max])], dim=0)
        self.depth_bin_values = nn.Parameter(bin_value, requires_grad=False)

        # Create modules
        d_model = model_cfg["hidden_dim"]
        #################################
        self.depth_fusion = AttentionFusion(d_model)
        # 残差融合处理模块 - 用于处理残差连接后的特征
        self.residual_fusion = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(32, d_model),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model, d_model, kernel_size=1),
            nn.GroupNorm(32, d_model)
        )
        # 可学习的权重参数，用于平衡基础融合和注意力融合
        self.fusion_weight = nn.Parameter(torch.tensor(0.5))
        #################################
        self.downsample = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(3, 3), stride=(2, 2), padding=1),
            nn.GroupNorm(32, d_model))
        self.proj = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(1, 1)),
            nn.GroupNorm(32, d_model))
        self.upsample = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(1, 1)),
            nn.GroupNorm(32, d_model))

        self.depth_head = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(3, 3), padding=1),
            nn.GroupNorm(32, num_channels=d_model),
            nn.ReLU(),
            nn.Conv2d(d_model, d_model, kernel_size=(3, 3), padding=1),
            nn.GroupNorm(32, num_channels=d_model),
            nn.ReLU())
        ####################################################
        # 使用增强的深度头部
        #self.depth_head = EnhancedDepthHead(d_model)
        # ================= OD module =================
        self.use_od = bool(model_cfg.get("use_od", True))

        if self.use_od:
            self.od_module = ODModule(
                channels=d_model,
                depth_channels=depth_num_bins + 1,
                refine_weight=float(model_cfg.get("od_refine_weight", 0.3)),
            )
        else:
            self.od_module = None
        # =============================================
        ####################################################
        self.depth_classifier = nn.Conv2d(d_model, depth_num_bins + 1, kernel_size=(1, 1))

        depth_encoder_layer = TransformerEncoderLayer(
            d_model, nhead=8, dim_feedforward=256, dropout=0.1)
        self.depth_encoder = TransformerEncoder(depth_encoder_layer, 1)
        
        self.depth_pos_embed = nn.Embedding(int(self.depth_max) + 1, d_model)

    def forward(self, feature, mask, pos):



        # foreground depth map
        src_16 = self.proj(feature[1])
        src_32 = self.upsample(F.interpolate(feature[2], size=src_16.shape[-2:], mode='bilinear'))
        src_8 = self.downsample(feature[0])

        # src = (src_8 + src_16 + src_32) / 3
        ############################################################
        # 特征增强
        # 基础加权平均融合（保留原始的简单有效方法）
        base_fusion = (src_8 + src_16 + src_32) / 3

        # attention_fusion = self.depth_fusion(src_8, src_16, src_32)
        # # 残差连接 - 使用可学习权重平衡两种融合方式
        # # 使用sigmoid确保权重在[0,1]范围内
        # alpha = torch.sigmoid(self.fusion_weight)
        # residual_fused = alpha * attention_fusion + (1 - alpha) * base_fusion
        # #
        # # #通过残差融合处理模块进一步处理特征
        # src = self.residual_fusion(residual_fused) + residual_fused  # 再次使用残差连接

        src= base_fusion
        ############################################################
        src = self.depth_head(src)

        # 原始深度分类 logits
        depth_logits_raw = self.depth_classifier(src)

        # ================= OD refinement =================
        pred_od_logits = None
        if self.od_module is not None:
            depth_logits, pred_od_logits = self.od_module(src, depth_logits_raw)
        else:
            depth_logits = depth_logits_raw
        # ================================================

        depth_probs = F.softmax(depth_logits, dim=1)
        weighted_depth = (depth_probs * self.depth_bin_values.reshape(1, -1, 1, 1)).sum(dim=1)


        # depth embeddings with depth positional encodings
        B, C, H, W = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        mask = mask.flatten(1)
        pos = pos.flatten(2).permute(2, 0, 1)

        depth_embed = self.depth_encoder(src, mask, pos)
        depth_embed = depth_embed.permute(1, 2, 0).reshape(B, C, H, W)
        
        depth_pos_embed_ip = self.interpolate_depth_embed(weighted_depth)
        depth_embed = depth_embed + depth_pos_embed_ip

        if pred_od_logits is None:
            return depth_logits, depth_embed, weighted_depth

        return depth_logits, depth_embed, weighted_depth, pred_od_logits


    def interpolate_depth_embed(self, depth):
        depth = depth.clamp(min=0, max=self.depth_max)
        pos = self.interpolate_1d(depth, self.depth_pos_embed)
        pos = pos.permute(0, 3, 1, 2)
        return pos

    def interpolate_1d(self, coord, embed):
        floor_coord = coord.floor()
        delta = (coord - floor_coord).unsqueeze(-1)
        floor_coord = floor_coord.long()
        ceil_coord = (floor_coord + 1).clamp(max=embed.num_embeddings - 1)
        return embed(floor_coord) * (1 - delta) + embed(ceil_coord) * delta

    ###########################################
    # od loss

    @staticmethod
    def compute_od_loss(
        pred_od_logits,
        od_prior,
        ignore_unknown=True,
        class_weights=(1.0, 4.0, 0.25),
    ):
        """
        Args:
            pred_od_logits: [B, 3, D, H, W]
            od_prior:       [B, D, H, W]，标签值为 0/1/2
            ignore_unknown: 是否忽略 unknown 类
            class_weights:  free/occupied/unknown 三类权重
        """
        if pred_od_logits is None:
            return torch.tensor(0.0, device=od_prior.device)

        if od_prior is None:
            return pred_od_logits.new_tensor(0.0)

        if od_prior.dim() == 5 and od_prior.shape[1] == 1:
            od_prior = od_prior[:, 0]

        if od_prior.dim() != 4:
            raise ValueError(
                f"od_prior must be [B,D,H,W] or [B,1,D,H,W], got {tuple(od_prior.shape)}"
            )

        target = od_prior.to(
            device=pred_od_logits.device,
            dtype=torch.long
        )

        _, _, d, h, w = pred_od_logits.shape

        if tuple(target.shape[-3:]) != (d, h, w):
            target = F.interpolate(
                target.unsqueeze(1).float(),
                size=(d, h, w),
                mode="nearest"
            ).squeeze(1).long()

        if ignore_unknown:
            valid_mask = target != 2
            if valid_mask.sum() == 0:
                return pred_od_logits.sum() * 0.0
            ignore_index = 2
        else:
            ignore_index = -100

        weight = torch.as_tensor(
            class_weights,
            dtype=pred_od_logits.dtype,
            device=pred_od_logits.device
        )

        loss = F.cross_entropy(
            pred_od_logits,
            target,
            weight=weight,
            ignore_index=ignore_index
        )

        return loss
    ######################################