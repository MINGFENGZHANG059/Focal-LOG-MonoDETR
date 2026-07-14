import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .transformer import TransformerEncoder, TransformerEncoderLayer
from .attention import AttentionFusion,EnhancedDepthHead
from scipy.ndimage import gaussian_filter


#################
# ASOD: Adaptive Soft Occupancy Depth
#################

class AdaptiveDepthBins(nn.Module):
    """
    Learnable adaptive depth bins with Softplus-constrained intervals.

    相比固定间隔，近距离学习较小间隔、远距离学习较大间隔，
    更符合单目深度误差随距离增大的规律。

    输出: bin_centers [num_bins + 1]，最后一个是 depth_max
    """

    def __init__(self, num_bins=80, min_depth=1e-3, max_depth=60.0):
        super().__init__()
        self.num_bins = num_bins
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)

        # 用 LID 二次分布初始化
        init_bins = self._lid_bins(num_bins, min_depth, max_depth)
        init_intervals = torch.diff(init_bins)  # [num_bins]

        # 学习间隔增量 (delta)，初始化为 0 → 初始间隔 = LID 间隔
        # 用 softplus 确保间隔为正
        self.delta = nn.Parameter(torch.zeros(num_bins))
        # 初始时 softplus(0) ≈ 0.693，需要补偿回到 LID 间隔
        # 先存下初始间隔，forward 时用 delta 调整
        init_softplus_inv = self._inverse_softplus(init_intervals)
        self.delta = nn.Parameter(init_softplus_inv)

    @staticmethod
    def _lid_bins(num_bins, depth_min, depth_max):
        """生成 LID 二次深度 bin 中心 (旧方案的初始化)"""
        bin_size = 2.0 * (depth_max - depth_min) / (num_bins * (1 + num_bins))
        bin_indice = torch.linspace(0, num_bins - 1, num_bins)
        bin_value = (bin_indice + 0.5).pow(2) * bin_size / 2.0 - bin_size / 8.0 + depth_min
        bin_value = torch.cat([bin_value, torch.tensor([depth_max])], dim=0)
        return bin_value

    @staticmethod
    def _inverse_softplus(y, eps=1e-6):
        """Compute x such that softplus(x) ≈ y."""
        y = torch.clamp(y, min=1e-6)
        # softplus(x) = log(1 + exp(x)), inverse: x = log(exp(y) - 1) for large y
        # For small y, use Newton or just approximate
        return torch.where(
            y > 20.0,
            y,
            torch.log(torch.expm1(y) + eps)
        )

    def forward(self):
        """返回: bin_centers [num_bins + 1]"""
        intervals = F.softplus(self.delta)  # 确保正间隔
        # 累积求和得到 bin 中心 (不包括最后一个边界)
        centers = self.min_depth + torch.cumsum(intervals, dim=0)
        # 限制最大深度，并确保最后一个是 max_depth
        # 最后一个 center 是 depth_max (边界)
        return centers


class ASODModule(nn.Module):
    """
    ASOD: Adaptive Soft Occupancy Depth Module

    相比旧 OD 模块的改进：
        1. 前景/背景分离建模 — P_occ = σ(fg) + σ(bg)
        2. 软占用标签 — 高斯分布替代硬三态标签
        3. 深度不确定性分支 — 预测方差用于加权损失

    Architecture:
        occ_encoder → fg_occ_head  → fg_occ_logits  [B, D, H, W]
                    → bg_occ_head  → bg_occ_logits  [B, D, H, W]
                    → depth_var_head → depth_var    [B, D, H, W] (log variance)

        P_occ = σ(fg_occ_logits) + σ(bg_occ_logits)  (clamped to [0, 1])
        refined_depth = depth_logits + refine_weight * log(P_occ + ε)
    """

    def __init__(self, channels, depth_channels, refine_weight=0.3):
        super().__init__()
        self.depth_channels = int(depth_channels)
        self.refine_weight = float(refine_weight)

        # 共享编码器
        self.occ_encoder = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, channels),
            nn.ReLU(inplace=True),
        )

        # 前景占用预测头
        self.fg_occ_head = nn.Conv2d(channels, depth_channels, kernel_size=1)

        # 背景占用预测头
        self.bg_occ_head = nn.Conv2d(channels, depth_channels, kernel_size=1)

        # 深度不确定性预测头 (log variance per bin)
        self.depth_var_head = nn.Conv2d(channels, depth_channels, kernel_size=1)

    def forward(self, src, depth_logits):
        """
        Args:
            src:          [B, C, H, W]
            depth_logits: [B, D, H, W]

        Returns:
            refined_depth_logits: [B, D, H, W]
            fg_occ_logits:        [B, D, H, W]
            bg_occ_logits:        [B, D, H, W]
            depth_var:            [B, D, H, W]
        """
        b, _, h, w = src.shape
        d = depth_logits.shape[1]

        feat = self.occ_encoder(src)

        fg_occ_logits = self.fg_occ_head(feat)       # [B, D, H, W]
        bg_occ_logits = self.bg_occ_head(feat)       # [B, D, H, W]
        depth_var = self.depth_var_head(feat)        # [B, D, H, W]

        if self.depth_channels != d:
            fg_occ_logits = F.interpolate(
                fg_occ_logits, size=(d, h, w),
                mode="trilinear", align_corners=False
            ).squeeze(1)
            bg_occ_logits = F.interpolate(
                bg_occ_logits, size=(d, h, w),
                mode="trilinear", align_corners=False
            ).squeeze(1)
            depth_var = F.interpolate(
                depth_var, size=(d, h, w),
                mode="trilinear", align_corners=False
            ).squeeze(1)

        # P_occ = σ(fg) + σ(bg)，clamp 到 [0, 1]
        fg_occ_prob = torch.sigmoid(fg_occ_logits)
        bg_occ_prob = torch.sigmoid(bg_occ_logits)
        occ_prob = torch.clamp(fg_occ_prob + bg_occ_prob, min=1e-6, max=1.0)

        # 占用概率作为深度先验
        occ_log_prob = torch.log(occ_prob)
        refined_depth_logits = depth_logits + self.refine_weight * occ_log_prob

        return refined_depth_logits, fg_occ_logits, bg_occ_logits, depth_var

    @staticmethod
    def compute_asod_loss(
        fg_occ_logits,
        bg_occ_logits,
        depth_var,
        occ_soft_target,
        fg_mask,
        valid_mask,
        ignore_free_suppression=True,
    ):
        """
        ASOD 损失计算。

        Args:
            fg_occ_logits:   [B, D, H, W] 前景占用 logits
            bg_occ_logits:   [B, D, H, W] 背景占用 logits
            depth_var:       [B, D, H, W] 深度方差 (log variance)
            occ_soft_target: [B, D, H, W] 软占用标签 (高斯平滑后的 LiDAR 深度)
            fg_mask:         [B, D, H, W] 前景区域掩码 (物体 2D box 内部)
            valid_mask:      [B, D, H, W] 有效像素掩码 (有 LiDAR 投影的像素)
            ignore_free_suppression: 是否在自由空间区域降低权重

        Returns:
            loss_dict: {
                'loss_fg_occ': ...,
                'loss_bg_occ': ...,
                'loss_occ_unc': ...,
            }
        """
        if fg_occ_logits is None:
            return {}

        device = fg_occ_logits.device
        target = occ_soft_target.to(device=device, dtype=fg_occ_logits.dtype)
        fg_mask = fg_mask.to(device=device, dtype=fg_occ_logits.dtype)
        valid_mask = valid_mask.to(device=device, dtype=fg_occ_logits.dtype)

        # ========== 前景占用损失 (仅在 object 区域内) ==========
        fg_occ_prob = torch.sigmoid(fg_occ_logits)

        # 在 FG 区域用 L2 监督软占用标签
        fg_diff = (fg_occ_prob - target) ** 2
        fg_weight = fg_mask * valid_mask
        fg_num = fg_weight.sum().clamp(min=1)
        loss_fg_occ = (fg_diff * fg_weight).sum() / fg_num

        # ========== 背景占用损失 (在非 FG 区域，但有 LiDAR 观测) ==========
        bg_occ_prob = torch.sigmoid(bg_occ_logits)

        # BG 区域: 非物体区域但有 LiDAR 命中
        bg_weight = (1.0 - fg_mask) * valid_mask
        bg_diff = (bg_occ_prob - target) ** 2
        bg_num = bg_weight.sum().clamp(min=1)
        loss_bg_occ = (bg_diff * bg_weight).sum() / bg_num

        # ========== 深度不确定性加权损失 ==========
        # Laplacian uncertainty: L = |pred - target| / σ + log(σ)
        sigma = torch.exp(depth_var) + 1e-6

        # 总占用概率
        total_occ_prob = torch.clamp(fg_occ_prob + bg_occ_prob, min=1e-6, max=1.0)
        total_diff = torch.abs(total_occ_prob - target)

        unc_loss = (total_diff / sigma + torch.log(sigma)) * valid_mask
        unc_num = valid_mask.sum().clamp(min=1)
        loss_occ_unc = unc_loss.sum() / unc_num

        return {
            'loss_fg_occ': loss_fg_occ,
            'loss_bg_occ': loss_bg_occ,
            'loss_occ_unc': loss_occ_unc,
        }
#################

class ODModule_Compat(nn.Module):
    """
    旧 OD 模块 (兼容模式) — 三态硬标签。
    保留用于对比实验和消融研究。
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

        self.occ_classifier = nn.Conv2d(
            channels,
            self.depth_channels * 3,
            kernel_size=1
        )

    def forward(self, src, depth_logits):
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

        occ_log_prob = F.log_softmax(od_logits, dim=1)[:, 1]
        refined_depth_logits = depth_logits + self.refine_weight * occ_log_prob

        return refined_depth_logits, od_logits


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
        self.depth_num_bins = depth_num_bins

        # ================= 自适应深度 bin =================
        self.use_asod = bool(model_cfg.get("use_asod", True))
        if self.use_asod:
            self.depth_bins = AdaptiveDepthBins(
                num_bins=depth_num_bins,
                min_depth=depth_min,
                max_depth=depth_max,
            )
        else:
            # 保持旧 LID bins
            bin_size = 2 * (depth_max - depth_min) / (depth_num_bins * (1 + depth_num_bins))
            bin_indice = torch.linspace(0, depth_num_bins - 1, depth_num_bins)
            bin_value = (bin_indice + 0.5).pow(2) * bin_size / 2 - bin_size / 8 + depth_min
            bin_value = torch.cat([bin_value, torch.tensor([depth_max])], dim=0)
            self.register_buffer('_depth_bin_values_buf', bin_value)

        # Create modules
        d_model = model_cfg["hidden_dim"]
        #################################
        self.depth_fusion = AttentionFusion(d_model)
        self.residual_fusion = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(32, d_model),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model, d_model, kernel_size=1),
            nn.GroupNorm(32, d_model)
        )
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
        # ================= ASOD / OD module =================
        if self.use_asod:
            self.asod_module = ASODModule(
                channels=d_model,
                depth_channels=depth_num_bins + 1,
                refine_weight=float(model_cfg.get("od_refine_weight", 0.3)),
            )
            self.od_module = None
        else:
            # 旧 OD 模块 (兼容模式)
            self.od_module = ODModule_Compat(
                channels=d_model,
                depth_channels=depth_num_bins + 1,
                refine_weight=float(model_cfg.get("od_refine_weight", 0.3)),
            )
            self.asod_module = None
        # =============================================
        ####################################################
        self.depth_classifier = nn.Conv2d(d_model, depth_num_bins + 1, kernel_size=(1, 1))

        depth_encoder_layer = TransformerEncoderLayer(
            d_model, nhead=8, dim_feedforward=256, dropout=0.1)
        self.depth_encoder = TransformerEncoder(depth_encoder_layer, 1)

        self.depth_pos_embed = nn.Embedding(int(self.depth_max) + 1, d_model)

    @property
    def depth_bin_values(self):
        """获取深度 bin 值。ASOD 模式下返回自适应 bins。"""
        if self.use_asod:
            return self.depth_bins()
        else:
            return self._depth_bin_values_buf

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

        # ================= OD / ASOD refinement =================
        pred_od_logits = None
        fg_occ_logits, bg_occ_logits, depth_var = None, None, None

        if self.od_module is not None:
            # 旧 OD 模块
            depth_logits, pred_od_logits = self.od_module(src, depth_logits_raw)
        elif self.asod_module is not None:
            # ASOD 模块
            depth_logits, fg_occ_logits, bg_occ_logits, depth_var = \
                self.asod_module(src, depth_logits_raw)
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

        # ================= Return based on mode =================
        if self.use_asod and self.asod_module is not None:
            return depth_logits, depth_embed, weighted_depth, \
                   fg_occ_logits, bg_occ_logits, depth_var

        if pred_od_logits is not None:
            return depth_logits, depth_embed, weighted_depth, pred_od_logits

        return depth_logits, depth_embed, weighted_depth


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