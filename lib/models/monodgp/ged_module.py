"""
CRGD: Confidence-aware Relational Geometry Distillation Module

将原 GED 模块升级为置信度感知关系蒸馏（CRGD），在保留原有特征蒸馏的基础上，
新增三项蒸馏机制：

1. 特征蒸馏（保留）:      L2 距离约束教师/学生投影特征，由置信度门控加权
2. 关系蒸馏（新增）:      对齐 token 相似度矩阵，迁移目标间空间关系
3. 查询蒸馏（新增）:      对齐 3D 对象查询及预测属性（类别、中心点、尺寸、朝向）
4. 置信度门控（新增）:    根据 LiDAR 密度、占用置信度、教师置信度调节蒸馏强度

Teacher (训练时):  LiDAR 深度图 → LiDARGeometryEncoder → ProjectionHead → 教师特征 → 教师查询
Student:           视觉特征 + OD 深度特征 → DepthEncoder → ProjectionHead → 学生特征 → 学生查询

推理阶段仅保留学生分支，不增加部署成本。

蒸馏损失组成:
    L_CRGD = w_feat * L_feat + w_rel * L_rel + w_query * L_query
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 基础组件
# ==============================================================================

class MLP(nn.Module):
    """Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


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
    投影头 — 将教师/学生特征映射到统一的蒸馏空间，消除模态差异带来的表示偏移。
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


# ==============================================================================
# CRGD 新增组件
# ==============================================================================

class TeacherQueryGenerator(nn.Module):
    """
    教师查询生成器

    通过一组可学习查询嵌入与教师几何特征进行交叉注意力，
    生成教师视角的 3D 对象查询，用于查询级蒸馏。
    结构: Query Embedding → Cross-Attention(Q, K=V=teacher_feat) → FFN → Teacher Queries
    """

    def __init__(self, d_model=256, num_queries=50, nhead=8, dropout=0.1):
        super().__init__()
        self.num_queries = num_queries
        self.query_embed = nn.Embedding(num_queries, d_model)

        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.query_embed.weight)

    def forward(self, teacher_feat):
        """
        Args:
            teacher_feat: [B, N, C] 教师投影特征（作为 key 和 value）

        Returns:
            teacher_queries: [B, num_queries, C] 教师 3D 对象查询
        """
        B = teacher_feat.shape[0]

        # 可学习查询嵌入
        query = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)

        # 交叉注意力
        attn_out, _ = self.cross_attn(
            query=query,
            key=teacher_feat,
            value=teacher_feat,
        )
        query = self.norm1(query + self.dropout(attn_out))

        # 前馈网络
        ffn_out = self.ffn(query)
        query = self.norm2(query + self.dropout(ffn_out))

        return query


class TeacherPredictionHeads(nn.Module):
    """
    教师预测头集合（仅用于蒸馏，不用于最终检测）

    包含: 类别头、中心点头、尺寸头、角度头
    """

    def __init__(self, d_model=256, num_classes=3):
        super().__init__()
        self.class_head = nn.Linear(d_model, num_classes)
        self.center_head = MLP(d_model, d_model, 2, 3)
        self.size_head = MLP(d_model, d_model, 3, 2)
        self.angle_head = MLP(d_model, d_model, 24, 2)

        # 初始化
        nn.init.constant_(self.class_head.bias.data, 0)
        nn.init.xavier_uniform_(self.class_head.weight.data)

    def forward(self, teacher_queries):
        """
        Args:
            teacher_queries: [B, N_q, C]

        Returns:
            preds: dict with 'pred_logits', 'pred_center', 'pred_size', 'pred_angle'
        """
        return {
            'pred_logits': self.class_head(teacher_queries),
            'pred_center': self.center_head(teacher_queries),
            'pred_size': self.size_head(teacher_queries),
            'pred_angle': self.angle_head(teacher_queries),
        }


# ==============================================================================
# CRGD 主模块
# ==============================================================================

class CRGDModule(nn.Module):
    """
    CRGD: Confidence-aware Relational Geometry Distillation

    在 GED 特征蒸馏的基础上新增:
      - 关系蒸馏: 对齐教师和学生 token 间余弦相似度矩阵，迁移目标间空间关系
      - 查询蒸馏: 对齐教师和学生 3D 对象查询及预测（类别、中心点、尺寸、朝向）
      - 置信度门控: 仅在高置信度区域（LiDAR 密集、占用置信度高、教师置信度高）施加蒸馏

    总损失:
        L_CRGD = w_feat * L_feat + w_rel * L_rel + w_query * (L_qf + w_cls*L_cls
                  + w_center*L_center + w_size*L_size + w_angle*L_angle)
    """

    def __init__(
        self,
        d_model=256,
        num_queries=50,
        num_classes=3,
        # 主损失权重
        feat_weight=1.0,
        rel_weight=0.5,
        query_weight=1.0,
        # 查询蒸馏子损失权重
        query_cls_weight=0.5,
        query_center_weight=1.0,
        query_size_weight=0.5,
        query_angle_weight=0.5,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_queries

        # 损失权重
        self.feat_weight = feat_weight
        self.rel_weight = rel_weight
        self.query_weight = query_weight
        self.query_cls_weight = query_cls_weight
        self.query_center_weight = query_center_weight
        self.query_size_weight = query_size_weight
        self.query_angle_weight = query_angle_weight

        # ---- 特征编码器 ----
        self.teacher_encoder = LiDARGeometryEncoder(d_model)
        self.student_encoder = DepthEncoder(d_model)

        # ---- 投影头 ----
        self.teacher_proj = ProjectionHead(d_model)
        self.student_proj = ProjectionHead(d_model)

        # ---- 教师查询生成器 ----
        self.teacher_query_gen = TeacherQueryGenerator(
            d_model=d_model,
            num_queries=num_queries,
        )

        # ---- 教师预测头 ----
        self.teacher_pred_heads = TeacherPredictionHeads(
            d_model=d_model,
            num_classes=num_classes,
        )

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    @staticmethod
    def compute_similarity(feat):
        """
        计算 token 间余弦相似度矩阵。

        R_ij = f_i^T f_j / (||f_i|| * ||f_j||)

        Args:
            feat: [B, N, C]

        Returns:
            sim_matrix: [B, N, N]
        """
        feat_norm = F.normalize(feat, p=2, dim=-1)
        sim_matrix = torch.bmm(feat_norm, feat_norm.transpose(1, 2))
        return sim_matrix

    @staticmethod
    def compute_lidar_density(lidar_depth, target_h, target_w):
        """
        从稀疏 LiDAR 深度图计算各空间位置的 LiDAR 点密度。

        Args:
            lidar_depth: [B, 1, H_img, W_img]
            target_h, target_w: 目标特征图空间尺寸

        Returns:
            density: [B, target_h, target_w] 归一化密度，范围 [0.1, 1.0]
        """
        has_point = (lidar_depth > 0).float()
        density = F.interpolate(
            has_point,
            size=(target_h, target_w),
            mode='bilinear',
            align_corners=False,
        )
        # 局部平滑
        density = F.avg_pool2d(density, kernel_size=3, stride=1, padding=1)
        # 归一化到 [0.1, 1.0]，避免零权重
        density = torch.clamp(density / 10.0, 0.1, 1.0)
        return density.squeeze(1)

    @staticmethod
    def compute_occupancy_confidence(pred_od_logits, target_h, target_w):
        """
        从 OD 模块输出计算各空间位置的占用置信度。

        Args:
            pred_od_logits: [B, 3, D, H_od, W_od]
            target_h, target_w: 目标特征图空间尺寸

        Returns:
            occ_conf: [B, target_h, target_w]，每个空间位置的最大占用概率
        """
        od_probs = F.softmax(pred_od_logits, dim=1)       # [B, 3, D, H_od, W_od]
        occ_prob = od_probs[:, 1]                          # occupied [B, D, H_od, W_od]
        occ_conf = occ_prob.max(dim=1)[0]                  # max over depth → [B, H_od, W_od]
        occ_conf = F.interpolate(
            occ_conf.unsqueeze(1),
            size=(target_h, target_w),
            mode='bilinear',
            align_corners=False,
        ).squeeze(1)                                        # [B, target_h, target_w]
        return occ_conf

    @staticmethod
    def compute_confidence_weights(lidar_density, teacher_conf, occ_conf):
        """
        综合置信度权重 = LiDAR 密度 × 占用置信度 × 教师置信度

        Args:
            lidar_density: [B, H, W]  LiDAR 点密度（已归一化）
            teacher_conf:  [B, N_q]   教师检测置信度
            occ_conf:      [B, H, W]  占用置信度

        Returns:
            spatial_conf:  [B, N]     空间 token 置信度
            query_conf:    [B, N_q]   查询级置信度
        """
        # 空间置信度: LiDAR 密度 × 占用置信度（两者都是 [B, H, W]）
        spatial_conf = lidar_density * occ_conf          # [B, H, W]
        B, H, W = spatial_conf.shape
        spatial_conf = spatial_conf.view(B, H * W)      # [B, N]，用于特征蒸馏加权

        # 查询置信度: 教师 softmax 置信度
        query_conf = teacher_conf                        # [B, N_q]

        return spatial_conf, query_conf

    # ------------------------------------------------------------------
    # 前向传播
    # ------------------------------------------------------------------

    def forward(
        self,
        lidar_depth,
        visual_feat,
        od_depth_feat,
        student_queries,
        student_pred,
        pred_od_logits=None,
    ):
        """
        Args:
            lidar_depth:      [B, 1, H_img, W_img]   稀疏 LiDAR 深度图（教师输入）
            visual_feat:      [B, d_model, H, W]      视觉编码特征（学生输入）
            od_depth_feat:    [B, d_model, H_d, W_d]  OD 结构化深度特征（学生输入）
            student_queries:  [B, N_q, d_model]       学生 3D 对象查询（det3d_transformer 输出）
            student_pred:     dict，包含:
                'pred_logits'   [B, N_q, num_classes]  学生类别预测
                'pred_boxes'    [B, N_q, 6]            学生 2D 框预测 (cx,cy,l,r,t,b)
                'pred_3d_dim'   [B, N_q, 3]            学生 3D 尺寸预测 (h,w,l)
                'pred_angle'    [B, N_q, 24]           学生朝向预测 (12 bin cls + 12 bin res)
            pred_od_logits:   [B, 3, D, H_od, W_od]   OD 模块输出（可选）

        Returns:
            loss_dict: {
                'feat':        float,  特征蒸馏损失
                'rel':         float,  关系蒸馏损失
                'query_feat':  float,  查询特征蒸馏损失
                'query_cls':   float,  查询类别蒸馏损失
                'query_center': float, 查询中心点蒸馏损失
                'query_size':  float,  查询尺寸蒸馏损失
                'query_angle': float,  查询角度蒸馏损失
            }
            各项可在 monodgp.py 中求和得到总 CRGD 损失。
        """
        device = lidar_depth.device
        zero = torch.tensor(0.0, device=device)

        # 推理阶段不计算蒸馏损失
        if not self.training:
            return {
                'feat': zero,
                'rel': zero,
                'query_feat': zero,
                'query_cls': zero,
                'query_center': zero,
                'query_size': zero,
                'query_angle': zero,
            }

        # ================================================================
        # 1. 特征编码 — 教师与学生分支
        # ================================================================
        teacher_feat_raw = self.teacher_encoder(lidar_depth)                 # [B, C, H/8, W/8]
        student_feat_raw = self.student_encoder(visual_feat, od_depth_feat)  # [B, C, H, W]

        # 对齐学生特征尺寸到教师特征尺寸
        if student_feat_raw.shape[-2:] != teacher_feat_raw.shape[-2:]:
            student_feat_raw = F.interpolate(
                student_feat_raw,
                size=teacher_feat_raw.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )

        B, C, H, W = teacher_feat_raw.shape
        N = H * W

        # 展平为 token 序列: [B, N, C]
        teacher_tokens = teacher_feat_raw.flatten(2).transpose(1, 2)
        student_tokens = student_feat_raw.flatten(2).transpose(1, 2)

        # 投影到统一蒸馏空间
        teacher_aligned = self.teacher_proj(teacher_tokens)   # [B, N, C]
        student_aligned = self.student_proj(student_tokens)   # [B, N, C]

        # ================================================================
        # 2. 置信度权重计算
        # ================================================================

        # LiDAR 点密度（基于 LiDAR 深度图的非零点统计）
        lidar_density = self.compute_lidar_density(lidar_depth, H, W)  # [B, H, W]

        # 占用置信度（来自 OD 模块）
        if pred_od_logits is not None:
            occ_conf = self.compute_occupancy_confidence(pred_od_logits, H, W)
        else:
            occ_conf = torch.ones(B, H, W, device=device)

        # 生成教师查询并获取预测置信度
        teacher_queries = self.teacher_query_gen(teacher_aligned)        # [B, N_q, C]
        teacher_preds = self.teacher_pred_heads(teacher_queries)
        teacher_conf = F.softmax(teacher_preds['pred_logits'], dim=-1).max(dim=-1)[0]  # [B, N_q]

        # 综合置信度权重
        spatial_conf, query_conf = self.compute_confidence_weights(
            lidar_density, teacher_conf, occ_conf
        )
        # spatial_conf: [B, N] — 空间 token 级的蒸馏权重
        # query_conf:   [B, N_q] — 查询级的蒸馏权重

        # ================================================================
        # 3. 特征蒸馏 L_feat（置信度门控 MSE）
        #    L_feat = Σ_i q_i * ||S_i - T_i||² / Σ_i q_i
        # ================================================================
        feat_diff = (student_aligned - teacher_aligned).pow(2).mean(dim=-1)  # [B, N]
        feat_loss = (feat_diff * spatial_conf).sum() / (spatial_conf.sum() + 1e-8)

        # ================================================================
        # 4. 关系蒸馏 L_rel
        #    L_rel = ||R_S - R_T||_1
        #    R_ij = cosine_similarity(token_i, token_j)
        # ================================================================
        student_sim = self.compute_similarity(student_aligned)  # [B, N, N]
        teacher_sim = self.compute_similarity(teacher_aligned)  # [B, N, N]
        relation_loss = F.l1_loss(student_sim, teacher_sim)

        # ================================================================
        # 5. 查询蒸馏 L_query
        # ================================================================

        # 5a. 查询特征蒸馏
        query_feat_loss = F.mse_loss(student_queries, teacher_queries)

        # 5b. 类别蒸馏（KL 散度: KL(student || teacher)）
        student_class_log_prob = F.log_softmax(student_pred['pred_logits'], dim=-1)
        teacher_class_prob = F.softmax(teacher_preds['pred_logits'], dim=-1)
        cls_loss = F.kl_div(
            student_class_log_prob,
            teacher_class_prob,
            reduction='batchmean',
        )

        # 5c. 中心点蒸馏（3D 中心投影到 2D 图像平面）
        student_center = student_pred['pred_boxes'][:, :, :2]             # [B, N_q, 2]
        teacher_center = teacher_preds['pred_center']                     # [B, N_q, 2]
        center_loss = F.l1_loss(student_center, teacher_center)

        # 5d. 尺寸蒸馏
        student_size = student_pred['pred_3d_dim']                        # [B, N_q, 3]
        teacher_size = teacher_preds['pred_size']                         # [B, N_q, 3]
        size_loss = F.l1_loss(student_size, teacher_size)

        # 5e. 角度蒸馏（包含 bin 分类 + 残差回归）
        student_angle = student_pred['pred_angle']                        # [B, N_q, 24]
        teacher_angle = teacher_preds['pred_angle']                       # [B, N_q, 24]
        angle_loss = F.l1_loss(student_angle, teacher_angle)

        # ================================================================
        # 6. 汇总返回（各分量乘以对应权重）
        # ================================================================
        return {
            'feat':         feat_loss * self.feat_weight,
            'rel':          relation_loss * self.rel_weight,
            'query_feat':   query_feat_loss * self.query_weight,
            'query_cls':    cls_loss * self.query_weight * self.query_cls_weight,
            'query_center': center_loss * self.query_weight * self.query_center_weight,
            'query_size':   size_loss * self.query_weight * self.query_size_weight,
            'query_angle':  angle_loss * self.query_weight * self.query_angle_weight,
        }


# ==============================================================================
# 向后兼容别名
# ==============================================================================

# 保留 GEDModule 作为 CRGDModule 的别名，确保现有引用不中断
GEDModule = CRGDModule
