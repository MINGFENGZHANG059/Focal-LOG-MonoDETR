from typing import Optional, List
import math
import copy

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.nn.init import xavier_uniform_, constant_, uniform_, normal_

from utils.misc import inverse_sigmoid
from .ops.modules import MSDeformAttn, MSDeformAttn_cross, MultiheadAttention

###########################
class FocalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads=8, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        # 使用深度可分离卷积减少参数
        #self.local_conv = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.local_conv = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(min(32, d_model // 4), d_model),
            nn.GELU()
        )
        self.global_pool = nn.AdaptiveAvgPool2d(7)  # 固定全局池化大小

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def infer_spatial_dims(self, seq_len):
        """从序列长度推导空间尺寸"""
        sqrt_n = int(seq_len ** 0.5)
        if sqrt_n * sqrt_n == seq_len:
            return sqrt_n, sqrt_n
        else:
            # 尝试常见的长宽比
            for h in range(1, int(seq_len ** 0.5) + 1):
                if seq_len % h == 0:
                    w = seq_len // h
                    if abs(h - w) <= min(h, w):  # 选择长宽比较接近的
                        return h, w
            # 如果找不到合适的，使用近似值
            h = int(seq_len ** 0.5)
            w = seq_len // h
            return h, w

    def forward(self, q, k, v, attn_mask=None, key_padding_mask=None):
        """
        兼容 MultiheadAttention 的接口
        Args:
            q: query tensor [seq_len, batch_size, embed_dim] 或 [batch_size, seq_len, embed_dim]
            k: key tensor [seq_len, batch_size, embed_dim] 或 [batch_size, seq_len, embed_dim]
            v: value tensor [seq_len, batch_size, embed_dim] 或 [batch_size, seq_len, embed_dim]
        """
        # 处理不同的输入格式
        if q.dim() == 3 and q.shape[0] != q.shape[1]:
            # 假设是 [seq_len, batch_size, embed_dim] 格式
            q = q.transpose(0, 1)  # 转为 [batch_size, seq_len, embed_dim]
            k = k.transpose(0, 1)
            v = v.transpose(0, 1)
            transpose_output = True
        else:
            transpose_output = False

        B, N, C = q.shape

        # 推导空间尺寸
        H, W = self.infer_spatial_dims(N)


        # 如果推导出的尺寸不匹配，回退到标准attention
        if H * W != N:
            # 使用标准的scaled dot-product attention
            qkv = self.qkv(v).chunk(3, dim=-1)  # 使用v作为输入，因为这通常是实际的特征
            q_proj, k_proj, v_proj = map(lambda t: t.view(B, N, self.n_heads, self.head_dim).transpose(1, 2), qkv)

            scores = torch.matmul(q_proj, k_proj.transpose(-2, -1)) * self.scale
            if attn_mask is not None:
                scores += attn_mask
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)

            out = torch.matmul(attn_weights, v_proj)
            out = out.transpose(1, 2).contiguous().view(B, N, C)
            out = self.proj(out)
        else:
            # 使用空间版本的focal attention
            # 重塑为空间特征图
            x_spatial = v.view(B, H, W, C).permute(0, 3, 1, 2)  # [B, C, H, W]

            # 局部特征提取
            local_feat = self.local_conv(x_spatial)

            # 全局特征提取
            global_feat = self.global_pool(x_spatial)
            global_feat = F.interpolate(global_feat, size=(H, W), mode='bilinear', align_corners=False)

            # 特征融合
            fused_feat = local_feat + global_feat
            fused_feat = fused_feat.permute(0, 2, 3, 1).view(B, N, C)  # 转回序列格式

            # 简化的attention
            qkv = self.qkv(fused_feat).chunk(3, dim=-1)
            q_proj, k_proj, v_proj = map(lambda t: t.view(B, N, self.n_heads, self.head_dim).transpose(1, 2), qkv)

            # 使用分块attention减少显存
            chunk_size = 64
            attn_output = []

            for i in range(0, N, chunk_size):
                end_i = min(i + chunk_size, N)
                q_chunk = q_proj[:, :, i:end_i]

                scores = torch.matmul(q_chunk, k_proj.transpose(-2, -1)) * self.scale
                attn_weights = F.softmax(scores, dim=-1)
                attn_weights = self.dropout(attn_weights)

                out_chunk = torch.matmul(attn_weights, v_proj)
                attn_output.append(out_chunk)

            out = torch.cat(attn_output, dim=2)
            out = out.transpose(1, 2).contiguous().view(B, N, C)
            out = self.proj(out)

        if transpose_output:
            out = out.transpose(0, 1)

        return out, None  # 第二个返回值是attention weights，这里返回None保持兼容性


class ImprovedFocalSelfAttention(nn.Module):
    """改进的Focal Self-Attention机制，结合局部卷积和全局注意力"""

    def __init__(self, d_model, n_heads=8, dropout=0.1, window_size=7):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size

        # 多尺度局部特征提取
        self.local_conv_1 = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model // 4),
            nn.GroupNorm(32, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
            nn.GroupNorm(32, d_model)
        )

        self.local_conv_2 = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=5, padding=2, groups=d_model // 4),
            nn.GroupNorm(32, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
            nn.GroupNorm(32, d_model)
        )

        # 全局池化和特征增强
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_fc = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, d_model),
            nn.Sigmoid()
        )

        # 注意力计算
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # 位置编码
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), n_heads))

        # 特征融合权重
        self.fusion_weight = nn.Parameter(torch.ones(3) / 3)

    def forward(self, q, k, v, attn_mask=None, key_padding_mask=None):
        # 输入格式处理
        if q.dim() == 3 and q.shape[0] != q.shape[1]:
            q = q.transpose(0, 1)
            k = k.transpose(0, 1)
            v = v.transpose(0, 1)
            transpose_output = True
        else:
            transpose_output = False

        B, N, C = v.shape

        # 尝试推导空间尺寸
        H = W = int(N ** 0.5)
        if H * W != N:
            # 回退到标准attention
            return self._standard_attention(q, k, v, transpose_output)

        # 重塑为空间特征图
        x_spatial = v.view(B, H, W, C).permute(0, 3, 1, 2)  # [B, C, H, W]

        # 多尺度局部特征
        local_feat_1 = self.local_conv_1(x_spatial)#3x3 Conv 高分辨率注意力建模
        local_feat_2 = self.local_conv_2(x_spatial)#5x5 Conv 更大感受野

        # 全局特征
        global_weight = self.global_fc(self.global_pool(x_spatial).squeeze(-1).squeeze(-1))
        global_feat = x_spatial * global_weight.unsqueeze(-1).unsqueeze(-1)

        # 特征融合
        fusion_weights = F.softmax(self.fusion_weight, dim=0)
        fused_feat = (fusion_weights[0] * x_spatial +
                      fusion_weights[1] * local_feat_1 +
                      fusion_weights[2] * local_feat_2 +
                      global_feat)

        # 转回序列格式
        fused_feat = fused_feat.permute(0, 2, 3, 1).view(B, N, C)

        # Window-based attention
        if H >= self.window_size and W >= self.window_size:
            out = self._window_attention(fused_feat, H, W)
        else:
            out = self._global_attention(fused_feat)

        if transpose_output:
            out = out.transpose(0, 1)

        return out, None

    def _window_attention(self, x, H, W):#-->manba?
        """窗口注意力机制"""
        B, N, C = x.shape
        ws = self.window_size

        # 确保可以整除
        if H % ws != 0 or W % ws != 0:
            return self._global_attention(x)

        x = x.view(B, H, W, C)

        # 分割为窗口
        x_windows = x.view(B, H // ws, ws, W // ws, ws, C)
        x_windows = x_windows.permute(0, 1, 3, 2, 4, 5).contiguous()
        x_windows = x_windows.view(B * (H // ws) * (W // ws), ws * ws, C)

        # 在每个窗口内进行attention
        qkv = self.qkv(x_windows).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.view(-1, ws * ws, self.n_heads, self.head_dim).transpose(1, 2), qkv)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B * (H // ws) * (W // ws), ws * ws, C)
        out = self.proj(out)

        # 重新组合
        out = out.view(B, H // ws, W // ws, ws, ws, C)
        out = out.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, C)
        out = out.view(B, N, C)

        return out

    def _global_attention(self, x):
        """全局注意力"""
        B, N, C = x.shape
        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.view(B, N, self.n_heads, self.head_dim).transpose(1, 2), qkv)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, N, C)
        out = self.proj(out)
        return out

    def _standard_attention(self, q, k, v, transpose_output):
        """标准注意力回退"""
        B, N, C = v.shape
        qkv = self.qkv(v).chunk(3, dim=-1)
        q_proj, k_proj, v_proj = map(lambda t: t.view(B, N, self.n_heads, self.head_dim).transpose(1, 2), qkv)

        scores = torch.matmul(q_proj, k_proj.transpose(-2, -1)) * self.scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, v_proj)
        out = out.transpose(1, 2).contiguous().view(B, N, C)
        out = self.proj(out)

        if transpose_output:
            out = out.transpose(0, 1)
        return out, None


class MultiScaleFocalAttention(nn.Module):
    """多尺度Focal注意力，专门为编码器设计，处理多尺度特征"""

    def __init__(self, d_model, n_levels=4, n_heads=8, n_points=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points

        # 使用MSDeformAttn作为基础注意力
        self.deform_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)

        # Focal attention增强
        self.focal_attn = ImprovedFocalSelfAttention(d_model, n_heads, dropout)

        # 特征融合
        self.fusion_weight = nn.Parameter(torch.tensor(0.7))  # 可学习的融合权重
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, reference_points, value, spatial_shapes, level_start_index, padding_mask=None):
        """
        Args:
            query: [N, B, C]
            reference_points: reference points for deformable attention
            value: [N, B, C]
            spatial_shapes: spatial shapes of multi-scale features
            level_start_index: level start index
            padding_mask: padding mask
        """
        # 1. 使用可变形注意力处理多尺度特征
        deform_output = self.deform_attn(query, reference_points, value, spatial_shapes, level_start_index,
                                         padding_mask)

        # 2. 使用focal attention增强特征表示
        # 将query, key, value都设为相同（自注意力）
        focal_output, _ = self.focal_attn(query, query, query)

        # 3. 特征融合
        alpha = torch.sigmoid(self.fusion_weight)
        fused_output = alpha * deform_output + (1 - alpha) * focal_output

        # 4. 投影和dropout
        output = self.proj(fused_output)
        output = self.dropout(output)

        return output


#########################
class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

class Det2DTransformer(nn.Module):
    def __init__(
            self,
            d_model=256,
            nhead=8,
            num_encoder_layers=6,
            num_decoder_layers=6,
            dim_feedforward=1024,
            dropout=0.1,
            activation="relu",
            return_intermediate_dec=False,
            num_feature_levels=4,
            dec_n_points=4,
            enc_n_points=4,
            group_num=1):

        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.group_num = group_num

        encoder_layer = VisualEncoderLayer(
            d_model, dim_feedforward, dropout, activation, num_feature_levels, nhead, enc_n_points)
        self.encoder = VisualEncoder(encoder_layer, num_encoder_layers)

        decoder_layer = TransformerDecoderLayer(
            d_model, dim_feedforward, dropout, activation, num_feature_levels, nhead, dec_n_points, group_num=group_num)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, return_intermediate_dec)

        self.level_embed = nn.Parameter(torch.Tensor(num_feature_levels, d_model))
        self.reference_points = nn.Linear(d_model, 2)

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()
        xavier_uniform_(self.reference_points.weight.data, gain=1.0)
        constant_(self.reference_points.bias.data, 0.)
        normal_(self.level_embed)

    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def forward(self, srcs, masks, pos_embeds, query_embed=None):
        
        # prepare input for encoder
        src_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (src, mask, pos_embed) in enumerate(zip(srcs, masks, pos_embeds)):
            bs, c, h, w = src.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            src = src.flatten(2).transpose(1, 2)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)

            mask = mask.flatten(1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            src_flatten.append(src)
            mask_flatten.append(mask)

        src_flatten = torch.cat(src_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=srcs[0].device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1, )), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)

        # encoder
        memory = self.encoder(src_flatten, spatial_shapes, level_start_index, valid_ratios, lvl_pos_embed_flatten,mask_flatten)

        # prepare input for decoder
        bs, _, c = memory.shape
        query_embed, tgt = torch.split(query_embed, c, dim=1)
        query_embed = query_embed.unsqueeze(0).expand(bs, -1, -1)
        tgt = tgt.unsqueeze(0).expand(bs, -1, -1)
        reference_points = self.reference_points(query_embed).sigmoid()
        init_reference_out = reference_points

        # decoder
        hs, inter_references = self.decoder(
            tgt,               
            reference_points,
            memory,
            spatial_shapes,
            level_start_index,
            valid_ratios,
            query_embed,
            mask_flatten,
            bs=bs)

        inter_references_out = inter_references
        reference_points = inter_references[-1]

        intermediate_output = {
            'hs': hs,
            'init_reference_out': init_reference_out,
            'inter_references_out': inter_references_out,
            'reference_points': reference_points,
            'memory': memory,
            'spatial_shapes': spatial_shapes,
            'level_start_index': level_start_index,
            'valid_ratios': valid_ratios,
            'mask_flatten': mask_flatten
        }
        
        return intermediate_output
    
class VisualEncoderLayer(nn.Module):
    def __init__(self,
                 d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4):
        super().__init__()



        # self attention
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        ####################
        # 使用混合注意力机制：MultiScaleFocalAttention
        #self.self_attn = MultiScaleFocalAttention(d_model, n_levels, n_heads, n_points, dropout)
        ####################
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, src):
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

    def forward(self, src, pos, reference_points, spatial_shapes, level_start_index, padding_mask=None):

        # self attention
        src2 = self.self_attn(self.with_pos_embed(src, pos), reference_points, src, spatial_shapes, level_start_index, padding_mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        # ffn
        src = self.forward_ffn(src)

        return src


class VisualEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        reference_points_list = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            # 生成参考点网络
            ref_y, ref_x = torch.meshgrid(torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
                                          torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device))
            # 归一化到[0, 1]
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H_)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W_)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        #跨尺度拼接
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points

    def forward(self, src, spatial_shapes, level_start_index, valid_ratios, pos=None, padding_mask=None,src_features=None, pos_embeds=None, masks=None):
        output = src
        reference_points = self.get_reference_points(spatial_shapes, valid_ratios, device=src.device)
        for _, layer in enumerate(self.layers):
            output = layer(output, pos, reference_points, spatial_shapes, level_start_index, padding_mask)

        return output


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4, group_num=1):
        super().__init__()
        
        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        ##################
        #self.self_attn = FocalSelfAttention(d_model, n_heads, dropout)  # 使用新的FocalSelfAttention
        #self.self_attn = ImprovedFocalSelfAttention(d_model, n_heads, dropout)
        ##################
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # cross attention
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

        self.group_num = group_num
        
    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward(self,
                tgt,
                query_pos,
                reference_points,
                src,
                src_spatial_shapes,
                level_start_index,
                src_padding_mask, 
                bs):

        # self attention
        q = k = self.with_pos_embed(tgt, query_pos)
        
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = tgt.transpose(0, 1)
        num_queries = q.shape[0]
       
        if self.training:
            num_noise = num_queries-self.group_num * 50
            num_queries = self.group_num * 50
            q_noise = q[:num_noise].repeat(1,self.group_num, 1)
            k_noise = k[:num_noise].repeat(1,self.group_num, 1)
            v_noise = v[:num_noise].repeat(1,self.group_num, 1)
            q = q[num_noise:]
            k = k[num_noise:]
            v = v[num_noise:]
            q = torch.cat(q.split(num_queries // self.group_num, dim=0), dim=1)
            k = torch.cat(k.split(num_queries // self.group_num, dim=0), dim=1)
            v = torch.cat(v.split(num_queries // self.group_num, dim=0), dim=1)
            q = torch.cat([q_noise,q], dim=0)
            k = torch.cat([k_noise,k], dim=0)
            v = torch.cat([v_noise,v], dim=0)
        
        tgt2 = self.self_attn(q, k, v)[0]
        if self.training:
            tgt2 = torch.cat(tgt2.split(bs, dim=1), dim=0).transpose(0, 1)
        else:
            tgt2 = tgt2.transpose(0, 1)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
      
        tgt2 = self.cross_attn(self.with_pos_embed(tgt, query_pos),
                               reference_points,
                               src, src_spatial_shapes, level_start_index, src_padding_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        # ffn
        tgt = self.forward_ffn(tgt)

        return tgt


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate
        self.bbox_embed = None
        self.dim_embed = None
        self.class_embed = None

    def forward(self, tgt, reference_points, src, src_spatial_shapes, src_level_start_index, src_valid_ratios,
                query_pos=None, src_padding_mask=None, bs=None):
        output = tgt

        intermediate = []
        intermediate_reference_points = []
        bs = src.shape[0]

        for lid, layer in enumerate(self.layers):
            if reference_points.shape[-1] == 6:
                reference_points_input = reference_points[:, :, None] * torch.cat([src_valid_ratios, src_valid_ratios, src_valid_ratios], -1)[:, None]
            else:
                assert reference_points.shape[-1] == 2
                reference_points_input = reference_points[:, :, None] * src_valid_ratios[:, None]
                
            output = layer(output,
                           query_pos,
                           reference_points_input,
                           src,
                           src_spatial_shapes,
                           src_level_start_index,
                           src_padding_mask,
                           bs)

            if self.bbox_embed is not None:
                tmp = self.bbox_embed[lid](output)
                if reference_points.shape[-1] == 6:
                    new_reference_points = tmp + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                else:
                    assert reference_points.shape[-1] == 2
                    new_reference_points = tmp
                    new_reference_points[..., :2] = tmp[..., :2] + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()
            
            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(intermediate_reference_points)

        return output, reference_points


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")


def build_det2d_transformer(cfg):
    return Det2DTransformer(
        d_model=cfg['hidden_dim'],
        dropout=cfg['dropout'],
        activation="relu",
        nhead=cfg['nheads'],
        dim_feedforward=cfg['dim_feedforward'],
        num_encoder_layers=cfg['enc_layers'],
        num_decoder_layers=cfg['dec_layers'],
        return_intermediate_dec=cfg['return_intermediate_dec'],
        num_feature_levels=cfg['num_feature_levels'],
        dec_n_points=cfg['dec_n_points'],
        enc_n_points=cfg['enc_n_points'])
