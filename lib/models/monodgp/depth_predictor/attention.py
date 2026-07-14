import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
from torch import nn

class AttentionFusion(nn.Module):   #AMFF
    """注意力融合模块，用于融合不同尺度的特征"""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

        # 为每个尺度特征创建注意力权重
        self.attention_8 = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.GroupNorm(channels // 8, channels // 4),
            nn.ReLU(),
            nn.Conv2d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.attention_16 = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.GroupNorm(channels // 8, channels // 4),
            nn.ReLU(),
            nn.Conv2d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.attention_32 = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.GroupNorm(channels // 8, channels // 4),
            nn.ReLU(),
            nn.Conv2d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid()
        )

        # 添加一个最终的融合处理
        self.fusion = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, channels),
            nn.ReLU()
        )

    def forward(self, src_8, src_16, src_32):
        # 创建注意力权重
        att_8 = self.attention_8(src_8)
        att_16 = self.attention_16(src_16)
        att_32 = self.attention_32(src_32)

        # 使用注意力权重融合特征
        weighted_8 = src_8 * att_8
        weighted_16 = src_16 * att_16
        weighted_32 = src_32 * att_32

        # 融合特征
        fused = weighted_8 + weighted_16 + weighted_32
        output = self.fusion(fused)

        return output


class EnhancedDepthHead(nn.Module): #膨胀卷积
    """Enhanced depth head with residual connections and dilated convolutions"""

    def __init__(self, channels):
        super().__init__()

        # First residual block
        self.res_block1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),

            nn.GroupNorm(32, channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, channels)
        )
        self.res_activation1 = nn.ReLU()

        # Calculate proper split sizes to ensure we don't lose channels
        # When channels=256, we want [86, 85, 85] instead of [85, 85, 85]
        self.split_sizes = self._get_split_sizes(channels, 3)

        # Dilated convolutions with different rates
        self.dilated_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(split_size, split_size, kernel_size=3, padding=rate, dilation=rate),
                nn.GroupNorm(8 if split_size % 8 == 0 else 1, split_size),
                nn.ReLU()
            ) for split_size, rate in zip(self.split_sizes, [1, 2, 4])
        ])

        # Fusion after dilated convolutions
        self.dilated_fusion = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),

            nn.GroupNorm(32, channels),
            nn.ReLU()
        )

        # Final convolution block
        self.final_block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, channels),
            nn.ReLU(inplace=True)
        )

    def _get_split_sizes(self, channels, num_splits):
        """Calculate split sizes that sum exactly to channels"""
        base_size = channels // num_splits
        remainder = channels % num_splits

        # Distribute the remainder across the first 'remainder' splits
        return [base_size + 1 if i < remainder else base_size
                for i in range(num_splits)]

    def _find_divisor(self, n, max_divisor=32):
        """Find a suitable divisor for GroupNorm"""
        for i in range(min(max_divisor, n), 0, -1):
            if n % i == 0:
                return i
        return 1

    def forward(self, x):
        # First residual block
        res = x
        out = self.res_block1(x)
        out = self.res_activation1(out + res)

        # Split channels according to calculated split sizes
        chunks = torch.split(out, self.split_sizes, dim=1)

        # Apply dilated convolutions to each chunk
        dilated_outputs = [conv(chunk) for conv, chunk in zip(self.dilated_convs, chunks)]

        # Concatenate the outputs back
        dilated_out = torch.cat(dilated_outputs, dim=1)
        dilated_out = self.dilated_fusion(dilated_out)

        # Final output with residual connection
        final_out = self.final_block(dilated_out + out)

        return final_out

