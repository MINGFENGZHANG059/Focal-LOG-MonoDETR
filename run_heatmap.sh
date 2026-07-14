#!/bin/bash

# MonoDGP热力图可视化脚本
# 适配自RT-DETR的GradCAM实现

echo "🔥 MonoDGP热力图可视化工具"
echo "================================"

# 项目根目录
cd "$(dirname "$0")"

# 检查必要文件
CONFIG="configs/monodgp.yaml"
CHECKPOINT="outputs/monodgp/checkpoint_best.pth"
DATA_ROOT="data/kitti"

if [ ! -f "$CONFIG" ]; then
    echo "❌ 配置文件不存在: $CONFIG"
    exit 1
fi

if [ ! -f "$CHECKPOINT" ]; then
    echo "⚠️  权重文件不存在: $CHECKPOINT"
    echo "请确认权重路径是否正确"
fi

if [ ! -d "$DATA_ROOT" ]; then
    echo "❌ 数据根目录不存在: $DATA_ROOT"
    exit 1
fi

# 默认参数
IMAGE_PATH="${DATA_ROOT}/training/image_2/000521.png"
CALIB_PATH="${DATA_ROOT}/training/calib/000521.txt"
OUTPUT_DIR="./heatmap_results"
DEVICE="cuda:0"
METHOD="GradCAMPlusPlus"

# 显示配置
echo ""
echo "📋 当前配置:"
echo "  配置文件: $CONFIG"
echo "  权重文件: $CHECKPOINT"
echo "  测试图像: $IMAGE_PATH"
echo "  标定文件: $CALIB_PATH"
echo "  输出目录: $OUTPUT_DIR"
echo "  设备: $DEVICE"
echo "  方法: $METHOD"
echo ""

# 询问用户是否使用默认配置
read -p "是否使用默认配置? (y/n): " use_default

if [ "$use_default" != "y" ]; then
    echo ""
    echo "请输入自定义参数 (直接回车使用默认值):"
    
    read -p "图像路径 [$IMAGE_PATH]: " custom_image
    if [ -n "$custom_image" ]; then
        IMAGE_PATH="$custom_image"
    fi
    
    read -p "标定文件路径 [$CALIB_PATH]: " custom_calib
    if [ -n "$custom_calib" ]; then
        CALIB_PATH="$custom_calib"
    fi
    
    read -p "输出目录 [$OUTPUT_DIR]: " custom_output
    if [ -n "$custom_output" ]; then
        OUTPUT_DIR="$custom_output"
    fi
    
    echo ""
    echo "可用的GradCAM方法:"
    echo "  1. GradCAMPlusPlus (推荐)"
    echo "  2. GradCAM"
    echo "  3. XGradCAM"
    echo "  4. EigenCAM"
    echo "  5. HiResCAM"
    echo "  6. LayerCAM"
    read -p "选择方法 (1-6) [1]: " method_choice
    
    case $method_choice in
        2) METHOD="GradCAM" ;;
        3) METHOD="XGradCAM" ;;
        4) METHOD="EigenCAM" ;;
        5) METHOD="HiResCAM" ;;
        6) METHOD="LayerCAM" ;;
        *) METHOD="GradCAMPlusPlus" ;;
    esac
fi

# 检查输入文件
if [ ! -f "$IMAGE_PATH" ]; then
    echo "❌ 图像文件不存在: $IMAGE_PATH"
    exit 1
fi

if [ ! -f "$CALIB_PATH" ]; then
    echo "❌ 标定文件不存在: $CALIB_PATH"
    exit 1
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

echo ""
echo "🚀 开始生成热力图..."
echo "================================"

# 运行热力图生成
python tools/monodgp_heatmap.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --image "$IMAGE_PATH" \
    --calib "$CALIB_PATH" \
    --output "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --method "$METHOD" \
    --show_box

# 检查执行结果
if [ $? -eq 0 ]; then
    echo ""
    echo "================================"
    echo "✅ 热力图生成成功！"
    echo ""
    echo "📁 输出文件保存在: $OUTPUT_DIR"
    echo ""
    echo "🎨 可视化特性:"
    echo "  - GradCAM热力图显示模型关注区域"
    echo "  - 3D检测框显示预测结果"
    echo "  - 红-黄色表示高关注度"
    echo "  - 蓝色表示低关注度"
    echo ""
    echo "🔧 可用的GradCAM方法:"
    echo "  - GradCAMPlusPlus: 改进的GradCAM (推荐)"
    echo "  - GradCAM: 经典方法"
    echo "  - XGradCAM: 加权GradCAM"
    echo "  - EigenCAM: 基于特征分解"
    echo "  - HiResCAM: 高分辨率CAM"
    echo "  - LayerCAM: 层级CAM"
    echo ""
    
    # 批量处理示例
    echo "💡 批量处理示例:"
    echo "python tools/monodgp_heatmap.py \\"
    echo "    --config configs/monodgp.yaml \\"
    echo "    --checkpoint outputs/monodgp/checkpoint_best.pth \\"
    echo "    --image data/kitti/training/image_2/ \\"
    echo "    --calib data/kitti/training/calib/ \\"
    echo "    --output ./heatmap_results_batch/ \\"
    echo "    --device cuda:0 \\"
    echo "    --method GradCAMPlusPlus \\"
    echo "    --show_box"
    echo ""
else
    echo ""
    echo "❌ 热力图生成失败"
    echo "请检查错误信息并重试"
    exit 1
fi

