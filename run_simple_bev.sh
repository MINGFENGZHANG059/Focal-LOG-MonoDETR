#!/bin/bash
# 运行简化的KITTI BEV可视化工具

echo "🚀 基于点云数据的KITTI BEV可视化工具"
echo "=================================="

# 进入项目目录
cd /autodl-tmp/Sunshine/MonoDGP-main

# 设置环境变量
export PYTHONPATH="/autodl-tmp/Sunshine/MonoDGP-main:$PYTHONPATH"

echo "当前目录: $(pwd)"
echo "环境变量:"
echo "  PYTHONPATH: $PYTHONPATH"

# 检查关键文件
echo ""
echo "检查关键文件..."

# 数据目录
DATA_ROOT="data/kitti"
if [ -d "$DATA_ROOT" ]; then
    echo "✅ KITTI数据目录存在: $DATA_ROOT"
else
    echo "❌ KITTI数据目录不存在: $DATA_ROOT"
    exit 1
fi

# 检查点云数据目录
VELO_DIR="data/kitti/training/velodyne"
if [ -d "$VELO_DIR" ]; then
    echo "✅ 点云数据目录存在: $VELO_DIR"
    # 检查示例点云文件
    if [ -f "data/kitti/training/velodyne/008616.bin" ]; then
        echo "✅ 示例点云文件存在: data/kitti/training/velodyne/008616.bin"
    else
        echo "⚠️  示例点云文件不存在，但目录存在"
    fi
else
    echo "❌ 点云数据目录不存在: $VELO_DIR"
    echo "请确保KITTI数据集包含velodyne数据"
    exit 1
fi

# 检查预测结果文件
PRED_FILE="outputs/monodgp/outputs/data/000521.txt"
if [ -f "$PRED_FILE" ]; then
    echo "✅ 预测结果文件存在: $PRED_FILE"
else
    echo "❌ 预测结果文件不存在: $PRED_FILE"
    echo "尝试查找其他预测文件..."
    PRED_FILES=$(find outputs/monodgp/outputs/data -name "*.txt" 2>/dev/null | head -5)
    if [ -n "$PRED_FILES" ]; then
        echo "找到预测文件:"
        echo "$PRED_FILES"
        # 使用第一个找到的文件
        PRED_FILE=$(echo "$PRED_FILES" | head -1)
        echo "✅ 使用预测文件: $PRED_FILE"
    else
        echo "❌ 找不到任何预测文件"
        echo "请检查以下路径:"
        ls -la outputs/monodgp/outputs/ 2>/dev/null || echo "outputs/monodgp/outputs/ 目录不存在"
        exit 1
    fi
fi

# 创建输出目录
echo ""
echo "创建输出目录..."
mkdir -p bev_results
echo "✅ 输出目录已创建: bev_results"

# 检查目录权限
if [ -w "bev_results" ]; then
    echo "✅ 输出目录可写"
else
    echo "❌ 输出目录不可写"
    exit 1
fi

echo ""
echo "🎯 运行简化BEV可视化..."
echo "数据目录: $DATA_ROOT"
echo "预测文件: $PRED_FILE"
echo "输出目录: ./bev_results/"
echo ""

# 运行基于点云数据的BEV可视化工具
echo "🎯 使用数据索引 0 进行测试..."
python tools/simple_bev_visualizer.py \
    --data_idx 0 \
    --pred_file "$PRED_FILE" \
    --output_dir ./bev_results/ \
    --data_root "$DATA_ROOT"

# 检查结果
if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 简化BEV可视化完成！"
    
    # 检查生成的文件
    echo "📊 生成的结果文件:"
    ls -la ./bev_results/ 2>/dev/null || echo "输出目录为空"
    
    # 检查具体文件
    if [ -f "./bev_results/000521_bev.png" ]; then
        echo "✅ BEV可视化: ./bev_results/000521_bev.png"
        echo "文件大小: $(du -h ./bev_results/000521_bev.png 2>/dev/null || echo '未知')"
    fi
    
    echo ""
    echo "📊 修复后的BEV可视化结果包含:"
    echo "  - Ground Truth BEV (绿色)"
    echo "  - Predictions BEV (红色)"
    echo "  - GT + Pred BEV (绿色+红色叠加)"
    echo "  - 点云数据作为背景"
    echo "  - 取消Car标记，保持简洁"
    
    echo ""
    echo "🎯 修复后的BEV可视化特点:"
    echo "  - 鸟瞰图视角，显示俯视图"
    echo "  - X轴: 前后方向 (0m 到 80m)"
    echo "  - Y轴: 左右方向 (-30m 到 +30m)"
    echo "  - 绿色: 真实标签"
    echo "  - 红色: 预测结果"
    echo "  - 点云数据作为背景显示环境信息"
    echo "  - 3D框投影到激光雷达坐标系"
    echo "  - 坐标系已调整，图像横过来显示"
    echo "  - 取消Car标记，提升观感"
    
else
    echo ""
    echo "❌ 简化BEV可视化失败"
    echo "请检查错误信息并重试"
    echo "检查输出目录:"
    ls -la ./bev_results/ 2>/dev/null || echo "输出目录不存在"
fi
