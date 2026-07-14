#!/bin/bash
# 运行灵活的KITTI 3D预测结果可视化工具

echo "🚀 KITTI 3D预测结果可视化工具 - 灵活版本"
echo "====================================="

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
mkdir -p pred_vis_results
echo "✅ 输出目录已创建: pred_vis_results"

# 检查目录权限
if [ -w "pred_vis_results" ]; then
    echo "✅ 输出目录可写"
else
    echo "❌ 输出目录不可写"
    exit 1
fi

echo ""
echo "🎯 运行预测结果可视化..."
echo "数据目录: $DATA_ROOT"
echo "预测文件: $PRED_FILE"
echo "输出目录: ./pred_vis_results/"
echo ""

# 运行预测结果可视化工具
python tools/kitti_3d_pred_vis_flexible.py \
    --data_idx 521 \
    --pred_file "$PRED_FILE" \
    --output_dir ./pred_vis_results/ \
    --data_root "$DATA_ROOT"

# 检查结果
if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 预测结果可视化完成！"
    
    # 检查生成的文件
    echo "📊 生成的结果文件:"
    ls -la ./pred_vis_results/ 2>/dev/null || echo "输出目录为空"
    
    # 检查具体文件
    if [ -f "./pred_vis_results/000521_2d.png" ]; then
        echo "✅ 2D框可视化: ./pred_vis_results/000521_2d.png"
        echo "文件大小: $(du -h ./pred_vis_results/000521_2d.png 2>/dev/null || echo '未知')"
    fi
    
    if [ -f "./pred_vis_results/000521_3d.png" ]; then
        echo "✅ 3D框可视化: ./pred_vis_results/000521_3d.png"
        echo "文件大小: $(du -h ./pred_vis_results/000521_3d.png 2>/dev/null || echo '未知')"
    fi
    
    if [ -f "./pred_vis_results/000521_comparison.png" ]; then
        echo "✅ 对比可视化: ./pred_vis_results/000521_comparison.png"
        echo "文件大小: $(du -h ./pred_vis_results/000521_comparison.png 2>/dev/null || echo '未知')"
    fi
    
    echo ""
    echo "📊 可视化结果包含:"
    echo "  - 原始图片"
    echo "  - 真实标签 (2D框) - 红色"
    echo "  - 真实标签 (3D框) - 红色"
    echo "  - 预测结果 (2D框) - 蓝色"
    echo "  - 预测结果 (3D框) - 蓝色"
    echo "  - 真实标签和预测结果3D框叠加对比 (红色+蓝色)"
    
else
    echo ""
    echo "❌ 预测结果可视化失败"
    echo "请检查错误信息并重试"
    echo "检查输出目录:"
    ls -la ./pred_vis_results/ 2>/dev/null || echo "输出目录不存在"
fi
