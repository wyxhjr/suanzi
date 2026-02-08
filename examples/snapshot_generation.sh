#!/bin/bash
# Suanzi 快照生成演示脚本
# 类似 LiteFlow 的 snapshot_generation.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUANZI_ROOT="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="$SCRIPT_DIR/snapshots"

echo "=========================================="
echo "Suanzi 快照生成演示"
echo "=========================================="
echo ""

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 检查模型文件
MODEL_FILE="$SCRIPT_DIR/simple_model.json"
if [ ! -f "$MODEL_FILE" ]; then
    echo "✗ 模型文件不存在: $MODEL_FILE"
    exit 1
fi

echo "✓ 找到模型文件: $MODEL_FILE"
echo ""

# 生成 3 个快照（类似 LiteFlow 的演示）
echo "生成快照 1..."
python3 "$SUANZI_ROOT/userspace/scripts/suanzi_snapshot_gen.py" \
    "$MODEL_FILE" 1 1 "$OUTPUT_DIR"
echo ""

echo "生成快照 2..."
python3 "$SUANZI_ROOT/userspace/scripts/suanzi_snapshot_gen.py" \
    "$MODEL_FILE" 2 1 "$OUTPUT_DIR"
echo ""

echo "生成快照 3..."
python3 "$SUANZI_ROOT/userspace/scripts/suanzi_snapshot_gen.py" \
    "$MODEL_FILE" 3 1 "$OUTPUT_DIR"
echo ""

echo "=========================================="
echo "✓ 快照生成完成！"
echo "=========================================="
echo ""
echo "生成的文件："
ls -lh "$OUTPUT_DIR"/suanzi_snapshot_*.c
echo ""
echo "编译快照："
echo "  cd $OUTPUT_DIR"
echo "  make -f Makefile.snapshot_1"
echo "  make -f Makefile.snapshot_2"
echo "  make -f Makefile.snapshot_3"
echo ""
