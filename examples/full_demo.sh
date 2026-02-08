#!/bin/bash
# Suanzi 完整演示脚本
# 展示从模型定义到内核部署的完整流程

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUANZI_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "Suanzi 完整演示"
echo "对齐 LiteFlow 功能"
echo "=========================================="
echo ""

# 步骤 1: 生成快照
echo "步骤 1: 生成神经网络快照..."
echo "----------------------------------------"
cd "$SCRIPT_DIR"
./snapshot_generation.sh
echo ""

# 步骤 2: 编译快照
echo "步骤 2: 编译快照模块..."
echo "----------------------------------------"
cd "$SCRIPT_DIR/snapshots"
make clean > /dev/null 2>&1 || true
make
echo "✓ 快照编译完成"
echo ""

# 步骤 3: 演示模块切换
echo "步骤 3: 演示模块热切换..."
echo "----------------------------------------"
cd "$SCRIPT_DIR"
./active_standby_switch.sh
echo ""

echo "=========================================="
echo "✓ 完整演示成功！"
echo "=========================================="
echo ""
echo "Suanzi 已实现 LiteFlow 的核心功能："
echo "  ✓ 快照生成 (snapshot generation)"
echo "  ✓ 模块热切换 (active/standby switch)"
echo "  ✓ 内核模块编译和加载"
echo ""
echo "下一步："
echo "  1. 查看生成的代码: $SCRIPT_DIR/snapshots/"
echo "  2. 查看内核日志: sudo dmesg | grep -i suanzi"
echo "  3. 运行 Python 用户态工具: cd $SUANZI_ROOT/userspace && python3 ..."
echo ""
