#!/bin/bash
# Suanzi 模块切换演示脚本
# 类似 LiteFlow 的 active_standby_switch.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SNAPSHOT_DIR="$SCRIPT_DIR/snapshots"

echo "=========================================="
echo "Suanzi 模块热切换演示"
echo "=========================================="
echo ""

# 检查快照模块
if [ ! -f "$SNAPSHOT_DIR/suanzi_snapshot_1.ko" ]; then
    echo "✗ 快照模块不存在，请先运行 snapshot_generation.sh"
    exit 1
fi

echo "✓ 找到快照模块"
echo ""

# 加载快照 1
echo "步骤 1: 加载快照 1..."
sudo insmod "$SNAPSHOT_DIR/suanzi_snapshot_1.ko"
sleep 1
echo "✓ 快照 1 已加载"
echo ""

# 查看内核日志
echo "内核日志:"
sudo dmesg | tail -5 | grep -i suanzi || true
echo ""

# 卸载快照 1
echo "步骤 2: 卸载快照 1..."
sudo rmmod suanzi_snapshot_1
sleep 1
echo "✓ 快照 1 已卸载"
echo ""

# 加载快照 2
echo "步骤 3: 加载快照 2..."
sudo insmod "$SNAPSHOT_DIR/suanzi_snapshot_2.ko"
sleep 1
echo "✓ 快照 2 已加载"
echo ""

# 查看内核日志
echo "内核日志:"
sudo dmesg | tail -5 | grep -i suanzi || true
echo ""

# 卸载快照 2
echo "步骤 4: 卸载快照 2..."
sudo rmmod suanzi_snapshot_2
sleep 1
echo "✓ 快照 2 已卸载"
echo ""

# 加载快照 3
echo "步骤 5: 加载快照 3..."
sudo insmod "$SNAPSHOT_DIR/suanzi_snapshot_3.ko"
sleep 1
echo "✓ 快照 3 已加载"
echo ""

# 查看内核日志
echo "内核日志:"
sudo dmesg | tail -5 | grep -i suanzi || true
echo ""

# 卸载快照 3
echo "步骤 6: 卸载快照 3..."
sudo rmmod suanzi_snapshot_3
echo "✓ 快照 3 已卸载"
echo ""

echo "=========================================="
echo "✓ 模块热切换演示完成！"
echo "=========================================="
echo ""
echo "查看完整内核日志:"
echo "  sudo dmesg | grep -i suanzi"
echo ""
