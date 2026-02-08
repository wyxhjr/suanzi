#!/bin/bash
# 编译和测试 Suanzi BPF 程序

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BPF_SRC="$SCRIPT_DIR/simple_xdp.bpf.c"
BPF_OBJ="$SCRIPT_DIR/simple_xdp.bpf.o"

echo "=========================================="
echo "Suanzi BPF 程序编译和测试"
echo "=========================================="

# 检查依赖
echo "[1] 检查依赖..."
if ! command -v clang &> /dev/null; then
    echo "错误: 需要 clang 编译器"
    exit 1
fi

if ! command -v bpftool &> /dev/null; then
    echo "警告: bpftool 未安装，将无法加载程序"
fi

# 编译 BPF 程序
echo "[2] 编译 BPF 程序..."
clang -O2 -g -target bpf \
    -D__TARGET_ARCH_x86 \
    -I/usr/include/bpf \
    -I/usr/include \
    -c "$BPF_SRC" -o "$BPF_OBJ"

if [ $? -eq 0 ]; then
    echo "    ✓ 编译成功: $BPF_OBJ"
    ls -lh "$BPF_OBJ"
else
    echo "    ✗ 编译失败"
    exit 1
fi

# 验证 BPF 程序
echo "[3] 验证 BPF 程序..."
if command -v llvm-objdump &> /dev/null; then
    echo "    BPF 指令数:"
    llvm-objdump -d "$BPF_OBJ" | grep -c ":" || true
fi

# 检查 kfunc 引用
echo "[4] 检查 kfunc 引用..."
if command -v llvm-readelf &> /dev/null; then
    echo "    外部符号:"
    llvm-readelf -s "$BPF_OBJ" | grep -E "bpf_nnos_" || echo "    (未找到 kfunc 引用)"
fi

echo ""
echo "=========================================="
echo "编译完成！"
echo "=========================================="
echo ""
echo "下一步手动操作:"
echo ""
echo "1. 初始化 map 数据:"
echo "   sudo python3 init_maps.py"
echo ""
echo "2. 加载 BPF 程序到 XDP:"
echo "   sudo ip link set dev lo xdpgeneric obj $BPF_OBJ sec xdp"
echo ""
echo "3. 查看统计信息:"
echo "   sudo bpftool map dump name stats_map"
echo ""
echo "4. 卸载程序:"
echo "   sudo ip link set dev lo xdpgeneric off"
echo ""
