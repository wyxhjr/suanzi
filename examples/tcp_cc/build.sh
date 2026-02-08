#!/bin/bash
# SPDX-License-Identifier: GPL-2.0
# Build script for suanzi TCP Congestion Control example

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KERNEL_DIR="$(cd "$PROJECT_ROOT/../.." && pwd)"
BUILD_DIR="$PROJECT_ROOT/build"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Clean and create build directory
log_info "Creating build directory..."
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

# Build kernel module
log_info "Building suanzi kernel module..."
cd "$KERNEL_DIR"
make clean
make -j$(nproc)
if [ $? -ne 0 ]; then
    log_error "Kernel module build failed"
    exit 1
fi

# Check if module was built
if [ ! -f "suanzi_nnos.ko" ]; then
    log_error "suanzi_nnos.ko not found after build"
    exit 1
fi

# Build BPF program
log_info "Building BPF inference program..."
cd "$PROJECT_ROOT"
clang -O2 -g -target bpf \
    -I"$KERNEL_DIR/include" \
    -I"$KERNEL_DIR" \
    -c examples/tcp_cc/suanzi_inference.bpf.c \
    -o "$BUILD_DIR/suanzi_inference.bpf.o"

if [ $? -ne 0 ]; then
    log_error "BPF program compilation failed"
    exit 1
fi

# Generate BPF skeleton (optional)
log_info "Generating BPF skeleton..."
bpftool btf dump file /sys/kernel/btf/vmlinux format c > "$BUILD_DIR/vmlinux.h" 2>/dev/null || true
if [ ! -f "$BUILD_DIR/vmlinux.h" ]; then
    log_warn "vmlinux.h generation failed (kernel module not loaded yet)"
fi

# Create deployment scripts
log_info "Creating deployment scripts..."
cat > "$BUILD_DIR/load.sh" << 'EOF'
#!/bin/bash
# Load suanzi kernel module and BPF program

set -e

MODULE="$KERNEL_DIR/suanzi_nnos.ko"
BPF_OBJ="$BUILD_DIR/suanzi_inference.bpf.o"

# Load kernel module
if ! lsmod | grep -q suanzi_nnos; then
    echo "Loading suanzi kernel module..."
    sudo insmod "$MODULE"
fi

# Create clsact qdisc
sudo tc qdisc add dev lo clsact 2>/dev/null || true

# Load BPF program
echo "Loading BPF inference program..."
sudo bpftool prog load "$BPF_OBJ" /sys/fs/bpf/suanzi_inference

# Attach to TC
echo "Attaching to TC ingress on lo..."
sudo bpftool net attach tc cls dev lo ingress pinned /sys/fs/bpf/suanzi_inference

echo "Deployment complete!"
echo ""
echo "To verify:"
echo "  sudo bpftool prog show"
echo "  dmesg | grep suanzi"
echo ""
echo "To unload:"
echo "  sudo bpftool net detach tc cls dev lo ingress pinned /sys/fs/bpf/suanzi_inference"
echo "  sudo rm -f /sys/fs/bpf/suanzi_inference"
echo "  sudo rmmod suanzi_nnos"
EOF

chmod +x "$BUILD_DIR/load.sh"

cat > "$BUILD_DIR/unload.sh" << 'EOF'
#!/bin/bash
# Unload suanzi kernel module and BPF program

set -e

# Detach from TC
sudo bpftool net detach tc cls dev lo ingress pinned /sys/fs/bpf/suanzi_inference 2>/dev/null || true

# Remove BPF program
sudo rm -f /sys/fs/bpf/suanzi_inference 2>/dev/null || true

# Unload kernel module
if lsmod | grep -q suanzi_nnos; then
    echo "Unloading suanzi kernel module..."
    sudo rmmod suanzi_nnos
fi

echo "Unloaded!"
EOF

chmod +x "$BUILD_DIR/unload.sh"

# Create test script
cat > "$BUILD_DIR/test.sh" << 'EOF'
#!/bin/bash
# Test suanzi inference with ping

set -e

if ! lsmod | grep -q suanzi_nnos; then
    echo "Error: suanzi_nnos module not loaded"
    echo "Run: ./load.sh"
    exit 1
fi

echo "Testing suanzi inference..."
echo "Sending ping packets to localhost..."

# Generate traffic
ping -c 5 localhost > /dev/null 2>&1 &

sleep 1

echo ""
echo "Checking BPF program statistics..."
sudo bpftool prog show | grep -A 10 suanzi

echo ""
echo "Checking kernel logs..."
dmesg | tail -20 | grep suanzi || echo "No suanzi messages found"

EOF

chmod +x "$BUILD_DIR/test.sh"

log_info "Build completed successfully!"
log_info ""
log_info "Build artifacts:"
log_info "  - Kernel module: $KERNEL_DIR/suanzi_nnos.ko"
log_info "  - BPF object: $BUILD_DIR/suanzi_inference.bpf.o"
log_info ""
log_info "Next steps:"
log_info "  1. Load: $BUILD_DIR/load.sh"
log_info "  2. Test: $BUILD_DIR/test.sh"
log_info "  3. Unload: $BUILD_DIR/unload.sh"

exit 0