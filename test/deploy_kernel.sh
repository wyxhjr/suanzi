#!/bin/bash
# SPDX-License-Identifier: GPL-2.0
# Suanzi 内核模块部署和验证完整流程

set -e

echo "🚀 Suanzi 完整流程验证 - 内核部署阶段"
echo "=" * 60

# 检查当前内核版本
CURRENT_KERNEL=$(uname -r)
echo "📋 当前内核版本: $CURRENT_KERNEL"

# 检查新编译的内核
NEW_KERNEL="6.6.0-72.6.0.56.oe2503.x86_64"
NEW_BZIMAGE="/home/wangyuexiang/kernel/out/arch/x86/boot/bzImage"
NEW_SYSTEM_MAP="/home/wangyuexiang/kernel/out/System.map"

if [ ! -f "$NEW_BZIMAGE" ]; then
    echo "❌ 新内核文件不存在: $NEW_BZIMAGE"
    echo "请先运行: make O=out -j\$(nproc)"
    exit 1
fi

echo "✅ 新内核编译完成: $NEW_BZIMAGE"
echo "   文件大小: $(du -h $NEW_BZIMAGE | cut -f1)"

# 检查当前内核是否已包含 suanzi
if grep -q "suanzi" /boot/config-$CURRENT_KERNEL 2>/dev/null; then
    echo "✅ 当前内核已包含 suanzi 支持"
else
    echo "⚠️  当前内核未包含 suanzi，需要切换到新内核"
fi

echo ""
echo "📦 内核模块文件检查:"
SUANZI_MOD="/home/wangyuexiang/kernel/out/drivers/suanzi/suanzi_nnos.ko"
if [ -f "$SUANZI_MOD" ]; then
    echo "✅ suanzi 内核模块已编译: $SUANZI_MOD"
    echo "   模块大小: $(du -h $SUANZI_MOD | cut -f1)"
else
    echo "❌ suanzi 内核模块未找到"
    echo "请检查编译配置: CONFIG_SUANZI=y|m"
fi

echo ""
echo "🔧 内核配置验证:"
if [ -f "/home/wangyuexiang/kernel/out/.config" ]; then
    if grep -q "CONFIG_SUANZI=y" /home/wangyuexiang/kernel/out/.config; then
        echo "✅ suanzi 已编译为内置模块 (CONFIG_SUANZI=y)"
    elif grep -q "CONFIG_SUANZI=m" /home/wangyuexiang/kernel/out/.config; then
        echo "✅ suanzi 已编译为可加载模块 (CONFIG_SUANZI=m)"
    else
        echo "❌ suanzi 未在内核配置中启用"
        echo "请运行: make O=out menuconfig"
        echo "然后启用: Device Drivers → Suanzi Neural Network Framework"
    fi
else
    echo "⚠️  内核配置文件未找到"
fi

echo ""
echo "📋 安装和重启步骤:"
echo "1. 安装新内核:"
echo "   sudo cp $NEW_BZIMAGE /boot/bzImage-$NEW_KERNEL"
echo "   sudo cp $NEW_SYSTEM_MAP /boot/System.map-$NEW_KERNEL"
echo "   sudo cp /home/wangyuexiang/kernel/out/arch/x86/boot/config .config-$NEW_KERNEL"
echo ""
echo "2. 更新引导加载程序 (根据你的系统):"
echo "   - GRUB2: sudo update-grub2"
echo "   - 或手动更新: sudo grub-mkconfig -o /boot/grub/grub.cfg"
echo ""
echo "3. 重启系统:"
echo "   sudo reboot"
echo ""
echo "4. 重启后验证:"
echo "   uname -r  # 应该显示: $NEW_KERNEL"
echo "   dmesg | grep suanzi | head -5"
echo "   lsmod | grep suanzi  # 如果是模块模式"

echo ""
echo "⚠️  重要提醒:"
echo "- 重启前请保存所有工作"
echo "- 建议在虚拟机或测试环境中进行"
echo "- 确保有恢复系统的方法"

echo ""
echo "🎯 重启后下一步操作:"
echo "1. 运行验证脚本:"
echo "   python3 /home/wangyuexiang/kernel/drivers/suanzi/test/verify_suanzi.py"
echo ""
echo "2. 运行完整流程测试:"
echo "   python3 /home/wangyuexiang/kernel/drivers/suanzi/test/step2_test_deployment.py"
echo ""
echo "3. 测试模型部署:"
echo "   python3 /home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts/suanzi_deploy.py \\"
echo "       --config /tmp/demo_model.json --model-id 1"

echo ""
echo "📚 相关文件位置:"
echo "- 内核镜像: $NEW_BZIMAGE"
echo "- 模块文件: $SUANZI_MOD"
echo "- 模型配置: /tmp/demo_model.json"
echo "- 训练数据: /tmp/training_data.json"
echo "- 测试脚本: /home/wangyuexiang/kernel/drivers/suanzi/test/"

echo ""
echo "🔍 快速验证命令 (无需重启):"
echo "# 检查模块符号"
echo "nm $SUANZI_MOD | grep suanzi_ | head -5"
echo ""
echo "# 检查模块信息"
echo "modinfo $SUANZI_MOD 2>/dev/null || echo '模块需要先加载到内核中查看'"
echo ""
echo "# 模拟模块加载测试"
echo "sudo insmod $SUANZI_MOD && sudo rmmod suanzi_nnos"

echo ""
echo "✅ 内核部署验证脚本完成！"
echo "请按照上述步骤重启系统后继续验证。"