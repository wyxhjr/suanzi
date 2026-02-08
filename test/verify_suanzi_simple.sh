#!/bin/bash
# 简化的 suanzi 内核验证

echo "🚀 Suanzi 内核验证"
echo "======================"

# 1. 检查内核版本
echo "📋 内核版本: $(uname -r)"
echo "📋 目标版本: 6.6.0-72.6.0.56.oe2503.x86_64"
if [ "$(uname -r)" = "6.6.0-72.6.0.56.oe2503.x86_64" ]; then
    echo "✅ 版本匹配"
else
    echo "❌ 版本不匹配"
fi

# 2. 检查内核配置
echo ""
echo "🔧 检查内核配置:"
CONFIG_FILE="/boot/config-$(uname -r)"
if [ -f "$CONFIG_FILE" ]; then
    if grep -q "CONFIG_SUANZI=y" "$CONFIG_FILE"; then
        echo "✅ CONFIG_SUANZI=y"
    else
        echo "❌ CONFIG_SUANZI=y 未找到"
    fi
    
    if grep -q "CONFIG_SUANZI_ENABLE_TC=y" "$CONFIG_FILE"; then
        echo "✅ CONFIG_SUANZI_ENABLE_TC=y"
    else
        echo "❌ CONFIG_SUANZI_ENABLE_TC=y 未找到"
    fi
    
    if grep -q "CONFIG_SUANZI_ENABLE_XDP=y" "$CONFIG_FILE"; then
        echo "✅ CONFIG_SUANZI_ENABLE_XDP=y"
    else
        echo "❌ CONFIG_SUANZI_ENABLE_XDP=y 未找到"
    fi
else
    echo "❌ 配置文件未找到: $CONFIG_FILE"
fi

# 3. 检查基础支持
echo ""
echo "🔥 检查基础支持:"

if [ -d "/sys/fs/bpf" ]; then
    echo "✅ BPF 文件系统"
else
    echo "❌ BPF 文件系统"
fi

if command -v bpftool >/dev/null 2>&1; then
    echo "✅ bpftool 工具"
else
    echo "❌ bpftool 工具"
fi

# 4. 检查 Genetlink
echo ""
echo "📡 检查 Genetlink:"
if modinfo genetlink >/dev/null 2>&1; then
    echo "✅ genetlink 模块"
else
    echo "❌ genetlink 模块"
fi

# 5. 尝试创建测试文件
echo ""
echo "🧠 创建测试数据:"
if [ -f "/tmp/demo_model.json" ]; then
    echo "✅ 模型配置文件存在"
    echo "   路径: /tmp/demo_model.json"
    echo "   大小: $(du -h /tmp/demo_model.json | cut -f1)"
else
    echo "❌ 模型配置文件不存在"
    echo "   请运行: python3 /home/wangyuexiang/kernel/drivers/suanzi/test/step1_create_model.py"
fi

# 6. 生成测试命令
echo ""
echo "🚀 测试命令:"
echo "如果上述检查大部分通过，可以运行以下命令测试:"

echo ""
echo "1. 基础功能测试:"
echo "   python3 -c \"import pyroute2; print('✅ pyroute2 可用')\" 2>/dev/null || echo \"❌ 需要安装 pyroute2\""

echo ""
echo "2. 尝试连接 Netlink family:"
echo "   python3 -c \""
echo "from pyroute2.netlink.generic import GenericNetlinkSocket;"
echo "try:"
echo "    s = GenericNetlinkSocket();"
echo "    s.bind('suanzi', None);"
echo "    print('✅ suanzi family 可连接');"
echo "    s.close();"
echo "except Exception as e:"
echo "    print(f'❌ 连接失败: {e}')"
echo "\""

echo ""
echo "3. 查看内核日志:"
echo "   sudo dmesg | grep suanzi | tail -10 || echo '无 suanzi 相关日志'"

echo ""
echo "4. 检查系统资源:"
echo "   cat /proc/meminfo | grep -E 'MemTotal|MemAvailable'"

echo ""
echo "📁 相关文件位置:"
echo "   - 验证脚本: /home/wangyuexiang/kernel/drivers/suanzi/test/verify_suanzi_simple.sh"
echo "   - 配置文件: $CONFIG_FILE"
echo "   - 内核日志: journalctl -k | grep suanzi"

echo ""
echo "🎯 验证完成！"