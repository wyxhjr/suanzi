#!/usr/bin/env python3
"""
Suanzi 内核验证脚本 - 验证内核是否包含 suanzi 框架
"""

import os
import subprocess
import sys

def run_command(cmd, description):
    """运行命令并返回结果"""
    print(f"🔍 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(f"✅ {description} - 成功")
            if result.stdout.strip():
                lines = result.stdout.strip().split('\n')
                for line in lines[:5]:  # 只显示前5行
                    print(f"   {line}")
            if len(lines) > 5:
                print(f"   ... 还有 {len(lines)-5} 行")
            return True
        else:
            print(f"❌ {description} - 失败")
            if result.stderr.strip():
                print(f"   错误: {result.stderr.strip()}")
            return False
    except subprocess.TimeoutExpired:
        print(f"❌ {description} - 超时")
        return False
    except Exception as e:
        print(f"❌ {description} - 异常: {e}")
        return False

def check_kernel_config():
    """检查内核配置"""
    kernel_version = subprocess.run(["uname", "-r"], capture_output=True, text=True).stdout.strip()
    config_path = f"/boot/config-{kernel_version}"
    
    print("=" * 60)
    print(f"🔧 检查内核配置: {kernel_version}")
    print("=" * 60)
    
    if not os.path.exists(config_path):
        print(f"❌ 配置文件不存在: {config_path}")
        return False
    
    # 检查 suanzi 配置
    with open(config_path, 'r') as f:
        config_content = f.read()
    
    suanzi_configs = [
        "CONFIG_SUANZI=y",
        "CONFIG_SUANZI_ENABLE_TC=y", 
        "CONFIG_SUANZI_ENABLE_XDP=y"
    ]
    
    all_found = True
    for config in suanzi_configs:
        if config in config_content:
            print(f"✅ {config}")
        else:
            print(f"❌ {config}")
            all_found = False
    
    return all_found

def check_kernel_symbols():
    """检查内核符号"""
    print("\n" + "=" * 60)
    print("🔍 检查内核符号表")
    print("=" * 60)
    
    # 检查 /proc/kallsyms
    return run_command("grep -i suanzi /proc/kallsyms | head -10", "搜索 suanzi 符号")

def check_available_features():
    """检查可用功能"""
    print("\n" + "=" * 60)  
    print("🧪 检查可用功能")
    print("=" * 60)
    
    # 检查 /proc/devices
    return run_command("grep -i suanzi /proc/devices 2>/dev/null", "检查设备文件")

def check_bpf_support():
    """检查 eBPF 支持"""
    print("\n" + "=" * 60)
    print("🔥 检查 eBPF 支持")
    print("=" * 60)
    
    checks = [
        ("ls /sys/fs/bpf 2>/dev/null", "BPF 文件系统"),
        ("which bpftool >/dev/null 2>&1", "bpftool 工具"),
        ("modprobe info bpf 2>/dev/null", "BPF 模块信息"),
    ]
    
    success_count = 0
    for cmd, desc in checks:
        if run_command(cmd, f"检查 {desc}"):
            success_count += 1
    
    return success_count, len(checks)

def check_netlink_support():
    """检查 Netlink 支持"""
    print("\n" + "=" * 60)
    print("📡 检查 Netlink 支持")
    print("=" * 60)
    
    # 检查 generic netlink
    return run_command("modprobe info genetlink 2>/dev/null", "Generic Netlink 模块")

def create_test_model():
    """创建测试模型"""
    print("\n" + "=" * 60)
    print("🧠 创建测试模型")
    print("=" * 60)
    
    # 检查模型配置文件
    model_config = "/tmp/demo_model.json"
    if os.path.exists(model_config):
        print(f"✅ 测试模型文件存在: {model_config}")
        
        import json
        try:
            with open(model_config, 'r') as f:
                config = json.load(f)
            print(f"   模型名称: {config.get('name', 'Unknown')}")
            print(f"   输入维度: {config.get('input_size', 0)}")
            print(f"   输出维度: {config.get('output_size', 0)}")
            print(f"   层数: {config.get('num_layers', 0)}")
            return True
        except Exception as e:
            print(f"❌ 解析模型配置失败: {e}")
            return False
    else:
        print(f"❌ 测试模型文件不存在: {model_config}")
        return False

def generate_deployment_commands():
    """生成部署命令"""
    print("\n" + "=" * 60)
    print("🚀 生成部署命令")
    print("=" * 60)
    
    print("如果验证通过，可以运行以下命令:")
    print()
    print("1. 创建数据通道:")
    print("   python3 /home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts/suanzi_deploy.py \\")
    print("       --create-channel --channel-id 1")
    print()
    print("2. 部署模型:")
    print("   python3 /home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts/suanzi_deploy.py \\")
    print("       --config /tmp/demo_model.json --model-id 1")
    print()
    print("3. 测试推理:")
    print("   # 在你的应用中调用 BPF kfunc")
    print("   # 或运行示例程序")
    print()
    print("4. 收集训练数据:")
    print("   python3 /home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts/suanzi_fetch.py \\")
    print("       --channel-id 1 --output samples.jsonl")
    print()
    print("5. 运行完整测试:")
    print("   python3 /home/wangyuexiang/kernel/drivers/suanzi/test/step2_test_deployment.py")

def main():
    print("🚀 Suanzi 内核验证脚本")
    print("验证内核是否正确包含和加载了 suanzi 框架")
    
    # 检查内核版本
    kernel_version = subprocess.run(["uname", "-r"], capture_output=True, text=True).stdout.strip()
    print(f"📋 当前内核版本: {kernel_version}")
    print(f"📋 目标版本: 6.6.0-72.6.0.56.oe2503.x86_64")
    print(f"📋 版本匹配: {'✅' if kernel_version == '6.6.0-72.6.0.56.oe2503.x86_64' else '❌'}")
    print()
    
    # 执行各项检查
    config_ok = check_kernel_config()
    symbols_ok = check_kernel_symbols()
    features_ok = check_available_features()
    bpf_success, bpf_total = check_bpf_support()
    netlink_ok = check_netlink_support()
    model_ok = create_test_model()
    
    # 总结
    print("\n" + "=" * 60)
    print("📊 验证结果总结")
    print("=" * 60)
    
    results = [
        ("内核配置", config_ok),
        ("内核符号", symbols_ok),
        ("设备文件", features_ok),
        ("eBPF 支持", bpf_success >= 2),
        ("Netlink 支持", netlink_ok),
        ("测试模型", model_ok),
    ]
    
    success_count = 0
    for name, success in results:
        status = "✅" if success else "❌"
        print(f"{status} {name}")
        if success:
            success_count += 1
    
    print(f"\n🎯 总体结果: {success_count}/{len(results)} 项检查通过")
    
    if success_count >= 5:
        print("\n🎉 Suanzi 框架已成功集成到内核中！")
        print("可以开始使用内核级神经网络推理功能。")
        generate_deployment_commands()
    else:
        print("\n⚠️  Suanzi 框架集成存在问题")
        print("请检查内核配置和编译过程。")
    
    print(f"\n📁 详细日志可查看:")
    print(f"   - 内核日志: dmesg | grep suanzi")
    print(f"   - 系统日志: journalctl -k | grep suanzi")

if __name__ == "__main__":
    main()