#!/usr/bin/env python3
"""
Suanzi 完整流程演示
"""
import sys
import os
sys.path.insert(0, '/home/wangyuexiang/kernel/suanzi/userspace')

from suanzi import Model, Linear, ReLU

print("=" * 60)
print("Suanzi 神经网络内核框架 - 完整流程演示")
print("=" * 60)
print()

# 步骤 1：定义神经网络模型
print("步骤 1：定义神经网络模型")
print("-" * 60)
model = Model("demo_network")

# 第一层：16 -> 32
model.add(Linear(input_size=16, output_size=32, name="fc1"))
model.add(ReLU(input_size=32, name="relu1"))

# 第二层：32 -> 16
model.add(Linear(input_size=32, output_size=16, name="fc2"))
model.add(ReLU(input_size=16, name="relu2"))

# 第三层：16 -> 8
model.add(Linear(input_size=16, output_size=8, name="fc3"))
model.add(ReLU(input_size=8, name="relu3"))

# 第四层：8 -> 1（输出）
model.add(Linear(input_size=8, output_size=1, name="output"))

model.summary()
print()

# 保存模型配置
model_config_path = "/tmp/demo_model.json"
model.save(model_config_path)
print(f"✓ 模型配置已保存到: {model_config_path}")
print()

# 步骤 2：检查内核模块
print("步骤 2：检查内核模块")
print("-" * 60)
module_path = "/home/wangyuexiang/kernel/suanzi/suanzi_nnos.ko"
if os.path.exists(module_path):
    file_size = os.path.getsize(module_path)
    print(f"✓ 内核模块已编译: {module_path}")
    print(f"  文件大小: {file_size} bytes ({file_size/1024:.1f} KB)")
else:
    print(f"✗ 内核模块未找到: {module_path}")
    print(f"  提示: 请先编译模块")
print()

# 步骤 3：显示加载命令
print("步骤 3：显示模块加载命令")
print("-" * 60)
print("使用以下命令加载内核模块:")
print(f"  sudo insmod {module_path}")
print()
print("查看模块加载状态:")
print("  dmesg | tail -20 | grep suanzi")
print("  lsmod | grep suanzi")
print()

# 步骤 4：显示部署流程
print("步骤 4：部署流程")
print("-" * 60)
print("完整的部署流程如下:")
print()
print("1. 加载内核模块:")
print(f"   sudo insmod {module_path}")
print()
print("2. 量化模型（如果已有训练好的模型）:")
print("   python3 userspace/suanzi/quantizer.py model.pth --output quantized.json --qfmt Q8_8")
print()
print("3. 生成 BPF 代码:")
print("   python3 userspace/suanzi/compiler.py quantized.json -o model.bpf.c")
print()
print("4. 编译 BPF 程序:")
print("   clang -O2 -g -target bpf -c model.bpf.c -o model.bpf.o")
print()
print("5. 部署到内核:")
print("   python3 userspace/scripts/suanzi_deploy.py model.bpf.o --model-id 1")
print()

# 步骤 5：显示可用算子
print("步骤 5：可用算子库")
print("-" * 60)
print("Suanzi 提供以下 BPF kfunc 算子:")
print()
operators = [
    ("bpf_nnos_linear", "全连接层", "(input, in_dim, out_dim, output)"),
    ("bpf_nnos_relu", "ReLU 激活", "(data, len)"),
    ("bpf_nnos_leaky_relu", "Leaky ReLU", "(data, len, alpha)"),
    ("bpf_nnos_quant_int", "量化", "(data, len, scale, zp, output)"),
    ("bpf_nnos_dequant_int", "反量化", "(data, len, scale, zp, output)"),
    ("bpf_nnos_elemwise_add", "元素加法", "(a, b, len, output)"),
    ("bpf_nnos_elemwise_mul", "元素乘法", "(a, b, len, output)"),
    ("bpf_nnos_pool_max_1d", "1D 最大池化", "(data, len, window, stride, output)"),
    ("bpf_nnos_pool_avg_1d", "1D 平均池化", "(data, len, window, stride, output)"),
]

for op, desc, params in operators:
    print(f"  • {op}")
    print(f"    {desc}")
    print(f"    参数: {params}")
    print()

# 步骤 6：典型应用场景
print("步骤 6：典型应用场景")
print("-" * 60)
print("Suanzi 可以应用于以下场景:")
print()
applications = [
    ("TCP 拥塞控制", "预测网络拥塞，调整拥塞窗口"),
    ("缓存替换策略", "预测缓存命中，优化替换决策"),
    ("CPU 任务调度", "预测任务行为，优化调度策略"),
    ("网络流量分类", "实时分类网络流量"),
    ("异常检测", "检测系统异常行为"),
]

for app, desc in applications:
    print(f"  • {app}")
    print(f"    {desc}")
    print()

# 步骤 7：总结
print("=" * 60)
print("演示完成！")
print("=" * 60)
print()
print("下一步:")
print("1. 加载内核模块: sudo insmod suanzi/suanzi_nnos.ko")
print("2. 查看内核日志: dmesg | grep suanzi")
print("3. 在你的应用中调用 BPF kfunc")
print("4. 收集训练数据并迭代模型")
print()
print("文档:")
print("  - 完整使用说明: suanzi/USAGE.md")
print("  - 快速开始指南: suanzi/QUICKSTART.md")
print("  - 架构设计: suanzi/ARCHITECTURE.md")
print()
print("许可证: GPL v2")
