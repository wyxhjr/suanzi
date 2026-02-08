#!/usr/bin/env python3
"""
Suanzi 简单使用示例
演示如何定义模型、生成代码并部署到内核
"""

import sys
sys.path.insert(0, '/home/wangyuexiang/kernel/suanzi/userspace')

from suanzi import Model, Linear, ReLU

def main():
    print("=== Suanzi 简单使用示例 ===\n")
    
    # 步骤1：定义神经网络模型
    print("步骤1：定义模型")
    model = Model("simple_demo")
    
    # 添加网络层
    model.add(Linear(input_size=16, output_size=32, name="fc1"))
    model.add(ReLU(name="relu1"))
    model.add(Linear(input_size=32, output_size=8, name="fc2"))
    model.add(ReLU(name="relu2"))
    model.add(Linear(input_size=8, output_size=1, name="output"))
    
    # 打印模型摘要
    model.summary()
    print()
    
    # 保存模型配置
    model.save("/tmp/model.json")
    print("✓ 模型配置已保存到 /tmp/model.json\n")
    
    # 步骤2：生成 BPF 代码
    print("步骤2：生成 BPF 代码")
    import subprocess
    
    try:
        result = subprocess.run(
            ['python3', '/home/wangyuexiang/kernel/suanzi/userspace/suanzi/compiler.py', 
             '/tmp/model.json', '/tmp/model.bpf.c'],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✓ BPF 代码已生成到 /tmp/model.bpf.c\n")
        else:
            print(f"✗ BPF 代码生成失败: {result.stderr}")
            return 1
            
    except Exception as e:
        print(f"✗ 无法运行编译器: {e}")
        return 1
    
    # 步骤3：编译 BPF 程序
    print("步骤3：编译 BPF 程序")
    
    try:
        result = subprocess.run(
            ['clang', '-O2', '-g', '-target', 'bpf', '-c', 
             '/tmp/model.bpf.c', '-o', '/tmp/model.bpf.o'],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✓ BPF 程序已编译到 /tmp/model.bpf.o\n")
        else:
            print(f"✗ BPF 编译失败: {result.stderr}")
            # 即使编译失败也继续（可能是 clang 不可用）
            
    except FileNotFoundError:
        print("⚠ clang 未找到，跳过编译步骤（需要安装 clang）\n")
    except Exception as e:
        print(f"⚠ 编译过程出错: {e}\n")
    
    # 步骤4：部署到内核
    print("步骤4：部署到内核")
    print("注意：需要先加载 suanzi_nnos.ko 模块\n")
    print("使用以下命令部署：")
    print("  sudo insmod /home/wangyuexiang/kernel/suanzi/suanzi_nnos.ko")
    print("  sudo bpftool prog load /tmp/model.bpf.o type tc")
    print("  python3 /home/wangyuexiang/kernel/suanzi/userspace/scripts/suanzi_deploy.py /tmp/model.bpf.o --model-id 1")
    print()
    
    print("=== 示例完成 ===")
    print("\n后续步骤：")
    print("1. 训练你的模型（使用 PyTorch/TensorFlow）")
    print("2. 使用 suanzi_quant.py 量化模型")
    print("3. 生成 BPF 代码")
    print("4. 编译并部署到内核")
    print("5. 在 eBPF 程序中调用 bpf_nnos_* kfunc")
    print()
    
    print("查看完整文档：")
    print("  cat /home/wangyuexiang/kernel/suanzi/USAGE.md")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
