#!/usr/bin/env python3
"""
Suanzi 完整流程验证 - 第一步：创建示例模型
"""

import json
import os

def create_simple_model():
    """创建一个简单的线性回归模型用于演示"""
    
    # 简单的线性回归模型: y = 2x + 1
    # 我们使用一个小型神经网络来拟合这个函数
    
    model_config = {
        "model_id": 1,
        "version": 1,
        "name": "demo_linear_regression",
        "input_size": 1,
        "output_size": 1,
        "num_layers": 3,
        "layers": [
            {
                "name": "fc1",
                "type": 0,  # SUANZI_LAYER_LINEAR
                "input_size": 1,
                "output_size": 4,
                "weights": [1.5, -0.8, 2.1, -1.2],  # 1x4 weights
                "bias": [0.1, -0.2, 0.3, -0.1]   # 4x1 bias
            },
            {
                "name": "relu1", 
                "type": 1,  # SUANZI_LAYER_RELU
                "input_size": 4,
                "output_size": 4
            },
            {
                "name": "fc2",
                "type": 0,  # SUANZI_LAYER_LINEAR
                "input_size": 4,
                "output_size": 1,
                "weights": [0.8, 1.2, -0.5, 1.5],  # 4x1 weights
                "bias": [0.05]  # 1x1 bias
            }
        ]
    }
    
    return model_config

def create_training_data():
    """创建训练数据"""
    
    # 生成一些训练样本 y = 2x + 1 + noise
    import random
    random.seed(42)
    
    training_data = []
    for i in range(20):  # 简化为20个样本
        # 简单的伪随机数生成
        x = (i - 10) * 0.5  # -2.5 到 2.5
        # 添加一些噪声
        noise = (random.randint(-100, 100) / 1000.0)  # -0.1 到 0.1
        y = 2 * x + 1 + noise
        
        sample = {
            "input": [float(x)],
            "output": [float(y)],
            "timestamp": 1640000000 + i  # 模拟时间戳
        }
        training_data.append(sample)
    
    return training_data

def create_deploy_script(model_config):
    """创建部署脚本"""
    
    script_content = f'''#!/usr/bin/env python3
"""
自动部署脚本
"""

import subprocess
import sys
import time

def deploy_model():
    """部署模型到内核"""
    
    print("🚀 开始部署模型...")
    
    # 1. 创建数据通道
    print("📊 创建数据通道...")
    try:
        result = subprocess.run([
            "python3", "suanzi_deploy.py",
            "--create-channel"
        ], capture_output=True, text=True, cwd="/home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts/")
        
        if result.returncode == 0:
            print("✅ 数据通道创建成功")
        else:
            print(f"❌ 数据通道创建失败: {{result.stderr}}")
            return False
    except Exception as e:
        print(f"❌ 执行失败: {{e}}")
        return False
    
    # 2. 部署模型
    print("🧠 部署模型...")
    model_config = {json.dumps(model_config)}
    
    try:
        result = subprocess.run([
            "python3", "suanzi_deploy.py",
            "--config", "/tmp/demo_model.json",
            "--model-id", "1"
        ], capture_output=True, text=True, cwd="/home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts/")
        
        if result.returncode == 0:
            print("✅ 模型部署成功")
        else:
            print(f"❌ 模型部署失败: {{result.stderr}}")
            return False
    except Exception as e:
        print(f"❌ 执行失败: {{e}}")
        return False
    
    print("✅ 模型部署完成！")
    return True

if __name__ == "__main__":
    deploy_model()
'''
    
    with open("/tmp/deploy_demo.sh", "w") as f:
        f.write(script_content)
    
    os.chmod("/tmp/deploy_demo.sh", 0o755)

def main():
    print("=" * 60)
    print("Suanzi 完整流程验证 - 第一步：创建示例模型")
    print("=" * 60)
    
    # 创建模型配置
    print("\n📝 创建模型配置...")
    model_config = create_simple_model()
    
    # 保存模型配置
    model_path = "/tmp/demo_model.json"
    with open(model_path, "w") as f:
        json.dump(model_config, f, indent=2)
    
    print(f"✅ 模型配置已保存到: {model_path}")
    print(f"   - 输入维度: {model_config['input_size']}")
    print(f"   - 输出维度: {model_config['output_size']}")
    print(f"   - 层数: {model_config['num_layers']}")
    
    # 创建训练数据
    print("\n📊 创建训练数据...")
    training_data = create_training_data()
    
    data_path = "/tmp/training_data.json"
    with open(data_path, "w") as f:
        json.dump(training_data, f, indent=2)
    
    print(f"✅ 训练数据已保存到: {data_path}")
    print(f"   - 样本数量: {len(training_data)}")
    
    # 显示样本示例
    print("\n📋 数据样本示例:")
    for i, sample in enumerate(training_data[:3]):
        print(f"   样本 {{i+1}}: input={{sample['input']}}, output={{sample['output']:.3f}}")
    
    # 创建部署脚本
    print("\n🚀 创建部署脚本...")
    create_deploy_script(model_config)
    print("✅ 部署脚本已创建: /tmp/deploy_demo.sh")
    
    print("\n🎯 下一步操作:")
    print("1. 编译内核模块（如果还未编译）:")
    print("   cd /home/wangyuexiang/kernel")
    print("   make O=out -j$(nproc) drivers/suanzi/built-in.a")
    print("   make O=out -j$(nproc)")
    print("")
    print("2. 加载内核模块:")
    print("   sudo insmod /home/wangyuexiang/kernel/out/drivers/suanzi/suanzi.ko")
    print("")
    print("3. 运行部署脚本:")
    print("   /tmp/deploy_demo.sh")
    print("")
    print("4. 启动数据收集:")
    print("   python3 /home/wangyuexiang/kernel/drivers/suanzi/test/test_data_flow.py")
    
    print("\n✅ 第一步完成！")

if __name__ == "__main__":
    main()