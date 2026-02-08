#!/usr/bin/env python3
"""
Suanzi TensorFlow 端到端示例
演示完整的训练 → 量化 → 部署流程（类似 LiteFlow）
"""

import numpy as np
import os
import sys

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

def train_simple_model():
    """训练一个简单的神经网络模型（类似 LiteFlow 的 Aurora）"""
    try:
        import tensorflow as tf
    except ImportError:
        print("Error: TensorFlow not installed")
        print("Install: pip install tensorflow")
        sys.exit(1)

    print("=" * 60)
    print("Step 1: Training TensorFlow Model")
    print("=" * 60)

    # 创建训练数据（简单的回归任务）
    print("\nGenerating training data...")
    dataset_x = np.array([
        [10, 20, 30, 40],
        [21, 32, 41, 51],
        [33, 43, 53, 62],
        [41, 50, 60, 70],
        [20, 29, 39, 53],
        [15, 25, 35, 45],
        [30, 40, 50, 60],
        [25, 35, 45, 55],
    ]).astype(np.float32)

    dataset_y = np.array([
        25.0,  # avg of [10,20,30,40]
        36.25,
        47.75,
        55.25,
        35.25,
        30.0,
        45.0,
        38.75,
    ]).astype(np.float32)

    print(f"  Training samples: {len(dataset_x)}")
    print(f"  Input shape: {dataset_x.shape}")
    print(f"  Output shape: {dataset_y.shape}")

    # 创建模型
    print("\nBuilding model...")
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(4,)),
        tf.keras.layers.Dense(8, activation='relu', name='fc1'),
        tf.keras.layers.Dense(4, activation='relu', name='fc2'),
        tf.keras.layers.Dense(1, name='output')
    ])

    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )

    print("\nModel architecture:")
    model.summary()

    # 训练模型
    print("\nTraining model...")
    history = model.fit(
        dataset_x, dataset_y,
        epochs=500,
        batch_size=4,
        verbose=0
    )

    final_loss = history.history['loss'][-1]
    final_mae = history.history['mae'][-1]
    print(f"  ✓ Training completed")
    print(f"  Final loss: {final_loss:.4f}")
    print(f"  Final MAE: {final_mae:.4f}")

    # 测试模型
    print("\nTesting model...")
    test_input = dataset_x[:3]
    predictions = model.predict(test_input, verbose=0)

    print("  Test results:")
    for i, (inp, pred, true) in enumerate(zip(test_input, predictions, dataset_y[:3])):
        print(f"    Input: {inp} → Pred: {pred[0]:.2f}, True: {true:.2f}, Error: {abs(pred[0]-true):.2f}")

    # 保存模型
    output_dir = "/tmp/suanzi_tf_model"
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nSaving model to: {output_dir}")
    tf.saved_model.save(model, output_dir)

    # 保存代表性数据集（用于量化校准）
    np.save(os.path.join(output_dir, "calibration_data.npy"), dataset_x)

    print(f"  ✓ Model saved")

    return output_dir, dataset_x


def quantize_model(model_dir, calibration_data):
    """量化模型"""
    print("\n" + "=" * 60)
    print("Step 2: Quantizing Model")
    print("=" * 60)

    from suanzi.tflite_converter import TFLiteConverter

    converter = TFLiteConverter()

    tflite_path = os.path.join(model_dir, "model_quantized.tflite")

    print(f"\nConverting to TFLite with INT8 quantization...")
    converter.convert_from_saved_model(
        model_dir,
        tflite_path,
        quantize=True,
        representative_dataset=calibration_data
    )

    # 测试量化后的模型
    print("\nTesting quantized model...")
    test_input = calibration_data[:1].astype(np.float32)
    output = converter.test_tflite_inference(tflite_path, test_input)

    print(f"  Test input: {test_input[0]}")
    print(f"  Quantized output: {output[0]}")

    return tflite_path


def deploy_to_kernel(model_dir, model_id=1):
    """部署到内核"""
    print("\n" + "=" * 60)
    print("Step 3: Deploying to Kernel")
    print("=" * 60)

    from suanzi.tf_loader import TensorFlowModelLoader
    from suanzi.quantizer import Quantizer

    # 加载模型
    print("\nLoading TensorFlow model...")
    loader = TensorFlowModelLoader()
    loader.load_saved_model(model_dir)

    # 转换为 Suanzi 格式
    print("\nConverting to Suanzi format...")
    suanzi_model = loader.convert_to_suanzi_format()

    print(f"  Model name: {suanzi_model['name']}")
    print(f"  Input size: {suanzi_model['input_size']}")
    print(f"  Output size: {suanzi_model['output_size']}")
    print(f"  Layers: {suanzi_model['num_layers']}")

    for i, layer in enumerate(suanzi_model['layers']):
        print(f"    Layer {i}: {layer['name']} ({layer['type']})", end='')
        if 'input_size' in layer:
            print(f" {layer['input_size']} → {layer['output_size']}")
        else:
            print()

    # 提取和量化权重
    print("\nExtracting and quantizing weights...")
    weights = loader.extract_weights()
    quantizer = Quantizer()

    quantized_weights = {}
    total_params = 0

    for layer_name, w in weights.items():
        if w['weights'] is not None:
            q_w = quantizer.quantize_fp32_to_fixed(w['weights'], "Q8_8")
            quantized_weights[f"{layer_name}_weights"] = q_w
            total_params += q_w.size

            print(f"  {layer_name} weights: {w['weights'].shape} → {q_w.shape} (Q8.8)")

        if w['bias'] is not None:
            q_b = quantizer.quantize_fp32_to_fixed(w['bias'], "Q8_8")
            quantized_weights[f"{layer_name}_bias"] = q_b
            total_params += q_b.size

            print(f"  {layer_name} bias: {w['bias'].shape} → {q_b.shape} (Q8.8)")

    print(f"\n  ✓ Total parameters: {total_params}")
    print(f"  ✓ Memory usage: {total_params * 2} bytes ({total_params * 2 / 1024:.2f} KB)")

    # 部署到内核
    print("\nDeploying to kernel...")
    print("  Note: Actual kernel deployment requires:")
    print("    1. Suanzi kernel module loaded (insmod suanzi_nnos.ko)")
    print("    2. Netlink communication implementation")
    print("    3. BPF program to use the model")

    print("\n  ✓ Model ready for deployment")

    return suanzi_model, quantized_weights


def generate_bpf_program(suanzi_model, quantized_weights, output_path):
    """生成 BPF 程序（类似 LiteFlow 的 snapshot generation）"""
    print("\n" + "=" * 60)
    print("Step 4: Generating BPF Program")
    print("=" * 60)

    from suanzi.bpf_generator import BPFProgramGenerator

    print(f"\nGenerating BPF program for model: {suanzi_model['name']}")

    # 使用 BPF 生成器
    generator = BPFProgramGenerator()
    generator.generate_inference_program(suanzi_model, quantized_weights, output_path)

    return output_path


def main():
    """主函数：完整的端到端流程"""
    print("\n" + "=" * 60)
    print("Suanzi TensorFlow End-to-End Example")
    print("(Similar to LiteFlow workflow)")
    print("=" * 60)

    # 步骤 1: 训练模型
    model_dir, calibration_data = train_simple_model()

    # 步骤 2: 量化模型
    tflite_path = quantize_model(model_dir, calibration_data)

    # 步骤 3: 部署到内核
    suanzi_model, quantized_weights = deploy_to_kernel(model_dir)

    # 步骤 4: 生成 BPF 程序
    bpf_path = os.path.join(model_dir, "inference.bpf.c")
    generate_bpf_program(suanzi_model, quantized_weights, bpf_path)

    # 总结
    print("\n" + "=" * 60)
    print("✓ End-to-End Pipeline Completed!")
    print("=" * 60)
    print(f"\nGenerated files:")
    print(f"  TensorFlow SavedModel: {model_dir}/")
    print(f"  TFLite quantized model: {tflite_path}")
    print(f"  BPF program: {bpf_path}")
    print(f"\nModel info:")
    print(f"  Input: {suanzi_model['input_size']} dimensions")
    print(f"  Output: {suanzi_model['output_size']} dimensions")
    print(f"  Layers: {suanzi_model['num_layers']}")
    print(f"  Parameters: {sum(w.size for w in quantized_weights.values())}")

    print(f"\nTo use this model:")
    print(f"  1. Load Suanzi kernel module:")
    print(f"     sudo insmod /path/to/suanzi_nnos.ko")
    print(f"  2. Deploy model to kernel (when Netlink is implemented)")
    print(f"  3. Compile and load BPF program")
    print(f"  4. Start inference!")


if __name__ == '__main__':
    main()
