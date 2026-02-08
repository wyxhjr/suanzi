#!/usr/bin/env python3
"""
Suanzi TensorFlow 端到端部署工具
实现类似 LiteFlow 的功能：训练 → 量化 → 部署到内核
"""

import sys
import os
import argparse
import numpy as np

# 添加 suanzi 模块路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from suanzi.tf_loader import TensorFlowModelLoader
from suanzi.tflite_converter import TFLiteConverter
from suanzi.quantizer import Quantizer


class SuanziTFDeployer:
    """Suanzi TensorFlow 部署器"""

    def __init__(self):
        self.tf_loader = TensorFlowModelLoader()
        self.tflite_converter = TFLiteConverter()
        self.quantizer = Quantizer()

    def deploy_tensorflow_model(self, model_path, model_id=1,
                                use_tflite=False, qfmt="Q8_8"):
        """
        部署 TensorFlow 模型到 Suanzi 内核

        Args:
            model_path: TensorFlow SavedModel 或 .h5 文件路径
            model_id: 模型 ID
            use_tflite: 是否使用 TFLite 量化
            qfmt: 量化格式 (Q8_8, Q4_12, Q16_16)

        Returns:
            success: 是否成功
        """
        print("=" * 60)
        print("Suanzi TensorFlow Model Deployment")
        print("=" * 60)
        print(f"Model path: {model_path}")
        print(f"Model ID: {model_id}")
        print(f"Use TFLite: {use_tflite}")
        print(f"Quantization format: {qfmt}")
        print()

        # 步骤 1: 加载 TensorFlow 模型
        print("[1/5] Loading TensorFlow model...")
        if model_path.endswith('.h5'):
            self.tf_loader.load_keras_model(model_path)
        else:
            self.tf_loader.load_saved_model(model_path)

        # 步骤 2: 转换为 Suanzi 格式
        print("\n[2/5] Converting to Suanzi format...")
        suanzi_model = self.tf_loader.convert_to_suanzi_format()
        print(f"  Model: {suanzi_model['name']}")
        print(f"  Input size: {suanzi_model['input_size']}")
        print(f"  Output size: {suanzi_model['output_size']}")
        print(f"  Layers: {suanzi_model['num_layers']}")

        # 步骤 3: 提取和量化权重
        print("\n[3/5] Extracting and quantizing weights...")
        weights_dict = self.tf_loader.extract_weights()

        quantized_weights = {}
        for layer_name, weights in weights_dict.items():
            print(f"  Quantizing layer: {layer_name}")

            if weights['weights'] is not None:
                q_weights = self.quantizer.quantize_fp32_to_fixed(
                    weights['weights'], qfmt
                )
                quantized_weights[f"{layer_name}_weights"] = q_weights

            if weights['bias'] is not None:
                q_bias = self.quantizer.quantize_fp32_to_fixed(
                    weights['bias'], qfmt
                )
                quantized_weights[f"{layer_name}_bias"] = q_bias

        print(f"  ✓ Quantized {len(quantized_weights)} weight tensors")

        # 步骤 4: 注册模型到内核
        print("\n[4/5] Registering model to kernel...")
        success = self._register_model_to_kernel(suanzi_model, model_id)

        if not success:
            print("  ✗ Model registration failed")
            return False

        # 步骤 5: 加载权重到内核
        print("\n[5/5] Loading weights to kernel...")
        success = self._load_weights_to_kernel(quantized_weights, model_id, qfmt)

        if not success:
            print("  ✗ Weight loading failed")
            return False

        print("\n" + "=" * 60)
        print("✓ Deployment completed successfully!")
        print("=" * 60)
        print(f"\nModel ID {model_id} is now ready for inference in kernel")
        print("You can now load your BPF program to use this model")

        return True

    def _register_model_to_kernel(self, suanzi_model, model_id):
        """通过 Netlink 注册模型到内核"""
        try:
            from suanzi.netlink_client import NetlinkClient

            # 创建 Netlink 客户端
            client = NetlinkClient()

            # 连接到内核
            if not client.connect():
                print(f"  ✗ Failed to connect to kernel module")
                print(f"  Note: Make sure suanzi kernel module is loaded:")
                print(f"    sudo insmod /path/to/suanzi_nnos.ko")
                return False

            # 构建模型配置
            model_config = {
                'input_size': suanzi_model['input_size'],
                'output_size': suanzi_model['output_size'],
                'num_layers': suanzi_model['num_layers'],
                'layers': suanzi_model['layers']
            }

            # 注册模型
            success = client.register_model(model_id, suanzi_model['name'], model_config)

            client.close()

            return success

        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _load_weights_to_kernel(self, quantized_weights, model_id, qfmt):
        """通过 Netlink 加载权重到内核"""
        try:
            from suanzi.netlink_client import NetlinkClient
            import numpy as np

            # 创建 Netlink 客户端
            client = NetlinkClient()

            if not client.connect():
                print(f"  ✗ Failed to connect to kernel module")
                return False

            # 加载每个层的权重
            model_config = self.tf_loader.convert_to_suanzi_format()
            weight_blob = client.build_weight_blob(model_config, quantized_weights, qfmt)

            success = client.load_weights(model_id, "model_blob", weight_blob)
            if not success:
                client.close()
                return False

            print(f"  ✓ Loaded weight blob ({len(weight_blob)} bytes)")

            client.close()
            return True

        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    parser = argparse.ArgumentParser(
        description='Deploy TensorFlow model to Suanzi kernel'
    )
    parser.add_argument('model_path', help='Path to TensorFlow SavedModel or .h5 file')
    parser.add_argument('--model-id', type=int, default=1, help='Model ID (default: 1)')
    parser.add_argument('--tflite', action='store_true', help='Use TFLite quantization')
    parser.add_argument('--qfmt', default='Q8_8', choices=['Q8_8', 'Q4_12', 'Q16_16'],
                       help='Quantization format (default: Q8_8)')
    parser.add_argument('--test', action='store_true', help='Test mode (no kernel deployment)')

    args = parser.parse_args()

    # 检查模型路径
    if not os.path.exists(args.model_path):
        print(f"Error: Model path not found: {args.model_path}")
        sys.exit(1)

    # 创建部署器
    deployer = SuanziTFDeployer()

    # 部署模型
    if args.test:
        print("Running in test mode (no kernel deployment)\n")
        # 只加载和转换，不部署到内核
        deployer.tf_loader.load_saved_model(args.model_path)
        suanzi_model = deployer.tf_loader.convert_to_suanzi_format()
        weights = deployer.tf_loader.extract_weights()

        print("\nModel conversion successful!")
        print(f"  Layers: {suanzi_model['num_layers']}")
        print(f"  Weights: {len(weights)} layers")

    else:
        success = deployer.deploy_tensorflow_model(
            args.model_path,
            model_id=args.model_id,
            use_tflite=args.tflite,
            qfmt=args.qfmt
        )

        if not success:
            sys.exit(1)


if __name__ == '__main__':
    main()
