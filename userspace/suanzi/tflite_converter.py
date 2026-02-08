"""
Suanzi TFLite Converter
将 TensorFlow 模型转换为 TFLite 并量化
"""

import numpy as np
import os


class TFLiteConverter:
    """TFLite 转换器"""

    def __init__(self):
        self.tflite_model = None
        self.interpreter = None

    def convert_from_saved_model(self, saved_model_dir, output_path,
                                 quantize=True, representative_dataset=None):
        """
        从 SavedModel 转换为 TFLite

        Args:
            saved_model_dir: SavedModel 目录
            output_path: 输出 .tflite 文件路径
            quantize: 是否量化
            representative_dataset: 代表性数据集用于量化校准

        Returns:
            output_path: 输出文件路径
        """
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow not installed")

        print(f"Converting SavedModel to TFLite...")
        print(f"  Input: {saved_model_dir}")
        print(f"  Output: {output_path}")
        print(f"  Quantize: {quantize}")

        # 创建转换器
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

        if quantize:
            print("  Applying quantization...")

            # 使用动态范围量化（更简单，不需要校准数据集）
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

            # 如果提供了代表性数据集，尝试使用 INT8 量化
            if representative_dataset is not None:
                print(f"  Attempting full INT8 quantization with {len(representative_dataset)} calibration samples...")

                def representative_data_gen():
                    for data in representative_dataset:
                        # 确保数据有正确的形状 (batch_size=1, features)
                        if len(data.shape) == 1:
                            data = np.expand_dims(data, axis=0)
                        yield [data.astype(np.float32)]

                converter.representative_dataset = representative_data_gen
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8

        # 转换（带错误处理）
        try:
            self.tflite_model = converter.convert()
        except Exception as e:
            if quantize and representative_dataset is not None:
                print(f"  Warning: Full INT8 quantization failed: {e}")
                print(f"  Falling back to dynamic range quantization...")

                # 重新创建转换器，只使用动态范围量化
                converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                self.tflite_model = converter.convert()
            else:
                raise

        # 保存
        with open(output_path, 'wb') as f:
            f.write(self.tflite_model)

        print(f"✓ TFLite model saved: {output_path}")
        print(f"  Size: {len(self.tflite_model)} bytes ({len(self.tflite_model)/1024:.2f} KB)")

        return output_path

    def load_tflite_model(self, tflite_path):
        """加载 TFLite 模型"""
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow not installed")

        print(f"Loading TFLite model from: {tflite_path}")

        # 创建解释器
        self.interpreter = tf.lite.Interpreter(model_path=tflite_path)
        self.interpreter.allocate_tensors()

        # 获取输入输出信息
        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()

        print(f"✓ TFLite model loaded")
        print(f"  Input: {input_details[0]['shape']}, dtype: {input_details[0]['dtype']}")
        print(f"  Output: {output_details[0]['shape']}, dtype: {output_details[0]['dtype']}")

        return self.interpreter

    def extract_tflite_weights(self, tflite_path):
        """
        从 TFLite 模型提取权重

        Args:
            tflite_path: .tflite 文件路径

        Returns:
            weights_dict: 权重字典
        """
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow not installed")

        # 加载模型
        if self.interpreter is None:
            self.load_tflite_model(tflite_path)

        # 获取所有张量
        tensor_details = self.interpreter.get_tensor_details()

        weights_dict = {}

        for tensor in tensor_details:
            tensor_idx = tensor['index']
            tensor_name = tensor['name']
            tensor_shape = tensor['shape']

            # 只提取权重张量（通常包含 'weight' 或 'bias'）
            if 'weight' in tensor_name.lower() or 'bias' in tensor_name.lower() or 'kernel' in tensor_name.lower():
                try:
                    tensor_data = self.interpreter.get_tensor(tensor_idx)
                    weights_dict[tensor_name] = {
                        'data': tensor_data,
                        'shape': tensor_shape,
                        'dtype': tensor['dtype'].__name__,
                        'quantization': tensor.get('quantization', None)
                    }
                    print(f"  Extracted: {tensor_name}, shape: {tensor_shape}, dtype: {tensor['dtype']}")
                except Exception as e:
                    print(f"  Warning: Could not extract {tensor_name}: {e}")

        return weights_dict

    def test_tflite_inference(self, tflite_path, test_input):
        """
        测试 TFLite 模型推理

        Args:
            tflite_path: .tflite 文件路径
            test_input: 测试输入数据

        Returns:
            output: 推理输出
        """
        if self.interpreter is None:
            self.load_tflite_model(tflite_path)

        # 获取输入输出索引
        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()

        # 设置输入
        self.interpreter.set_tensor(input_details[0]['index'], test_input)

        # 执行推理
        self.interpreter.invoke()

        # 获取输出
        output = self.interpreter.get_tensor(output_details[0]['index'])

        return output


def convert_to_tflite(saved_model_dir, output_path, quantize=True, calibration_data=None):
    """
    便捷函数：转换为 TFLite

    Args:
        saved_model_dir: SavedModel 目录
        output_path: 输出路径
        quantize: 是否量化
        calibration_data: 校准数据

    Returns:
        output_path: 输出文件路径
    """
    converter = TFLiteConverter()
    return converter.convert_from_saved_model(
        saved_model_dir, output_path,
        quantize=quantize,
        representative_dataset=calibration_data
    )


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 3:
        print("Usage: python tflite_converter.py <saved_model_dir> <output.tflite>")
        sys.exit(1)

    saved_model_dir = sys.argv[1]
    output_path = sys.argv[2]

    # 转换
    converter = TFLiteConverter()
    converter.convert_from_saved_model(saved_model_dir, output_path, quantize=True)

    # 提取权重
    weights = converter.extract_tflite_weights(output_path)
    print(f"\nExtracted {len(weights)} weight tensors")
