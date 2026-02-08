"""
Suanzi TensorFlow Model Loader
加载 TensorFlow/Keras 模型并提取权重
"""

import numpy as np
import json
import os


class TensorFlowModelLoader:
    """TensorFlow 模型加载器"""

    def __init__(self):
        self.model = None
        self.model_info = {}

    def load_saved_model(self, model_path):
        """
        加载 TensorFlow SavedModel 格式

        Args:
            model_path: SavedModel 目录路径

        Returns:
            model_info: 模型信息字典
        """
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow not installed. Run: pip install tensorflow")

        print(f"Loading TensorFlow SavedModel from: {model_path}")

        # 加载模型 - Keras 3 需要使用 TFSMLayer
        try:
            # 尝试直接加载（Keras 2 或 .keras 文件）
            self.model = tf.keras.models.load_model(model_path)
        except ValueError as e:
            if "File format not supported" in str(e) or "SavedModel" in str(e):
                # Keras 3 不支持 SavedModel，使用 TFSMLayer
                print(f"  Using TFSMLayer for Keras 3 compatibility...")

                # 使用 TFSMLayer 包装 SavedModel
                class SavedModelWrapper(tf.keras.Model):
                    def __init__(self, model_path):
                        super().__init__()
                        self.tfsm_layer = tf.keras.layers.TFSMLayer(
                            model_path,
                            call_endpoint='serving_default'
                        )

                    def call(self, inputs):
                        result = self.tfsm_layer(inputs)
                        # TFSMLayer 返回字典，提取输出
                        if isinstance(result, dict):
                            # 获取第一个输出
                            return list(result.values())[0]
                        return result

                self.model = SavedModelWrapper(model_path)

                # 为了提取权重，我们需要加载原始的 SavedModel
                self._saved_model = tf.saved_model.load(model_path)
            else:
                raise

        print(f"Model loaded successfully")
        print(f"Model summary:")
        self.model.summary()

        # 提取模型信息
        self.model_info = self._extract_model_info()

        return self.model_info

    def load_keras_model(self, model_path):
        """
        加载 Keras H5 格式模型

        Args:
            model_path: .h5 文件路径

        Returns:
            model_info: 模型信息字典
        """
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow not installed. Run: pip install tensorflow")

        print(f"Loading Keras model from: {model_path}")

        self.model = tf.keras.models.load_model(model_path)

        print(f"Model loaded successfully")
        self.model.summary()

        self.model_info = self._extract_model_info()

        return self.model_info

    def _extract_model_info(self):
        """提取模型结构信息"""

        # 如果使用了 SavedModel（Keras 3），从 _saved_model 提取信息
        if hasattr(self, '_saved_model'):
            print("  Extracting model info from SavedModel...")

            # 从权重推断层信息
            weights_dict = {}
            if hasattr(self._saved_model, 'trainable_variables'):
                variables = self._saved_model.trainable_variables
            elif hasattr(self._saved_model, 'variables'):
                variables = self._saved_model.variables
            else:
                variables = []

            # 按层组织
            layer_weights = {}
            for var in variables:
                var_name = var.name
                if '/' in var_name:
                    layer_name = var_name.split('/')[0]
                else:
                    layer_name = var_name.split(':')[0]

                if layer_name not in layer_weights:
                    layer_weights[layer_name] = []
                layer_weights[layer_name].append(var)

            # 构建层信息
            layers_info = []
            for i, (layer_name, vars) in enumerate(layer_weights.items()):
                layer_info = {
                    'index': i,
                    'name': layer_name,
                    'type': 'Dense',  # 假设是 Dense 层
                    'config': {},
                    'has_weights': True,
                    'num_weights': len(vars),
                    'weight_shapes': [tuple(v.shape.as_list()) for v in vars]
                }
                layers_info.append(layer_info)

            # 推断输入输出形状
            input_shape = [None, 4]  # 默认值
            output_shape = [None, 1]  # 默认值

            if layers_info:
                # 从第一层推断输入
                first_layer_shapes = layers_info[0]['weight_shapes']
                if first_layer_shapes:
                    input_shape = [None, first_layer_shapes[0][0]]

                # 从最后一层推断输出
                last_layer_shapes = layers_info[-1]['weight_shapes']
                if last_layer_shapes:
                    output_shape = [None, last_layer_shapes[0][1]]

            model_info = {
                'name': 'saved_model',
                'num_layers': len(layers_info),
                'layers': layers_info,
                'input_shape': input_shape,
                'output_shape': output_shape,
            }

            return model_info

        # 标准 Keras 模型
        layers_info = []

        for i, layer in enumerate(self.model.layers):
            layer_info = {
                'index': i,
                'name': layer.name,
                'type': layer.__class__.__name__,
                'config': {}
            }

            # 提取层配置
            if hasattr(layer, 'units'):
                layer_info['config']['units'] = int(layer.units)

            if hasattr(layer, 'activation'):
                activation = layer.activation
                if hasattr(activation, '__name__'):
                    layer_info['config']['activation'] = activation.__name__
                else:
                    layer_info['config']['activation'] = str(activation)

            # 提取输入输出形状
            if hasattr(layer, 'input_shape'):
                layer_info['input_shape'] = [int(d) if d is not None else None
                                             for d in layer.input_shape]

            if hasattr(layer, 'output_shape'):
                layer_info['output_shape'] = [int(d) if d is not None else None
                                              for d in layer.output_shape]

            # 检查是否有权重
            weights = layer.get_weights()
            if weights:
                layer_info['has_weights'] = True
                layer_info['num_weights'] = len(weights)
                layer_info['weight_shapes'] = [w.shape for w in weights]
            else:
                layer_info['has_weights'] = False

            layers_info.append(layer_info)

        model_info = {
            'name': self.model.name,
            'num_layers': len(self.model.layers),
            'layers': layers_info,
            'input_shape': [int(d) if d is not None else None
                           for d in self.model.input_shape],
            'output_shape': [int(d) if d is not None else None
                            for d in self.model.output_shape],
        }

        return model_info

    def extract_weights(self):
        """
        提取所有层的权重

        Returns:
            weights_dict: {layer_name: {'weights': np.array, 'bias': np.array}}
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_saved_model() first.")

        weights_dict = {}

        # 如果使用了 SavedModel（Keras 3），从 _saved_model 提取权重
        if hasattr(self, '_saved_model'):
            print("  Extracting weights from SavedModel...")

            # 尝试多种方式获取变量
            variables = []

            # 方法 1: trainable_variables
            if hasattr(self._saved_model, 'trainable_variables'):
                variables = self._saved_model.trainable_variables
                print(f"    Found {len(variables)} trainable variables")

            # 方法 2: variables
            if not variables and hasattr(self._saved_model, 'variables'):
                variables = self._saved_model.variables
                print(f"    Found {len(variables)} variables")

            # 方法 3: 从 signatures 获取
            if not variables and hasattr(self._saved_model, 'signatures'):
                print("    Trying to extract from signatures...")
                # 获取 serving_default signature
                if 'serving_default' in self._saved_model.signatures:
                    sig = self._saved_model.signatures['serving_default']
                    # 尝试从 signature 的 graph 获取变量
                    if hasattr(sig, 'variables'):
                        variables = sig.variables
                        print(f"    Found {len(variables)} variables from signature")

            # 方法 4: 从 TFSMLayer 获取
            if not variables and hasattr(self.model, 'tfsm_layer'):
                if hasattr(self.model.tfsm_layer, 'variables'):
                    variables = self.model.tfsm_layer.variables
                    print(f"    Found {len(variables)} variables from TFSMLayer")

            if not variables:
                print("  Warning: Could not find variables in SavedModel")
                print(f"  Available attributes: {dir(self._saved_model)}")
                return weights_dict

            # 按层组织权重
            layer_weights = {}
            for var in variables:
                var_name = var.name
                var_value = var.numpy()

                # 解析层名称（例如 "dense/kernel:0" -> "dense"）
                if '/' in var_name:
                    layer_name = var_name.split('/')[0]
                    weight_type = var_name.split('/')[-1].split(':')[0]  # kernel 或 bias
                else:
                    layer_name = var_name.split(':')[0]
                    weight_type = 'weights'

                if layer_name not in layer_weights:
                    layer_weights[layer_name] = {}

                if 'kernel' in weight_type or 'weight' in weight_type:
                    layer_weights[layer_name]['weights'] = var_value
                elif 'bias' in weight_type:
                    layer_weights[layer_name]['bias'] = var_value

            # 转换为标准格式
            for layer_name, weights in layer_weights.items():
                weights_dict[layer_name] = {
                    'weights': weights.get('weights', None),
                    'bias': weights.get('bias', None)
                }

            return weights_dict

        # 标准 Keras 模型
        for layer in self.model.layers:
            weights = layer.get_weights()

            if not weights:
                continue

            layer_weights = {}

            # Dense/Linear 层: [weights, bias]
            if len(weights) >= 2:
                layer_weights['weights'] = weights[0]  # shape: (in_features, out_features)
                layer_weights['bias'] = weights[1]     # shape: (out_features,)
            elif len(weights) == 1:
                layer_weights['weights'] = weights[0]
                layer_weights['bias'] = None

            weights_dict[layer.name] = layer_weights

        return weights_dict

    def save_model_info(self, output_path):
        """保存模型信息到 JSON"""
        if not self.model_info:
            raise ValueError("Model info not available")

        with open(output_path, 'w') as f:
            # 转换 numpy 类型为 Python 原生类型
            json.dump(self.model_info, f, indent=2, default=self._json_serializer)

        print(f"Model info saved to: {output_path}")

    def _json_serializer(self, obj):
        """JSON 序列化辅助函数"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return str(obj)

    def convert_to_suanzi_format(self):
        """
        转换为 Suanzi 模型格式

        Returns:
            suanzi_model: Suanzi 模型配置字典
        """
        if self.model is None:
            raise ValueError("Model not loaded")

        suanzi_layers = []

        # 如果使用了 SavedModel（Keras 3），从权重推断层结构
        if hasattr(self, '_saved_model'):
            print("  Converting SavedModel to Suanzi format...")

            # 从权重推断层结构
            weights_dict = self.extract_weights()

            for i, (layer_name, weights) in enumerate(weights_dict.items()):
                if weights['weights'] is not None:
                    w = weights['weights']
                    suanzi_layer = {
                        'name': layer_name,
                        'index': i,
                        'type': 'Linear',
                        'input_size': int(w.shape[0]),
                        'output_size': int(w.shape[1]),
                        'has_bias': weights['bias'] is not None
                    }
                    suanzi_layers.append(suanzi_layer)

            # 计算整体输入输出大小
            if suanzi_layers:
                input_size = suanzi_layers[0].get('input_size', 0)
                output_size = suanzi_layers[-1].get('output_size', 0)
            else:
                input_size = 0
                output_size = 0

            suanzi_model = {
                'name': 'saved_model',
                'input_size': input_size,
                'output_size': output_size,
                'num_layers': len(suanzi_layers),
                'layers': suanzi_layers
            }

            return suanzi_model

        # 标准 Keras 模型
        for i, layer in enumerate(self.model.layers):
            layer_type = layer.__class__.__name__

            # 跳过 Input 层
            if layer_type == 'InputLayer':
                continue

            suanzi_layer = {
                'name': layer.name,
                'index': i,
            }

            # Dense/Linear 层
            if layer_type == 'Dense':
                weights = layer.get_weights()
                if weights:
                    w = weights[0]  # shape: (in, out)
                    suanzi_layer['type'] = 'Linear'
                    suanzi_layer['input_size'] = int(w.shape[0])
                    suanzi_layer['output_size'] = int(w.shape[1])
                    suanzi_layer['has_bias'] = len(weights) > 1

            # Activation 层
            elif layer_type == 'Activation':
                activation = str(layer.activation.__name__)
                if activation == 'relu':
                    suanzi_layer['type'] = 'ReLU'
                elif activation == 'leaky_relu':
                    suanzi_layer['type'] = 'LeakyReLU'
                else:
                    print(f"Warning: Unsupported activation: {activation}")
                    continue

                # 获取输入输出大小
                if hasattr(layer, 'input_shape') and layer.input_shape:
                    input_size = int(np.prod([d for d in layer.input_shape[1:] if d is not None]))
                    suanzi_layer['input_size'] = input_size
                    suanzi_layer['output_size'] = input_size

            # Dense 层内置激活
            elif layer_type == 'Dense' and hasattr(layer, 'activation'):
                activation_name = layer.activation.__name__
                if activation_name != 'linear':
                    # 需要分离为两层
                    pass

            suanzi_layers.append(suanzi_layer)

        # 计算整体输入输出大小
        if suanzi_layers:
            input_size = suanzi_layers[0].get('input_size', 0)
            output_size = suanzi_layers[-1].get('output_size', 0)
        else:
            input_size = 0
            output_size = 0

        suanzi_model = {
            'name': self.model.name,
            'input_size': input_size,
            'output_size': output_size,
            'num_layers': len(suanzi_layers),
            'layers': suanzi_layers
        }

        return suanzi_model


def load_tensorflow_model(model_path, model_format='saved_model'):
    """
    便捷函数：加载 TensorFlow 模型

    Args:
        model_path: 模型路径
        model_format: 'saved_model' 或 'h5'

    Returns:
        loader: TensorFlowModelLoader 实例
    """
    loader = TensorFlowModelLoader()

    if model_format == 'saved_model':
        loader.load_saved_model(model_path)
    elif model_format == 'h5':
        loader.load_keras_model(model_path)
    else:
        raise ValueError(f"Unsupported format: {model_format}")

    return loader


if __name__ == '__main__':
    # 测试代码
    import sys

    if len(sys.argv) < 2:
        print("Usage: python tf_loader.py <model_path>")
        sys.exit(1)

    model_path = sys.argv[1]

    # 加载模型
    loader = load_tensorflow_model(model_path)

    # 提取权重
    weights = loader.extract_weights()
    print(f"\nExtracted weights from {len(weights)} layers:")
    for name, w in weights.items():
        if w['weights'] is not None:
            print(f"  {name}: weights shape {w['weights'].shape}", end='')
            if w['bias'] is not None:
                print(f", bias shape {w['bias'].shape}")
            else:
                print()

    # 转换为 Suanzi 格式
    suanzi_model = loader.convert_to_suanzi_format()
    print(f"\nSuanzi model format:")
    print(f"  Input size: {suanzi_model['input_size']}")
    print(f"  Output size: {suanzi_model['output_size']}")
    print(f"  Layers: {suanzi_model['num_layers']}")

    # 保存模型信息
    loader.save_model_info('model_info.json')
