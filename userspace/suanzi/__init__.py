"""
suanzi - eBPF-based Neural Network Infrastructure
Model definition DSL for neural networks
"""

class Layer:
    """Base class for neural network layers"""
    def __init__(self, input_size=None, output_size=None, name=None):
        self.input_size = input_size
        self.output_size = output_size
        self.name = name or self.__class__.__name__.lower()
        self.params = {}

    def validate(self):
        """Validate layer configuration"""
        return True

    def get_code(self, idx):
        """Generate C code for this layer"""
        raise NotImplementedError


class Linear(Layer):
    """Linear (fully connected) layer"""
    def __init__(self, input_size, output_size, bias=True, name=None):
        super().__init__(input_size, output_size, name)
        self.has_bias = bias
        self.layer_type = "SUANZI_LAYER_LINEAR"

    def validate(self):
        if self.input_size <= 0 or self.output_size <= 0:
            raise ValueError("Input and output sizes must be positive")
        return True


class ReLU(Layer):
    """ReLU activation layer"""
    def __init__(self, input_size, name=None):
        super().__init__(input_size, input_size, name)
        self.layer_type = "SUANZI_LAYER_RELU"


class LeakyReLU(Layer):
    """LeakyReLU activation layer"""
    def __init__(self, input_size, alpha=0.01, name=None):
        super().__init__(input_size, input_size, name)
        self.alpha = alpha
        self.layer_type = "SUANZI_LAYER_LEAKY_RELU"


class ElementwiseAdd(Layer):
    """Elementwise addition layer"""
    def __init__(self, input_size, name=None):
        super().__init__(input_size, input_size, name)
        self.layer_type = "SUANZI_LAYER_ELEMWISE_ADD"


class ElementwiseMul(Layer):
    """Elementwise multiplication layer"""
    def __init__(self, input_size, name=None):
        super().__init__(input_size, input_size, name)
        self.layer_type = "SUANZI_LAYER_ELEMWISE_MUL"


class PoolMax1D(Layer):
    """1D max pooling layer"""
    def __init__(self, input_size, window=2, stride=None, name=None):
        output_size = input_size // window
        stride = stride or window
        super().__init__(input_size, output_size, name)
        self.window = window
        self.stride = stride
        self.layer_type = "SUANZI_LAYER_POOL_MAX_1D"


class PoolAvg1D(Layer):
    """1D average pooling layer"""
    def __init__(self, input_size, window=2, stride=None, name=None):
        output_size = input_size // window
        stride = stride or window
        super().__init__(input_size, output_size, name)
        self.window = window
        self.stride = stride
        self.layer_type = "SUANZI_LAYER_POOL_AVG_1D"


class Quant(Layer):
    """Quantization layer"""
    def __init__(self, input_size, scale=1.0, zero_point=0, name=None):
        super().__init__(input_size, input_size, name)
        self.scale = scale
        self.zero_point = zero_point
        self.layer_type = "SUANZI_LAYER_QUANT"


class Dequant(Layer):
    """Dequantization layer"""
    def __init__(self, input_size, scale=1.0, zero_point=0, name=None):
        super().__init__(input_size, input_size, name)
        self.scale = scale
        self.zero_point = zero_point
        self.layer_type = "SUANZI_LAYER_DEQUANT"


class Model:
    """Neural network model"""

    def __init__(self, name="model", model_id=None):
        self.name = name
        self.model_id = model_id
        self.layers = []
        self.input_size = None
        self.output_size = None

    def add(self, layer):
        """Add a layer to the model"""
        if self.layers:
            prev_layer = self.layers[-1]
            if layer.input_size is None:
                layer.input_size = prev_layer.output_size
            elif layer.input_size != prev_layer.output_size:
                raise ValueError(
                    f"Layer input size mismatch: {layer.input_size} vs {prev_layer.output_size}"
                )
        else:
            if layer.input_size is None:
                raise ValueError("First layer must specify input_size")
            self.input_size = layer.input_size

        layer.validate()
        self.layers.append(layer)
        self.output_size = layer.output_size
        return self

    def validate(self):
        """Validate the entire model"""
        if not self.layers:
            raise ValueError("Model has no layers")

        for i, layer in enumerate(self.layers):
            if not layer.validate():
                raise ValueError(f"Layer {i} ({layer.name}) validation failed")

        return True

    def summary(self):
        """Print model summary"""
        print(f"Model: {self.name}")
        print(f"Input size: {self.input_size}")
        print(f"Output size: {self.output_size}")
        print(f"Number of layers: {len(self.layers)}")
        print("\nLayers:")
        for i, layer in enumerate(self.layers):
            print(
                f"  {i}: {layer.name} ({layer.layer_type}) "
                f"{layer.input_size} -> {layer.output_size}"
            )

    def get_config(self):
        """Get model configuration for code generation"""
        return {
            "name": self.name,
            "model_id": self.model_id,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "num_layers": len(self.layers),
            "layers": [
                {
                    "name": layer.name,
                    "type": layer.layer_type,
                    "input_size": layer.input_size,
                    "output_size": layer.output_size,
                    "params": getattr(layer, "params", {}),
                }
                for layer in self.layers
            ],
        }

    def save(self, path):
        """Save model to file"""
        import json

        config = self.get_config()
        with open(path, "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, path):
        """Load model from file"""
        import json

        with open(path) as f:
            config = json.load(f)

        model = cls(config["name"], config.get("model_id"))
        model.input_size = config["input_size"]
        model.output_size = config["output_size"]

        # Recreate layers from config
        layer_map = {
            "SUANZI_LAYER_LINEAR": Linear,
            "SUANZI_LAYER_RELU": ReLU,
            "SUANZI_LAYER_LEAKY_RELU": LeakyReLU,
            "SUANZI_LAYER_ELEMWISE_ADD": ElementwiseAdd,
            "SUANZI_LAYER_ELEMWISE_MUL": ElementwiseMul,
            "SUANZI_LAYER_POOL_MAX_1D": PoolMax1D,
            "SUANZI_LAYER_POOL_AVG_1D": PoolAvg1D,
            "SUANZI_LAYER_QUANT": Quant,
            "SUANZI_LAYER_DEQUANT": Dequant,
        }

        for layer_config in config["layers"]:
            layer_class = layer_map.get(layer_config["type"])
            if layer_class:
                # Create layer with basic parameters
                layer = layer_class(
                    input_size=layer_config["input_size"],
                    output_size=layer_config["output_size"],
                    name=layer_config["name"],
                )
                model.layers.append(layer)

        return model