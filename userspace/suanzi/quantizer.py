"""
suanzi quantizer
Fixed-point quantization utilities
"""

import numpy as np


class Quantizer:
    """Fixed-point quantization utilities"""

    Q_FORMATS = {
        "Q8_8": {"frac_bits": 8, "int_bits": 8, "dtype": np.int16},
        "Q4_12": {"frac_bits": 12, "int_bits": 4, "dtype": np.int16},
        "Q16_16": {"frac_bits": 16, "int_bits": 16, "dtype": np.int32},
    }

    @staticmethod
    def quantize_fp32_to_fixed(arr, qfmt="Q8_8"):
        """Quantize float32 array to fixed-point"""

        if qfmt not in Quantizer.Q_FORMATS:
            raise ValueError(f"Unsupported Q format: {qfmt}")

        fmt_info = Quantizer.Q_FORMATS[qfmt]
        scale = 1 << fmt_info["frac_bits"]
        quantized = (arr * scale).astype(fmt_info["dtype"])

        return quantized

    @staticmethod
    def dequantize_fixed_to_fp32(arr, qfmt="Q8_8"):
        """Dequantize fixed-point array to float32"""

        if qfmt not in Quantizer.Q_FORMATS:
            raise ValueError(f"Unsupported Q format: {qfmt}")

        fmt_info = Quantizer.Q_FORMATS[qfmt]
        scale = 1 << fmt_info["frac_bits"]
        dequantized = arr.astype(np.float32) / scale

        return dequantized

    @staticmethod
    def symmetric_quantize(arr, num_bits=8, calibration_data=None):
        """Symmetric quantization (zero-point = 0)"""

        max_val = np.max(np.abs(arr))

        if max_val == 0:
            return np.zeros_like(arr, dtype=np.int16), 1.0

        qmax = (1 << (num_bits - 1)) - 1
        scale = max_val / qmax

        quantized = (arr / scale).astype(np.int16)

        return quantized, scale

    @staticmethod
    def asymmetric_quantize(arr, num_bits=8):
        """Asymmetric quantization with zero-point"""

        min_val = np.min(arr)
        max_val = np.max(arr)

        qmin = -(1 << (num_bits - 1))
        qmax = (1 << (num_bits - 1)) - 1

        scale = (max_val - min_val) / (qmax - qmin) if max_val != min_val else 1.0
        zero_point = qmin - min_val / scale

        quantized = (arr / scale + zero_point).astype(np.int16)
        quantized = np.clip(quantized, qmin, qmax)

        return quantized, scale, zero_point

    @staticmethod
    def quantize_linear_layer(weights, bias, qfmt="Q8_8"):
        """Quantize a linear layer (weights + bias)"""

        q_weights = Quantizer.quantize_fp32_to_fixed(weights, qfmt)
        q_bias = Quantizer.quantize_fp32_to_fixed(bias, qfmt)

        return q_weights, q_bias

    @staticmethod
    def calculate_quantization_error(original, quantized, dequantized):
        """Calculate quantization error metrics"""

        mse = np.mean((original - dequantized) ** 2)
        mae = np.mean(np.abs(original - dequantized))
        max_error = np.max(np.abs(original - dequantized))

        return {
            "mse": float(mse),
            "mae": float(mae),
            "max_error": float(max_error),
        }


def quantize_model_weights(model_dict, qfmt="Q8_8"):
    """Quantize all weights in a model dictionary"""

    quantized_model = model_dict.copy()

    for layer in quantized_model.get("layers", []):
        if layer["type"] == "SUANZI_LAYER_LINEAR":
            # Placeholder: In real implementation, load actual weights
            # and quantize them here
            params = layer.get("params", {})

            weights_shape = params.get("weights_shape", [])
            bias_shape = params.get("bias_shape", [])

            if weights_shape and bias_shape:
                # Create dummy weights for demonstration
                dummy_weights = np.random.randn(*weights_shape).astype(np.float32)
                dummy_bias = np.random.randn(*bias_shape).astype(np.float32)

                # Quantize
                q_weights, q_bias = Quantizer.quantize_linear_layer(
                    dummy_weights, dummy_bias, qfmt
                )

                # Store quantization info
                params["qfmt"] = qfmt
                params["scale"] = 1.0  # Placeholder
                params["zero_point"] = 0

    return quantized_model