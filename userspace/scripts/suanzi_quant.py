#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""
suanzi quantization tool
Quantize floating-point models to fixed-point format
"""

import argparse
import json
import numpy as np
from pathlib import Path


class Quantizer:
    """Fixed-point quantization utilities"""

    @staticmethod
    def quantize_fp32_to_q8_8(arr):
        """Quantize float32 to Q8.8 fixed-point"""
        scale = 1 << 8
        return (arr * scale).astype(np.int16)

    @staticmethod
    def dequantize_q8_8(arr):
        """Dequantize Q8.8 to float32"""
        scale = 1 << 8
        return arr.astype(np.float32) / scale

    @staticmethod
    def quantize_fp32_to_q4_12(arr):
        """Quantize float32 to Q4.12 fixed-point"""
        scale = 1 << 12
        return (arr * scale).astype(np.int16)

    @staticmethod
    def quantize_weights(weights, qfmt="Q8_8"):
        """Quantize weight matrix to specified format"""

        if qfmt == "Q8_8":
            return Quantizer.quantize_fp32_to_q8_8(weights)
        elif qfmt == "Q4_12":
            return Quantizer.quantize_fp32_to_q4_12(weights)
        else:
            raise ValueError(f"Unsupported quantization format: {qfmt}")

    @staticmethod
    def quantize_bias(bias, qfmt="Q8_8"):
        """Quantize bias vector to int32"""

        if qfmt == "Q8_8":
            scale = 1 << 8
            return (bias * scale).astype(np.int32)
        elif qfmt == "Q4_12":
            scale = 1 << 12
            return (bias * scale).astype(np.int32)
        else:
            raise ValueError(f"Unsupported quantization format: {qfmt}")

    @staticmethod
    def calculate_quantization_range(arr, num_bits=8):
        """Calculate optimal scale and zero-point for quantization"""

        min_val = np.min(arr)
        max_val = np.max(arr)

        qmin = -(1 << (num_bits - 1))
        qmax = (1 << (num_bits - 1)) - 1

        scale = (max_val - min_val) / (qmax - qmin)
        zero_point = qmin - min_val / scale

        return scale, zero_point

    @staticmethod
    def symmetric_quantize(arr, num_bits=8):
        """Symmetric quantization (zero_point = 0)"""

        max_val = np.max(np.abs(arr))
        qmax = (1 << (num_bits - 1)) - 1

        scale = max_val / qmax if max_val > 0 else 1.0
        quantized = (arr / scale).astype(np.int16)

        return quantized, scale

    @staticmethod
    def asymmetric_quantize(arr, num_bits=8):
        """Asymmetric quantization with zero-point"""

        scale, zero_point = Quantizer.calculate_quantization_range(arr, num_bits)

        quantized = (arr / scale + zero_point).astype(np.int16)
        quantized = np.clip(quantized, -(1 << (num_bits - 1)), (1 << (num_bits - 1)) - 1)

        return quantized, scale, zero_point


def quantize_model(model_file, output_file, qfmt="Q8_8", data_file=None):
    """Quantize a model from PyTorch/TensorFlow to fixed-point"""

    print(f"Quantizing model: {model_file}")
    print(f"Quantization format: {qfmt}")

    # Load model (placeholder - in real implementation, load from PyTorch/TensorFlow)
    # For now, create dummy weights for demonstration
    model_config = {
        "name": "quantized_model",
        "model_id": 1,
        "input_size": 64,
        "output_size": 16,
        "num_layers": 3,
        "layers": [
            {
                "name": "fc1",
                "type": "SUANZI_LAYER_LINEAR",
                "input_size": 64,
                "output_size": 32,
                "params": {
                    "weights_shape": [32, 64],
                    "bias_shape": [32],
                }
            },
            {
                "name": "relu1",
                "type": "SUANZI_LAYER_RELU",
                "input_size": 32,
                "output_size": 32,
                "params": {}
            },
            {
                "name": "fc2",
                "type": "SUANZI_LAYER_LINEAR",
                "input_size": 32,
                "output_size": 16,
                "params": {
                    "weights_shape": [16, 32],
                    "bias_shape": [16],
                }
            },
        ],
    }

    # Quantize weights (demonstration)
    for layer in model_config["layers"]:
        if layer["type"] == "SUANZI_LAYER_LINEAR":
            weights_shape = layer["params"]["weights_shape"]
            bias_shape = layer["params"]["bias_shape"]

            # Create dummy weights and quantize
            dummy_weights = np.random.randn(*weights_shape).astype(np.float32)
            dummy_bias = np.random.randn(*bias_shape).astype(np.float32)

            quantized_weights = Quantizer.quantize_weights(dummy_weights, qfmt)
            quantized_bias = Quantizer.quantize_bias(dummy_bias, qfmt)

            # Store quantization info
            layer["params"]["qfmt"] = qfmt
            layer["params"]["scale"] = 1.0  # Placeholder
            layer["params"]["zero_point"] = 0

    # Save quantized model
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(model_config, f, indent=2)

    print(f"Quantized model saved to: {output_path}")
    print(f"Number of layers: {len(model_config['layers'])}")

    return 0


def main():
    parser = argparse.ArgumentParser(description="Quantize model for suanzi")
    parser.add_argument("model", help="Model file (PyTorch/TensorFlow)")
    parser.add_argument("-o", "--output", default="quantized_model.json",
                       help="Output quantized model JSON")
    parser.add_argument("-q", "--qfmt", default="Q8_8",
                       choices=["Q8_8", "Q4_12", "Q16_16"],
                       help="Quantization format")
    parser.add_argument("-d", "--data",
                       help="Representative dataset for calibration (optional)")

    args = parser.parse_args()

    return quantize_model(args.model, args.output, args.qfmt, args.data)


if __name__ == "__main__":
    import sys
    sys.exit(main())