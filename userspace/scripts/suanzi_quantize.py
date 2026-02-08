#!/usr/bin/env python3
"""
Suanzi 模型量化工具
将浮点模型转换为 Q8.8 定点格式
"""

import os
import sys
import argparse
import numpy as np
import json
from pathlib import Path

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

class Q8_8Quantizer:
    """
    Q8.8 量化器
    Q8.8 格式: 8位整数部分 + 8位小数部分 = 16位有符号整数
    范围: [-128, 127.99609375]
    精度: 1/256 = 0.00390625
    """
    
    def __init__(self):
        self.scale = 256.0  # 2^8
        self.min_val = -128.0
        self.max_val = 127.99609375
        
    def quantize(self, value):
        """
        将浮点数量化为 Q8.8 格式
        """
        # 裁剪到有效范围
        value = np.clip(value, self.min_val, self.max_val)
        
        # 量化: value * 256 并四舍五入
        quantized = np.round(value * self.scale).astype(np.int16)
        
        return quantized
        
    def dequantize(self, quantized):
        """
        将 Q8.8 格式反量化为浮点数
        """
        return quantized.astype(np.float32) / self.scale
        
    def quantize_array(self, array):
        """量化数组"""
        return self.quantize(array)
        
    def compute_quantization_error(self, original, quantized):
        """计算量化误差"""
        dequantized = self.dequantize(quantized)
        mse = np.mean((original - dequantized) ** 2)
        mae = np.mean(np.abs(original - dequantized))
        max_error = np.max(np.abs(original - dequantized))
        
        return {
            'mse': mse,
            'mae': mae,
            'max_error': max_error,
            'relative_error': mae / (np.abs(original).mean() + 1e-8)
        }

class SuanziQuantizer:
    """Suanzi 量化器"""
    
    def __init__(self, model_file, output_dir="./models"):
        self.model_file = Path(model_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.quantizer = Q8_8Quantizer()
        
        print(f"{Colors.BLUE}Suanzi 模型量化工具{Colors.END}")
        print(f"模型文件: {self.model_file}")
        print(f"输出目录: {self.output_dir}")
        print(f"量化格式: Q8.8 (16-bit signed)")
        print()
        
    def load_model(self):
        """加载模型"""
        print(f"{Colors.BLUE}加载模型...{Colors.END}")
        
        if not self.model_file.exists():
            print(f"{Colors.RED}错误: 模型文件不存在: {self.model_file}{Colors.END}")
            return False
            
        data = np.load(self.model_file, allow_pickle=True)
        
        self.W1 = data['W1']
        self.b1 = data['b1']
        self.W2 = data['W2']
        self.b2 = data['b2']
        self.feature_mean = data['feature_mean']
        self.feature_std = data['feature_std']
        
        print(f"  W1 shape: {self.W1.shape}, range: [{self.W1.min():.4f}, {self.W1.max():.4f}]")
        print(f"  b1 shape: {self.b1.shape}, range: [{self.b1.min():.4f}, {self.b1.max():.4f}]")
        print(f"  W2 shape: {self.W2.shape}, range: [{self.W2.min():.4f}, {self.W2.max():.4f}]")
        print(f"  b2 shape: {self.b2.shape}, range: [{self.b2.min():.4f}, {self.b2.max():.4f}]")
        print(f"{Colors.GREEN}✓ 模型加载完成{Colors.END}\n")
        
        return True
        
    def quantize_model(self):
        """量化模型"""
        print(f"{Colors.BLUE}量化模型...{Colors.END}")
        
        # 量化权重和偏置
        self.W1_q = self.quantizer.quantize_array(self.W1)
        self.b1_q = self.quantizer.quantize_array(self.b1)
        self.W2_q = self.quantizer.quantize_array(self.W2)
        self.b2_q = self.quantizer.quantize_array(self.b2)
        
        # 计算量化误差
        errors = {
            'W1': self.quantizer.compute_quantization_error(self.W1, self.W1_q),
            'b1': self.quantizer.compute_quantization_error(self.b1, self.b1_q),
            'W2': self.quantizer.compute_quantization_error(self.W2, self.W2_q),
            'b2': self.quantizer.compute_quantization_error(self.b2, self.b2_q),
        }
        
        print(f"  量化误差:")
        for name, error in errors.items():
            print(f"    {name}: MAE={error['mae']:.6f}, "
                  f"Max={error['max_error']:.6f}, "
                  f"Relative={error['relative_error']*100:.2f}%")
        
        print(f"{Colors.GREEN}✓ 量化完成{Colors.END}\n")
        
        return True
        
    def save_quantized_model(self, filename="qos_classifier_q8_8.npz"):
        """保存量化模型"""
        output_file = self.output_dir / filename
        
        np.savez(
            output_file,
            W1_q=self.W1_q,
            b1_q=self.b1_q,
            W2_q=self.W2_q,
            b2_q=self.b2_q,
            feature_mean=self.feature_mean,
            feature_std=self.feature_std,
            model_config={
                'input_dim': 4,
                'hidden_dim': 16,
                'output_dim': 2,
                'quantization': 'Q8.8',
                'scale': 256
            }
        )
        
        print(f"{Colors.GREEN}✓ 量化模型已保存: {output_file}{Colors.END}")
        
        # 保存为二进制格式 (用于内核加载)
        bin_file = self.output_dir / filename.replace('.npz', '.bin')
        with open(bin_file, 'wb') as f:
            # 写入权重: W1, b1, W2, b2 (按顺序)
            self.W1_q.astype(np.int16).tofile(f)
            self.b1_q.astype(np.int16).tofile(f)
            self.W2_q.astype(np.int16).tofile(f)
            self.b2_q.astype(np.int16).tofile(f)
        
        print(f"{Colors.GREEN}✓ 二进制权重已保存: {bin_file}{Colors.END}")
        
        # 保存为 JSON (便于查看)
        json_file = self.output_dir / filename.replace('.npz', '.json')
        model_dict = {
            'W1_q': self.W1_q.tolist(),
            'b1_q': self.b1_q.tolist(),
            'W2_q': self.W2_q.tolist(),
            'b2_q': self.b2_q.tolist(),
            'feature_mean': self.feature_mean.tolist(),
            'feature_std': self.feature_std.tolist(),
            'model_config': {
                'input_dim': 4,
                'hidden_dim': 16,
                'output_dim': 2,
                'quantization': 'Q8.8',
                'scale': 256
            }
        }
        
        with open(json_file, 'w') as f:
            json.dump(model_dict, f, indent=2)
        
        print(f"{Colors.GREEN}✓ JSON 模型已保存: {json_file}{Colors.END}")
        
        return True
        
    def print_quantized_info(self):
        """打印量化信息"""
        print(f"\n{Colors.BLUE}量化模型信息:{Colors.END}")
        print(f"  格式: Q8.8 (16-bit signed)")
        print(f"  范围: [-128, 127.996]")
        print(f"  精度: 1/256 = 0.00391")
        
        total_params = (
            self.W1_q.size + self.b1_q.size +
            self.W2_q.size + self.b2_q.size
        )
        total_bytes = total_params * 2  # 2 bytes per int16
        
        print(f"  总参数数: {total_params}")
        print(f"  模型大小: {total_bytes} 字节 ({total_bytes/1024:.2f} KB)")
        print(f"  权重形状:")
        print(f"    W1_q: {self.W1_q.shape}")
        print(f"    b1_q: {self.b1_q.shape}")
        print(f"    W2_q: {self.W2_q.shape}")
        print(f"    b2_q: {self.b2_q.shape}")

def main():
    parser = argparse.ArgumentParser(description='Suanzi 模型量化工具')
    parser.add_argument('-m', '--model', required=True,
                       help='模型文件 (.npz)')
    parser.add_argument('-o', '--output', default='./models',
                       help='输出目录 (默认: ./models)')
    
    args = parser.parse_args()
    
    quantizer = SuanziQuantizer(
        model_file=args.model,
        output_dir=args.output
    )
    
    # 加载模型
    if not quantizer.load_model():
        return 1
    
    # 量化模型
    if not quantizer.quantize_model():
        return 1
    
    # 打印量化信息
    quantizer.print_quantized_info()
    
    # 保存量化模型
    if not quantizer.save_quantized_model():
        return 1
    
    print(f"\n{Colors.GREEN}✓ 量化流程完成！{Colors.END}")
    return 0

if __name__ == '__main__':
    sys.exit(main())
