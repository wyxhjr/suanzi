#!/usr/bin/env python3
"""
Suanzi 数据收集工具
从 Ring Buffer 读取 eBPF 采样的数据并保存为训练数据集
"""

import os
import sys
import time
import struct
import signal
import argparse
import numpy as np
from datetime import datetime
from pathlib import Path

# 尝试导入 BCC (BPF Compiler Collection)
try:
    from bcc import BPF
    HAS_BCC = True
except ImportError:
    HAS_BCC = False
    print("Warning: BCC not available, will use alternative method")

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

class SuanziCollector:
    """Suanzi 数据收集器"""
    
    def __init__(self, output_dir="./data", max_samples=10000):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_samples = max_samples
        self.samples = []
        self.running = True
        
        # 数据结构定义 (must match eBPF program)
        # struct suanzi_sample {
        #     __u64 timestamp;      // 8 bytes
        #     __u32 model_id;       // 4 bytes
        #     __s16 features[8];    // 16 bytes
        #     __s16 output[2];      // 4 bytes
        #     __u32 label;          // 4 bytes
        #     __u32 context;        // 4 bytes
        # };
        self.sample_format = 'QIHHHHHHHHHHHII'  # Q=u64, I=u32, H=s16
        self.sample_size = struct.calcsize(self.sample_format)
        
        print(f"{Colors.BLUE}Suanzi 数据收集器{Colors.END}")
        print(f"输出目录: {self.output_dir}")
        print(f"最大样本数: {self.max_samples}")
        print(f"样本大小: {self.sample_size} 字节")
        print()
        
    def setup_signal_handlers(self):
        """设置信号处理器"""
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
    def _signal_handler(self, signum, frame):
        """信号处理函数"""
        print(f"\n{Colors.YELLOW}收到信号 {signum}，正在停止...{Colors.END}")
        self.running = False
        
    def collect_from_ringbuf_file(self, ringbuf_path="/sys/fs/bpf/sample_ringbuf"):
        """
        从 Ring Buffer 文件读取数据
        这是一个简化的实现，实际需要使用 libbpf 或 BCC
        """
        print(f"{Colors.YELLOW}注意: 直接从文件读取 Ring Buffer 需要特殊支持{Colors.END}")
        print(f"{Colors.YELLOW}建议使用 BCC 或 libbpf 进行数据收集{Colors.END}")
        print()
        
        if not os.path.exists(ringbuf_path):
            print(f"{Colors.RED}错误: Ring Buffer 文件不存在: {ringbuf_path}{Colors.END}")
            return False
            
        # 这里需要实现实际的 Ring Buffer 读取逻辑
        # 由于直接读取 Ring Buffer 比较复杂，这里提供一个占位实现
        print(f"{Colors.YELLOW}TODO: 实现 Ring Buffer 读取逻辑{Colors.END}")
        return False
        
    def collect_from_bcc(self, bpf_prog_path):
        """
        使用 BCC 从 eBPF 程序收集数据
        """
        if not HAS_BCC:
            print(f"{Colors.RED}错误: BCC 未安装{Colors.END}")
            print("请安装: sudo apt-get install python3-bpfcc")
            return False
            
        print(f"{Colors.GREEN}使用 BCC 收集数据...{Colors.END}")
        
        # TODO: 实现 BCC 数据收集
        print(f"{Colors.YELLOW}TODO: 实现 BCC 数据收集逻辑{Colors.END}")
        return False
        
    def generate_synthetic_data(self):
        """
        生成合成数据用于测试
        模拟网络流量特征和 QoS 标签
        """
        print(f"{Colors.BLUE}生成合成训练数据...{Colors.END}")
        
        np.random.seed(42)
        
        for i in range(self.max_samples):
            # 生成特征 (Q8.8 格式，范围 0-255)
            # Feature 0: Source IP (0-255)
            # Feature 1: Dest IP (0-255)
            # Feature 2: Protocol (6=TCP, 17=UDP)
            # Feature 3: Packet length (0-250)
            
            # 模拟两类流量：
            # Class 0: 低优先级 (小包，随机IP)
            # Class 1: 高优先级 (大包，特定IP范围)
            
            if i % 2 == 0:
                # Class 0: 低优先级
                features = [
                    np.random.randint(0, 128),      # Source IP
                    np.random.randint(0, 128),      # Dest IP
                    6 if np.random.rand() > 0.5 else 17,  # Protocol
                    np.random.randint(20, 100),     # Small packets
                    0, 0, 0, 0  # Padding
                ]
                label = 0
                output = [-50, 50]  # output[0] > output[1]
            else:
                # Class 1: 高优先级
                features = [
                    np.random.randint(128, 256),    # Source IP
                    np.random.randint(128, 256),    # Dest IP
                    6,                               # TCP
                    np.random.randint(100, 250),    # Large packets
                    0, 0, 0, 0  # Padding
                ]
                label = 1
                output = [50, -50]  # output[1] > output[0]
            
            sample = {
                'timestamp': int(time.time() * 1e9),
                'model_id': 1,
                'features': features,
                'output': output,
                'label': label,
                'context': 0
            }
            
            self.samples.append(sample)
            
            if (i + 1) % 1000 == 0:
                print(f"  生成 {i + 1}/{self.max_samples} 样本...")
                
        print(f"{Colors.GREEN}✓ 生成 {len(self.samples)} 个样本{Colors.END}")
        return True
        
    def save_dataset(self, format='npz'):
        """
        保存数据集
        支持格式: npz (NumPy), csv
        """
        if not self.samples:
            print(f"{Colors.RED}错误: 没有数据可保存{Colors.END}")
            return False
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 转换为 NumPy 数组
        features = np.array([s['features'][:4] for s in self.samples], dtype=np.float32)
        labels = np.array([s['label'] for s in self.samples], dtype=np.int32)
        outputs = np.array([s['output'] for s in self.samples], dtype=np.float32)
        
        if format == 'npz':
            output_file = self.output_dir / f"suanzi_data_{timestamp}.npz"
            np.savez(
                output_file,
                features=features,
                labels=labels,
                outputs=outputs,
                metadata={
                    'num_samples': len(self.samples),
                    'num_features': 4,
                    'num_classes': 2,
                    'timestamp': timestamp
                }
            )
            print(f"{Colors.GREEN}✓ 数据已保存: {output_file}{Colors.END}")
            print(f"  样本数: {len(self.samples)}")
            print(f"  特征维度: {features.shape}")
            print(f"  标签分布: Class 0: {np.sum(labels == 0)}, Class 1: {np.sum(labels == 1)}")
            
        elif format == 'csv':
            import csv
            output_file = self.output_dir / f"suanzi_data_{timestamp}.csv"
            with open(output_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['feature0', 'feature1', 'feature2', 'feature3', 'label'])
                for feat, label in zip(features, labels):
                    writer.writerow(list(feat) + [label])
            print(f"{Colors.GREEN}✓ 数据已保存: {output_file}{Colors.END}")
            
        return True
        
    def print_statistics(self):
        """打印数据统计信息"""
        if not self.samples:
            return
            
        features = np.array([s['features'][:4] for s in self.samples], dtype=np.float32)
        labels = np.array([s['label'] for s in self.samples], dtype=np.int32)
        
        print(f"\n{Colors.BLUE}数据统计:{Colors.END}")
        print(f"  总样本数: {len(self.samples)}")
        print(f"  特征维度: {features.shape[1]}")
        print(f"  标签分布:")
        for i in range(2):
            count = np.sum(labels == i)
            pct = count / len(labels) * 100
            print(f"    Class {i}: {count} ({pct:.1f}%)")
        print(f"  特征范围:")
        for i in range(features.shape[1]):
            print(f"    Feature {i}: [{features[:, i].min():.2f}, {features[:, i].max():.2f}]")

def main():
    parser = argparse.ArgumentParser(description='Suanzi 数据收集工具')
    parser.add_argument('-o', '--output', default='./data',
                       help='输出目录 (默认: ./data)')
    parser.add_argument('-n', '--num-samples', type=int, default=10000,
                       help='最大样本数 (默认: 10000)')
    parser.add_argument('-m', '--mode', choices=['ringbuf', 'bcc', 'synthetic'],
                       default='synthetic',
                       help='数据收集模式 (默认: synthetic)')
    parser.add_argument('-f', '--format', choices=['npz', 'csv'],
                       default='npz',
                       help='输出格式 (默认: npz)')
    
    args = parser.parse_args()
    
    collector = SuanziCollector(
        output_dir=args.output,
        max_samples=args.num_samples
    )
    
    collector.setup_signal_handlers()
    
    # 收集数据
    success = False
    if args.mode == 'ringbuf':
        success = collector.collect_from_ringbuf_file()
    elif args.mode == 'bcc':
        success = collector.collect_from_bcc(None)
    elif args.mode == 'synthetic':
        success = collector.generate_synthetic_data()
    
    if not success:
        print(f"{Colors.RED}数据收集失败{Colors.END}")
        return 1
    
    # 打印统计信息
    collector.print_statistics()
    
    # 保存数据集
    if not collector.save_dataset(format=args.format):
        return 1
    
    print(f"\n{Colors.GREEN}✓ 数据收集完成！{Colors.END}")
    return 0

if __name__ == '__main__':
    sys.exit(main())
