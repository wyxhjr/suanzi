#!/usr/bin/env python3
"""
Suanzi Ring Buffer 实时轮询工具 - 使用 BCC
从运行中的 eBPF 程序读取 Ring Buffer 数据
"""

import sys
import time
import struct
import signal
import argparse
from datetime import datetime
from bpfcc import BPF

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

class RingBufferPoller:
    """使用 BCC 轮询 Ring Buffer"""

    def __init__(self, bpf_obj_path, max_samples=1000):
        self.bpf_obj_path = bpf_obj_path
        self.max_samples = max_samples
        self.samples = []
        self.running = True

        # 数据结构定义 (must match eBPF program)
        # struct suanzi_sample {
        #     __u64 timestamp;      // 8 bytes
        #     __u32 model_id;       // 4 bytes
        #     __s32 features[8];    // 32 bytes
        #     __s32 output[2];      // 8 bytes
        #     __u32 label;          // 4 bytes
        #     __u32 context;        // 4 bytes
        # };
        self.sample_format = 'QI8i2iII'  # Total: 60 bytes
        self.sample_size = struct.calcsize(self.sample_format)

        print(f"{Colors.BLUE}Suanzi Ring Buffer 实时轮询{Colors.END}")
        print(f"eBPF 对象: {self.bpf_obj_path}")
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

    def parse_sample(self, data):
        """解析 Ring Buffer 样本"""
        if len(data) < self.sample_size:
            return None

        try:
            unpacked = struct.unpack(self.sample_format, data[:self.sample_size])

            sample = {
                'timestamp': unpacked[0],
                'model_id': unpacked[1],
                'features': list(unpacked[2:10]),  # 8 features
                'output': list(unpacked[10:12]),   # 2 outputs
                'label': unpacked[12],
                'context': unpacked[13]
            }

            # Convert Q8.8 to float
            sample['features_float'] = [f / 256.0 for f in sample['features']]
            sample['output_float'] = [o / 256.0 for o in sample['output']]

            return sample

        except struct.error as e:
            print(f"{Colors.RED}解析错误: {e}{Colors.END}")
            return None

    def ringbuf_callback(self, ctx, data, size):
        """Ring Buffer 回调函数"""
        if not self.running:
            return

        sample = self.parse_sample(data)
        if sample:
            self.samples.append(sample)

            # 显示样本信息
            ts = datetime.fromtimestamp(sample['timestamp'] / 1e9)
            print(f"{Colors.GREEN}[{len(self.samples)}]{Colors.END} "
                  f"时间: {ts.strftime('%H:%M:%S.%f')[:-3]} | "
                  f"模型: {sample['model_id']} | "
                  f"标签: {sample['label']} | "
                  f"输出: [{sample['output_float'][0]:.2f}, {sample['output_float'][1]:.2f}]")

            # 达到最大样本数后停止
            if len(self.samples) >= self.max_samples:
                print(f"\n{Colors.YELLOW}已收集 {self.max_samples} 个样本，停止轮询{Colors.END}")
                self.running = False

    def poll(self):
        """开始轮询 Ring Buffer"""
        try:
            print(f"{Colors.BLUE}加载 eBPF 程序...{Colors.END}")

            # 加载 eBPF 对象文件
            b = BPF(src_file=None, obj=self.bpf_obj_path)

            print(f"{Colors.GREEN}✓ eBPF 程序已加载{Colors.END}")

            # 获取 Ring Buffer
            print(f"{Colors.BLUE}打开 Ring Buffer...{Colors.END}")

            # 查找 sample_ringbuf map
            ringbuf_map = None
            for map_name in b.get_table_names():
                if 'ringbuf' in map_name or 'sample' in map_name:
                    ringbuf_map = b.get_table(map_name)
                    print(f"{Colors.GREEN}✓ 找到 Ring Buffer: {map_name}{Colors.END}")
                    break

            if not ringbuf_map:
                print(f"{Colors.RED}错误: 未找到 Ring Buffer map{Colors.END}")
                return False

            # 打开 Ring Buffer 并设置回调
            print(f"{Colors.BLUE}开始轮询...{Colors.END}")
            print(f"{Colors.YELLOW}按 Ctrl+C 停止{Colors.END}\n")

            ringbuf_map.open_ring_buffer(self.ringbuf_callback)

            # 轮询循环
            while self.running:
                try:
                    b.ring_buffer_poll(timeout=100)  # 100ms timeout
                except KeyboardInterrupt:
                    break

            print(f"\n{Colors.GREEN}✓ 轮询完成{Colors.END}")
            return True

        except Exception as e:
            print(f"{Colors.RED}错误: {e}{Colors.END}")
            import traceback
            traceback.print_exc()
            return False

    def save_samples(self, output_file):
        """保存收集的样本"""
        if not self.samples:
            print(f"{Colors.YELLOW}没有样本可保存{Colors.END}")
            return

        import numpy as np

        # 转换为 NumPy 数组
        features = np.array([s['features_float'][:4] for s in self.samples])
        labels = np.array([s['label'] for s in self.samples])
        outputs = np.array([s['output_float'] for s in self.samples])

        # 保存
        np.savez(output_file,
                 features=features,
                 labels=labels,
                 outputs=outputs,
                 timestamps=np.array([s['timestamp'] for s in self.samples]))

        print(f"\n{Colors.GREEN}✓ 已保存 {len(self.samples)} 个样本到: {output_file}{Colors.END}")
        print(f"  特征维度: {features.shape}")
        print(f"  标签分布: Class 0={np.sum(labels==0)}, Class 1={np.sum(labels==1)}")


def main():
    parser = argparse.ArgumentParser(description='Suanzi Ring Buffer 实时轮询')
    parser.add_argument('-o', '--obj', required=True,
                       help='eBPF 对象文件路径 (.o)')
    parser.add_argument('-n', '--max-samples', type=int, default=1000,
                       help='最大样本数 (默认: 1000)')
    parser.add_argument('-s', '--save', default='ringbuf_samples.npz',
                       help='保存样本的文件名 (默认: ringbuf_samples.npz)')

    args = parser.parse_args()

    poller = RingBufferPoller(args.obj, args.max_samples)
    poller.setup_signal_handlers()

    if poller.poll():
        poller.save_samples(args.save)
        return 0
    else:
        return 1


if __name__ == '__main__':
    sys.exit(main())
