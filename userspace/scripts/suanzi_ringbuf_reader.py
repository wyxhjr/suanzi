#!/usr/bin/env python3
"""
Suanzi Ring Buffer 读取工具
使用 bpftool 和 Python 直接读取 Ring Buffer 数据
"""

import os
import sys
import time
import struct
import subprocess
import json
from pathlib import Path

class RingBufferReader:
    """Ring Buffer 读取器 - 使用 bpftool"""

    def __init__(self, ringbuf_path="/sys/fs/bpf/sample_ringbuf"):
        self.ringbuf_path = ringbuf_path
        self.ringbuf_id = None

        # 数据结构定义 (must match eBPF program)
        # struct suanzi_sample {
        #     __u64 timestamp;      // 8 bytes
        #     __u32 model_id;       // 4 bytes
        #     __s32 features[8];    // 32 bytes (Q8.8 format)
        #     __s32 output[2];      // 8 bytes (Q8.8 format)
        #     __u32 label;          // 4 bytes
        #     __u32 context;        // 4 bytes
        # };
        # Total: 60 bytes
        self.sample_format = 'QI8i2iII'  # Q=u64, I=u32, i=s32
        self.sample_size = struct.calcsize(self.sample_format)

    def find_ringbuf_id(self):
        """查找 Ring Buffer 的 ID"""
        try:
            # 使用 bpftool 列出所有 maps
            result = subprocess.run(
                ['bpftool', 'map', 'list', '-j'],
                capture_output=True,
                text=True,
                check=True
            )

            maps = json.loads(result.stdout)

            # 查找 sample_ringbuf
            for m in maps:
                if m.get('name') == 'sample_ringbuf' or \
                   (m.get('type') == 'ringbuf' and 'sample' in m.get('name', '')):
                    self.ringbuf_id = m['id']
                    print(f"Found Ring Buffer: ID={self.ringbuf_id}, name={m.get('name')}")
                    return True

            print("Ring Buffer not found")
            return False

        except subprocess.CalledProcessError as e:
            print(f"Error running bpftool: {e}")
            return False
        except json.JSONDecodeError as e:
            print(f"Error parsing bpftool output: {e}")
            return False

    def read_samples(self, max_samples=100, timeout=10):
        """
        读取 Ring Buffer 中的样本

        注意: 这是一个简化实现，实际的 Ring Buffer 读取需要使用
        libbpf 的 ring_buffer__poll() 或 BCC 的 RingBuffer API
        """
        samples = []

        if not self.ringbuf_id:
            if not self.find_ringbuf_id():
                return samples

        print(f"Reading from Ring Buffer ID {self.ringbuf_id}...")
        print(f"Note: Direct Ring Buffer reading requires libbpf or BCC")
        print(f"This is a placeholder implementation")

        # TODO: 实现实际的 Ring Buffer 轮询
        # 需要使用 libbpf Python bindings 或 BCC

        return samples

    def parse_sample(self, data):
        """解析样本数据"""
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
            print(f"Error parsing sample: {e}")
            return None


def main():
    """主函数"""
    reader = RingBufferReader()

    # 尝试查找 Ring Buffer
    if reader.find_ringbuf_id():
        print(f"\n✓ Ring Buffer found (ID: {reader.ringbuf_id})")
        print(f"Sample size: {reader.sample_size} bytes")
        print(f"\nTo actually read data, you need:")
        print(f"1. Install BCC: sudo apt-get install python3-bpfcc")
        print(f"2. Or use libbpf Python bindings")
        print(f"3. Or use: bpftool map event_pipe {reader.ringbuf_id}")
    else:
        print("\n✗ Ring Buffer not found")
        print("\nPossible reasons:")
        print("1. eBPF program not loaded")
        print("2. Ring Buffer not pinned to /sys/fs/bpf/")
        print("3. Insufficient permissions (try sudo)")

    return 0


if __name__ == '__main__':
    sys.exit(main())
