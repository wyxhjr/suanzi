#!/usr/bin/env python3
"""
Suanzi 权重加载工具
将量化模型权重加载到 BPF Map
"""

import os
import sys
import json
import struct
import argparse
import subprocess
import numpy as np
from pathlib import Path

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

class WeightLoader:
    """BPF Map 权重加载器"""

    def __init__(self, model_file, map_name="weight_map"):
        self.model_file = Path(model_file)
        self.map_name = map_name
        self.map_id = None
        self.weights = None

    def find_weight_map(self):
        """查找 weight_map 的 ID"""
        try:
            result = subprocess.run(
                ['bpftool', 'map', 'list', '-j'],
                capture_output=True,
                text=True,
                check=True
            )

            maps = json.loads(result.stdout)

            for m in maps:
                if m.get('name') == self.map_name:
                    self.map_id = m['id']
                    print(f"{Colors.GREEN}✓ Found {self.map_name}: ID={self.map_id}{Colors.END}")
                    return True

            print(f"{Colors.RED}✗ Map '{self.map_name}' not found{Colors.END}")
            return False

        except subprocess.CalledProcessError as e:
            print(f"{Colors.RED}Error running bpftool: {e}{Colors.END}")
            return False
        except json.JSONDecodeError as e:
            print(f"{Colors.RED}Error parsing bpftool output: {e}{Colors.END}")
            return False

    def load_weights(self):
        """从文件加载权重"""
        if not self.model_file.exists():
            print(f"{Colors.RED}Error: Model file not found: {self.model_file}{Colors.END}")
            return False

        print(f"{Colors.BLUE}Loading weights from {self.model_file}...{Colors.END}")

        data = np.load(self.model_file, allow_pickle=True)

        W1_q = data['W1_q']
        b1_q = data['b1_q']
        W2_q = data['W2_q']
        b2_q = data['b2_q']

        # Transpose to match expected layout: [out_dim][in_dim]
        if W1_q.shape[0] < W1_q.shape[1]:
            W1_q = W1_q.T
        if W2_q.shape[0] < W2_q.shape[1]:
            W2_q = W2_q.T

        # Flatten weights to 1D array
        self.weights = np.concatenate([
            W1_q.flatten(),  # 4x16 = 64
            b1_q,            # 16
            W2_q.flatten(),  # 16x2 = 32
            b2_q             # 2
        ])

        print(f"  W1: {W1_q.shape} -> {W1_q.size} elements")
        print(f"  b1: {b1_q.shape} -> {b1_q.size} elements")
        print(f"  W2: {W2_q.shape} -> {W2_q.size} elements")
        print(f"  b2: {b2_q.shape} -> {b2_q.size} elements")
        print(f"  Total: {self.weights.size} weights")
        print(f"{Colors.GREEN}✓ Weights loaded{Colors.END}\n")

        return True

    def update_map(self):
        """更新 BPF Map 中的权重"""
        if self.map_id is None:
            print(f"{Colors.RED}Error: Map ID not found{Colors.END}")
            return False

        if self.weights is None:
            print(f"{Colors.RED}Error: Weights not loaded{Colors.END}")
            return False

        print(f"{Colors.BLUE}Updating BPF Map (ID={self.map_id})...{Colors.END}")

        success_count = 0
        error_count = 0

        for idx, weight in enumerate(self.weights):
            # Convert weight to bytes (s32, little-endian)
            key_bytes = struct.pack('I', idx)  # u32 key
            value_bytes = struct.pack('i', int(weight))  # s32 value

            try:
                # Use bpftool to update map element
                # bpftool map update id <map_id> key <key_bytes> value <value_bytes>
                result = subprocess.run(
                    ['bpftool', 'map', 'update', 'id', str(self.map_id),
                     'key', 'hex'] + [f'{b:02x}' for b in key_bytes] +
                    ['value', 'hex'] + [f'{b:02x}' for b in value_bytes],
                    capture_output=True,
                    text=True,
                    check=True
                )
                success_count += 1

                if (idx + 1) % 20 == 0:
                    print(f"  Progress: {idx + 1}/{len(self.weights)} weights loaded")

            except subprocess.CalledProcessError as e:
                error_count += 1
                if error_count <= 5:  # Only show first 5 errors
                    print(f"{Colors.YELLOW}Warning: Failed to update index {idx}: {e}{Colors.END}")

        print(f"\n{Colors.GREEN}✓ Map update complete{Colors.END}")
        print(f"  Success: {success_count}/{len(self.weights)}")
        if error_count > 0:
            print(f"  {Colors.YELLOW}Errors: {error_count}{Colors.END}")

        return error_count == 0

    def verify_map(self, num_samples=10):
        """验证 BPF Map 中的权重"""
        if self.map_id is None:
            return False

        print(f"\n{Colors.BLUE}Verifying weights (sampling {num_samples} entries)...{Colors.END}")

        indices = np.linspace(0, len(self.weights) - 1, num_samples, dtype=int)

        for idx in indices:
            key_bytes = struct.pack('I', idx)

            try:
                result = subprocess.run(
                    ['bpftool', 'map', 'lookup', 'id', str(self.map_id),
                     'key', 'hex'] + [f'{b:02x}' for b in key_bytes],
                    capture_output=True,
                    text=True,
                    check=True
                )

                # Parse output to get value
                # Output format: "key: <hex> value: <hex>"
                if 'value:' in result.stdout:
                    value_hex = result.stdout.split('value:')[1].strip().split()[0]
                    # Parse hex value
                    value_bytes = bytes.fromhex(value_hex.replace(' ', ''))
                    value = struct.unpack('i', value_bytes)[0]

                    expected = int(self.weights[idx])
                    match = "✓" if value == expected else "✗"
                    print(f"  [{idx:3d}] Expected: {expected:6d}, Got: {value:6d} {match}")

            except subprocess.CalledProcessError as e:
                print(f"{Colors.YELLOW}Warning: Failed to lookup index {idx}{Colors.END}")

        print(f"{Colors.GREEN}✓ Verification complete{Colors.END}")
        return True


def main():
    parser = argparse.ArgumentParser(description='Load quantized weights to BPF Map')
    parser.add_argument('-m', '--model', required=True,
                       help='Quantized model file (.npz)')
    parser.add_argument('--map-name', default='weight_map',
                       help='BPF map name (default: weight_map)')
    parser.add_argument('--verify', action='store_true',
                       help='Verify weights after loading')

    args = parser.parse_args()

    loader = WeightLoader(args.model, args.map_name)

    print(f"{Colors.BLUE}=== Suanzi Weight Loader ==={Colors.END}\n")

    # Step 1: Find weight map
    if not loader.find_weight_map():
        print(f"\n{Colors.RED}✗ Failed to find BPF map{Colors.END}")
        print(f"\nMake sure:")
        print(f"1. eBPF program is loaded")
        print(f"2. Map is pinned to /sys/fs/bpf/")
        print(f"3. You have sufficient permissions (try sudo)")
        return 1

    # Step 2: Load weights from file
    if not loader.load_weights():
        print(f"\n{Colors.RED}✗ Failed to load weights{Colors.END}")
        return 1

    # Step 3: Update BPF map
    if not loader.update_map():
        print(f"\n{Colors.YELLOW}⚠ Map update completed with errors{Colors.END}")

    # Step 4: Verify (optional)
    if args.verify:
        loader.verify_map()

    print(f"\n{Colors.GREEN}✓ Weight loading complete!{Colors.END}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
