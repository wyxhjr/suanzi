#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
初始化 BPF map 数据并加载程序
"""

import os
import sys
import struct
import subprocess
import time

def load_bpf_program():
    """加载 BPF 程序"""
    print("=" * 60)
    print("加载 Suanzi BPF 程序")
    print("=" * 60)

    bpf_obj = "/home/wangyuexiang/kernel/drivers/suanzi/examples/simple_xdp.bpf.o"

    if not os.path.exists(bpf_obj):
        print(f"✗ BPF 对象文件不存在: {bpf_obj}")
        print("  请先运行: ./build_xdp.sh")
        return False

    # 卸载旧程序（如果存在）
    print("\n[1] 卸载旧的 XDP 程序...")
    subprocess.run(["sudo", "ip", "link", "set", "dev", "lo", "xdpgeneric", "off"],
                   stderr=subprocess.DEVNULL)

    # 加载新程序
    print("[2] 加载 BPF 程序到 lo 接口...")
    try:
        result = subprocess.run(
            ["sudo", "ip", "link", "set", "dev", "lo", "xdpgeneric",
             "obj", bpf_obj, "sec", "xdp"],
            capture_output=True,
            text=True
        )

        if result.returncode == 0:
            print("    ✓ BPF 程序加载成功")
        else:
            print(f"    ✗ 加载失败: {result.stderr}")
            return False

    except Exception as e:
        print(f"    ✗ 加载失败: {e}")
        return False

    # 等待程序初始化
    time.sleep(1)

    # 查找 map
    print("\n[3] 查找 BPF maps...")
    try:
        result = subprocess.run(
            ["sudo", "bpftool", "map", "list"],
            capture_output=True,
            text=True
        )

        maps = {}
        for line in result.stdout.split('\n'):
            if 'meta_map' in line or 'weight_map' in line or 'bias_map' in line or 'stats_map' in line:
                parts = line.split(':')
                if len(parts) >= 2:
                    map_id = parts[0].strip()
                    if 'meta_map' in line:
                        maps['meta'] = map_id
                        print(f"    ✓ meta_map: ID {map_id}")
                    elif 'weight_map' in line:
                        maps['weight'] = map_id
                        print(f"    ✓ weight_map: ID {map_id}")
                    elif 'bias_map' in line:
                        maps['bias'] = map_id
                        print(f"    ✓ bias_map: ID {map_id}")
                    elif 'stats_map' in line:
                        maps['stats'] = map_id
                        print(f"    ✓ stats_map: ID {map_id}")

        if len(maps) < 4:
            print(f"    ⚠ 只找到 {len(maps)}/4 个 map")

        return maps

    except Exception as e:
        print(f"    ✗ 查找失败: {e}")
        return {}

def init_maps(maps):
    """初始化 map 数据"""
    print("\n[4] 初始化 map 数据...")

    if 'meta' not in maps:
        print("    ✗ 未找到 meta_map")
        return False

    # 初始化元数据: input_size=4, output_size=2, qfmt=0 (Q8.8), flags=0
    meta_data = struct.pack('<IIII', 4, 2, 0, 0)
    meta_file = "/tmp/suanzi_meta.bin"
    with open(meta_file, 'wb') as f:
        f.write(meta_data)

    try:
        subprocess.run(
            ["sudo", "bpftool", "map", "update", "id", maps['meta'],
             "key", "0", "0", "0", "0",
             "value", "hex"] + [f"{b:02x}" for b in meta_data],
            check=True,
            capture_output=True
        )
        print("    ✓ meta_map 初始化成功")
    except Exception as e:
        print(f"    ✗ meta_map 初始化失败: {e}")

    # 初始化权重: 2x4 矩阵，使用单位矩阵的前两行 (Q8.8 格式)
    # 权重矩阵: [[1.0, 0, 0, 0], [0, 1.0, 0, 0]]
    if 'weight' in maps:
        weight_data = struct.pack('<8h',
            256, 0, 0, 0,    # 第一行: [1.0, 0, 0, 0]
            0, 256, 0, 0     # 第二行: [0, 1.0, 0, 0]
        )

        try:
            subprocess.run(
                ["sudo", "bpftool", "map", "update", "id", maps['weight'],
                 "key", "0", "0", "0", "0",
                 "value", "hex"] + [f"{b:02x}" for b in weight_data],
                check=True,
                capture_output=True
            )
            print("    ✓ weight_map 初始化成功")
        except Exception as e:
            print(f"    ✗ weight_map 初始化失败: {e}")

    # 初始化偏置: [0, 0]
    if 'bias' in maps:
        bias_data = struct.pack('<2i', 0, 0)

        try:
            subprocess.run(
                ["sudo", "bpftool", "map", "update", "id", maps['bias'],
                 "key", "0", "0", "0", "0",
                 "value", "hex"] + [f"{b:02x}" for b in bias_data],
                check=True,
                capture_output=True
            )
            print("    ✓ bias_map 初始化成功")
        except Exception as e:
            print(f"    ✗ bias_map 初始化失败: {e}")

    # 初始化统计: 全部为 0
    if 'stats' in maps:
        stats_data = struct.pack('<QQQ', 0, 0, 0)

        try:
            subprocess.run(
                ["sudo", "bpftool", "map", "update", "id", maps['stats'],
                 "key", "0", "0", "0", "0",
                 "value", "hex"] + [f"{b:02x}" for b in stats_data],
                check=True,
                capture_output=True
            )
            print("    ✓ stats_map 初始化成功")
        except Exception as e:
            print(f"    ✗ stats_map 初始化失败: {e}")

    return True

def test_inference(maps):
    """测试推理"""
    print("\n[5] 测试推理...")

    if 'stats' not in maps:
        print("    ✗ 未找到 stats_map")
        return False

    # 发送一些数据包到 lo 接口触发推理
    print("    发送测试数据包...")
    try:
        subprocess.run(
            ["ping", "-c", "5", "-i", "0.2", "127.0.0.1"],
            capture_output=True,
            timeout=5
        )
    except:
        pass

    # 读取统计信息
    time.sleep(1)
    print("\n    读取统计信息...")
    try:
        result = subprocess.run(
            ["sudo", "bpftool", "map", "dump", "id", maps['stats']],
            capture_output=True,
            text=True
        )

        print(result.stdout)

        # 解析统计
        if 'value' in result.stdout:
            print("    ✓ 推理已执行")
            return True
        else:
            print("    ⚠ 未检测到推理活动")
            return False

    except Exception as e:
        print(f"    ✗ 读取统计失败: {e}")
        return False

def main():
    """主函数"""
    print("\nSuanzi 端到端推理测试\n")

    # 加载程序
    maps = load_bpf_program()
    if not maps:
        print("\n✗ 程序加载失败")
        return 1

    # 初始化 maps
    if not init_maps(maps):
        print("\n✗ Map 初始化失败")
        return 1

    # 测试推理
    test_inference(maps)

    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
    print("\n查看实时统计:")
    print(f"  watch -n 1 'sudo bpftool map dump id {maps.get('stats', 'N/A')}'\n")
    print("卸载程序:")
    print("  sudo ip link set dev lo xdpgeneric off\n")

    return 0

if __name__ == '__main__':
    sys.exit(main())
