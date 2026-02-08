#!/usr/bin/env python3
"""
Suanzi 模型部署工具
将量化模型通过 Netlink 下发到内核
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

class SuanziDeployer:
    """Suanzi 部署器"""

    def __init__(self, model_file, model_id=1, model_name="suanzi_model",
                 qfmt="Q8_8", update=False):
        self.model_file = Path(model_file)
        self.model_id = model_id
        self.model_name = model_name
        self.qfmt = qfmt
        self.update = update

        print(f"{Colors.BLUE}Suanzi 模型部署工具{Colors.END}")
        print(f"模型文件: {self.model_file}")
        print(f"模型 ID: {self.model_id}")
        print(f"模型名称: {self.model_name}")
        print(f"量化格式: {self.qfmt}")
        print(f"更新模式: {'yes' if self.update else 'no'}")
        print()

    def load_model(self):
        """加载量化模型"""
        print(f"{Colors.BLUE}加载量化模型...{Colors.END}")

        if not self.model_file.exists():
            print(f"{Colors.RED}错误: 模型文件不存在: {self.model_file}{Colors.END}")
            return False

        data = np.load(self.model_file, allow_pickle=True)

        self.W1_q = data['W1_q']
        self.b1_q = data['b1_q']
        self.W2_q = data['W2_q']
        self.b2_q = data['b2_q']
        self.model_config = data.get('model_config', {}).item()

        if not self.model_config:
            print(f"{Colors.RED}错误: 模型配置缺失{Colors.END}")
            return False

        print(f"  W1_q: {self.W1_q.shape}")
        print(f"  b1_q: {self.b1_q.shape}")
        print(f"  W2_q: {self.W2_q.shape}")
        print(f"  b2_q: {self.b2_q.shape}")
        print(f"{Colors.GREEN}✓ 模型加载完成{Colors.END}\n")

        return True

    def _build_model_config(self):
        input_dim = int(self.model_config.get('input_dim', self.W1_q.shape[0]))
        hidden_dim = int(self.model_config.get('hidden_dim', self.W1_q.shape[1]))
        output_dim = int(self.model_config.get('output_dim', self.W2_q.shape[1]))

        return {
            'input_size': input_dim,
            'output_size': output_dim,
            'num_layers': 3,
            'layers': [
                {
                    'name': 'fc1',
                    'type': 'SUANZI_LAYER_LINEAR',
                    'input_size': input_dim,
                    'output_size': hidden_dim,
                },
                {
                    'name': 'relu1',
                    'type': 'SUANZI_LAYER_RELU',
                    'input_size': hidden_dim,
                    'output_size': hidden_dim,
                },
                {
                    'name': 'fc2',
                    'type': 'SUANZI_LAYER_LINEAR',
                    'input_size': hidden_dim,
                    'output_size': output_dim,
                },
            ]
        }

    def _build_quantized_weights(self):
        return {
            'fc1_weights': self.W1_q,
            'fc1_bias': self.b1_q,
            'fc2_weights': self.W2_q,
            'fc2_bias': self.b2_q,
        }

    def _resolve_update_version(self, model_id):
        import subprocess
        import re

        try:
            output = subprocess.check_output(['dmesg']).decode()
        except Exception:
            return None

        pattern = rf"updating model {model_id} to version (\d+)"
        matches = re.findall(pattern, output)
        if not matches:
            return None
        return int(matches[-1])

    def deploy(self):
        from suanzi.netlink_client import NetlinkClient

        model_config = self._build_model_config()
        quantized_weights = self._build_quantized_weights()

        client = NetlinkClient()
        if not client.connect():
            print(f"{Colors.RED}✗ Netlink 连接失败{Colors.END}")
            return False

        if self.update:
            version = client.update_model(self.model_id, model_config)
            if not version:
                version = self._resolve_update_version(self.model_id)
            if not version:
                client.close()
                print(f"{Colors.RED}✗ Failed to resolve model update version{Colors.END}")
                return False

            weight_blob = client.build_weight_blob(model_config, quantized_weights, self.qfmt)
            if not client.update_weights(self.model_id, version, weight_blob):
                client.close()
                return False

            client.close()
            print(f"{Colors.GREEN}✓ 更新完成 (version={version}){Colors.END}")
            return True

        if not client.register_model(self.model_id, self.model_name, model_config):
            client.close()
            return False

        weight_blob = client.build_weight_blob(model_config, quantized_weights, self.qfmt)
        if not client.load_weights(self.model_id, "model_blob", weight_blob):
            client.close()
            return False

        client.close()
        print(f"{Colors.GREEN}✓ 初次部署完成{Colors.END}")
        return True

def main():
    parser = argparse.ArgumentParser(description='Suanzi 模型部署工具')
    parser.add_argument('-m', '--model', required=True,
                        help='量化模型文件 (.npz)')
    parser.add_argument('--model-id', type=int, default=1,
                        help='模型 ID (默认: 1)')
    parser.add_argument('--model-name', default='suanzi_model',
                        help='模型名称')
    parser.add_argument('--qfmt', default='Q8_8',
                        choices=['Q8_8', 'Q4_12', 'Q16_16'],
                        help='量化格式')
    parser.add_argument('--update', action='store_true',
                        help='更新已存在的模型')

    args = parser.parse_args()

    deployer = SuanziDeployer(
        model_file=args.model,
        model_id=args.model_id,
        model_name=args.model_name,
        qfmt=args.qfmt,
        update=args.update,
    )

    if not deployer.load_model():
        return 1

    if not deployer.deploy():
        return 1

    print(f"\n{Colors.GREEN}✓ 部署流程完成！{Colors.END}")
    return 0

if __name__ == '__main__':
    sys.exit(main())
