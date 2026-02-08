#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""
Suanzi Snapshot Generation Tool
类似 LiteFlow 的快照生成，从量化模型生成可加载的内核模块代码
"""

import sys
import os
import json
import argparse
import numpy as np
from pathlib import Path

# 模板：生成内核模块 C 代码
SNAPSHOT_TEMPLATE = """// SPDX-License-Identifier: GPL-2.0
// Auto-generated Suanzi snapshot - Model UUID: {model_uuid}
// Generated for App ID: {app_id}

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/init.h>

#define MODEL_UUID {model_uuid}
#define APP_ID {app_id}
#define INPUT_SIZE {input_size}
#define OUTPUT_SIZE {output_size}
#define NUM_LAYERS {num_layers}

// Model weights and biases (quantized)
{weight_definitions}

// Layer definitions
{layer_definitions}

// Inference function
static int suanzi_snapshot_{model_uuid}_inference(s32 *input, s32 *output)
{{
    s32 layer_buf_0[{max_layer_size}];
    s32 layer_buf_1[{max_layer_size}];
    s32 *curr_input = input;
    s32 *curr_output = layer_buf_0;
    s32 *temp;
    int i, j;

{inference_code}

    // Copy final output
    for (i = 0; i < OUTPUT_SIZE; i++) {{
        output[i] = curr_output[i];
    }}

    return 0;
}}

static int __init suanzi_snapshot_{model_uuid}_init(void)
{{
    s32 test_input[INPUT_SIZE] = {{0}};
    s32 test_output[OUTPUT_SIZE] = {{0}};

    pr_info("Suanzi Snapshot {model_uuid}: Loaded for App %d\\n", APP_ID);
    pr_info("  Input size: %d, Output size: %d, Layers: %d\\n",
            INPUT_SIZE, OUTPUT_SIZE, NUM_LAYERS);

    // Test inference to avoid unused function warning
    suanzi_snapshot_{model_uuid}_inference(test_input, test_output);
    pr_info("Suanzi Snapshot {model_uuid}: Test inference completed\\n");

    return 0;
}}

static void __exit suanzi_snapshot_{model_uuid}_exit(void)
{{
    pr_info("Suanzi Snapshot {model_uuid}: Unloaded\\n");
}}

module_init(suanzi_snapshot_{model_uuid}_init);
module_exit(suanzi_snapshot_{model_uuid}_exit);

MODULE_LICENSE("GPL v2");
MODULE_DESCRIPTION("Suanzi Neural Network Snapshot - UUID {model_uuid}");
MODULE_AUTHOR("Suanzi");
"""

MAKEFILE_TEMPLATE = """# Auto-generated Makefile for Suanzi snapshots
obj-m += suanzi_snapshot_{model_uuid}.o

KDIR := /lib/modules/$(shell uname -r)/build
PWD := $(shell pwd)

all:
\t$(MAKE) -C $(KDIR) M=$(PWD) modules

clean:
\t$(MAKE) -C $(KDIR) M=$(PWD) clean
\trm -f *.o *.ko *.mod.c *.mod *.order *.symvers
"""


class SuanziSnapshotGenerator:
    """Suanzi 快照生成器"""

    def __init__(self):
        self.layers = []
        self.weights = []
        self.max_layer_size = 0

    def load_quantized_model(self, model_path):
        """加载量化模型（JSON 格式）"""
        with open(model_path, 'r') as f:
            model_data = json.load(f)

        self.model_name = model_data.get('name', 'unknown')
        self.layers = model_data.get('layers', [])

        # 计算最大层大小
        for layer in self.layers:
            if layer['type'] == 'linear':
                self.max_layer_size = max(self.max_layer_size, layer['output_size'])

        return model_data

    def generate_weight_definitions(self):
        """生成权重定义代码"""
        code_lines = []

        for idx, layer in enumerate(self.layers):
            if layer['type'] == 'linear':
                in_size = layer['input_size']
                out_size = layer['output_size']

                # 权重矩阵
                code_lines.append(f"static s32 layer_{idx}_weights[{out_size}][{in_size}] = {{")

                # 这里应该从实际模型加载权重，现在用占位符
                for i in range(out_size):
                    code_lines.append("    {" + ", ".join(["0"] * in_size) + "},")
                code_lines.append("};")
                code_lines.append("")

                # 偏置
                code_lines.append(f"static s32 layer_{idx}_bias[{out_size}] = {{")
                code_lines.append("    " + ", ".join(["0"] * out_size))
                code_lines.append("};")
                code_lines.append("")

        return "\n".join(code_lines)

    def generate_layer_definitions(self):
        """生成层定义代码"""
        code_lines = []

        for idx, layer in enumerate(self.layers):
            code_lines.append(f"// Layer {idx}: {layer['type']}")
            if layer['type'] == 'linear':
                code_lines.append(f"#define LAYER_{idx}_IN_SIZE {layer['input_size']}")
                code_lines.append(f"#define LAYER_{idx}_OUT_SIZE {layer['output_size']}")
            code_lines.append("")

        return "\n".join(code_lines)

    def generate_inference_code(self):
        """生成推理代码"""
        code_lines = []

        for idx, layer in enumerate(self.layers):
            code_lines.append(f"    // Layer {idx}: {layer['type']}")

            if layer['type'] == 'linear':
                out_size = layer['output_size']
                in_size = layer['input_size']

                code_lines.append(f"    // Linear layer: {in_size} -> {out_size}")
                code_lines.append(f"    for (i = 0; i < {out_size}; i++) {{")
                code_lines.append(f"        s64 acc = layer_{idx}_bias[i];")
                code_lines.append(f"        for (j = 0; j < {in_size}; j++) {{")
                code_lines.append(f"            acc += (s64)curr_input[j] * layer_{idx}_weights[i][j];")
                code_lines.append(f"        }}")
                code_lines.append(f"        curr_output[i] = (s32)(acc >> 8); // Q8.8 format")
                code_lines.append(f"    }}")

            elif layer['type'] == 'relu':
                size = layer.get('size', self.max_layer_size)
                code_lines.append(f"    // ReLU activation")
                code_lines.append(f"    for (i = 0; i < {size}; i++) {{")
                code_lines.append(f"        if (curr_output[i] < 0) curr_output[i] = 0;")
                code_lines.append(f"    }}")

            # 交换缓冲区
            if idx < len(self.layers) - 1:
                code_lines.append(f"    // Swap buffers")
                code_lines.append(f"    temp = curr_input;")
                code_lines.append(f"    curr_input = curr_output;")
                code_lines.append(f"    curr_output = (curr_output == layer_buf_0) ? layer_buf_1 : layer_buf_0;")

            code_lines.append("")

        return "\n".join(code_lines)

    def generate_snapshot(self, model_uuid, app_id, output_dir):
        """生成快照代码"""
        if not self.layers:
            raise ValueError("No layers loaded. Call load_quantized_model first.")

        input_size = self.layers[0].get('input_size', 0)
        output_size = self.layers[-1].get('output_size', 0)
        num_layers = len(self.layers)

        # 生成代码
        code = SNAPSHOT_TEMPLATE.format(
            model_uuid=model_uuid,
            app_id=app_id,
            input_size=input_size,
            output_size=output_size,
            num_layers=num_layers,
            max_layer_size=self.max_layer_size,
            weight_definitions=self.generate_weight_definitions(),
            layer_definitions=self.generate_layer_definitions(),
            inference_code=self.generate_inference_code()
        )

        # 写入文件
        output_file = Path(output_dir) / f"suanzi_snapshot_{model_uuid}.c"
        with open(output_file, 'w') as f:
            f.write(code)

        # 生成 Makefile
        makefile = MAKEFILE_TEMPLATE.format(model_uuid=model_uuid)
        makefile_path = Path(output_dir) / f"Makefile.snapshot_{model_uuid}"
        with open(makefile_path, 'w') as f:
            f.write(makefile)

        print(f"✓ Generated snapshot: {output_file}")
        print(f"✓ Generated Makefile: {makefile_path}")
        print(f"\nTo compile:")
        print(f"  cd {output_dir}")
        print(f"  make -f Makefile.snapshot_{model_uuid}")

        return output_file


def main():
    parser = argparse.ArgumentParser(description='Suanzi Snapshot Generator')
    parser.add_argument('model', help='Path to quantized model (JSON)')
    parser.add_argument('uuid', type=int, help='Model UUID')
    parser.add_argument('app_id', type=int, help='Application ID')
    parser.add_argument('output_dir', help='Output directory')

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 生成快照
    generator = SuanziSnapshotGenerator()

    try:
        print(f"Loading model from {args.model}...")
        generator.load_quantized_model(args.model)

        print(f"Generating snapshot for UUID={args.uuid}, App ID={args.app_id}...")
        generator.generate_snapshot(args.uuid, args.app_id, args.output_dir)

        print("\n✓ Snapshot generation completed successfully!")

    except Exception as e:
        print(f"✗ Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
