"""
Suanzi BPF Program Generator
生成完整的 BPF 程序（类似 LiteFlow 的 C 代码生成）
"""

import numpy as np


class BPFProgramGenerator:
    """BPF 程序生成器"""

    def __init__(self):
        pass

    def generate_inference_program(self, suanzi_model, quantized_weights, output_path):
        """
        生成完整的 BPF 推理程序

        Args:
            suanzi_model: Suanzi 模型配置
            quantized_weights: 量化后的权重字典
            output_path: 输出文件路径

        Returns:
            output_path: 生成的文件路径
        """
        print(f"\nGenerating BPF program for model: {suanzi_model['name']}")

        # 生成头部
        code = self._generate_header(suanzi_model)

        # 生成权重定义
        code += self._generate_weights(suanzi_model, quantized_weights)

        # 生成推理函数
        code += self._generate_inference_function(suanzi_model)

        # 生成 license
        code += self._generate_footer()

        # 保存到文件
        with open(output_path, 'w') as f:
            f.write(code)

        print(f"  ✓ BPF program generated: {output_path}")
        print(f"\nNext steps:")
        print(f"  1. Compile: clang -O2 -g -target bpf -c {output_path} -o model.bpf.o")
        print(f"  2. Load: sudo ip link set dev lo xdpgeneric obj model.bpf.o sec xdp")
        print(f"  3. Test: ping 127.0.0.1 (will trigger XDP program)")

        return output_path

    def _generate_header(self, model):
        """生成头部"""
        return f"""// SPDX-License-Identifier: GPL-2.0
/* Auto-generated BPF program for Suanzi model: {model['name']} */

#include <linux/bpf.h>
#include <linux/types.h>
#include <bpf/bpf_helpers.h>

/* Model configuration */
#define INPUT_DIM {model['input_size']}
#define OUTPUT_DIM {model['output_size']}
#define NUM_LAYERS {model['num_layers']}
#define BUF_SIZE ((INPUT_DIM + OUTPUT_DIM) * 2)  /* s16 = 2 bytes */

/* Suanzi kfunc declaration */
extern int bpf_nnos_linear(__u32 in_dim, __u32 out_dim,
                           void *input_output_buf, __u32 buf_size,
                           void *weights_buf) __ksym;

extern int bpf_nnos_relu(void *data, __u32 len_bytes, __u32 qfmt) __ksym;

/* BPF map for input/output buffer (required for kfunc pointer validation) */
struct {{
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, __s16[BUF_SIZE]);
}} io_buf_map SEC(".maps");

"""

    def _generate_weights(self, model, quantized_weights):
        """生成权重定义"""
        code = "/* Model weights (Q8.8 fixed-point format) */\n"

        for layer in model['layers']:
            layer_name = layer['name']

            # 查找对应的权重
            weight_key = f"{layer_name}_weights"
            bias_key = f"{layer_name}_bias"

            if weight_key in quantized_weights:
                weights = quantized_weights[weight_key]
                code += self._generate_weight_array(f"{layer_name}_weights", weights)

            if bias_key in quantized_weights:
                bias = quantized_weights[bias_key]
                code += self._generate_weight_array(f"{layer_name}_bias", bias)

        code += "\n"
        return code

    def _generate_weight_array(self, name, data):
        """生成权重数组定义"""
        # 将 numpy 数组转换为 C 数组
        flat_data = data.flatten()

        code = f"static __s16 {name}[{len(flat_data)}] = {{\n"

        # 每行 8 个元素
        for i in range(0, len(flat_data), 8):
            chunk = flat_data[i:i+8]
            values = ", ".join([f"{int(v)}" for v in chunk])
            code += f"    {values},\n"

        code += "};\n\n"
        return code

    def _generate_inference_function(self, model):
        """生成推理函数"""
        code = """/* Inference function */
SEC("xdp")
int suanzi_inference(struct xdp_md *ctx)
{
    __u32 key = 0;

    /* Get I/O buffer from map (required for kfunc) */
    __s16 *io_buf = bpf_map_lookup_elem(&io_buf_map, &key);
    if (!io_buf) {
        return XDP_ABORTED;
    }

    /* Initialize input in the buffer */
    for (int i = 0; i < INPUT_DIM; i++) {
        io_buf[i] = (i + 1) * 256;  /* Q8.8: 1.0, 2.0, 3.0, ... */
    }

"""

        # 为每一层生成推理代码
        for i, layer in enumerate(model['layers']):
            if layer['type'] == 'Linear':
                code += self._generate_linear_layer_code(layer, i)

        code += """
    /* Inference result is in io_buf[INPUT_DIM...INPUT_DIM+OUTPUT_DIM-1] */
    return XDP_PASS;
}

"""
        return code

    def _generate_linear_layer_code(self, layer, layer_idx):
        """生成 Linear 层的推理代码"""
        layer_name = layer['name']
        in_size = layer['input_size']
        out_size = layer['output_size']
        buf_size = (in_size + out_size) * 2  # s16 = 2 bytes

        code = f"""    /* Layer {layer_idx}: {layer_name} ({in_size} -> {out_size}) */
    int ret_{layer_idx} = bpf_nnos_linear(
        {in_size},  /* in_dim */
        {out_size},  /* out_dim */
        io_buf,  /* input_output_buf (input at [0], output at [in_dim]) */
        {buf_size},  /* buf_size */
        {layer_name}_weights  /* weights_buf */
    );

    if (ret_{layer_idx} != 0) {{
        return XDP_ABORTED;
    }}

"""
        return code

    def _generate_footer(self):
        """生成尾部"""
        return """char _license[] SEC("license") = "GPL";
"""


def generate_bpf_program(suanzi_model, quantized_weights, output_path):
    """
    便捷函数：生成 BPF 程序

    Args:
        suanzi_model: Suanzi 模型配置
        quantized_weights: 量化后的权重
        output_path: 输出路径

    Returns:
        output_path: 生成的文件路径
    """
    generator = BPFProgramGenerator()
    return generator.generate_inference_program(suanzi_model, quantized_weights, output_path)


if __name__ == '__main__':
    # 测试代码
    import sys

    if len(sys.argv) < 2:
        print("Usage: python bpf_generator.py <output.bpf.c>")
        sys.exit(1)

    output_path = sys.argv[1]

    # 创建测试模型
    model = {
        'name': 'test_model',
        'input_size': 4,
        'output_size': 1,
        'num_layers': 1,
        'layers': [
            {
                'name': 'fc1',
                'type': 'Linear',
                'input_size': 4,
                'output_size': 1
            }
        ]
    }

    # 创建测试权重
    weights = {
        'fc1_weights': np.array([[256, 512, 768, 1024]], dtype=np.int16),  # Q8.8
        'fc1_bias': np.array([128], dtype=np.int16)  # Q8.8
    }

    generate_bpf_program(model, weights, output_path)
