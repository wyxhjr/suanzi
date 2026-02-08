# suanzi BPF Templates

This directory contains Jinja2 templates for BPF code generation.

## Template Files

### model.bpf.c.j2
Main BPF program template.

**Variables:**
- `model_name`: Name of the model
- `model_id`: Model identifier
- `input_size`: Input tensor size
- `output_size`: Output tensor size
- `layers`: List of layer definitions
- `qfmt`: Quantization format

### layer_linear.bpf.c.j2
Linear (fully connected) layer template.

**Variables:**
- `layer_id`: Layer index
- `input_size`: Input dimension
- `output_size`: Output dimension
- `has_bias`: Whether to include bias
- `qfmt`: Quantization format

### layer_relu.bpf.c.j2
ReLU activation layer template.

**Variables:**
- `layer_id`: Layer index
- `input_size`: Input dimension (same as output)

### layer_pool_max_1d.bpf.c.j2
1D max pooling layer template.

**Variables:**
- `layer_id`: Layer index
- `input_size`: Input dimension
- `output_size`: Output dimension
- `window_size`: Pooling window size
- `stride`: Stride value

## Usage

### Generate BPF Code from Template

```python
from jinja2 import Template

# Load template
with open('model.bpf.c.j2') as f:
    template = Template(f.read())

# Render with variables
code = template.render(
    model_name="my_model",
    model_id=1,
    input_size=64,
    output_size=16,
    layers=[...],
    qfmt="Q8_8"
)

# Write to file
with open('my_model.bpf.c', 'w') as f:
    f.write(code)
```

### Extend Templates

To add new layer types:

1. Create `layer_<new_type>.bpf.c.j2`
2. Add layer code using BPF kfunc calls
3. Ensure verifier-friendly code (no loops, no dynamic memory)
4. Add template variables for layer parameters
5. Update `suanzi_gen.py` to use new template

## Template Guidelines

### BPF Verifier Compliance

- **No unbounded loops**: Use `#pragma clang loop unroll(full)` for fixed iterations
- **No dynamic memory**: Use stack or per-CPU maps
- **Fixed-size arrays**: Declare size at compile time
- **Pointer safety**: Check NULL before dereference

### Code Style

- Use fixed-point arithmetic (no float)
- Follow kernel coding style
- Add comments for complex operations
- Use meaningful variable names

### kfunc Usage

```c
// Correct: Call kfunc with checked pointers
const struct nnos_linear_meta *meta = bpf_map_lookup_elem(&ctrl_map, &k);
if (!meta)
    return TC_ACT_SHOT;

int ret = bpf_nnos_linear(meta, input, weights, bias, output);
if (ret)
    return TC_ACT_SHOT;

// Incorrect: Unchecked dereference
int ret = bpf_nnos_linear(meta, input, weights, bias, output);
```

## Example Templates

### Simple Linear Layer

```c
/* Linear layer */
{
    __s16 w_local[OUT_DIM][IN_DIM];
    __s32 bias_local[OUT_DIM];

    // Load weights from map
    #pragma clang loop unroll(full)
    for (int i = 0; i < OUT_DIM; i++) {
        const struct weight_row *row = bpf_map_lookup_elem(&weights_map, &i);
        if (!row)
            return TC_ACT_SHOT;

        #pragma clang loop unroll(full)
        for (int j = 0; j < IN_DIM; j++)
            w_local[i][j] = row->w[j];
    }

    // Call kfunc
    int ret = bpf_nnos_linear(meta, input, w_local, bias_local, output);
    if (ret)
        return TC_ACT_SHOT;
}
```

### ReLU Layer

```c
/* ReLU activation */
{
    int ret = bpf_nnos_relu(input, sizeof(input), qfmt);
    if (ret)
        return TC_ACT_SHOT;
}
```

## Testing Templates

```bash
# Generate BPF code with dummy data
python3 -c "
from jinja2 import Template
with open('model.bpf.c.j2') as f:
    template = Template(f.read())
code = template.render(
    model_name='test',
    model_id=1,
    input_size=4,
    output_size=2,
    layers=[{'type': 'SUANZI_LAYER_LINEAR', 'input_size': 4, 'output_size': 2}],
    qfmt='Q8_8'
)
print(code)
"
```