# suanzi Userspace Tools

This directory contains user-space tools for the suanzi neural network infrastructure.

## Tools

### 0. suanzi_closed_loop.py - eBPF Closed Loop Demo

Runs an end-to-end loop: load eBPF program, collect samples, train, update
weights, and report accuracy improvements.

```bash
sudo python3 drivers/suanzi/userspace/scripts/suanzi_closed_loop.py \
  --iters 3 --samples 200 --steps 100 --lr 0.05
```

Notes:
- Attaches a TC classifier to `lo` (clsact) and sends UDP traffic locally.
- Requires NNOS kfuncs to be available in the running kernel.

Shadow + rollback tuning (optional):
- `--shadow-rate N`: enable shadow inference every N samples (0=off).
- `--shadow-min-delta`: require acc_new - acc_old >= delta.
- `--shadow-risk-max`: cap risk (old correct + new wrong) ratio.
- `--guard-windows` / `--guard-window-samples`: post-commit guard windows.
- `--guard-delta`: rollback if accuracy drops more than this for K windows.
- `--guard-k`: consecutive windows required to rollback.

### 1. suanzi_gen.py - BPF Code Generator

Generates eBPF C code from model definitions.

```bash
python3 suanzi_gen.py model.json -o model.bpf.c
```

**Features:**
- Generates BPF program with kfunc calls
- Creates BPF map definitions for weights
- Supports multiple layer types
- Verifier-friendly code generation

### 2. suanzi_quant.py - Quantization Tool

Quantizes floating-point models to fixed-point format.

```bash
python3 suanzi_quant.py model.pth --output quantized.json --qfmt Q8_8
```

**Features:**
- Symmetric and asymmetric quantization
- Multiple Q formats (Q8.8, Q4.12, Q16_16)
- Calibration with representative dataset
- Scale and zero-point calculation

### 3. suanzi_deploy.py - Deployment Tool

Deploys quantized models to the kernel.

```bash
python3 suanzi_deploy.py quantized.json --model-id 1
python3 suanzi_deploy.py model.bpf.o --bpf-only
```

**Features:**
- Netlink communication with kernel
- BPF program loading
- Model registration
- Data channel creation

### 4. pipeline.sh - Training Pipeline

Complete workflow from training to deployment.

```bash
./pipeline.sh --model-name tcp_cc --qfmt Q8_8
```

**Pipeline Steps:**
1. Train model (placeholder - implement your training)
2. Quantize model
3. Generate BPF code
4. Compile BPF program
5. Deploy to kernel

## Python Package

The `suanzi/` directory contains the Python DSL for model definition.

```python
from suanzi import Model, Linear, ReLU

model = Model("my_model")
model.add(Linear(input_size=64, output_size=32))
model.add(ReLU())
model.add(Linear(input_size=32, output_size=16))
model.save("my_model.json")
```

## Example Workflow

### Complete Training and Deployment

```bash
# 1. Define model
python3 -c "
from suanzi import Model, Linear, ReLU
model = Model('tcp_cc')
model.add(Linear(64, 32))
model.add(ReLU())
model.add(Linear(32, 16))
model.save('model.json')
"

# 2. Run complete pipeline
./pipeline.sh --model-name tcp_cc

# Or run steps manually:

# 2a. Quantize
python3 suanzi_quant.py model.pth -o quantized.json --qfmt Q8_8

# 2b. Generate BPF code
python3 suanzi_gen.py quantized.json -o model.bpf.c

# 2c. Compile BPF
clang -O2 -g -target bpf -c model.bpf.c -o model.bpf.o

# 2d. Deploy
python3 suanzi_deploy.py model.bpf.o --model-id 1
```

## Requirements

- Python 3.7+
- clang (for BPF compilation)
- bpftool (for BPF program management)
- NumPy (for quantization)

## Installation

```bash
# Install Python dependencies
pip3 install numpy

# Install tools (Ubuntu/Debian)
sudo apt-get install clang bpftool linux-headers-$(uname -r)
```

## Development

To add new features to the tools:

1. **suanzi_gen.py**: Add new layer templates in `LAYER_CODE_TEMPLATES`
2. **suanzi_quant.py**: Add new quantization methods to `Quantizer` class
3. **suanzi_deploy.py**: Add new Netlink commands or deployment options
4. **suanzi/ package**: Extend layer classes in `__init__.py`

## Troubleshooting

### BPF Compilation Fails

```
error: 'bpf_nnos_linear' undeclared
```

**Solution**: Ensure kernel module is loaded: `sudo insmod suanzi_nnos.ko`

### Netlink Communication Fails

```
error: [Errno 111] Connection refused
```

**Solution**: Check Netlink family is registered: `dmesg | grep suanzi`

### Quantization Warnings

```
RuntimeWarning: overflow encountered in multiply
```

**Solution**: Adjust scale factors or use different Q format

## License

GPL v2
