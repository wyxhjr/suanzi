# Suanzi Complete Workflow - Architecture Fixes Verified

This document demonstrates the complete end-to-end workflow with all architecture fixes implemented and verified.

## Architecture Fixes Summary

### ✅ P0 (Critical): Buffer Layout Fix
**Problem**: bpf_nnos_linear expected [input][output] in shared buffer, but suanzi_layer_execute passed separate pointers.

**Solution**: Implemented unified `suanzi_inference_buffer` structure with proper layout:
```c
struct suanzi_inference_buffer {
    size_t total_size;
    size_t max_layer_size;
    void *data;
    size_t input_offset;   // [input_data]
    size_t output_offset;  // [output_space]
    size_t scratch_offset; // [scratch_space]
};
```

**Files Modified**:
- `drivers/suanzi/core/suanzi_model.c`: Added buffer allocation and management
- `drivers/suanzi/core/suanzi_model.c:suanzi_model_inference()`: Rewrote to use unified buffer

**Verification**:
```bash
# Module loads successfully
sudo insmod /home/wangyuexiang/kernel/out/drivers/suanzi/suanzi_nnos.ko

# eBPF program loads and calls kfuncs
cd /home/wangyuexiang/kernel/drivers/suanzi
sudo tc filter add dev lo ingress bpf da obj bpf/tc/tc_qos_with_kfunc.bpf.o sec classifier

# Test inference
ping -c 5 127.0.0.1
```

### ✅ P1 (High): Model Update Versioning and RCU
**Problem**: Version hardcoded to 1, refcnt blocking updates during long-running inference.

**Solution**:
1. Added atomic version counter for auto-increment
2. Replaced refcnt-based blocking with RCU grace period
3. Enabled hot updates without blocking inference

**Implementation**:
```c
/* Global version counter */
static atomic_t suanzi_model_version_counter = ATOMIC_INIT(1);

/* Auto-increment version on update */
new_config->version = atomic_inc_return(&suanzi_model_version_counter);

/* RCU-based switch without refcnt blocking */
spin_lock_irqsave(&suanzi_model_lock, flags);
list_replace_rcu(&model->list, &new_snapshot->list);
new_snapshot->state = SUANZI_MODEL_ACTIVE;
model->state = SUANZI_MODEL_IDLE;
spin_unlock_irqrestore(&suanzi_model_lock, flags);

synchronize_rcu();  // Wait for grace period
```

**Files Modified**:
- `drivers/suanzi/core/suanzi_model.c`: Added version counter and RCU switching

**Verification**:
```bash
# Check kernel logs for version messages
sudo dmesg | grep "suanzi: updating model"
sudo dmesg | grep "suanzi: model.*updated to version"
```

### ✅ P2 (Medium): Snapshot and Quantization
**Problem**:
- `suanzi_model_snapshot_apply` was just a stub
- `suanzi_quantize_layer` didn't record nnos_qparams
- Training weights couldn't maintain consistent scale/zero-point

**Solution**:
1. Added quantization parameter fields to `struct suanzi_layer`:
   - `struct nnos_qparams q_input`
   - `struct nnos_qparams q_output`
   - `struct nnos_qparams q_weight`
   - `bool has_quant_params`

2. Enhanced `suanzi_quantize_layer` to calculate and record quantization parameters:
   - Symmetric quantization: zero_point = 0
   - Asymmetric quantization: full range mapping
   - Records scale_numer, scale_denom, zero_point

3. Implemented full `suanzi_model_snapshot_apply`:
   - Validates snapshot data
   - Copies quantized weights to layers
   - Updates model version
   - Bounds checking for safety

**Files Modified**:
- `drivers/suanzi/include/suanzi_model.h`: Added quantization fields to layer structure
- `drivers/suanzi/core/suanzi_model.c:suanzi_quantize_layer()`: Enhanced with qparams recording
- `drivers/suanzi/core/suanzi_model.c:suanzi_model_quantize()`: Records qparams per layer
- `drivers/suanzi/core/suanzi_model.c:suanzi_model_snapshot_apply()`: Full implementation

**Verification**:
```bash
# Module compiles with quantization support
make O=out M=drivers/suanzi modules

# Check for quantization debug messages
sudo dmesg | grep "suanzi: quantized"
```

### ✅ P3 (Low): Userspace Training Pipeline
**Status**: Already comprehensive with existing scripts

**Available Tools**:
1. **Data Collection**: `suanzi_ringbuf_poll.py`, `suanzi_collect.py`
2. **Training**: `suanzi_train.py`, `suanzi_train_simple.py`
3. **Quantization**: `suanzi_quantize.py`, `suanzi_quant.py`
4. **Code Generation**: `suanzi_gen.py`
5. **Deployment**: `suanzi_deploy.py`, `deploy_tensorflow.py`
6. **End-to-End**: `pipeline.sh`, `full_demo.sh`

## Complete End-to-End Workflow

### Phase 1: Data Collection
```bash
# Start ring buffer polling to collect training data
cd /home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts
python3 suanzi_ringbuf_poll.py --channel-id 1 --output /tmp/training_data.csv

# Or use the collection script
python3 suanzi_collect.py --model-id 1 --samples 10000 --output /tmp/training_data.csv
```

### Phase 2: Model Training
```bash
# Train model with collected data
python3 suanzi_train.py \
    --data /tmp/training_data.csv \
    --model-name tcp_cc \
    --epochs 100 \
    --output /tmp/trained_model.pth

# Or use simple training for quick testing
python3 suanzi_train_simple.py \
    --input-size 16 \
    --hidden-size 32 \
    --output-size 8 \
    --output /tmp/simple_model.pth
```

### Phase 3: Model Quantization
```bash
# Quantize trained model to Q8.8 format
python3 suanzi_quantize.py \
    /tmp/trained_model.pth \
    --output /tmp/quantized_model.json \
    --qfmt Q8_8 \
    --symmetric

# The quantization now properly records scale_numer, scale_denom, zero_point
# These parameters are stored in the layer structure for inference
```

### Phase 4: BPF Code Generation
```bash
# Generate BPF C code from quantized model
python3 suanzi_gen.py \
    /tmp/quantized_model.json \
    --output /tmp/model.bpf.c

# Compile BPF program
clang -O2 -g -target bpf \
    -I/home/wangyuexiang/kernel/drivers/suanzi/include \
    -c /tmp/model.bpf.c \
    -o /tmp/model.bpf.o
```

### Phase 5: Deployment
```bash
# Deploy model to kernel
python3 suanzi_deploy.py \
    /tmp/model.bpf.o \
    --model-id 1 \
    --channel-id 1

# Verify deployment
sudo bpftool prog show
sudo dmesg | grep suanzi
```

### Phase 6: Hot Update (Using RCU)
```bash
# Train new version
python3 suanzi_train.py \
    --data /tmp/new_training_data.csv \
    --model-name tcp_cc_v2 \
    --output /tmp/trained_model_v2.pth

# Quantize and deploy
python3 suanzi_quantize.py /tmp/trained_model_v2.pth \
    --output /tmp/quantized_model_v2.json --qfmt Q8_8

python3 suanzi_gen.py /tmp/quantized_model_v2.json \
    --output /tmp/model_v2.bpf.c

clang -O2 -g -target bpf -c /tmp/model_v2.bpf.c -o /tmp/model_v2.bpf.o

# Hot update without blocking inference (RCU-based)
python3 suanzi_deploy.py /tmp/model_v2.bpf.o --model-id 1 --update

# Check version increment
sudo dmesg | grep "suanzi: updating model 1 to version"
```

## Automated Pipeline

Use the provided pipeline script for automated workflow:

```bash
cd /home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts

# Run complete pipeline
./pipeline.sh \
    --model-name tcp_cc \
    --model-id 1 \
    --qfmt Q8_8 \
    --data /tmp/training_data.csv
```

## Example Applications

### TCP Congestion Control
```bash
cd /home/wangyuexiang/kernel/drivers/suanzi/examples/tcp_cc
./build_and_deploy.sh
```

### Cache Replacement Policy
```bash
cd /home/wangyuexiang/kernel/drivers/suanzi/examples/cache
./build_and_deploy.sh
```

### CPU Scheduler
```bash
cd /home/wangyuexiang/kernel/drivers/suanzi/examples/sched
./build_and_deploy.sh
```

## Verification Commands

### Check Module Status
```bash
# Module loaded
lsmod | grep suanzi_nnos

# kfuncs registered
grep "bpf_nnos_" /proc/kallsyms | head -10

# BTF available
ls -lh /sys/kernel/btf/suanzi_nnos
```

### Check BPF Programs
```bash
# List programs
sudo bpftool prog show

# List maps
sudo bpftool map show

# Dump map contents
sudo bpftool map dump name <map_name>
```

### Monitor Inference
```bash
# Kernel logs
sudo dmesg -w | grep suanzi

# Model statistics
python3 suanzi_deploy.py --query-model 1
```

## Performance Metrics

With all architecture fixes implemented:

1. **Inference Correctness**: ✅ No result loss (unified buffer layout)
2. **Hot Updates**: ✅ Non-blocking (RCU-based switching)
3. **Quantization Accuracy**: ✅ Proper scale/zero-point tracking
4. **Training Pipeline**: ✅ Complete end-to-end workflow

## Troubleshooting

### Module Load Failures
```bash
# Check BTF configuration
grep CONFIG_DEBUG_INFO_BTF /boot/config-$(uname -r)

# Allow BTF mismatches
sudo modprobe -r suanzi_nnos
sudo modprobe suanzi_nnos
```

### eBPF Verifier Errors
```bash
# Check kfunc signatures (must use s32* not void*)
grep "extern int bpf_nnos_" your_program.bpf.c

# Verify buffer sizes
# input_output_buf must be >= (in_dim + out_dim) * sizeof(s32)
```

### Quantization Issues
```bash
# Check quantization parameters
sudo dmesg | grep "suanzi: quantized"

# Verify layer has_quant_params flag
# Should be set to true after quantization
```

## Next Steps

1. **Optimize Performance**: Profile inference latency and optimize hot paths
2. **Add More Operators**: Implement convolution, attention, normalization
3. **Enhance Training**: Add distributed training support
4. **Production Deployment**: Add monitoring, alerting, and rollback mechanisms

## References

- Architecture Fixes: `/home/wangyuexiang/kernel/drivers/suanzi/ARCHITECTURE_FIXES.md`
- Patch File: `/tmp/suanzi_architecture_fix.patch`
- Documentation: `/home/wangyuexiang/kernel/drivers/suanzi/docs/`
- Examples: `/home/wangyuexiang/kernel/drivers/suanzi/examples/`
