# suanzi TCP Congestion Control Example

This example demonstrates how to use suanzi for TCP congestion control inference.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    Kernel Space                    │
│  ┌──────────────────────────────────────────┐  │
│  │ suanzi_nnos.ko                     │  │
│  │  - Operators (Linear, ReLU, etc.)   │  │
│  │  - Model management                  │  │
│  │  - Data channel                     │  │
│  └──────────────────────────────────────────┘  │
│                  │ kfunc                    │
│  ┌──────────────────────────────────────────┐  │
│  │ suanzi_inference.bpf.o              │  │
│  │  - TC ingress hook                    │  │
│  │  - Feature extraction                │  │
│  │  - Inference via kfunc               │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────┘
                        │ Netlink
┌─────────────────────────────────────────────────────┐
│                  Userspace                    │
│  ┌──────────────────────────────────────────┐  │
│  │ Model training & quantization        │  │
│  │  - PyTorch/TensorFlow              │  │
│  │  - suanzi Python tools             │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────┘
```

## Example Model

Simple neural network for TCP CC decisions:

```
Input (4 features):
  - RTT ratio
  - Send ratio
  - Loss rate
  - Throughput trend

Hidden layer (4 units):
  - Linear(4 -> 4)
  - ReLU

Output layer (2 values):
  - Linear(4 -> 2)
  - [0] = cwnd_adjust
  - [1] = rate_adjust
```

## Features

### Inference in Kernel

- **Feature Extraction**: Extract TCP metrics from `struct tcp_sock`
- **Model Inference**: Call suanzi operators via kfunc
- **Decision Making**: Adjust congestion window and pacing rate
- **Data Collection**: Sample input/output for training

### Training in Userspace

- **Data Collection**: Receive samples via Netlink/Perf buffer
- **Model Training**: Train with PyTorch/TensorFlow
- **Quantization**: Convert to fixed-point format
- **Model Update**: Deploy new model to kernel

## Usage

### Build

```bash
cd examples/tcp_cc
./build.sh
```

### Deploy

```bash
cd build
sudo ./load.sh
```

### Test

```bash
cd build
sudo ./test.sh
```

### Unload

```bash
cd build
sudo ./unload.sh
```

## Model Definition Example

```python
from suanzi import Model, Linear, ReLU

# Define TCP CC model
model = Model("tcp_cc")
model.add(Linear(input_size=4, output_size=4))
model.add(ReLU())
model.add(Linear(input_size=4, output_size=2))
model.save("tcp_cc_model.json")

# Quantize
python3 ../userspace/scripts/suanzi_quant.py \
    tcp_cc_model.pth \
    --output quantized_tcp_cc.json \
    --qfmt Q8_8

# Generate BPF code
python3 ../userspace/scripts/suanzi_gen.py \
    quantized_tcp_cc.json \
    --output suanzi_inference.bpf.c
```

## BPF Program

The BPF program `suanzi_inference.bpf.c` implements:

1. **BPF Maps**:
   - `model_meta_map`: Model metadata
   - `weight_map`: Neural network weights
   - `bias_map`: Bias values
   - `scratch_map`: Per-CPU scratch buffer

2. **Layers**:
   - Linear layer with matrix multiplication
   - ReLU activation
   - Output decision logic

3. **Hook Point**:
   - TC ingress on loopback interface
   - In real implementation: TC on actual network interface

## Integration Points

### 1. Feature Extraction

In `suanzi_inference.bpf.c`, replace hardcoded input with:

```c
struct bpf_sock_ops *skops = bpf_skc_lookup_tcp(skb);
if (skops) {
    struct tcp_sock *tp = bpf_skc_to_tcp_sock(skops);
    
    // Extract RTT, throughput, loss rate
    __s32 rtt_ratio = ...;
    __s32 send_ratio = ...;
    __s32 loss_rate = ...;
    __s32 throughput_trend = ...;
    
    __s16 input[4] = {rtt_ratio, send_ratio, loss_rate, throughput_trend};
}
```

### 2. Apply Decision

Apply inference result:

```c
if (output[0] > 0) {
    // Increase congestion window
    struct bpf_sock_ops *skops = bpf_skc_lookup_tcp(skb);
    struct tcp_sock *tp = bpf_skc_to_tcp_sock(skops);
    
    tp->snd_cwnd = min(tp->snd_cwnd + (u32)output[0], max_cwnd);
} else if (output[0] < 0) {
    // Decrease congestion window
    struct bpf_sock_ops *skops = bpf_skc_lookup_tcp(skb);
    struct tcp_sock *tp = bpf_skc_to_tcp_sock(skops);
    
    tp->snd_cwnd = max(tp->snd_cwnd - (u32)abs(output[0]), min_cwnd);
}

// Adjust pacing rate
sk->sk_pacing_rate = calculate_pacing_rate(output[1]);
```

### 3. Data Collection

Sample input/output for training:

```c
// In userspace Netlink handler
struct suanzi_sample {
    __u64 timestamp;
    __s32 input[4];
    __s32 output[2];
    __u32 flow_id;
};

// Send sample to userspace
bpf_ringbuf_submit(&ringbuf, &sample, sizeof(sample));
```

## Training Workflow

1. **Collect Data**: Run inference for time period
2. **Extract Samples**: Retrieve via Netlink/Perf buffer
3. **Train Model**: `python train_tcp_cc.py samples.npy`
4. **Quantize**: `python3 suanzi_quant.py model.pth --qfmt Q8_8`
5. **Generate BPF**: `python3 suanzi_gen.py quantized.json`
6. **Deploy**: Update kernel maps with new weights

## Advantages over Traditional CC

- **Adaptive**: Model learns network characteristics
- **Multi-objective**: Optimize for RTT, throughput, loss
- **Context-aware**: Consider per-flow and system state
- **Updatable**: Retrain and redeploy without kernel rebuild

## Limitations

- **Model Size**: Must fit in BPF verifier limits
- **Latency**: Inference adds microsecond overhead
- **Complexity**: Requires ML expertise for training
- **Debugging**: BPF verifier errors can be hard to debug

## References

- TCP Congestion Control: Documentation/networking/tcp.txt
- BPF TC Documentation: Documentation/bpf/prog_tc.rst
- suanzi Operators: `include/nnos.h`
- suanzi Model API: `include/suanzi_model.h`