#!/bin/bash
# SPDX-License-Identifier: GPL-2.0
# suanzi training pipeline - Complete workflow from training to deployment

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Configuration
MODEL_NAME="tcp_cc"
MODEL_ID=1
CHANNEL_ID=1
QFMT="Q8_8"
DATA_FILE=""
TRAINED_MODEL=""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -m|--model-name)
            MODEL_NAME="$2"
            shift 2
            ;;
        -i|--model-id)
            MODEL_ID="$2"
            shift 2
            ;;
        -q|--qfmt)
            QFMT="$2"
            shift 2
            ;;
    -d|--data)
        DATA_FILE="$2"
        shift 2
        ;;
    -t|--trained-model)
        TRAINED_MODEL="$2"
        shift 2
        ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  -m, --model-name NAME     Model name (default: tcp_cc)"
            echo "  -i, --model-id ID        Model ID (default: 1)"
            echo "  -q, --qfmt FORMAT        Quantization format (default: Q8_8)"
            echo "  -d, --data FILE          Training data file (optional)"
            echo "  -t, --trained-model FILE Pretrained model .npz (skip training)"
            echo "  -h, --help               Show this help message"
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            exit 1
            ;;
    esac
done

log_info "Starting suanzi training pipeline"
log_info "Model: $MODEL_NAME (ID: $MODEL_ID)"
log_info "Quantization format: $QFMT"

# Step 1: Train model
log_info "Step 1: Training model..."
mkdir -p "$PROJECT_ROOT/build"

if [ -z "$TRAINED_MODEL" ]; then
    if [ -z "$DATA_FILE" ]; then
        log_error "Training data is required for the default trainer"
        log_error "Use -d/--data or provide -t/--trained-model"
        exit 1
    fi

    python3 "$PROJECT_ROOT/userspace/scripts/suanzi_train_simple.py" \
        --data "$DATA_FILE" \
        --output "$PROJECT_ROOT/build"

    TRAINED_MODEL="$PROJECT_ROOT/build/qos_classifier_simple.npz"
fi

if [ ! -f "$TRAINED_MODEL" ]; then
    log_error "Trained model not found: $TRAINED_MODEL"
    exit 1
fi

# Step 2: Quantize model
log_info "Step 2: Quantizing model..."
python3 "$PROJECT_ROOT/userspace/scripts/suanzi_quantize.py" \
    --model "$TRAINED_MODEL" \
    --output "$PROJECT_ROOT/build"

if [ $? -ne 0 ]; then
    log_error "Quantization failed"
    exit 1
fi

# Step 3: Generate BPF code
log_info "Step 3: Generating BPF code..."
MODEL_JSON="$PROJECT_ROOT/build/${MODEL_NAME}.json"

SUANZI_MODEL="$PROJECT_ROOT/build/qos_classifier_q8_8.npz" \
SUANZI_MODEL_JSON="$MODEL_JSON" \
python3 - <<'PY'
import json
import numpy as np
import os

model_path = os.environ.get("SUANZI_MODEL")
out_path = os.environ.get("SUANZI_MODEL_JSON")

data = np.load(model_path, allow_pickle=True)
cfg = data.get("model_config", {}).item()
input_dim = int(cfg.get("input_dim", data["W1_q"].shape[0]))
hidden_dim = int(cfg.get("hidden_dim", data["W1_q"].shape[1]))
output_dim = int(cfg.get("output_dim", data["W2_q"].shape[1]))

model = {
    "name": "suanzi_model",
    "model_id": 1,
    "input_size": input_dim,
    "output_size": output_dim,
    "num_layers": 3,
    "layers": [
        {
            "name": "fc1",
            "type": "SUANZI_LAYER_LINEAR",
            "input_size": input_dim,
            "output_size": hidden_dim,
            "params": {"weights_shape": [hidden_dim, input_dim], "bias_shape": [hidden_dim]},
        },
        {
            "name": "relu1",
            "type": "SUANZI_LAYER_RELU",
            "input_size": hidden_dim,
            "output_size": hidden_dim,
            "params": {},
        },
        {
            "name": "fc2",
            "type": "SUANZI_LAYER_LINEAR",
            "input_size": hidden_dim,
            "output_size": output_dim,
            "params": {"weights_shape": [output_dim, hidden_dim], "bias_shape": [output_dim]},
        },
    ],
}

with open(out_path, "w") as f:
    json.dump(model, f, indent=2)
PY

python3 "$PROJECT_ROOT/userspace/scripts/suanzi_gen.py" \
    "$MODEL_JSON" \
    --output "$PROJECT_ROOT/build/${MODEL_NAME}.bpf.c"

if [ $? -ne 0 ]; then
    log_error "BPF code generation failed"
    exit 1
fi

# Step 4: Compile BPF program
log_info "Step 4: Compiling BPF program..."
clang -O2 -g -target bpf \
    -I"$PROJECT_ROOT/include" \
    -c "$PROJECT_ROOT/build/${MODEL_NAME}.bpf.c" \
    -o "$PROJECT_ROOT/build/${MODEL_NAME}.bpf.o"

if [ $? -ne 0 ]; then
    log_error "BPF compilation failed"
    exit 1
fi

# Step 5: Deploy to kernel
log_info "Step 5: Deploying to kernel..."
python3 "$PROJECT_ROOT/userspace/scripts/suanzi_deploy.py" \
    --model "$PROJECT_ROOT/build/qos_classifier_q8_8.npz" \
    --model-id "$MODEL_ID" \
    --model-name "$MODEL_NAME" \
    --qfmt "$QFMT"

if [ $? -ne 0 ]; then
    log_error "Deployment failed"
    exit 1
fi

log_info "Pipeline completed successfully!"
log_info "Model $MODEL_NAME (ID: $MODEL_ID) deployed to kernel"
log_info ""
log_info "Next steps:"
log_info "  1. Verify BPF program: bpftool prog show"
log_info "  2. Attach to hook point (e.g., TC, XDP, kprobe)"
log_info "  3. Monitor model performance: dmesg | grep suanzi"

exit 0
