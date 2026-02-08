/* SPDX-License-Identifier: GPL-2.0 */
/*
 * suanzi - eBPF-based Neural Network Infrastructure for Kernel
 *
 * Architecture Overview:
 * - Operators: Fixed-point neural network operators callable via kfunc
 * - Model Management: Dynamic model registration and execution
 * - Weight Storage: BPF maps for model weights with hot-reload support
 * - Data Channel: Ring buffer/perf buffer for training data collection
 * - Training Pipeline: Userspace training, quantization, and model updates
 */

#ifndef _SUANZI_H
#define _SUANZI_H

#include <linux/types.h>

/* Return codes */
#define SUANZI_OK              0
#define SUANZI_ERROR           -1
#define SUANZI_INVAL           -EINVAL
#define SUANZI_NOMEM           -ENOMEM
#define SUANZI_EXIST           -EEXIST
#define SUANZI_NOTFOUND        -ENOENT
#define SUANZI_NOSUPP          -EOPNOTSUPP

/* Model limits */
#define SUANZI_MAX_MODELS      16
#define SUANZI_MAX_LAYERS      32
#define SUANZI_MAX_NAME_LEN    32

/* Layer types */
enum suanzi_layer_type {
	SUANZI_LAYER_LINEAR = 0,
	SUANZI_LAYER_RELU,
	SUANZI_LAYER_LEAKY_RELU,
	SUANZI_LAYER_ELEMWISE_ADD,
	SUANZI_LAYER_ELEMWISE_MUL,
	SUANZI_LAYER_ELEMWISE_MAX,
	SUANZI_LAYER_CLAMP,
	SUANZI_LAYER_QUANT,
	SUANZI_LAYER_DEQUANT,
	SUANZI_LAYER_REQUANT,
	SUANZI_LAYER_POOL_MAX_1D,
	SUANZI_LAYER_POOL_AVG_1D,
	SUANZI_LAYER_SOFTMAX_LITE,
	SUANZI_LAYER_LAYER_NORM_LITE,
};

/* Model state */
enum suanzi_model_state {
	SUANZI_MODEL_IDLE = 0,
	SUANZI_MODEL_ACTIVE,
	SUANZI_MODEL_PENDING_UPDATE,
};

/* Forward declarations */
struct suanzi_layer;
struct suanzi_model;

/* Layer configuration */
struct suanzi_layer_config {
	enum suanzi_layer_type type;
	u32 input_size;
	u32 output_size;
	char name[SUANZI_MAX_NAME_LEN];
	void *private_data;
};

/* Model configuration */
struct suanzi_model_config {
	u32 model_id;
	u32 version;
	u32 input_size;
	u32 output_size;
	u32 num_layers;
	char name[SUANZI_MAX_NAME_LEN];
};

/* Inference result callback */
typedef int (*suanzi_inference_callback_t)(const void *output,
					   u32 output_size,
					   void *ctx);

#endif /* _SUANZI_H */