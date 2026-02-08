/* SPDX-License-Identifier: GPL-2.0 */
/*
 * suanzi model management - Dynamic model registration and execution
 */

#ifndef _SUANZI_MODEL_H
#define _SUANZI_MODEL_H

#include "suanzi.h"
#include "nnos.h"
#include <linux/list.h>
#include <linux/spinlock.h>
#include <linux/rcupdate.h>

struct suanzi_layer {
	struct list_head list;
	u32 layer_id;
	enum suanzi_layer_type type;
	u32 input_size;
	u32 output_size;
	char name[SUANZI_MAX_NAME_LEN];

	/* Layer-specific parameters */
	void *params;
	size_t params_size;

	/* For BPF integration: map references */
	u32 weight_map_fd;
	u32 bias_map_fd;
	u32 scratch_map_fd;

	/* Quantization parameters for this layer */
	struct nnos_qparams q_input;
	struct nnos_qparams q_output;
	struct nnos_qparams q_weight;
	bool has_quant_params;
};

struct suanzi_model {
	struct list_head list;
	u32 model_id;
	u32 version;
	char name[SUANZI_MAX_NAME_LEN];

	u32 input_size;
	u32 output_size;
	u32 num_layers;

	enum suanzi_model_state state;

	/* Layer list */
	struct list_head layers;

	/* For hot-reload: double-buffering */
	struct suanzi_model *next_model;

	/* Statistics */
	u64 inference_count;
	u64 total_latency_ns;

	/* Number of in-flight inferences on this model */
	atomic_t inflight;

	/* Reference counting */
	atomic_t refcnt;

	/* RCU protection */
	struct rcu_head rcu;
};

struct suanzi_inference_ctx {
	struct suanzi_model *model;
	void *input;
	void *output;
	void *scratch;
	size_t scratch_size;
	u64 timestamp;
};

/* Model management API */
int suanzi_model_register(const struct suanzi_model_config *config);
int suanzi_model_unregister(u32 model_id);
int suanzi_model_update(u32 model_id, const struct suanzi_model_config *new_config,
		       struct suanzi_layer_config **layer_configs);

/* Commit a pending update after weights are ready */
int suanzi_model_commit_pending(u32 model_id);
struct suanzi_model *suanzi_model_get(u32 model_id);
void suanzi_model_put(struct suanzi_model *model);

/* Layer management API */
int suanzi_layer_add(struct suanzi_model *model,
		    const struct suanzi_layer_config *config);
int suanzi_layer_remove(struct suanzi_model *model, u32 layer_id);

/* Inference API */
int suanzi_model_inference(u32 model_id,
			  const void *input,
			  void *output,
			  suanzi_inference_callback_t callback,
			  void *ctx);

/* Model statistics */
int suanzi_model_get_stats(u32 model_id,
			   u64 *inference_count,
			   u64 *total_latency_ns);

/* Model snapshot support */
struct suanzi_model_snapshot {
	u32 version;
	u32 model_id;
	char name[SUANZI_MAX_NAME_LEN];
	u32 input_size;
	u32 output_size;
	u32 num_layers;
	
	/* Quantized layer data */
	void *layer_data;
	size_t layer_data_size;
	
	/* Model metadata */
	u64 snapshot_timestamp;
	nnos_qfmt_t quant_format;
};

/* Model quantization support */
struct suanzi_quant_config {
	nnos_qfmt_t target_format;
	u32 calibration_samples;
	bool symmetric_quant;
	u8 accuracy_bits;
};

/* Internal helpers */
int suanzi_model_validate(const struct suanzi_model *model);
void suanzi_model_free(struct suanzi_model *model);

/* Model snapshot API */
int suanzi_model_snapshot_create(u32 model_id, const struct suanzi_quant_config *quant_config,
				struct suanzi_model_snapshot **snapshot);
int suanzi_model_snapshot_apply(u32 model_id, const struct suanzi_model_snapshot *snapshot);
void suanzi_model_snapshot_free(struct suanzi_model_snapshot *snapshot);

/* Model quantization API */
int suanzi_model_quantize(u32 model_id, const struct suanzi_quant_config *config);
int suanzi_model_dequantize(u32 model_id);

#endif /* _SUANZI_MODEL_H */
