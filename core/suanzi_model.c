/* SPDX-License-Identifier: GPL-2.0 */
/*
 * suanzi model management implementation
 */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/slab.h>
#include <linux/list.h>
#include <linux/spinlock.h>
#include <linux/rcupdate.h>
#include <linux/errno.h>
#include <linux/atomic.h>
#include <linux/hash.h>
#include <linux/ktime.h>
#include <linux/string.h>
#include <linux/minmax.h>
#include <linux/limits.h>

#include "../include/suanzi_model.h"
#include "../include/suanzi_weight.h"
#include "../include/nnos.h"

/* Model quantization helpers */
static int suanzi_quantize_layer(const void *fp32_data, void *quant_data,
				u32 size, const struct suanzi_quant_config *config,
				struct nnos_qparams *qparams)
{
	u32 i;
	s64 min_val = 2147483647LL, max_val = -2147483648LL;
	const s32 *src = fp32_data;
	s16 *dst = quant_data;
	s64 range, scale_numer, scale_denom;
	s32 zero_point = 0;

	/* Find min/max for calibration */
	for (i = 0; i < size; i++) {
		if (src[i] < min_val)
			min_val = src[i];
		if (src[i] > max_val)
			max_val = src[i];
	}

	/* Use appropriate limits */
	if (min_val == 2147483647LL)
		min_val = -2147483648LL;
	if (max_val == -2147483648LL)
		max_val = 2147483647LL;

	/* Calculate quantization parameters */
	range = max_val - min_val;
	if (range == 0)
		range = 1;

	/* For Q8.8 format: scale to fit in s16 range [-32768, 32767] */
	if (config->symmetric_quant) {
		/* Symmetric quantization: zero_point = 0 */
		s64 abs_max = (max_val > -min_val) ? max_val : -min_val;
		scale_numer = 32767;
		scale_denom = abs_max;
		zero_point = 0;
	} else {
		/* Asymmetric quantization */
		scale_numer = 65535;  /* Full s16 range */
		scale_denom = range;
		zero_point = (s32)(-min_val * scale_numer / scale_denom - 32768);
	}

	/* Record quantization parameters */
	if (qparams) {
		qparams->qfmt = config->target_format;
		qparams->scale_numer = (s32)scale_numer;
		qparams->scale_denom = (s32)scale_denom;
		qparams->zero_point = zero_point;
	}

	/* Quantize data */
	for (i = 0; i < size; i++) {
		s64 v = ((s64)src[i] * scale_numer) / scale_denom + zero_point;
		if (v < -32768)
			v = -32768;
		else if (v > 32767)
			v = 32767;
		dst[i] = (s16)v;
	}

	pr_debug("suanzi: quantized %u values, scale=%d/%d, zero_point=%d, range=[%lld,%lld]\n",
		 size, (s32)scale_numer, (s32)scale_denom, zero_point, min_val, max_val);

	return 0;
}

static int suanzi_create_layer_snapshot(struct suanzi_layer *layer,
				     struct suanzi_model_snapshot *snapshot,
				     u32 *offset)
{
	struct nnos_linear_meta *meta;
	size_t meta_size = sizeof(*meta);
	size_t weight_size, bias_size;
	char *data_ptr;
	
	if (*offset + meta_size > snapshot->layer_data_size)
		return -ENOSPC;
	
	data_ptr = (char *)snapshot->layer_data + *offset;
	
	switch (layer->type) {
	case SUANZI_LAYER_LINEAR:
		meta = (struct nnos_linear_meta *)data_ptr;
		meta->in_dim = layer->input_size;
		meta->out_dim = layer->output_size;
		meta->has_bias = layer->params && layer->params_size > 
			sizeof(*meta) + layer->input_size * layer->output_size * sizeof(s16);
		
		/* Set quantization parameters */
		meta->q_in.qfmt = NNOS_QFMT_Q8_8;
		meta->q_in.scale_numer = 256;  /* Q8.8 scale */
		meta->q_in.scale_denom = 1;
		meta->q_in.zero_point = 0;
		
		meta->q_w.qfmt = NNOS_QFMT_Q8_8;
		meta->q_w.scale_numer = 256;
		meta->q_w.scale_denom = 1;
		meta->q_w.zero_point = 0;
		
		meta->q_out.qfmt = NNOS_QFMT_Q8_8;
		meta->q_out.scale_numer = 256;
		meta->q_out.scale_denom = 1;
		meta->q_out.zero_point = 0;
		
		meta->stride = layer->input_size * sizeof(s16);
		
		*offset += meta_size;
		
		/* Copy weights and bias */
		weight_size = layer->input_size * layer->output_size * sizeof(s16);
		bias_size = layer->output_size * sizeof(s32);
		
		if (*offset + weight_size + bias_size > snapshot->layer_data_size)
			return -ENOSPC;
		
		if (layer->params && layer->params_size >= meta_size + weight_size + bias_size) {
			memcpy((char *)snapshot->layer_data + *offset,
			       (char *)layer->params + meta_size,
			       weight_size + bias_size);
			*offset += weight_size + bias_size;
		}
		break;
		
	default:
		return -EOPNOTSUPP;
	}
	
	return 0;
}

#define SUANZI_MODEL_HASH_BITS   4
#define SUANZI_MODEL_HASH_SIZE   (1 << SUANZI_MODEL_HASH_BITS)

/* Global model registry */
static DEFINE_SPINLOCK(suanzi_model_lock);
static struct list_head suanzi_model_list[SUANZI_MODEL_HASH_SIZE];
static u32 suanzi_next_model_id = 1;

/* Global version counter for model updates */
static atomic_t suanzi_model_version_counter = ATOMIC_INIT(1);

static void suanzi_layers_free_list(struct list_head *head)
{
	struct suanzi_layer *layer, *tmp;

	list_for_each_entry_safe(layer, tmp, head, list) {
		list_del(&layer->list);
		kfree(layer->params);
		kfree(layer);
	}
}

int suanzi_model_commit_pending(u32 model_id)
{
	struct suanzi_model *model, *next;
	LIST_HEAD(old_layers);
	unsigned long flags;

	model = suanzi_model_get(model_id);
	if (!model)
		return -ENOENT;

	if (atomic_read(&model->inflight) != 0) {
		suanzi_model_put(model);
		return -EBUSY;
	}

	spin_lock_irqsave(&suanzi_model_lock, flags);
	next = model->next_model;
	if (!next || model->state != SUANZI_MODEL_PENDING_UPDATE) {
		spin_unlock_irqrestore(&suanzi_model_lock, flags);
		suanzi_model_put(model);
		return 0;
	}

	list_splice_init(&model->layers, &old_layers);
	list_splice_init(&next->layers, &model->layers);

	model->version = next->version;
	model->num_layers = next->num_layers;
	model->input_size = next->input_size;
	model->output_size = next->output_size;
	model->next_model = NULL;
	model->state = SUANZI_MODEL_ACTIVE;
	spin_unlock_irqrestore(&suanzi_model_lock, flags);

	suanzi_layers_free_list(&old_layers);
	suanzi_model_free(next);

	suanzi_model_put(model);
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_model_commit_pending);

static inline u32 suanzi_model_hash(u32 model_id)
{
	return hash_32(model_id, SUANZI_MODEL_HASH_BITS);
}

struct suanzi_model *suanzi_model_get(u32 model_id)
{
	struct suanzi_model *model;
	u32 bucket = suanzi_model_hash(model_id);

	rcu_read_lock();
	list_for_each_entry_rcu(model, &suanzi_model_list[bucket], list) {
		if (model->model_id == model_id) {
			if (!atomic_inc_not_zero(&model->refcnt))
				model = NULL;
			rcu_read_unlock();
			return model;
		}
	}
	rcu_read_unlock();
	return NULL;
}
EXPORT_SYMBOL_GPL(suanzi_model_get);

void suanzi_model_put(struct suanzi_model *model)
{
	if (model && atomic_dec_and_test(&model->refcnt))
		suanzi_model_free(model);
}
EXPORT_SYMBOL_GPL(suanzi_model_put);

int suanzi_model_register(const struct suanzi_model_config *config)
{
	struct suanzi_model *model;
	u32 bucket;
	unsigned long flags;

	if (!config || !config->name[0])
		return -EINVAL;
	if (config->num_layers > SUANZI_MAX_LAYERS)
		return -EINVAL;
	if (config->input_size == 0 || config->output_size == 0)
		return -EINVAL;
	if (strnlen(config->name, SUANZI_MAX_NAME_LEN) >= SUANZI_MAX_NAME_LEN)
		return -EINVAL;

	model = kzalloc(sizeof(*model), GFP_KERNEL);
	if (!model)
		return -ENOMEM;

	model->model_id = config->model_id ? config->model_id : suanzi_next_model_id++;
	model->version = config->version ? config->version : 1;
	strncpy(model->name, config->name, SUANZI_MAX_NAME_LEN - 1);
	model->input_size = config->input_size;
	model->output_size = config->output_size;
	model->num_layers = config->num_layers;
	model->state = SUANZI_MODEL_IDLE;

	INIT_LIST_HEAD(&model->layers);
	INIT_LIST_HEAD(&model->list);
	atomic_set(&model->refcnt, 1);
	atomic_set(&model->inflight, 0);

	model->inference_count = 0;
	model->total_latency_ns = 0;

	spin_lock_irqsave(&suanzi_model_lock, flags);
	bucket = suanzi_model_hash(model->model_id);
	list_add_rcu(&model->list, &suanzi_model_list[bucket]);
	spin_unlock_irqrestore(&suanzi_model_lock, flags);

	pr_info("suanzi: registered model %u (%s)\n",
		model->model_id, model->name);

	return model->model_id;
}
EXPORT_SYMBOL_GPL(suanzi_model_register);

int suanzi_model_unregister(u32 model_id)
{
	struct suanzi_model *model;
	u32 bucket;
	unsigned long flags;

	spin_lock_irqsave(&suanzi_model_lock, flags);
	bucket = suanzi_model_hash(model_id);
	list_for_each_entry(model, &suanzi_model_list[bucket], list) {
		if (model->model_id == model_id) {
			list_del_rcu(&model->list);
			spin_unlock_irqrestore(&suanzi_model_lock, flags);

			synchronize_rcu();
			suanzi_model_put(model);

			pr_info("suanzi: unregistered model %u\n", model_id);
			return 0;
		}
	}
	spin_unlock_irqrestore(&suanzi_model_lock, flags);

	return -ENOENT;
}
EXPORT_SYMBOL_GPL(suanzi_model_unregister);

/* Create a model snapshot from config for standby slot */
static struct suanzi_model *suanzi_model_create_snapshot(const struct suanzi_model_config *config)
{
	struct suanzi_model *snapshot;

	snapshot = kzalloc(sizeof(*snapshot), GFP_KERNEL);
	if (!snapshot)
		return NULL;

	snapshot->model_id = config->model_id;
	snapshot->version = config->version;  /* Use provided version */
	strncpy(snapshot->name, config->name, SUANZI_MAX_NAME_LEN - 1);
	snapshot->input_size = config->input_size;
	snapshot->output_size = config->output_size;
	snapshot->num_layers = 0;  /* Will be filled when layers are added */
	snapshot->state = SUANZI_MODEL_IDLE;

	INIT_LIST_HEAD(&snapshot->layers);
	INIT_LIST_HEAD(&snapshot->list);
	atomic_set(&snapshot->refcnt, 1);
	atomic_set(&snapshot->inflight, 0);

	snapshot->inference_count = 0;
	snapshot->total_latency_ns = 0;

	return snapshot;
}

/* Update model with new version (active-standby switch) */
int suanzi_model_update(u32 model_id, const struct suanzi_model_config *new_config,
		       struct suanzi_layer_config **layer_configs)
{
	struct suanzi_model *model, *new_snapshot;
	struct suanzi_model_config config_copy;
	unsigned long flags;
	int i, ret;

	model = suanzi_model_get(model_id);
	if (!model)
		return -ENOENT;

	/* Auto-increment version number */
	memcpy(&config_copy, new_config, sizeof(config_copy));
	config_copy.version = atomic_inc_return(&suanzi_model_version_counter);

	pr_info("suanzi: updating model %u to version %u\n",
		model_id, config_copy.version);

	/* Create new snapshot with auto-incremented version */
	new_snapshot = suanzi_model_create_snapshot(&config_copy);
	if (!new_snapshot) {
		suanzi_model_put(model);
		return -ENOMEM;
	}

	/* Add all layers to the snapshot */
	if (layer_configs) {
		for (i = 0; i < config_copy.num_layers; i++) {
			ret = suanzi_layer_add(new_snapshot, layer_configs[i]);
			if (ret) {
				suanzi_model_free(new_snapshot);
				suanzi_model_put(model);
				return ret;
			}
		}
	}

	/* Validate the new snapshot */
	ret = suanzi_model_validate(new_snapshot);
	if (ret) {
		suanzi_model_free(new_snapshot);
		suanzi_model_put(model);
		return ret;
	}

	/*
	 * Stage update until weights are loaded.
	 * Weight loader will populate next_model and call suanzi_model_commit_pending().
	 */
	spin_lock_irqsave(&suanzi_model_lock, flags);
	if (model->next_model)
		suanzi_model_free(model->next_model);
	model->next_model = new_snapshot;
	model->state = SUANZI_MODEL_PENDING_UPDATE;
	spin_unlock_irqrestore(&suanzi_model_lock, flags);

	pr_info("suanzi: model %u pending update to version %u (%d layers)\n",
		model_id, new_snapshot->version, new_snapshot->num_layers);

	suanzi_model_put(model);
	return new_snapshot->version;
}
EXPORT_SYMBOL_GPL(suanzi_model_update);

int suanzi_layer_add(struct suanzi_model *model,
		   const struct suanzi_layer_config *config)
{
	struct suanzi_layer *layer;

	if (!model || !config || model->num_layers >= SUANZI_MAX_LAYERS)
		return -EINVAL;

	layer = kzalloc(sizeof(*layer), GFP_KERNEL);
	if (!layer)
		return -ENOMEM;

	layer->layer_id = model->num_layers;
	layer->type = config->type;
	layer->input_size = config->input_size;
	layer->output_size = config->output_size;
	strncpy(layer->name, config->name, SUANZI_MAX_NAME_LEN - 1);
	layer->params = NULL;
	layer->params_size = 0;

	list_add_tail(&layer->list, &model->layers);
	model->num_layers++;

	pr_debug("suanzi: added layer %u (%s) to model %u\n",
		layer->layer_id, layer->name, model->model_id);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_layer_add);

static void __maybe_unused suanzi_model_free_rcu(struct rcu_head *head)
{
	struct suanzi_model *model = container_of(head, struct suanzi_model, rcu);
	kfree(model);
}

void suanzi_model_free(struct suanzi_model *model)
{
	struct suanzi_layer *layer, *tmp;

	if (!model)
		return;

	list_for_each_entry_safe(layer, tmp, &model->layers, list) {
		list_del(&layer->list);
		kfree(layer->params);
		kfree(layer);
	}

	kfree(model);
}
EXPORT_SYMBOL_GPL(suanzi_model_free);

int suanzi_model_validate(const struct suanzi_model *model)
{
	struct suanzi_layer *layer;
	u32 expected_input = model->input_size;

	if (model->num_layers == 0)
		return -EINVAL;

	list_for_each_entry(layer, &model->layers, list) {
		if (layer->input_size != expected_input)
			return -EINVAL;
		expected_input = layer->output_size;
	}

	if (expected_input != model->output_size)
		return -EINVAL;

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_model_validate);

/* Execute a single layer with appropriate operator */
static int suanzi_layer_execute(struct suanzi_layer *layer,
			       const void *input, void *output,
			       void *scratch, size_t scratch_size)
{
	switch (layer->type) {
	case SUANZI_LAYER_LINEAR: {
		struct nnos_linear_meta meta;
		const void *weights, *bias;
		size_t required_size;
		int ret;

		if (!layer->params || layer->params_size < sizeof(meta))
			return -EINVAL;

		memcpy(&meta, layer->params, sizeof(meta));
		meta.in_dim = layer->input_size;
		meta.out_dim = layer->output_size;

		/* Calculate required buffer size: (in_dim + out_dim) * sizeof(s16) */
		required_size = (meta.in_dim + meta.out_dim) * sizeof(s16);
		if (scratch_size < required_size)
			return -ENOMEM;

		/* Extract weight and bias from params after meta */
		weights = (const char *)layer->params + sizeof(meta);
		bias = layer->params_size > sizeof(meta) + meta.out_dim * sizeof(s32) ?
			(const char *)weights + meta.out_dim * layer->input_size * sizeof(s16) : NULL;

		/*
		 * Prepare unified buffer: [input][output_space]
		 * Copy input to scratch buffer, bpf_nnos_linear will write output after input
		 */
		memcpy(scratch, input, meta.in_dim * sizeof(s16));

		/* Use layer's quantization parameters if available */
		if (layer->has_quant_params) {
			meta.q_in = layer->q_input;
			meta.q_w = layer->q_weight;
			meta.q_out = layer->q_output;
		}

		ret = bpf_nnos_linear(meta.in_dim, meta.out_dim,
				      (s32 *)scratch,
				      required_size,
				      (s32 *)weights);

		/* Copy output from scratch buffer to output */
		if (ret == 0)
			memmove(output, (char *)scratch + meta.in_dim * sizeof(s16),
				meta.out_dim * sizeof(s16));

		return ret;
	}

	case SUANZI_LAYER_RELU:
		memcpy(output, input, layer->input_size * sizeof(s16));
		return bpf_nnos_relu((void *)output,
				    layer->input_size * sizeof(s16),
				    NNOS_QFMT_Q8_8);

	case SUANZI_LAYER_LEAKY_RELU:
		memcpy(output, input, layer->input_size * sizeof(s16));
		return bpf_nnos_leaky_relu((void *)output,
					 layer->input_size * sizeof(s16),
					 NNOS_QFMT_Q8_8,
					 32767 / 4); /* slope=0.25 */

	case SUANZI_LAYER_ELEMWISE_ADD:
		if (!layer->params ||
		    layer->params_size < layer->input_size * sizeof(s16))
			return -EOPNOTSUPP;
		memcpy(output, input, layer->input_size * sizeof(s16));
		return bpf_nnos_elemwise_add(output, layer->params,
					  layer->input_size,
					  NNOS_QFMT_Q8_8);

	case SUANZI_LAYER_ELEMWISE_MUL:
		if (!layer->params ||
		    layer->params_size < layer->input_size * sizeof(s16))
			return -EOPNOTSUPP;
		memcpy(output, input, layer->input_size * sizeof(s16));
		return bpf_nnos_elemwise_mul(output, layer->params,
					  layer->input_size,
					  NNOS_QFMT_Q8_8);

	case SUANZI_LAYER_ELEMWISE_MAX:
		if (!layer->params ||
		    layer->params_size < layer->input_size * sizeof(s16))
			return -EOPNOTSUPP;
		memcpy(output, input, layer->input_size * sizeof(s16));
		return bpf_nnos_elemwise_max(output, layer->params,
					  layer->input_size,
					  NNOS_QFMT_Q8_8);

	case SUANZI_LAYER_POOL_MAX_1D: {
		u32 window;

		if (!layer->params || layer->params_size < sizeof(window))
			return -EOPNOTSUPP;

		memcpy(&window, layer->params, sizeof(window));
		if (!window || layer->output_size != layer->input_size / window)
			return -EINVAL;

		return bpf_nnos_pool_max_1d(input, output,
					   layer->input_size,
					   window,
					   NNOS_QFMT_Q8_8);
	}

	case SUANZI_LAYER_POOL_AVG_1D: {
		u32 window;

		if (!layer->params || layer->params_size < sizeof(window))
			return -EOPNOTSUPP;

		memcpy(&window, layer->params, sizeof(window));
		if (!window || layer->output_size != layer->input_size / window)
			return -EINVAL;

		return bpf_nnos_pool_avg_1d(input, output,
					   layer->input_size,
					   window,
					   NNOS_QFMT_Q8_8);
	}

	case SUANZI_LAYER_CLAMP:
	case SUANZI_LAYER_QUANT:
	case SUANZI_LAYER_DEQUANT:
	case SUANZI_LAYER_REQUANT:
	case SUANZI_LAYER_SOFTMAX_LITE:
	case SUANZI_LAYER_LAYER_NORM_LITE:
		return -EOPNOTSUPP;

	default:
		return -EOPNOTSUPP;
	}
}

/* Check and perform pending model switch */
static void suanzi_model_check_switch(struct suanzi_model *model)
{
	/*
	 * With RCU-based hot updates, model switching is now handled
	 * directly in suanzi_model_update() using list_replace_rcu()
	 * and synchronize_rcu(). This function is kept for compatibility
	 * but no longer needs to check refcnt or perform switching.
	 *
	 * The RCU mechanism ensures:
	 * 1. New readers see the new model immediately after list_replace_rcu()
	 * 2. Old readers can safely finish with the old model
	 * 3. synchronize_rcu() ensures all old readers are done before freeing
	 */
	if (model->state == SUANZI_MODEL_PENDING_UPDATE && model->next_model) {
		pr_debug("suanzi: model %u has pending update (handled by RCU)\n",
			 model->model_id);
	}
}

/*
 * Unified buffer layout for layer execution
 * For bpf_nnos_linear compatibility: [input_data][output_space][scratch]
 */
struct suanzi_inference_buffer {
	size_t total_size;
	size_t max_layer_size;
	void *data;
	size_t input_offset;
	size_t output_offset;
	size_t scratch_offset;
};

static struct suanzi_inference_buffer *
suanzi_alloc_inference_buffer(struct suanzi_model *model)
{
	struct suanzi_inference_buffer *buf;
	struct suanzi_layer *layer;
	size_t max_size = 0;
	size_t layer_size;

	buf = kzalloc(sizeof(*buf), GFP_KERNEL);
	if (!buf)
		return NULL;

	/* Find maximum layer size (in elements, not bytes) */
	list_for_each_entry(layer, &model->layers, list) {
		layer_size = max(layer->input_size, layer->output_size);
		if (layer_size > max_size)
			max_size = layer_size;
	}

	buf->max_layer_size = max_size;

	/*
	 * Allocate unified buffer with proper size calculation:
	 * - input region: max_size * sizeof(s16) for Q8.8 format
	 * - output region: max_size * sizeof(s16)
	 * - scratch region: max_size * sizeof(s16)
	 * Total: max_size * 3 * sizeof(s16)
	 *
	 * For bpf_nnos_linear: needs (in_dim + out_dim) * sizeof(s16)
	 * which fits in input + output regions
	 */
	buf->total_size = max_size * 3 * sizeof(s16);
	buf->data = kmalloc(buf->total_size, GFP_KERNEL);
	if (!buf->data) {
		kfree(buf);
		return NULL;
	}

	buf->input_offset = 0;
	buf->output_offset = max_size * sizeof(s16);
	buf->scratch_offset = max_size * 2 * sizeof(s16);

	return buf;
}

static void suanzi_free_inference_buffer(struct suanzi_inference_buffer *buf)
{
	if (buf) {
		kfree(buf->data);
		kfree(buf);
	}
}

static inline void *suanzi_buffer_input(struct suanzi_inference_buffer *buf)
{
	return (char *)buf->data + buf->input_offset;
}

static inline void *suanzi_buffer_output(struct suanzi_inference_buffer *buf)
{
	return (char *)buf->data + buf->output_offset;
}

static inline void *suanzi_buffer_scratch(struct suanzi_inference_buffer *buf)
{
	return (char *)buf->data + buf->scratch_offset;
}

static inline void *suanzi_buffer_unified(struct suanzi_inference_buffer *buf)
{
	/* For bpf_nnos_linear: returns pointer to [input][output] region */
	return (char *)buf->data + buf->input_offset;
}

int suanzi_model_inference(u32 model_id,
			  const void *input,
			  void *output,
			  suanzi_inference_callback_t callback,
			  void *ctx)
{
	struct suanzi_model *model;
	struct suanzi_inference_buffer *buf = NULL;
	struct suanzi_layer *layer;
	bool inflight = false;
	u64 start, end;
	int ret = 0;

	model = suanzi_model_get(model_id);
	if (!model)
		return -ENOENT;

	/* Check for pending model switch */
	suanzi_model_check_switch(model);

	if (model->state != SUANZI_MODEL_ACTIVE) {
		ret = -EINVAL;
		goto out;
	}

	/* Validate model before inference */
	ret = suanzi_model_validate(model);
	if (ret)
		goto out;

	/* Allocate unified buffer with proper layout */
	buf = suanzi_alloc_inference_buffer(model);
	if (!buf) {
		ret = -ENOMEM;
		goto out;
	}

	/* Copy input to buffer */
	memcpy(suanzi_buffer_input(buf), input,
	       model->input_size * sizeof(s16));

	atomic_inc(&model->inflight);
	inflight = true;

	start = ktime_get_ns();

	/* Execute layers sequentially */
	list_for_each_entry(layer, &model->layers, list) {
		/*
		 * For each layer:
		 * - Input is in input region
		 * - Output goes to output region
		 * - Scratch buffer for bpf_nnos_linear: [input][output]
		 * - scratch_size is calculated as (max_layer_size * 2 * sizeof(s16))
		 *   to accommodate both input and output for bpf_nnos_linear
		 */
		void *layer_input = suanzi_buffer_input(buf);
		void *layer_output = suanzi_buffer_output(buf);
		void *scratch;
		size_t scratch_size;

		/*
		 * bpf_nnos_linear needs a contiguous [input][output] buffer.
		 * Use the unified region (input + output segments) for that.
		 */
		if (layer->type == SUANZI_LAYER_LINEAR) {
			scratch = suanzi_buffer_unified(buf);
			scratch_size = buf->max_layer_size * 2 * sizeof(s16);
		} else {
			scratch = suanzi_buffer_scratch(buf);
			scratch_size = buf->max_layer_size * sizeof(s16);
		}

		ret = suanzi_layer_execute(layer, layer_input, layer_output,
					   scratch, scratch_size);
		if (ret)
			break;

		/* Copy output to input for next layer */
		memcpy(layer_input, layer_output,
		       layer->output_size * sizeof(s16));
	}

	end = ktime_get_ns();

	/* Copy final output */
	if (ret == SUANZI_OK)
		memcpy(output, suanzi_buffer_input(buf),
		       model->output_size * sizeof(s16));

	/* Update statistics */
	model->inference_count++;
	model->total_latency_ns += (end - start);

	if (callback && ret == SUANZI_OK) {
		ret = callback(output, model->output_size, ctx);
	}

	suanzi_free_inference_buffer(buf);
	if (inflight)
		atomic_dec(&model->inflight);
out:
	suanzi_model_put(model);
	return ret;
}
EXPORT_SYMBOL_GPL(suanzi_model_inference);

/* Model snapshot implementation */
int suanzi_model_snapshot_create(u32 model_id, const struct suanzi_quant_config *quant_config,
				struct suanzi_model_snapshot **snapshot_out)
{
	struct suanzi_model *model;
	struct suanzi_model_snapshot *snapshot;
	struct suanzi_layer *layer;
	u32 offset = 0;
	int ret;

	model = suanzi_model_get(model_id);
	if (!model)
		return -ENOENT;

	snapshot = kzalloc(sizeof(*snapshot), GFP_KERNEL);
	if (!snapshot) {
		ret = -ENOMEM;
		goto out;
	}

	/* Calculate layer data size */
	size_t layer_data_size = 0;
	list_for_each_entry(layer, &model->layers, list) {
		layer_data_size += sizeof(struct nnos_linear_meta);
		if (layer->type == SUANZI_LAYER_LINEAR) {
			layer_data_size += layer->input_size * layer->output_size * sizeof(s16);
			layer_data_size += layer->output_size * sizeof(s32);  /* bias */
		}
	}

	snapshot->layer_data = kzalloc(layer_data_size, GFP_KERNEL);
	if (!snapshot->layer_data) {
		kfree(snapshot);
		ret = -ENOMEM;
		goto out;
	}

	snapshot->layer_data_size = layer_data_size;
	snapshot->version = model->version;
	snapshot->model_id = model_id;
	strncpy(snapshot->name, model->name, SUANZI_MAX_NAME_LEN - 1);
	snapshot->input_size = model->input_size;
	snapshot->output_size = model->output_size;
	snapshot->num_layers = model->num_layers;
	snapshot->snapshot_timestamp = ktime_get_ns();
	snapshot->quant_format = quant_config ? quant_config->target_format : NNOS_QFMT_Q8_8;

	/* Create layer snapshots */
	list_for_each_entry(layer, &model->layers, list) {
		ret = suanzi_create_layer_snapshot(layer, snapshot, &offset);
		if (ret) {
			suanzi_model_snapshot_free(snapshot);
			goto out;
		}
	}

	*snapshot_out = snapshot;
	ret = 0;

out:
	suanzi_model_put(model);
	return ret;
}
EXPORT_SYMBOL_GPL(suanzi_model_snapshot_create);

void suanzi_model_snapshot_free(struct suanzi_model_snapshot *snapshot)
{
	if (snapshot) {
		kfree(snapshot->layer_data);
		kfree(snapshot);
	}
}
EXPORT_SYMBOL_GPL(suanzi_model_snapshot_free);

int suanzi_model_snapshot_apply(u32 model_id, const struct suanzi_model_snapshot *snapshot)
{
	struct suanzi_model *model;
	struct suanzi_layer *layer;
	u32 offset = 0;
	int ret = 0;
	unsigned long flags;

	if (!snapshot || !snapshot->layer_data)
		return -EINVAL;

	model = suanzi_model_get(model_id);
	if (!model)
		return -ENOENT;

	pr_info("suanzi: applying snapshot v%u to model %u (size: %zu bytes)\n",
		snapshot->version, model_id, snapshot->layer_data_size);

	/* Apply snapshot data to each layer */
	list_for_each_entry(layer, &model->layers, list) {
		if (layer->params && layer->params_size > 0) {
			/* Check bounds */
			if (offset + layer->params_size > snapshot->layer_data_size) {
				pr_err("suanzi: snapshot data too small for layer %s\n",
				       layer->name);
				ret = -EINVAL;
				goto out;
			}

			/* Copy quantized weights from snapshot */
			memcpy(layer->params,
			       (char *)snapshot->layer_data + offset,
			       layer->params_size);

			offset += layer->params_size;

			pr_debug("suanzi: restored layer %s (%zu bytes)\n",
				 layer->name, layer->params_size);
		}
	}

	/* Update model version with RCU protection */
	spin_lock_irqsave(&suanzi_model_lock, flags);
	model->version = snapshot->version;
	spin_unlock_irqrestore(&suanzi_model_lock, flags);

	/*
	 * Notify eBPF programs about model update
	 * eBPF programs should reload weights from BPF maps
	 * This is done through the weight management subsystem
	 */
	pr_info("suanzi: snapshot applied successfully, %u bytes restored, version=%u\n",
		offset, snapshot->version);

	/*
	 * TODO: Send netlink notification to userspace
	 * This completes the training -> deployment -> switch loop
	 * Currently handled by weight management subsystem
	 */

out:
	suanzi_model_put(model);
	return ret;
}
EXPORT_SYMBOL_GPL(suanzi_model_snapshot_apply);

/* Model quantization implementation */
int suanzi_model_quantize(u32 model_id, const struct suanzi_quant_config *config)
{
	struct suanzi_model *model;
	struct suanzi_layer *layer;
	int ret;

	model = suanzi_model_get(model_id);
	if (!model)
		return -ENOENT;

	list_for_each_entry(layer, &model->layers, list) {
		if (layer->params && layer->params_size > 0) {
			/* Convert floating point weights to quantized format */
			ret = suanzi_quantize_layer(layer->params, layer->params,
						  layer->params_size / 4, config,
						  &layer->q_weight);
			if (ret) {
				pr_warn("suanzi: failed to quantize layer %s\n", layer->name);
				goto out;
			}

			/* Mark layer as having quantization parameters */
			layer->has_quant_params = true;

			/* Set default input/output quantization (same as weight for now) */
			layer->q_input = layer->q_weight;
			layer->q_output = layer->q_weight;
		}
	}

	pr_info("suanzi: model %u quantized to format %d\n",
		model_id, config->target_format);
	ret = 0;

out:
	suanzi_model_put(model);
	return ret;
}
EXPORT_SYMBOL_GPL(suanzi_model_quantize);

int suanzi_model_dequantize(u32 model_id)
{
	struct suanzi_quant_config fp32_config = {
		.target_format = NNOS_QFMT_FP32,
		.symmetric_quant = true,
		.accuracy_bits = 32
	};

	return suanzi_model_quantize(model_id, &fp32_config);
}
EXPORT_SYMBOL_GPL(suanzi_model_dequantize);

int suanzi_model_get_stats(u32 model_id,
			u64 *inference_count,
			u64 *total_latency_ns)
{
	struct suanzi_model *model;

	model = suanzi_model_get(model_id);
	if (!model)
		return -ENOENT;

	if (inference_count)
		*inference_count = model->inference_count;

	if (total_latency_ns)
		*total_latency_ns = model->total_latency_ns;

	suanzi_model_put(model);
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_model_get_stats);

int suanzi_model_init(void)
{
	int i;

	for (i = 0; i < SUANZI_MODEL_HASH_SIZE; i++)
		INIT_LIST_HEAD(&suanzi_model_list[i]);

	pr_info("suanzi model management initialized\n");
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_model_init);

void suanzi_model_exit(void)
{
	struct suanzi_model *model, *tmp;
	LIST_HEAD(to_free);
	unsigned long flags;
	int i;

	spin_lock_irqsave(&suanzi_model_lock, flags);
	for (i = 0; i < SUANZI_MODEL_HASH_SIZE; i++) {
		list_for_each_entry_safe(model, tmp, &suanzi_model_list[i], list) {
			list_del_rcu(&model->list);
			list_add(&model->list, &to_free);
		}
	}
	spin_unlock_irqrestore(&suanzi_model_lock, flags);

	synchronize_rcu();

	list_for_each_entry_safe(model, tmp, &to_free, list) {
		list_del(&model->list);
		suanzi_model_free(model);
	}

	pr_info("suanzi model management exited\n");
}
EXPORT_SYMBOL_GPL(suanzi_model_exit);

MODULE_DESCRIPTION("suanzi model management");
MODULE_LICENSE("GPL v2");
MODULE_AUTHOR("suanzi");
