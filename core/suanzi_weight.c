/* SPDX-License-Identifier: GPL-2.0 */
/*
 * suanzi weight management - BPF map-based weight storage
 */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/errno.h>
#include <linux/spinlock.h>

#include "../include/suanzi_weight.h"
#include "../include/suanzi.h"
#include "../include/nnos.h"
#include "../include/suanzi_model.h"

#define SUANZI_WEIGHT_MAP_MAX  64
#define SUANZI_PINNED_PATH_LEN   256

/* Weight map entry */
struct suanzi_weight_map {
	struct list_head list;
	u32 map_id;
	u32 model_id;
	u32 layer_id;
	u32 bpf_fd;
	char pinned_path[SUANZI_PINNED_PATH_LEN];
	size_t data_size;
	u32 version;
	bool active;
};

/* Global weight map registry */
static DEFINE_SPINLOCK(suanzi_weight_lock);
static struct list_head suanzi_weight_map_list;
static u32 suanzi_next_map_id = 1;

static int suanzi_weight_apply_to_model(u32 model_id, const void *weight_data,
				      size_t weight_size)
{
	struct suanzi_model *model;
	struct suanzi_model *target;
	struct suanzi_layer *layer;
	const u8 *p = weight_data;
	size_t off = 0;

	if (!weight_data || !weight_size)
		return -EINVAL;

	model = suanzi_model_get(model_id);
	if (!model)
		return -ENOENT;

	if (atomic_read(&model->inflight) != 0) {
		suanzi_model_put(model);
		return -EBUSY;
	}

	/* If an update is pending, load weights into the staged model. */
	target = model;
	if (READ_ONCE(model->state) == SUANZI_MODEL_PENDING_UPDATE && model->next_model)
		target = model->next_model;

	list_for_each_entry(layer, &target->layers, list) {
		struct nnos_linear_meta meta;
		size_t wbytes, bbytes, psize;
		u32 window;

		if (layer->type != SUANZI_LAYER_LINEAR)
			goto non_linear;

		if (off + sizeof(meta) > weight_size) {
			suanzi_model_put(model);
			return -EINVAL;
		}

		memcpy(&meta, p + off, sizeof(meta));
		off += sizeof(meta);

		if (meta.in_dim != layer->input_size ||
		    meta.out_dim != layer->output_size) {
			suanzi_model_put(model);
			return -EINVAL;
		}

		wbytes = (size_t)meta.in_dim * (size_t)meta.out_dim * sizeof(s16);
		bbytes = meta.has_bias ? (size_t)meta.out_dim * sizeof(s32) : 0;
		psize = sizeof(meta) + wbytes + bbytes;

		if (off + wbytes + bbytes > weight_size) {
			suanzi_model_put(model);
			return -EINVAL;
		}

		kfree(layer->params);
		layer->params = kmalloc(psize, GFP_KERNEL);
		if (!layer->params) {
			suanzi_model_put(model);
			return -ENOMEM;
		}
		layer->params_size = psize;

		memcpy(layer->params, &meta, sizeof(meta));
		memcpy((u8 *)layer->params + sizeof(meta), p + off, wbytes + bbytes);
		off += wbytes + bbytes;

		layer->q_input = meta.q_in;
		layer->q_weight = meta.q_w;
		layer->q_output = meta.q_out;
		layer->has_quant_params = true;
		continue;

non_linear:
		switch (layer->type) {
		case SUANZI_LAYER_ELEMWISE_ADD:
		case SUANZI_LAYER_ELEMWISE_MUL:
		case SUANZI_LAYER_ELEMWISE_MAX:
			psize = layer->input_size * sizeof(s16);
			if (off + psize > weight_size) {
				suanzi_model_put(model);
				return -EINVAL;
			}
			kfree(layer->params);
			layer->params = kmalloc(psize, GFP_KERNEL);
			if (!layer->params) {
				suanzi_model_put(model);
				return -ENOMEM;
			}
			layer->params_size = psize;
			memcpy(layer->params, p + off, psize);
			off += psize;
			continue;
		case SUANZI_LAYER_POOL_MAX_1D:
		case SUANZI_LAYER_POOL_AVG_1D:
			if (off + sizeof(window) > weight_size) {
				suanzi_model_put(model);
				return -EINVAL;
			}
			memcpy(&window, p + off, sizeof(window));
			off += sizeof(window);
			kfree(layer->params);
			layer->params = kmalloc(sizeof(window), GFP_KERNEL);
			if (!layer->params) {
				suanzi_model_put(model);
				return -ENOMEM;
			}
			layer->params_size = sizeof(window);
			memcpy(layer->params, &window, sizeof(window));
			continue;
		default:
			continue;
		}
	}

	/* Activate or switch to the new snapshot if needed. */
	if (target == model) {
		WRITE_ONCE(model->state, SUANZI_MODEL_ACTIVE);
		suanzi_model_put(model);
		return 0;
	}

	suanzi_model_put(model);
	return suanzi_model_commit_pending(model_id);
}

static struct suanzi_weight_map *suanzi_weight_map_find(u32 map_id)
{
	struct suanzi_weight_map *wmap;

	list_for_each_entry(wmap, &suanzi_weight_map_list, list) {
		if (wmap->map_id == map_id && wmap->active)
			return wmap;
	}
	return NULL;
}

int suanzi_weight_map_create(const struct suanzi_weight_map_config *config)
{
	struct suanzi_weight_map *wmap;
	unsigned long flags;
	int __maybe_unused ret;

	if (!config || config->value_size == 0 || config->max_entries == 0)
		return -EINVAL;

	wmap = kzalloc(sizeof(*wmap), GFP_KERNEL);
	if (!wmap)
		return -ENOMEM;

	wmap->map_id = config->map_id ? config->map_id : suanzi_next_map_id++;
	wmap->model_id = 0;
	wmap->layer_id = 0;
	wmap->bpf_fd = 0;
	wmap->data_size = config->value_size * config->max_entries;
	wmap->version = 1;
	wmap->active = true;

	snprintf(wmap->pinned_path, SUANZI_PINNED_PATH_LEN,
		 "/sys/fs/bpf/suanzi_weight_%u", wmap->map_id);

	spin_lock_irqsave(&suanzi_weight_lock, flags);
	list_add(&wmap->list, &suanzi_weight_map_list);
	spin_unlock_irqrestore(&suanzi_weight_lock, flags);

	pr_debug("suanzi: created weight map %u\n", wmap->map_id);

	return wmap->map_id;
}
EXPORT_SYMBOL_GPL(suanzi_weight_map_create);

int suanzi_weight_map_delete(u32 map_id)
{
	struct suanzi_weight_map *wmap;
	unsigned long flags;

	spin_lock_irqsave(&suanzi_weight_lock, flags);
	wmap = suanzi_weight_map_find(map_id);
	if (!wmap) {
		spin_unlock_irqrestore(&suanzi_weight_lock, flags);
		return -ENOENT;
	}

	wmap->active = false;
	list_del(&wmap->list);
	spin_unlock_irqrestore(&suanzi_weight_lock, flags);

	kfree(wmap);
	pr_debug("suanzi: deleted weight map %u\n", map_id);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_weight_map_delete);

int suanzi_weight_map_update(u32 map_id, const void *key, const void *value)
{
	struct suanzi_weight_map *wmap;

	if (!key || !value)
		return -EINVAL;

	wmap = suanzi_weight_map_find(map_id);
	if (!wmap)
		return -ENOENT;

	pr_debug("suanzi: updated weight map %u\n", map_id);
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_weight_map_update);

int suanzi_weight_map_lookup(u32 map_id, const void *key, void *value)
{
	struct suanzi_weight_map *wmap;

	if (!key || !value)
		return -EINVAL;

	wmap = suanzi_weight_map_find(map_id);
	if (!wmap)
		return -ENOENT;

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_weight_map_lookup);

int suanzi_weight_load_model(u32 model_id,
			     const void *weight_data,
			     size_t weight_size)
{
	struct suanzi_weight_map *wmap;
	unsigned long flags;
	int ret, map_id;

	ret = suanzi_weight_apply_to_model(model_id, weight_data, weight_size);
	if (ret)
		return ret;

	map_id = suanzi_weight_map_create(&(struct suanzi_weight_map_config){
		.map_id = 0,
		.type = SUANZI_WEIGHT_MAP_ARRAY,
		.key_size = sizeof(u32),
		.value_size = weight_size,
		.max_entries = 1,
		.flags = 0
	});
	if (map_id < 0)
		return map_id;

	wmap = suanzi_weight_map_find(map_id);
	if (!wmap)
		return -ENOMEM;

	spin_lock_irqsave(&suanzi_weight_lock, flags);
	wmap->model_id = model_id;
	spin_unlock_irqrestore(&suanzi_weight_lock, flags);

	pr_info("suanzi: loaded weights for model %u (size=%zu)\n",
		model_id, weight_size);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_weight_load_model);

int suanzi_weight_update_model(u32 model_id,
			      u32 new_version,
			      const void *weight_data,
			      size_t weight_size)
{
	struct suanzi_model *model;
	unsigned long flags;
	int ret;

	struct suanzi_weight_map *wmap;

	if (!weight_data || weight_size == 0)
		return -EINVAL;

	model = suanzi_model_get(model_id);
	if (!model)
		return -ENOENT;

	if (model->state == SUANZI_MODEL_PENDING_UPDATE && model->next_model) {
		if (new_version != model->next_model->version) {
			suanzi_model_put(model);
			return -EINVAL;
		}
	} else if (new_version < model->version) {
		suanzi_model_put(model);
		return -EINVAL;
	}
	suanzi_model_put(model);

	ret = suanzi_weight_apply_to_model(model_id, weight_data, weight_size);
	if (ret)
		return ret;

	model = suanzi_model_get(model_id);
	if (model) {
		if (model->state == SUANZI_MODEL_ACTIVE &&
		    model->version != new_version)
			WRITE_ONCE(model->version, new_version);
		suanzi_model_put(model);
	}

	spin_lock_irqsave(&suanzi_weight_lock, flags);
	list_for_each_entry(wmap, &suanzi_weight_map_list, list) {
		if (wmap->model_id == model_id && wmap->active) {
			wmap->version = new_version;
			spin_unlock_irqrestore(&suanzi_weight_lock, flags);

			pr_info("suanzi: updated weights for model %u to version %u\n",
				model_id, new_version);
			return 0;
		}
	}
	spin_unlock_irqrestore(&suanzi_weight_lock, flags);

	return -ENOENT;
}
EXPORT_SYMBOL_GPL(suanzi_weight_update_model);

int suanzi_weight_get_info(u32 map_id,
			   struct suanzi_weight_map_info *info)
{
	struct suanzi_weight_map *wmap;

	if (!info)
		return -EINVAL;

	wmap = suanzi_weight_map_find(map_id);
	if (!wmap)
		return -ENOENT;

	info->map_id = wmap->map_id;
	info->model_id = wmap->model_id;
	info->layer_id = wmap->layer_id;
	info->num_elements = wmap->data_size;
	info->element_size = 1;
	info->version = wmap->version;
	strncpy(info->pinned_path, wmap->pinned_path,
		sizeof(info->pinned_path) - 1);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_weight_get_info);

int suanzi_weight_validate_model(u32 model_id)
{
	struct suanzi_weight_map *wmap;
	int count = 0;

	list_for_each_entry(wmap, &suanzi_weight_map_list, list) {
		if (wmap->model_id == model_id && wmap->active)
			count++;
	}

	if (count == 0)
		return -ENOENT;

	pr_debug("suanzi: validated model %u (%d weight maps)\n",
		 model_id, count);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_weight_validate_model);

int suanzi_weight_init(void)
{
	INIT_LIST_HEAD(&suanzi_weight_map_list);
	pr_info("suanzi weight management initialized\n");
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_weight_init);

void suanzi_weight_exit(void)
{
	struct suanzi_weight_map *wmap, *tmp;
	unsigned long flags;

	spin_lock_irqsave(&suanzi_weight_lock, flags);
	list_for_each_entry_safe(wmap, tmp, &suanzi_weight_map_list, list) {
		list_del(&wmap->list);
		kfree(wmap);
	}
	spin_unlock_irqrestore(&suanzi_weight_lock, flags);

	pr_info("suanzi weight management exited\n");
}
EXPORT_SYMBOL_GPL(suanzi_weight_exit);

MODULE_DESCRIPTION("suanzi weight management");
MODULE_LICENSE("GPL v2");
MODULE_AUTHOR("suanzi");
