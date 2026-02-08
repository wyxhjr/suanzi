/* SPDX-License-Identifier: GPL-2.0 */
/*
 * suanzi weight management - BPF map-based weight storage
 */

#ifndef _SUANZI_WEIGHT_H
#define _SUANZI_WEIGHT_H

#include "suanzi.h"
#include <linux/types.h>

/* Weight map types */
enum suanzi_weight_map_type {
	SUANZI_WEIGHT_MAP_ARRAY = 0,
	SUANZI_WEIGHT_MAP_PERCPU_ARRAY,
	SUANZI_WEIGHT_MAP_HASH,
};

/* Weight map configuration */
struct suanzi_weight_map_config {
	u32 map_id;
	enum suanzi_weight_map_type type;
	u32 key_size;
	u32 value_size;
	u32 max_entries;
	const char name[SUANZI_MAX_NAME_LEN];
	u32 flags;
};

/* Weight map metadata */
struct suanzi_weight_map_info {
	u32 map_id;
	u32 model_id;
	u32 layer_id;
	u32 num_elements;
	size_t element_size;
	u32 version;
	char pinned_path[256];
};

/* Weight management API */
int suanzi_weight_map_create(const struct suanzi_weight_map_config *config);
int suanzi_weight_map_delete(u32 map_id);
int suanzi_weight_map_update(u32 map_id, const void *key, const void *value);
int suanzi_weight_map_lookup(u32 map_id, const void *key, void *value);

/* Model weight management */
int suanzi_weight_load_model(u32 model_id,
			     const void *weight_data,
			     size_t weight_size);
int suanzi_weight_update_model(u32 model_id,
			      u32 new_version,
			      const void *weight_data,
			      size_t weight_size);

/* Weight map utilities */
int suanzi_weight_get_info(u32 map_id,
			   struct suanzi_weight_map_info *info);
int suanzi_weight_validate_model(u32 model_id);

#endif /* _SUANZI_WEIGHT_H */