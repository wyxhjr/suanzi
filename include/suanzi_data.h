/* SPDX-License-Identifier: GPL-2.0 */
/*
 * suanzi data channel - Training data collection and delivery
 */

#ifndef _SUANZI_DATA_H
#define _SUANZI_DATA_H

#include "suanzi.h"
#include <linux/types.h>

/* Data channel types */
enum suanzi_data_channel_type {
	SUANZI_DATA_CHANNEL_RING_BUFFER = 0,
	SUANZI_DATA_CHANNEL_PERF_BUFFER,
	SUANZI_DATA_CHANNEL_NETLINK,
	SUANZI_DATA_CHANNEL_BATCH_BUFFER,
};

/* Batch buffer configuration */
struct suanzi_batch_config {
	u32 batch_size;        /* Samples per batch */
	u32 flush_interval_ms;  /* Auto-flush interval */
	u32 max_buffer_size;    /* Max total buffer size */
	bool auto_flush;        /* Enable auto-flush timer */
};

/* Data sample metadata */
struct suanzi_sample_meta {
	u32 model_id;
	u64 timestamp;
	u32 input_size;
	u32 output_size;
	u32 sample_id;
};

/* Data sample */
struct suanzi_sample {
	struct suanzi_sample_meta meta;
	u8 data[];
};

/* Data channel configuration */
struct suanzi_data_channel_config {
	enum suanzi_data_channel_type type;
	u32 buffer_size;
	u32 sample_size;
	u32 max_samples;
	const char name[SUANZI_MAX_NAME_LEN];
	u32 flags;
	struct suanzi_batch_config batch_config;
};

/* Data channel statistics */
struct suanzi_data_channel_stats {
	u64 samples_collected;
	u64 samples_dropped;
	u64 bytes_transmitted;
	u32 current_samples;
};

/* Data channel API */
int suanzi_data_channel_create(const struct suanzi_data_channel_config *config);
int suanzi_data_channel_delete(u32 channel_id);
int suanzi_data_channel_sample(u32 channel_id,
			       const void *input, u32 input_size,
			       const void *output, u32 output_size);

/* Training data delivery */
int suanzi_data_flush_to_userspace(u32 channel_id);
int suanzi_data_set_sample_rate(u32 channel_id, u32 samples_per_sec);

/* Batch transmission API */
int suanzi_data_batch_sample_start(u32 channel_id);
int suanzi_data_batch_sample_add(u32 channel_id,
				const void *input, u32 input_size,
				const void *output, u32 output_size);
int suanzi_data_batch_sample_flush(u32 channel_id);
int suanzi_data_batch_config_set(u32 channel_id, const struct suanzi_batch_config *config);

/* Statistics */
int suanzi_data_get_stats(u32 channel_id,
			 struct suanzi_data_channel_stats *stats);

/* For inference callback integration */
int suanzi_data_sample_from_inference(u32 model_id,
				     const void *input, u32 input_size,
				     const void *output, u32 output_size);

/* Sample iteration for dumpit interface */
struct suanzi_sample_iter {
	struct suanzi_data_channel *channel;
	size_t pos;
	u32 sample_idx;
};

int suanzi_data_sample_iter_start(u32 channel_id, struct suanzi_sample_iter *iter);
int suanzi_data_sample_iter_next(struct suanzi_sample_iter *iter,
				struct suanzi_sample_meta *meta,
				void *input_buf, u32 *input_size,
				void *output_buf, u32 *output_size);
void suanzi_data_sample_iter_end(struct suanzi_sample_iter *iter);

#endif /* _SUANZI_DATA_H */