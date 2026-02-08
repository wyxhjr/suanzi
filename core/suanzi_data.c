/* SPDX-License-Identifier: GPL-2.0 */
/*
 * suanzi data channel - Training data collection and delivery
 */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/slab.h>
#include <linux/errno.h>
#include <linux/spinlock.h>
#include <linux/bpf.h>
#include <linux/uaccess.h>
#include <linux/timer.h>
#include <linux/jiffies.h>
#include <linux/ktime.h>

#include "../include/suanzi_data.h"
#include "../include/suanzi.h"
#include "../include/suanzi_nl.h"

#define SUANZI_DATA_CHANNEL_MAX  16
#define SUANZI_MAX_SAMPLE_SIZE   (16 * 1024)

/* Data channel structure */
struct suanzi_data_channel {
	struct list_head list;
	u32 channel_id;
	enum suanzi_data_channel_type type;
	char name[SUANZI_MAX_NAME_LEN];

	void *ring_buffer;
	size_t buffer_size;
	size_t buffer_pos;
	size_t sample_size;
	u32 max_samples;
	u32 sample_rate;
	u32 samples_collected;
	u32 samples_dropped;
	u64 bytes_transmitted;

	bool active;

	/* Batch transmission support */
	struct suanzi_batch_config batch_config;
	u32 batch_current_count;
	u64 batch_last_flush_ns;
	struct timer_list batch_timer;
};

/* Global data channel registry */
static DEFINE_SPINLOCK(suanzi_data_lock);
static struct list_head suanzi_data_channel_list;
static u32 suanzi_next_channel_id = 1;

/* Forward declarations */
static void suanzi_batch_timer_callback(struct timer_list *t);

/* Batch transmission implementation */
static void suanzi_batch_timer_callback(struct timer_list *t)
{
	struct suanzi_data_channel *channel = from_timer(channel, t, batch_timer);
	
	if (channel->batch_current_count > 0) {
		suanzi_data_flush_to_userspace(channel->channel_id);
		channel->batch_current_count = 0;
	}
	
	/* Restart timer if auto-flush is enabled */
	if (channel->batch_config.auto_flush && channel->active) {
		mod_timer(&channel->batch_timer,
			 jiffies + msecs_to_jiffies(channel->batch_config.flush_interval_ms));
	}
}

static struct suanzi_data_channel *suanzi_data_channel_find(u32 channel_id)
{
	struct suanzi_data_channel *channel;

	list_for_each_entry(channel, &suanzi_data_channel_list, list) {
		if (channel->channel_id == channel_id && channel->active)
			return channel;
	}
	return NULL;
}

int suanzi_data_channel_create(const struct suanzi_data_channel_config *config)
{
	struct suanzi_data_channel *channel;
	unsigned long flags;

	if (!config || config->buffer_size == 0 || config->sample_size == 0)
		return -EINVAL;

	channel = kzalloc(sizeof(*channel), GFP_KERNEL);
	if (!channel)
		return -ENOMEM;

	channel->channel_id = suanzi_next_channel_id++;
	channel->type = config->type;
	strncpy((char *)channel->name, config->name, SUANZI_MAX_NAME_LEN - 1);
	channel->buffer_size = config->buffer_size;
	channel->sample_size = config->sample_size;
	channel->max_samples = config->max_samples;
	channel->sample_rate = 1;
	channel->samples_collected = 0;
	channel->samples_dropped = 0;
	channel->bytes_transmitted = 0;

	channel->ring_buffer = kzalloc(config->buffer_size, GFP_KERNEL);
	if (!channel->ring_buffer) {
		kfree(channel);
		return -ENOMEM;
	}

	channel->buffer_pos = 0;
	channel->active = true;

	/* Initialize batch configuration with defaults */
	if (config->batch_config.batch_size == 0) {
		channel->batch_config.batch_size = 32;          /* Default 32 samples */
		channel->batch_config.flush_interval_ms = 100;   /* Default 100ms */
		channel->batch_config.max_buffer_size = config->buffer_size;
		channel->batch_config.auto_flush = true;
	} else {
		channel->batch_config = config->batch_config;
	}
	channel->batch_current_count = 0;
	channel->batch_last_flush_ns = ktime_get_ns();
	timer_setup(&channel->batch_timer, suanzi_batch_timer_callback, 0);

	spin_lock_irqsave(&suanzi_data_lock, flags);
	list_add(&channel->list, &suanzi_data_channel_list);
	spin_unlock_irqrestore(&suanzi_data_lock, flags);

	pr_info("suanzi: created data channel %u (%s)\n",
		channel->channel_id, channel->name);

	return channel->channel_id;
}
EXPORT_SYMBOL_GPL(suanzi_data_channel_create);

int suanzi_data_channel_delete(u32 channel_id)
{
	struct suanzi_data_channel *channel;
	unsigned long flags;

	spin_lock_irqsave(&suanzi_data_lock, flags);
	channel = suanzi_data_channel_find(channel_id);
	if (!channel) {
		spin_unlock_irqrestore(&suanzi_data_lock, flags);
		return -ENOENT;
	}

	channel->active = false;
	list_del(&channel->list);
	
	/* Clean up batch timer */
	if (timer_pending(&channel->batch_timer)) {
		del_timer_sync(&channel->batch_timer);
	}
	
	spin_unlock_irqrestore(&suanzi_data_lock, flags);

	kfree(channel->ring_buffer);
	kfree(channel);
	pr_info("suanzi: deleted data channel %u\n", channel_id);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_channel_delete);

int suanzi_data_channel_sample(u32 channel_id,
			       const void *input, u32 input_size,
			       const void *output, u32 output_size)
{
	struct suanzi_data_channel *channel;
	size_t total_size;
	u64 timestamp;
	unsigned long flags;

	if (!input || !output)
		return -EINVAL;

	channel = suanzi_data_channel_find(channel_id);
	if (!channel)
		return -ENOENT;

	total_size = sizeof(struct suanzi_sample_meta) + input_size + output_size;
	if (total_size > SUANZI_MAX_SAMPLE_SIZE)
		return -E2BIG;

	timestamp = ktime_get_ns();

	spin_lock_irqsave(&suanzi_data_lock, flags);

	if (channel->buffer_pos + total_size > channel->buffer_size) {
		channel->samples_dropped++;
		spin_unlock_irqrestore(&suanzi_data_lock, flags);
		return -ENOSPC;
	}

	memcpy((char *)channel->ring_buffer + channel->buffer_pos,
		       &(struct suanzi_sample_meta){
			   .model_id = 0,
			   .timestamp = timestamp,
			   .input_size = input_size,
			   .output_size = output_size,
			   .sample_id = channel->samples_collected,
		       },
	       sizeof(struct suanzi_sample_meta));
	channel->buffer_pos += sizeof(struct suanzi_sample_meta);

	memcpy((char *)channel->ring_buffer + channel->buffer_pos,
	       input, input_size);
	channel->buffer_pos += input_size;

	memcpy((char *)channel->ring_buffer + channel->buffer_pos,
	       output, output_size);
	channel->buffer_pos += output_size;

	channel->samples_collected++;
	channel->bytes_transmitted += total_size;

	spin_unlock_irqrestore(&suanzi_data_lock, flags);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_channel_sample);

int suanzi_data_flush_to_userspace(u32 channel_id)
{
	struct suanzi_data_channel *channel;

	channel = suanzi_data_channel_find(channel_id);
	if (!channel)
		return -ENOENT;

	/*
	 * Minimal implementation: just notify userspace that data is available.
	 * Userspace can query stats and then pull data once we implement a dumpit
	 * interface for samples.
	 */
	suanzi_nl_notify_data_available(channel_id, channel->samples_collected);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_flush_to_userspace);

int suanzi_data_set_sample_rate(u32 channel_id, u32 samples_per_sec)
{
	struct suanzi_data_channel *channel;

	channel = suanzi_data_channel_find(channel_id);
	if (!channel)
		return -ENOENT;

	channel->sample_rate = samples_per_sec;

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_set_sample_rate);

int suanzi_data_get_stats(u32 channel_id,
			 struct suanzi_data_channel_stats *stats)
{
	struct suanzi_data_channel *channel;
	unsigned long flags;

	if (!stats)
		return -EINVAL;

	channel = suanzi_data_channel_find(channel_id);
	if (!channel)
		return -ENOENT;

	spin_lock_irqsave(&suanzi_data_lock, flags);
	stats->samples_collected = channel->samples_collected;
	stats->samples_dropped = channel->samples_dropped;
	stats->bytes_transmitted = channel->bytes_transmitted;
	stats->current_samples = channel->buffer_pos / channel->sample_size;
	spin_unlock_irqrestore(&suanzi_data_lock, flags);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_get_stats);

int suanzi_data_sample_from_inference(u32 model_id,
				     const void *input, u32 input_size,
				     const void *output, u32 output_size)
{
	static u32 default_channel_id = 1;

	return suanzi_data_channel_sample(default_channel_id,
					 input, input_size,
					 output, output_size);
}
EXPORT_SYMBOL_GPL(suanzi_data_sample_from_inference);

int suanzi_data_sample_iter_start(u32 channel_id, struct suanzi_sample_iter *iter)
{
	struct suanzi_data_channel *channel;
	unsigned long flags;

	if (!iter)
		return -EINVAL;

	channel = suanzi_data_channel_find(channel_id);
	if (!channel)
		return -ENOENT;

	spin_lock_irqsave(&suanzi_data_lock, flags);
	iter->channel = channel;
	iter->pos = 0;
	iter->sample_idx = 0;
	spin_unlock_irqrestore(&suanzi_data_lock, flags);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_sample_iter_start);

int suanzi_data_sample_iter_next(struct suanzi_sample_iter *iter,
				struct suanzi_sample_meta *meta,
				void *input_buf, u32 *input_size,
				void *output_buf, u32 *output_size)
{
	struct suanzi_sample_meta sample_meta;
	size_t remaining;
	unsigned long flags;

	if (!iter || !meta || !input_size || !output_size)
		return -EINVAL;

	spin_lock_irqsave(&suanzi_data_lock, flags);

	remaining = iter->channel->buffer_pos - iter->pos;
	if (remaining == 0 || iter->pos >= iter->channel->buffer_pos) {
		spin_unlock_irqrestore(&suanzi_data_lock, flags);
		return 1; /* No more samples */
	}

	if (remaining < sizeof(struct suanzi_sample_meta)) {
		spin_unlock_irqrestore(&suanzi_data_lock, flags);
		return -EINVAL; /* Corrupted data */
	}

	memcpy(&sample_meta, (char *)iter->channel->ring_buffer + iter->pos,
	       sizeof(struct suanzi_sample_meta));
	iter->pos += sizeof(struct suanzi_sample_meta);

	if (iter->pos + sample_meta.input_size + sample_meta.output_size > iter->channel->buffer_pos) {
		spin_unlock_irqrestore(&suanzi_data_lock, flags);
		return -EINVAL; /* Corrupted data */
	}

	if (sample_meta.input_size <= *input_size && input_buf) {
		memcpy(input_buf, (char *)iter->channel->ring_buffer + iter->pos,
		       sample_meta.input_size);
	}
	*input_size = sample_meta.input_size;
	iter->pos += sample_meta.input_size;

	if (sample_meta.output_size <= *output_size && output_buf) {
		memcpy(output_buf, (char *)iter->channel->ring_buffer + iter->pos,
		       sample_meta.output_size);
	}
	*output_size = sample_meta.output_size;
	iter->pos += sample_meta.output_size;

	*meta = sample_meta;
	iter->sample_idx++;

	spin_unlock_irqrestore(&suanzi_data_lock, flags);

	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_sample_iter_next);

void suanzi_data_sample_iter_end(struct suanzi_sample_iter *iter)
{
	if (iter) {
		iter->channel = NULL;
		iter->pos = 0;
		iter->sample_idx = 0;
	}
}
EXPORT_SYMBOL_GPL(suanzi_data_sample_iter_end);

int suanzi_data_batch_sample_start(u32 channel_id)
{
	struct suanzi_data_channel *channel;
	unsigned long flags;

	channel = suanzi_data_channel_find(channel_id);
	if (!channel)
		return -ENOENT;

	spin_lock_irqsave(&suanzi_data_lock, flags);
	channel->batch_current_count = 0;
	channel->batch_last_flush_ns = ktime_get_ns();
	
	/* Initialize batch timer if needed */
	if (channel->batch_config.auto_flush && !timer_pending(&channel->batch_timer)) {
		timer_setup(&channel->batch_timer, suanzi_batch_timer_callback, 0);
		mod_timer(&channel->batch_timer,
			 jiffies + msecs_to_jiffies(channel->batch_config.flush_interval_ms));
	}
	
	spin_unlock_irqrestore(&suanzi_data_lock, flags);
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_batch_sample_start);

int suanzi_data_batch_sample_add(u32 channel_id,
				const void *input, u32 input_size,
				const void *output, u32 output_size)
{
	struct suanzi_data_channel *channel;
	int ret;

	channel = suanzi_data_channel_find(channel_id);
	if (!channel)
		return -ENOENT;

	/* Add sample to current batch */
	ret = suanzi_data_channel_sample(channel_id, input, input_size, output, output_size);
	if (ret == 0) {
		unsigned long flags;
		
		spin_lock_irqsave(&suanzi_data_lock, flags);
		channel->batch_current_count++;
		
		/* Auto-flush if batch size reached */
		if (channel->batch_current_count >= channel->batch_config.batch_size) {
			spin_unlock_irqrestore(&suanzi_data_lock, flags);
			suanzi_data_flush_to_userspace(channel_id);
			spin_lock_irqsave(&suanzi_data_lock, flags);
			channel->batch_current_count = 0;
			channel->batch_last_flush_ns = ktime_get_ns();
		}
		
		spin_unlock_irqrestore(&suanzi_data_lock, flags);
	}
	
	return ret;
}
EXPORT_SYMBOL_GPL(suanzi_data_batch_sample_add);

int suanzi_data_batch_sample_flush(u32 channel_id)
{
	struct suanzi_data_channel *channel;
	unsigned long flags;

	channel = suanzi_data_channel_find(channel_id);
	if (!channel)
		return -ENOENT;

	spin_lock_irqsave(&suanzi_data_lock, flags);
	if (channel->batch_current_count > 0) {
		channel->batch_current_count = 0;
		channel->batch_last_flush_ns = ktime_get_ns();
		spin_unlock_irqrestore(&suanzi_data_lock, flags);
		
		suanzi_data_flush_to_userspace(channel_id);
	} else {
		spin_unlock_irqrestore(&suanzi_data_lock, flags);
	}
	
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_batch_sample_flush);

int suanzi_data_batch_config_set(u32 channel_id, const struct suanzi_batch_config *config)
{
	struct suanzi_data_channel *channel;
	unsigned long flags;

	if (!config)
		return -EINVAL;

	channel = suanzi_data_channel_find(channel_id);
	if (!channel)
		return -ENOENT;

	spin_lock_irqsave(&suanzi_data_lock, flags);
	channel->batch_config = *config;
	
	/* Initialize timer if needed */
	if (config->auto_flush && !timer_pending(&channel->batch_timer)) {
		timer_setup(&channel->batch_timer, suanzi_batch_timer_callback, 0);
		mod_timer(&channel->batch_timer,
			 jiffies + msecs_to_jiffies(config->flush_interval_ms));
	} else if (!config->auto_flush && timer_pending(&channel->batch_timer)) {
		del_timer_sync(&channel->batch_timer);
	}
	
	spin_unlock_irqrestore(&suanzi_data_lock, flags);
	
	pr_info("suanzi: channel %u batch config updated: batch_size=%u, interval=%ums, auto_flush=%d\n",
		channel_id, config->batch_size, config->flush_interval_ms, config->auto_flush);
	
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_batch_config_set);

int suanzi_data_init(void)
{
	INIT_LIST_HEAD(&suanzi_data_channel_list);
	pr_info("suanzi data channel initialized\n");
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_data_init);

void suanzi_data_exit(void)
{
	struct suanzi_data_channel *channel, *tmp;
	unsigned long flags;

	spin_lock_irqsave(&suanzi_data_lock, flags);
	list_for_each_entry_safe(channel, tmp, &suanzi_data_channel_list, list) {
		list_del(&channel->list);
		if (timer_pending(&channel->batch_timer)) {
			del_timer_sync(&channel->batch_timer);
		}
		kfree(channel->ring_buffer);
		kfree(channel);
	}
	spin_unlock_irqrestore(&suanzi_data_lock, flags);

	pr_info("suanzi data channel exited\n");
}
EXPORT_SYMBOL_GPL(suanzi_data_exit);

MODULE_DESCRIPTION("suanzi data channel");
MODULE_LICENSE("GPL v2");
MODULE_AUTHOR("suanzi");
