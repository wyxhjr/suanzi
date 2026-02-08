/* SPDX-License-Identifier: GPL-2.0 */
/*
 * suanzi netlink interface - Control channel for model management
 */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/netlink.h>
#include <net/genetlink.h>

#include "../include/suanzi_nl.h"
#include "../include/suanzi_model.h"
#include "../include/suanzi_weight.h"
#include "../include/suanzi_data.h"

/* Netlink family */
static struct genl_family suanzi_nl_family;

/* Netlink multicast groups */
static const struct genl_multicast_group suanzi_nl_mcgrps[] = {
	[SUANZI_NL_MCGRP_DEFAULT] = { .name = "default", },
	[SUANZI_NL_MCGRP_DATA] = { .name = "data", },
	[SUANZI_NL_MCGRP_EVENTS] = { .name = "events", },
};

/* Netlink attribute policy */
static const struct nla_policy suanzi_nl_policy[SUANZI_NL_ATTR_MAX + 1] = {
	[SUANZI_NL_ATTR_MODEL_ID] = { .type = NLA_U32 },
	[SUANZI_NL_ATTR_MODEL_NAME] = { .type = NLA_STRING, .len = SUANZI_MAX_NAME_LEN - 1 },
	[SUANZI_NL_ATTR_MODEL_CONFIG] = { .type = NLA_NESTED },
	[SUANZI_NL_ATTR_MODEL_VERSION] = { .type = NLA_U32 },
	[SUANZI_NL_ATTR_WEIGHT_DATA] = { .type = NLA_BINARY },
	[SUANZI_NL_ATTR_WEIGHT_SIZE] = { .type = NLA_U32 },
	[SUANZI_NL_ATTR_DATA_CHANNEL_ID] = { .type = NLA_U32 },
	[SUANZI_NL_ATTR_DATA_SAMPLES] = { .type = NLA_NESTED },
	[SUANZI_NL_ATTR_STATS_INFERENCES] = { .type = NLA_U64 },
	[SUANZI_NL_ATTR_STATS_LATENCY] = { .type = NLA_U64 },
};

static const struct nla_policy suanzi_nl_cfg_policy[SUANZI_NL_CFG_ATTR_MAX + 1] = {
	[SUANZI_NL_CFG_ATTR_INPUT_SIZE] = { .type = NLA_U32 },
	[SUANZI_NL_CFG_ATTR_OUTPUT_SIZE] = { .type = NLA_U32 },
	[SUANZI_NL_CFG_ATTR_NUM_LAYERS] = { .type = NLA_U32 },
	[SUANZI_NL_CFG_ATTR_LAYERS] = { .type = NLA_NESTED },
};

static const struct nla_policy suanzi_nl_layer_policy[SUANZI_NL_LAYER_ATTR_MAX + 1] = {
	[SUANZI_NL_LAYER_ATTR_NAME] = { .type = NLA_STRING, .len = SUANZI_MAX_NAME_LEN - 1 },
	[SUANZI_NL_LAYER_ATTR_TYPE] = { .type = NLA_U32 },
	[SUANZI_NL_LAYER_ATTR_INPUT_SIZE] = { .type = NLA_U32 },
	[SUANZI_NL_LAYER_ATTR_OUTPUT_SIZE] = { .type = NLA_U32 },
};

static const struct nla_policy suanzi_nl_sample_policy[SUANZI_NL_SAMPLE_ATTR_MAX + 1] = {
	[SUANZI_NL_SAMPLE_ATTR_MODEL_ID] = { .type = NLA_U32 },
	[SUANZI_NL_SAMPLE_ATTR_TIMESTAMP] = { .type = NLA_U64 },
	[SUANZI_NL_SAMPLE_ATTR_SAMPLE_ID] = { .type = NLA_U32 },
	[SUANZI_NL_SAMPLE_ATTR_INPUT_SIZE] = { .type = NLA_U32 },
	[SUANZI_NL_SAMPLE_ATTR_OUTPUT_SIZE] = { .type = NLA_U32 },
	[SUANZI_NL_SAMPLE_ATTR_INPUT] = { .type = NLA_BINARY },
	[SUANZI_NL_SAMPLE_ATTR_OUTPUT] = { .type = NLA_BINARY },
};

/* Command handlers */
static int suanzi_nl_model_register(struct sk_buff *skb, struct genl_info *info)
{
	struct suanzi_model_config config;
	u32 model_id;
	int ret;

	if (!info->attrs[SUANZI_NL_ATTR_MODEL_NAME] ||
	    !info->attrs[SUANZI_NL_ATTR_MODEL_CONFIG])
		return -EINVAL;

	memset(&config, 0, sizeof(config));
	strncpy(config.name, nla_data(info->attrs[SUANZI_NL_ATTR_MODEL_NAME]),
		SUANZI_MAX_NAME_LEN - 1);
	if (info->attrs[SUANZI_NL_ATTR_MODEL_ID])
		config.model_id = nla_get_u32(info->attrs[SUANZI_NL_ATTR_MODEL_ID]);
	{
		struct nlattr *cfg_tb[SUANZI_NL_ATTR_MAX + 1];
		struct nlattr *cfg_nl;
		struct nlattr *layer;
		int rem;
		int err;
		u32 seen_layers = 0;

		cfg_nl = info->attrs[SUANZI_NL_ATTR_MODEL_CONFIG];
		err = nla_parse_nested(cfg_tb, SUANZI_NL_CFG_ATTR_MAX, cfg_nl,
				       suanzi_nl_cfg_policy, info->extack);
		if (err)
			return err;

		if (cfg_tb[SUANZI_NL_CFG_ATTR_INPUT_SIZE])
			config.input_size = nla_get_u32(cfg_tb[SUANZI_NL_CFG_ATTR_INPUT_SIZE]);
		if (cfg_tb[SUANZI_NL_CFG_ATTR_OUTPUT_SIZE])
			config.output_size = nla_get_u32(cfg_tb[SUANZI_NL_CFG_ATTR_OUTPUT_SIZE]);
		if (cfg_tb[SUANZI_NL_CFG_ATTR_NUM_LAYERS])
			config.num_layers = nla_get_u32(cfg_tb[SUANZI_NL_CFG_ATTR_NUM_LAYERS]);

		model_id = suanzi_model_register(&config);
		if ((int)model_id < 0)
			return (int)model_id;

		/* Parse layer list: each nested attr is a layer entry */
		if (cfg_tb[SUANZI_NL_CFG_ATTR_LAYERS]) {
			nla_for_each_nested(layer, cfg_tb[SUANZI_NL_CFG_ATTR_LAYERS], rem) {
				struct nlattr *ltb[SUANZI_NL_ATTR_MAX + 1];
				struct suanzi_layer_config lcfg;
				struct suanzi_model *m;

				memset(&lcfg, 0, sizeof(lcfg));
				err = nla_parse_nested(ltb, SUANZI_NL_LAYER_ATTR_MAX, layer,
						       suanzi_nl_layer_policy, info->extack);
				if (err)
					goto err_unregister;

				if (!ltb[SUANZI_NL_LAYER_ATTR_NAME] ||
				    !ltb[SUANZI_NL_LAYER_ATTR_TYPE] ||
				    !ltb[SUANZI_NL_LAYER_ATTR_INPUT_SIZE] ||
				    !ltb[SUANZI_NL_LAYER_ATTR_OUTPUT_SIZE])
					goto err_unregister;

				strscpy(lcfg.name, nla_data(ltb[SUANZI_NL_LAYER_ATTR_NAME]),
					SUANZI_MAX_NAME_LEN);
				lcfg.type = nla_get_u32(ltb[SUANZI_NL_LAYER_ATTR_TYPE]);
				lcfg.input_size = nla_get_u32(ltb[SUANZI_NL_LAYER_ATTR_INPUT_SIZE]);
				lcfg.output_size = nla_get_u32(ltb[SUANZI_NL_LAYER_ATTR_OUTPUT_SIZE]);

				m = suanzi_model_get(model_id);
				if (!m)
					goto err_unregister;
				err = suanzi_layer_add(m, &lcfg);
				suanzi_model_put(m);
				if (err)
					goto err_unregister;

				seen_layers++;
			}
		}

		if (!config.num_layers)
			config.num_layers = seen_layers;
	}

	ret = suanzi_nl_notify_model_update(model_id, 1);
	if (ret)
		pr_warn("suanzi: failed to notify model update\n");

	return 0;

err_unregister:
	suanzi_model_unregister(model_id);
	return -EINVAL;
}

static int suanzi_nl_model_unregister(struct sk_buff *skb, struct genl_info *info)
{
	u32 model_id;

	if (!info->attrs[SUANZI_NL_ATTR_MODEL_ID])
		return -EINVAL;

	model_id = nla_get_u32(info->attrs[SUANZI_NL_ATTR_MODEL_ID]);

	return suanzi_model_unregister(model_id);
}

static int suanzi_nl_model_update(struct sk_buff *skb, struct genl_info *info)
{
	struct suanzi_model_config config;
	struct suanzi_layer_config **layer_configs = NULL;
	struct nlattr *cfg_nl, *layers_nl, *layer;
	u32 model_id;
	u32 version;
	int rem, ret, i;
	struct sk_buff *msg = NULL;
	void *hdr = NULL;

	if (!info->attrs[SUANZI_NL_ATTR_MODEL_ID] ||
	    !info->attrs[SUANZI_NL_ATTR_MODEL_CONFIG])
		return -EINVAL;

	model_id = nla_get_u32(info->attrs[SUANZI_NL_ATTR_MODEL_ID]);

	/* Parse model config */
	cfg_nl = info->attrs[SUANZI_NL_ATTR_MODEL_CONFIG];
	{
		struct nlattr *cfg_tb[SUANZI_NL_CFG_ATTR_MAX + 1];

		ret = nla_parse_nested(cfg_tb, SUANZI_NL_CFG_ATTR_MAX, cfg_nl,
				       suanzi_nl_cfg_policy, info->extack);
		if (ret)
			return ret;

		memset(&config, 0, sizeof(config));
		config.model_id = model_id;

		/*
		 * Version will be auto-incremented by suanzi_model_update()
		 * Don't set it here - let the model management layer handle versioning
		 */
		config.version = 0;  /* Will be overwritten by suanzi_model_update() */
		
		if (cfg_tb[SUANZI_NL_CFG_ATTR_INPUT_SIZE])
			config.input_size = nla_get_u32(cfg_tb[SUANZI_NL_CFG_ATTR_INPUT_SIZE]);
		if (cfg_tb[SUANZI_NL_CFG_ATTR_OUTPUT_SIZE])
			config.output_size = nla_get_u32(cfg_tb[SUANZI_NL_CFG_ATTR_OUTPUT_SIZE]);
		if (cfg_tb[SUANZI_NL_CFG_ATTR_NUM_LAYERS])
			config.num_layers = nla_get_u32(cfg_tb[SUANZI_NL_CFG_ATTR_NUM_LAYERS]);

		/* Allocate layer config array */
		if (config.num_layers > 0) {
			layer_configs = kmalloc_array(config.num_layers,
						   sizeof(*layer_configs), GFP_KERNEL);
			if (!layer_configs)
				return -ENOMEM;

			/* Parse layer configurations */
			if (cfg_tb[SUANZI_NL_CFG_ATTR_LAYERS]) {
				layers_nl = cfg_tb[SUANZI_NL_CFG_ATTR_LAYERS];
				i = 0;
				
				nla_for_each_nested(layer, layers_nl, rem) {
					struct nlattr *ltb[SUANZI_NL_LAYER_ATTR_MAX + 1];
					struct suanzi_layer_config *lcfg;

					if (i >= config.num_layers)
						break;

					ret = nla_parse_nested(ltb, SUANZI_NL_LAYER_ATTR_MAX,
							       layer, suanzi_nl_layer_policy, info->extack);
					if (ret)
						goto err_free;

					lcfg = kzalloc(sizeof(*lcfg), GFP_KERNEL);
					if (!lcfg) {
						ret = -ENOMEM;
						goto err_free;
					}

					if (ltb[SUANZI_NL_LAYER_ATTR_NAME])
						strncpy(lcfg->name, nla_data(ltb[SUANZI_NL_LAYER_ATTR_NAME]),
							SUANZI_MAX_NAME_LEN - 1);
					
					if (ltb[SUANZI_NL_LAYER_ATTR_TYPE])
						lcfg->type = nla_get_u32(ltb[SUANZI_NL_LAYER_ATTR_TYPE]);
					if (ltb[SUANZI_NL_LAYER_ATTR_INPUT_SIZE])
						lcfg->input_size = nla_get_u32(ltb[SUANZI_NL_LAYER_ATTR_INPUT_SIZE]);
					if (ltb[SUANZI_NL_LAYER_ATTR_OUTPUT_SIZE])
						lcfg->output_size = nla_get_u32(ltb[SUANZI_NL_LAYER_ATTR_OUTPUT_SIZE]);

					layer_configs[i] = lcfg;
					i++;
				}
			}
		}
	}

	/* Perform model update */
	ret = suanzi_model_update(model_id, &config, layer_configs);
	if (ret < 0)
		goto err_free;

	/*
	 * Notify about model update with the actual version number
	 * The version was auto-incremented by suanzi_model_update()
	 */
	version = ret;
	if (version)
		suanzi_nl_notify_model_update(model_id, version);

	if (version) {
		msg = genlmsg_new(NLMSG_DEFAULT_SIZE, GFP_KERNEL);
		if (!msg) {
			ret = -ENOMEM;
			goto err_free;
		}

		hdr = genlmsg_put(msg, info->snd_portid, info->snd_seq,
				  &suanzi_nl_family, 0,
				  SUANZI_NL_CMD_MODEL_UPDATE);
		if (!hdr) {
			nlmsg_free(msg);
			ret = -EMSGSIZE;
			goto err_free;
		}

		ret = nla_put_u32(msg, SUANZI_NL_ATTR_MODEL_ID, model_id);
		if (ret)
			goto err_reply;

		ret = nla_put_u32(msg, SUANZI_NL_ATTR_MODEL_VERSION, version);
		if (ret)
			goto err_reply;

		genlmsg_end(msg, hdr);
		ret = genlmsg_reply(msg, info);
		if (ret)
			pr_warn("suanzi: failed to reply model update: %d\n", ret);
	}

	ret = 0;

	pr_info("suanzi: netlink model update completed, model_id=%u\n", model_id);

err_free:
	/* Cleanup temporary layer configs */
	if (layer_configs) {
		for (i = 0; i < config.num_layers; i++) {
			kfree(layer_configs[i]);
		}
		kfree(layer_configs);
	}

	return ret;

err_reply:
	genlmsg_cancel(msg, hdr);
	nlmsg_free(msg);
	goto err_free;
}

static int suanzi_nl_model_query(struct sk_buff *skb, struct genl_info *info)
{
	u32 model_id;
	u64 inference_count, latency_ns;
	void *hdr;
	int ret;

	if (!info->attrs[SUANZI_NL_ATTR_MODEL_ID])
		return -EINVAL;

	model_id = nla_get_u32(info->attrs[SUANZI_NL_ATTR_MODEL_ID]);

	ret = suanzi_model_get_stats(model_id, &inference_count, &latency_ns);
	if (ret)
		return ret;

	hdr = genlmsg_put(skb, info->snd_portid, info->snd_seq,
			&suanzi_nl_family, 0, SUANZI_NL_CMD_MODEL_QUERY);
	if (!hdr)
		return -EMSGSIZE;

	ret = nla_put_s64(skb, SUANZI_NL_ATTR_STATS_INFERENCES, inference_count, 0);
	if (ret)
		goto err;

	ret = nla_put_s64(skb, SUANZI_NL_ATTR_STATS_LATENCY, latency_ns, 0);
	if (ret)
		goto err;

	genlmsg_end(skb, hdr);
	return 0;

err:
	genlmsg_cancel(skb, hdr);
	return ret;
}

static int suanzi_nl_model_get_stats(struct sk_buff *skb, struct genl_info *info)
{
	return suanzi_nl_model_query(skb, info);
}

static int suanzi_nl_weight_load(struct sk_buff *skb, struct genl_info *info)
{
	u32 model_id;
	void *weight_data;
	u32 weight_size;

	if (!info->attrs[SUANZI_NL_ATTR_MODEL_ID] ||
	    !info->attrs[SUANZI_NL_ATTR_WEIGHT_DATA] ||
	    !info->attrs[SUANZI_NL_ATTR_WEIGHT_SIZE])
		return -EINVAL;

	model_id = nla_get_u32(info->attrs[SUANZI_NL_ATTR_MODEL_ID]);
	weight_size = nla_get_u32(info->attrs[SUANZI_NL_ATTR_WEIGHT_SIZE]);
	weight_data = nla_data(info->attrs[SUANZI_NL_ATTR_WEIGHT_DATA]);

	return suanzi_weight_load_model(model_id, weight_data, weight_size);
}

static int suanzi_nl_weight_update(struct sk_buff *skb, struct genl_info *info)
{
	u32 model_id, new_version;
	void *weight_data;
	u32 weight_size;

	if (!info->attrs[SUANZI_NL_ATTR_MODEL_ID] ||
	    !info->attrs[SUANZI_NL_ATTR_MODEL_VERSION] ||
	    !info->attrs[SUANZI_NL_ATTR_WEIGHT_DATA] ||
	    !info->attrs[SUANZI_NL_ATTR_WEIGHT_SIZE])
		return -EINVAL;

	model_id = nla_get_u32(info->attrs[SUANZI_NL_ATTR_MODEL_ID]);
	new_version = nla_get_u32(info->attrs[SUANZI_NL_ATTR_MODEL_VERSION]);
	weight_size = nla_get_u32(info->attrs[SUANZI_NL_ATTR_WEIGHT_SIZE]);
	weight_data = nla_data(info->attrs[SUANZI_NL_ATTR_WEIGHT_DATA]);

	return suanzi_weight_update_model(model_id, new_version, weight_data, weight_size);
}

static int suanzi_nl_data_channel_create(struct sk_buff *skb, struct genl_info *info)
{
	struct suanzi_data_channel_config config;
	u32 channel_id;

	memset(&config, 0, sizeof(config));
	config.type = SUANZI_DATA_CHANNEL_RING_BUFFER;
	config.buffer_size = 64 * 1024;
	config.sample_size = 1024;
	config.max_samples = 100;
	strncpy((char *)config.name, "default_channel", SUANZI_MAX_NAME_LEN - 1);

	channel_id = suanzi_data_channel_create(&config);
	if (channel_id < 0)
		return channel_id;

	return 0;
}

static int suanzi_nl_data_channel_delete(struct sk_buff *skb, struct genl_info *info)
{
	u32 channel_id;

	if (!info->attrs[SUANZI_NL_ATTR_DATA_CHANNEL_ID])
		return -EINVAL;

	channel_id = nla_get_u32(info->attrs[SUANZI_NL_ATTR_DATA_CHANNEL_ID]);

	return suanzi_data_channel_delete(channel_id);
}

static int suanzi_nl_data_channel_flush(struct sk_buff *skb, struct genl_info *info)
{
	u32 channel_id;

	if (!info->attrs[SUANZI_NL_ATTR_DATA_CHANNEL_ID])
		return -EINVAL;

	channel_id = nla_get_u32(info->attrs[SUANZI_NL_ATTR_DATA_CHANNEL_ID]);

	return suanzi_data_flush_to_userspace(channel_id);
}

static int suanzi_nl_data_channel_get_stats(struct sk_buff *skb, struct genl_info *info)
{
	u32 channel_id;
	struct suanzi_data_channel_stats stats;
	void *hdr;
	int ret;

	if (!info->attrs[SUANZI_NL_ATTR_DATA_CHANNEL_ID])
		return -EINVAL;

	channel_id = nla_get_u32(info->attrs[SUANZI_NL_ATTR_DATA_CHANNEL_ID]);

	ret = suanzi_data_get_stats(channel_id, &stats);
	if (ret)
		return ret;

	hdr = genlmsg_put(skb, info->snd_portid, info->snd_seq,
			&suanzi_nl_family, 0, SUANZI_NL_CMD_DATA_CHANNEL_GET_STATS);
	if (!hdr)
		return -EMSGSIZE;

	ret = nla_put_s64(skb, SUANZI_NL_ATTR_STATS_INFERENCES, stats.samples_collected, 0);
	if (ret)
		goto err;

	ret = nla_put_s64(skb, SUANZI_NL_ATTR_STATS_LATENCY, stats.bytes_transmitted, 0);
	if (ret)
		goto err;

	genlmsg_end(skb, hdr);
	return 0;

err:
	genlmsg_cancel(skb, hdr);
	return ret;
}

static int suanzi_nl_data_dump(struct sk_buff *skb, struct netlink_callback *cb)
{
	struct suanzi_sample_meta meta;
	u32 channel_id;
	void *hdr;
	u8 *input_buf, *output_buf;
	u32 input_size, output_size;
	int ret;
	struct suanzi_sample_iter *iter;

	if (!cb->args[0]) {
		if (!genl_dumpit_info(cb)->info.attrs[SUANZI_NL_ATTR_DATA_CHANNEL_ID])
			return -EINVAL;
		channel_id = nla_get_u32(genl_dumpit_info(cb)->info.attrs[SUANZI_NL_ATTR_DATA_CHANNEL_ID]);
		cb->args[0] = channel_id;

		iter = kmalloc(sizeof(*iter), GFP_KERNEL);
		if (!iter)
			return -ENOMEM;

		ret = suanzi_data_sample_iter_start(channel_id, iter);
		if (ret) {
			kfree(iter);
			cb->args[1] = -1;
			return ret;
		}
		cb->args[1] = 1;
		cb->args[2] = (unsigned long)iter;
	} else if (cb->args[1] == 1) {
		iter = (struct suanzi_sample_iter *)(unsigned long)cb->args[2];
	} else {
		return 0;
	}

	input_buf = kmalloc(4096, GFP_KERNEL);
	output_buf = kmalloc(4096, GFP_KERNEL);
	if (!input_buf || !output_buf) {
		kfree(input_buf);
		kfree(output_buf);
		return -ENOMEM;
	}
	input_size = 4096;
	output_size = 4096;
	ret = suanzi_data_sample_iter_next(iter, &meta, input_buf, &input_size, output_buf, &output_size);
	
	if (ret == 1) {
		suanzi_data_sample_iter_end(iter);
		kfree(iter);
		kfree(input_buf);
		kfree(output_buf);
		cb->args[1] = -1;
		return 0;
	} else if (ret != 0) {
		suanzi_data_sample_iter_end(iter);
		kfree(iter);
		kfree(input_buf);
		kfree(output_buf);
		cb->args[1] = -1;
		return ret;
	}

	hdr = genlmsg_put(skb, NETLINK_CB(cb->skb).portid, cb->nlh->nlmsg_seq,
			&suanzi_nl_family, NLM_F_MULTI, SUANZI_NL_CMD_DATA_DUMP);
	if (!hdr)
		return -EMSGSIZE;

	{
		struct nlattr *sample_nest = nla_nest_start(skb, SUANZI_NL_ATTR_DATA_SAMPLES);
		if (!sample_nest)
			goto err_cancel;

		ret = nla_put_u32(skb, SUANZI_NL_SAMPLE_ATTR_MODEL_ID, meta.model_id);
		if (ret)
			goto err_cancel;

		ret = nla_put_u64_64bit(skb, SUANZI_NL_SAMPLE_ATTR_TIMESTAMP, meta.timestamp, SUANZI_NL_SAMPLE_ATTR_UNSPEC);
		if (ret)
			goto err_cancel;

		ret = nla_put_u32(skb, SUANZI_NL_SAMPLE_ATTR_SAMPLE_ID, meta.sample_id);
		if (ret)
			goto err_cancel;

		ret = nla_put_u32(skb, SUANZI_NL_SAMPLE_ATTR_INPUT_SIZE, meta.input_size);
		if (ret)
			goto err_cancel;

		ret = nla_put_u32(skb, SUANZI_NL_SAMPLE_ATTR_OUTPUT_SIZE, meta.output_size);
		if (ret)
			goto err_cancel;

		if (input_size > 0) {
			ret = nla_put(skb, SUANZI_NL_SAMPLE_ATTR_INPUT, input_size, input_buf);
			if (ret)
				goto err_cancel;
		}

		if (output_size > 0) {
			ret = nla_put(skb, SUANZI_NL_SAMPLE_ATTR_OUTPUT, output_size, output_buf);
			if (ret)
				goto err_cancel;
		}

		nla_nest_end(skb, sample_nest);
	}

	genlmsg_end(skb, hdr);

	kfree(input_buf);
	kfree(output_buf);
	return skb->len;

err_cancel:
	genlmsg_cancel(skb, hdr);
	kfree(input_buf);
	kfree(output_buf);
	return ret;
}

/* Netlink operations */
static const struct genl_ops suanzi_nl_ops[] = {
	{
		.cmd = SUANZI_NL_CMD_MODEL_REGISTER,
		.doit = suanzi_nl_model_register,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_MODEL_UNREGISTER,
		.doit = suanzi_nl_model_unregister,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_MODEL_UPDATE,
		.doit = suanzi_nl_model_update,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_MODEL_QUERY,
		.doit = suanzi_nl_model_query,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_MODEL_GET_STATS,
		.doit = suanzi_nl_model_get_stats,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_WEIGHT_LOAD,
		.doit = suanzi_nl_weight_load,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_WEIGHT_UPDATE,
		.doit = suanzi_nl_weight_update,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_DATA_CHANNEL_CREATE,
		.doit = suanzi_nl_data_channel_create,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_DATA_CHANNEL_DELETE,
		.doit = suanzi_nl_data_channel_delete,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_DATA_CHANNEL_FLUSH,
		.doit = suanzi_nl_data_channel_flush,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_DATA_CHANNEL_GET_STATS,
		.doit = suanzi_nl_data_channel_get_stats,
		.flags = GENL_ADMIN_PERM,
	},
	{
		.cmd = SUANZI_NL_CMD_DATA_DUMP,
		.dumpit = suanzi_nl_data_dump,
		.flags = GENL_ADMIN_PERM,
	},
};

/* Netlink family definition */
static struct genl_family suanzi_nl_family __ro_after_init = {
	.name = "suanzi",
	.version = 1,
	.netnsok = false,
	.maxattr = SUANZI_NL_ATTR_MAX,
	.policy = suanzi_nl_policy,
	.ops = suanzi_nl_ops,
	.n_ops = ARRAY_SIZE(suanzi_nl_ops),
	.mcgrps = suanzi_nl_mcgrps,
	.n_mcgrps = ARRAY_SIZE(suanzi_nl_mcgrps),
	.module = THIS_MODULE,
};

int suanzi_nl_init(const struct suanzi_nl_config *config)
{
	int ret;

	ret = genl_register_family(&suanzi_nl_family);
	if (ret) {
		pr_err("suanzi: failed to register netlink family: %d\n", ret);
		return ret;
	}

	pr_info("suanzi netlink interface initialized\n");
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_nl_init);

int suanzi_nl_exit(void)
{
	genl_unregister_family(&suanzi_nl_family);
	pr_info("suanzi netlink interface exited\n");
	return 0;
}
EXPORT_SYMBOL_GPL(suanzi_nl_exit);

int suanzi_nl_notify_model_update(u32 model_id, u32 new_version)
{
	struct sk_buff *skb;
	void *msg_head;
	int ret;

	skb = genlmsg_new(NLMSG_GOODSIZE, GFP_ATOMIC);
	if (!skb)
		return -ENOMEM;

	msg_head = genlmsg_put(skb, 0, 0, &suanzi_nl_family, 0,
			       SUANZI_NL_CMD_MODEL_UPDATE);
	if (!msg_head) {
		nlmsg_free(skb);
		return -EMSGSIZE;
	}

	ret = nla_put_u32(skb, SUANZI_NL_ATTR_MODEL_ID, model_id);
	if (ret)
		goto err;

	ret = nla_put_u32(skb, SUANZI_NL_ATTR_MODEL_VERSION, new_version);
	if (ret)
		goto err;

	genlmsg_end(skb, msg_head);

	ret = genlmsg_multicast(&suanzi_nl_family, skb, 0,
				SUANZI_NL_MCGRP_EVENTS, GFP_ATOMIC);
	if (ret)
		return ret;

	return 0;

err:
	genlmsg_cancel(skb, msg_head);
	nlmsg_free(skb);
	return ret;
}
EXPORT_SYMBOL_GPL(suanzi_nl_notify_model_update);

int suanzi_nl_notify_data_available(u32 channel_id, u32 num_samples)
{
	struct sk_buff *skb;
	void *msg_head;
	int ret;

	skb = genlmsg_new(NLMSG_GOODSIZE, GFP_ATOMIC);
	if (!skb)
		return -ENOMEM;

	msg_head = genlmsg_put(skb, 0, 0, &suanzi_nl_family, 0,
			       SUANZI_NL_CMD_DATA_CHANNEL_FLUSH);
	if (!msg_head) {
		nlmsg_free(skb);
		return -EMSGSIZE;
	}

	ret = nla_put_u32(skb, SUANZI_NL_ATTR_DATA_CHANNEL_ID, channel_id);
	if (ret)
		goto err;

	ret = nla_put_u64_64bit(skb, SUANZI_NL_ATTR_STATS_INFERENCES,
			      num_samples, SUANZI_NL_ATTR_UNSPEC);
	if (ret)
		goto err;

	genlmsg_end(skb, msg_head);

	ret = genlmsg_multicast(&suanzi_nl_family, skb, 0,
				SUANZI_NL_MCGRP_DATA, GFP_ATOMIC);
	if (ret)
		return ret;

	return 0;

err:
	genlmsg_cancel(skb, msg_head);
	nlmsg_free(skb);
	return ret;
}
EXPORT_SYMBOL_GPL(suanzi_nl_notify_data_available);
