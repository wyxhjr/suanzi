// SPDX-License-Identifier: GPL-2.0
/* suanzi additional operators - Softmax and LayerNorm */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/errno.h>
#include <linux/types.h>
#include <linux/string.h>
#include <linux/btf.h>

#include "../include/suanzi.h"
#include "../include/nnos.h"
#include "ops.h"

static int suanzi_qinfo_get(nnos_qfmt_t qfmt, struct suanzi_qinfo *qi)
{
	switch (qfmt) {
	case NNOS_QFMT_Q8_8:
		qi->frac_bits = 8;
		qi->elem_size = sizeof(s16);
		return 0;
	case NNOS_QFMT_Q4_12:
		qi->frac_bits = 12;
		qi->elem_size = sizeof(s16);
		return 0;
	case NNOS_QFMT_Q16_16:
		qi->frac_bits = 16;
		qi->elem_size = sizeof(s32);
		return 0;
	default:
		return -EOPNOTSUPP;
	}
}

static inline s16 suanzi_sat_s32_to_s16(s64 v)
{
	if (v > 32767)
		return 32767;
	if (v < -32768)
		return -32768;
	return (s16)v;
}

/* Helper function for exp approximation using fixed-point */
static s32 suanzi_exp_approx_q15(s32 x)
{
	s32 x2, x4, result;

	if (x > 32767) x = 32767;
	if (x < -32768) x = -32768;

	x2 = (x * x) >> 15;
	x4 = (x2 * x2) >> 15;

	result = 32768 + x + (x2 >> 1) + (x4 >> 2) + (x4 >> 4) +
		 (x4 >> 7) + (x4 >> 10) + (x4 >> 13);

	if (x > 0)
		return result;
	else
		return (32768 * 32768) / result;
}

/* Softmax-lite for small vectors (max 64 elements) */
__bpf_kfunc int bpf_nnos_softmax_lite(void *data, u32 len, nnos_qfmt_t qfmt)
{
	struct suanzi_qinfo qi;
	s32 *data_s32 = data;
	s64 sum, max_val;
	u32 i;
	s32 scale_q15;

	if (!data || len == 0 || len > 64)
		return -EINVAL;

	if (suanzi_qinfo_get(qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size != sizeof(s16) && qi.elem_size != sizeof(s32))
		return -EOPNOTSUPP;

	max_val = data_s32[0];
	for (i = 1; i < len; i++) {
		if (data_s32[i] > max_val)
			max_val = data_s32[i];
	}

	/* Compute exp sum using Q15 fixed-point */
	sum = 0;
	for (i = 0; i < len; i++) {
		s32 diff = (data_s32[i] - max_val) >> (15 - qi.frac_bits);
		s32 exp_val = suanzi_exp_approx_q15(diff);
		sum += exp_val;
	}

	if (sum == 0)
		return -EINVAL;

	scale_q15 = (32768 << 15) / sum;

	for (i = 0; i < len; i++) {
		s32 diff = (data_s32[i] - max_val) >> (15 - qi.frac_bits);
		s32 exp_val = suanzi_exp_approx_q15(diff);
		s32 softmax_val = (exp_val * scale_q15) >> 15;
		data_s32[i] = suanzi_sat_s32_to_s16(softmax_val);
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_softmax_lite);

/* LayerNorm-lite for small vectors */
__bpf_kfunc int bpf_nnos_layer_norm_lite(void *data, u32 len, nnos_qfmt_t qfmt,
			     const struct nnos_qparams *q_out)
{
	struct suanzi_qinfo qi;
	s32 *data_s32 = data;
	s64 mean, var, std_dev, eps = 256;
	u32 i;

	if (!data || len == 0 || len > 64)
		return -EINVAL;

	if (!q_out)
		return -EINVAL;

	if (suanzi_qinfo_get(qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size != sizeof(s16) && qi.elem_size != sizeof(s32))
		return -EOPNOTSUPP;

	/* Compute mean */
	mean = 0;
	for (i = 0; i < len; i++)
		mean += data_s32[i];
	mean = mean / len;

	/* Compute variance */
	var = 0;
	for (i = 0; i < len; i++) {
		s64 diff = data_s32[i] - mean;
		var += (diff * diff) >> 15;
	}
	var = var / len;

	std_dev = var + eps;

	/* Normalize: (x - mean) / sqrt(var) */
	for (i = 0; i < len; i++) {
		s64 diff = data_s32[i] - mean;
		s64 scaled = (diff << 15) / std_dev;
		data_s32[i] = suanzi_sat_s32_to_s16(scaled);
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_layer_norm_lite);