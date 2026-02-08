// SPDX-License-Identifier: GPL-2.0
/* suanzi NNOS core operator baseline: fixed-point first, soft-float only where required */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/errno.h>
#include <linux/types.h>
#include <linux/stddef.h>
#include <linux/string.h>
#include <linux/types.h>
#include <linux/btf.h>
#include "../include/nnos.h"
#include "bpf_iface.h"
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

static inline s32 suanzi_round_shift_s64(s64 v, u8 shift)
{
	if (!shift)
		return (s32)v;
	
	/* Enhanced rounding with overflow protection */
	if (v >= 0) {
		v += (1LL << (shift - 1));
		if (v > (S64_MAX >> shift) << shift) {
			/* Clamp if it would overflow the shift range */
			return 2147483647; 
		}
	} else {
		v -= (1LL << (shift - 1));
		if (v < (S64_MIN >> shift) << shift) {
			return -2147483648LL;
		}
	}
	return (s32)(v >> shift);
}

static inline s16 suanzi_sat_s32_to_s16(s64 v)
{
	if (v > 32767)
		return 32767;
	if (v < -32768)
		return -32768;
	return (s16)v;
}

static inline s32 suanzi_sat_s64_to_s32(s64 v)
{
	if (v > 2147483647LL)
		return 2147483647;
	if (v < -2147483648LL)
		return -2147483648LL;
	return (s32)v;
}

static inline int suanzi_qparams_valid(const struct nnos_qparams *qp)
{
	return qp && qp->scale_denom > 0 && qp->scale_numer > 0;
}

static int suanzi_relu_stub(void *data, u32 len_bytes, nnos_qfmt_t qfmt)
{
	u32 i;
	struct suanzi_qinfo qi;

	if (!data || !len_bytes)
		return -EINVAL;
	if (suanzi_qinfo_get(qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size == sizeof(s16)) {
		s16 *p = data;
		u32 cnt = len_bytes / sizeof(s16);

		for (i = 0; i < cnt; i++)
			p[i] = p[i] < 0 ? 0 : p[i];
	} else {
		s32 *p = data;
		u32 cnt = len_bytes / sizeof(s32);

		for (i = 0; i < cnt; i++)
			p[i] = p[i] < 0 ? 0 : p[i];
	}

	return 0;
}

static int suanzi_leaky_relu_stub(void *data, u32 len_bytes, nnos_qfmt_t qfmt, s16 slope_q15)
{
	u32 i;
	struct suanzi_qinfo qi;

	if (!data || !len_bytes)
		return -EINVAL;
	if (suanzi_qinfo_get(qfmt, &qi))
		return -EOPNOTSUPP;
	if (slope_q15 < 0)
		return -EINVAL;

	if (qi.elem_size == sizeof(s16)) {
		s16 *p = data;
		u32 cnt = len_bytes / sizeof(s16);
		s32 slope = slope_q15;

		for (i = 0; i < cnt; i++)
			p[i] = p[i] < 0 ? suanzi_sat_s32_to_s16(((s32)p[i] * slope) >> 15) : p[i];
	} else {
		s32 *p = data;
		u32 cnt = len_bytes / sizeof(s32);
		s32 slope = slope_q15;

		for (i = 0; i < cnt; i++)
			p[i] = p[i] < 0 ? suanzi_sat_s64_to_s32(((s64)p[i] * slope) >> 15) : p[i];
	}

	return 0;
}

/* BPF-callable wrapper - use s32* for verifier compatibility */
__bpf_kfunc int bpf_nnos_linear(u32 in_dim, u32 out_dim,
		    s32 *input_output_buf, u32 buf_size,
		    s32 *weights_buf)
{
	u32 i, j;
	s64 acc;
	s32 *input;
	s32 *output;

	if (!input_output_buf || !weights_buf)
		return -EINVAL;

	/* Buffer is s32 Q8.8: input then output */
	if (buf_size < (in_dim + out_dim) * sizeof(*input_output_buf))
		return -EINVAL;

	input = input_output_buf;
	output = (s32 *)((char *)input_output_buf + in_dim * sizeof(*input_output_buf));

	for (i = 0; i < out_dim; i++) {
		acc = 0;
		for (j = 0; j < in_dim; j++)
			acc += (s64)weights_buf[i * in_dim + j] * (s64)input[j];
		acc = suanzi_round_shift_s64(acc, 8);
		output[i] = suanzi_sat_s64_to_s32(acc);
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_linear);

__bpf_kfunc int bpf_nnos_relu(s32 *data, u32 len_bytes, nnos_qfmt_t qfmt)
{
	return suanzi_relu_stub(data, len_bytes, qfmt);
}
EXPORT_SYMBOL_GPL(bpf_nnos_relu);

__bpf_kfunc int bpf_nnos_leaky_relu(void *data, u32 len_bytes, nnos_qfmt_t qfmt, s16 slope_q15)
{
	return suanzi_leaky_relu_stub(data, len_bytes, qfmt, slope_q15);
}
EXPORT_SYMBOL_GPL(bpf_nnos_leaky_relu);

__bpf_kfunc int bpf_nnos_requant(const void *in, void *out, u32 len,
		      const struct nnos_qparams *src,
		      const struct nnos_qparams *dst)
{
	u32 i;
	struct suanzi_qinfo src_qi, dst_qi;

	if (!in || !out || !src || !dst)
		return -EINVAL;
	if (!len)
		return -EINVAL;
	if (!suanzi_qparams_valid(src) || !suanzi_qparams_valid(dst))
		return -EINVAL;
	if (suanzi_qinfo_get(src->qfmt, &src_qi))
		return -EOPNOTSUPP;
	if (suanzi_qinfo_get(dst->qfmt, &dst_qi))
		return -EOPNOTSUPP;

	for (i = 0; i < len; i++) {
		s64 v_src;
		s64 v_dst;

		if (src_qi.elem_size == sizeof(s16))
			v_src = ((const s16 *)in)[i];
		else
			v_src = ((const s32 *)in)[i];

		v_src -= src->zero_point;
		v_src = v_src * src->scale_denom;
		v_src = div_s64(v_src, src->scale_numer);

		v_dst = v_src * dst->scale_numer;
		v_dst = div_s64(v_dst, dst->scale_denom);
		v_dst += dst->zero_point;

		if (dst_qi.elem_size == sizeof(s16))
			((s16 *)out)[i] = suanzi_sat_s32_to_s16(v_dst);
		else
			((s32 *)out)[i] = suanzi_sat_s64_to_s32(v_dst);
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_requant);

__bpf_kfunc int bpf_nnos_quant_int(const s32 *in, void *out, u32 len, const struct nnos_qparams *qp)
{
	u32 i;
	struct suanzi_qinfo qi;

	if (!in || !out || !qp)
		return -EINVAL;
	if (!len)
		return -EINVAL;
	if (!suanzi_qparams_valid(qp))
		return -EINVAL;
	if (suanzi_qinfo_get(qp->qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size == sizeof(s16)) {
		s16 *o16 = out;
		for (i = 0; i < len; i++) {
			s64 v = (s64)in[i] * qp->scale_numer;
			v = div_s64(v, qp->scale_denom);
			v += qp->zero_point;
			o16[i] = suanzi_sat_s32_to_s16(v);
		}
	} else {
		s32 *o32 = out;
		for (i = 0; i < len; i++) {
			s64 v = (s64)in[i] * qp->scale_numer;
			v = div_s64(v, qp->scale_denom);
			v += qp->zero_point;
			o32[i] = suanzi_sat_s64_to_s32(v);
		}
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_quant_int);

__bpf_kfunc int bpf_nnos_dequant_int(const void *in, s32 *out, u32 len, const struct nnos_qparams *qp)
{
	u32 i;
	struct suanzi_qinfo qi;

	if (!in || !out || !qp)
		return -EINVAL;
	if (!len)
		return -EINVAL;
	if (!suanzi_qparams_valid(qp))
		return -EINVAL;
	if (suanzi_qinfo_get(qp->qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size == sizeof(s16)) {
		const s16 *in16 = in;
		for (i = 0; i < len; i++) {
			s64 v = (s64)in16[i] - qp->zero_point;
			v = v * qp->scale_denom;
			v = div_s64(v, qp->scale_numer);
			out[i] = suanzi_sat_s64_to_s32(v);
		}
	} else {
		const s32 *in32 = in;
		for (i = 0; i < len; i++) {
			s64 v = (s64)in32[i] - qp->zero_point;
			v = v * qp->scale_denom;
			v = div_s64(v, qp->scale_numer);
			out[i] = suanzi_sat_s64_to_s32(v);
		}
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_dequant_int);


__bpf_kfunc int bpf_nnos_elemwise_add(void *dst, const void *src, u32 len, nnos_qfmt_t qfmt)
{
	u32 i;
	struct suanzi_qinfo qi;

	if (!dst || !src || !len)
		return -EINVAL;
	if (suanzi_qinfo_get(qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size == sizeof(s16)) {
		s16 *d16 = dst;
		const s16 *s16p = src;
		for (i = 0; i < len; i++) {
			s32 v = (s32)d16[i] + (s32)s16p[i];
			d16[i] = suanzi_sat_s32_to_s16(v);
		}
	} else {
		s32 *d32 = dst;
		const s32 *s32p = src;
		for (i = 0; i < len; i++) {
			s64 v = (s64)d32[i] + (s64)s32p[i];
			d32[i] = suanzi_sat_s64_to_s32(v);
		}
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_elemwise_add);

__bpf_kfunc int bpf_nnos_elemwise_mul(void *dst, const void *src, u32 len, nnos_qfmt_t qfmt)
{
	u32 i;
	struct suanzi_qinfo qi;

	if (!dst || !src || !len)
		return -EINVAL;
	if (suanzi_qinfo_get(qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size == sizeof(s16)) {
		s16 *d16 = dst;
		const s16 *s16p = src;
		for (i = 0; i < len; i++) {
			s64 v = (s64)d16[i] * (s64)s16p[i];
			v = suanzi_round_shift_s64(v, qi.frac_bits);
			d16[i] = suanzi_sat_s32_to_s16(v);
		}
	} else {
		s32 *d32 = dst;
		const s32 *s32p = src;
		for (i = 0; i < len; i++) {
			s64 v = (s64)d32[i] * (s64)s32p[i];
			v = suanzi_round_shift_s64(v, qi.frac_bits);
			d32[i] = suanzi_sat_s64_to_s32(v);
		}
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_elemwise_mul);

__bpf_kfunc int bpf_nnos_elemwise_max(void *dst, const void *src, u32 len, nnos_qfmt_t qfmt)
{
	u32 i;
	struct suanzi_qinfo qi;

	if (!dst || !src || !len)
		return -EINVAL;
	if (suanzi_qinfo_get(qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size == sizeof(s16)) {
		s16 *d16 = dst;
		const s16 *s16p = src;
		for (i = 0; i < len; i++)
			d16[i] = d16[i] > s16p[i] ? d16[i] : s16p[i];
	} else {
		s32 *d32 = dst;
		const s32 *s32p = src;
		for (i = 0; i < len; i++)
			d32[i] = d32[i] > s32p[i] ? d32[i] : s32p[i];
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_elemwise_max);

__bpf_kfunc int bpf_nnos_clamp(void *data, u32 len, nnos_qfmt_t qfmt, s32 min_q, s32 max_q)
{
	u32 i;
	struct suanzi_qinfo qi;

	if (!data || !len)
		return -EINVAL;
	if (min_q > max_q)
		return -EINVAL;
	if (suanzi_qinfo_get(qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size == sizeof(s16)) {
		s16 *p = data;
		u32 cnt = len;

		for (i = 0; i < cnt; i++) {
			s32 v = p[i];
			if (v < min_q)
				v = min_q;
			else if (v > max_q)
				v = max_q;
			p[i] = suanzi_sat_s32_to_s16(v);
		}
	} else {
		s32 *p = data;
		u32 cnt = len;

		for (i = 0; i < cnt; i++) {
			s64 v = p[i];
			if (v < min_q)
				v = min_q;
			else if (v > max_q)
				v = max_q;
			p[i] = suanzi_sat_s64_to_s32(v);
		}
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_clamp);



__bpf_kfunc int bpf_nnos_pool_max_1d(const void *in, void *out, u32 len, u32 window, nnos_qfmt_t qfmt)
{
	u32 i, j;
	struct suanzi_qinfo qi;

	if (!in || !out || !len)
		return -EINVAL;
	if (!suanzi_window_valid(len, window))
		return -EINVAL;
	if (suanzi_qinfo_get(qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size == sizeof(s16)) {
		const s16 *in16 = in;
		s16 *out16 = out;
		for (i = 0; i + window <= len; i++) {
			s16 m = in16[i];
			for (j = 1; j < window; j++)
				if (in16[i + j] > m)
					m = in16[i + j];
			out16[i] = m;
		}
	} else {
		const s32 *in32 = in;
		s32 *out32 = out;
		for (i = 0; i + window <= len; i++) {
			s32 m = in32[i];
			for (j = 1; j < window; j++)
				if (in32[i + j] > m)
					m = in32[i + j];
			out32[i] = m;
		}
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_pool_max_1d);

__bpf_kfunc int bpf_nnos_pool_avg_1d(const void *in, void *out, u32 len, u32 window, nnos_qfmt_t qfmt)
{
	u32 i, j;
	struct suanzi_qinfo qi;

	if (!in || !out || !len)
		return -EINVAL;
	if (!suanzi_window_valid(len, window))
		return -EINVAL;
	if (suanzi_qinfo_get(qfmt, &qi))
		return -EOPNOTSUPP;

	if (qi.elem_size == sizeof(s16)) {
		const s16 *in16 = in;
		s16 *out16 = out;
		for (i = 0; i + window <= len; i++) {
			s64 sum = 0;
			for (j = 0; j < window; j++)
				sum += in16[i + j];
			sum = (sum + (window / 2)) / window;
			out16[i] = suanzi_sat_s32_to_s16(sum);
		}
	} else {
		const s32 *in32 = in;
		s32 *out32 = out;
		for (i = 0; i + window <= len; i++) {
			s64 sum = 0;
			for (j = 0; j < window; j++)
				sum += in32[i + j];
			sum = (sum + (window / 2)) / window;
			out32[i] = suanzi_sat_s64_to_s32(sum);
		}
	}

	return 0;
}
EXPORT_SYMBOL_GPL(bpf_nnos_pool_avg_1d);


MODULE_DESCRIPTION("suanzi nnos core operator baseline");
MODULE_LICENSE("GPL v2");
MODULE_AUTHOR("suanzi");
