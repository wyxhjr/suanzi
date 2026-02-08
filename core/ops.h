/* SPDX-License-Identifier: GPL-2.0 */
/* Internal helpers for suanzi NNOS core */

#ifndef _SUANZI_OPS_H
#define _SUANZI_OPS_H

#include <linux/kernel.h>
#include <linux/errno.h>
#include <linux/types.h>
#include <linux/stddef.h>
#include <linux/types.h>
#include "../include/nnos.h"


#define SUANZI_DIM_MAX    256

#define SUANZI_SCRATCH_MAX (16 * 1024)

struct suanzi_qinfo {
	u8 frac_bits;
	u8 elem_size;
};

static inline int suanzi_dim_valid(u16 in_dim, u16 out_dim)
{
    return in_dim && out_dim && in_dim <= SUANZI_DIM_MAX && out_dim <= SUANZI_DIM_MAX;
}

static inline int suanzi_window_valid(u32 len, u32 window)
{
    return window > 0 && window <= len;
}

#endif /* _SUANZI_OPS_H */
