// SPDX-License-Identifier: GPL-2.0
/* Common BPF helpers and definitions for Suanzi */

#ifndef __SUANZI_BPF_HELPERS_H
#define __SUANZI_BPF_HELPERS_H

#include <linux/types.h>

/* 验证器友好的循环宏 */
#define SUANZI_UNROLL_8 _Pragma("unroll")
#define SUANZI_UNROLL_16 _Pragma("unroll")

/* 边界检查宏（验证器要求） */
#define SUANZI_BOUNDS_CHECK(idx, max) \
    if ((idx) >= (max)) return -1

/* 指针检查宏（验证器要求） */
#define SUANZI_PTR_CHECK(ptr, data_end) \
    if ((void *)(ptr) + sizeof(*ptr) > (void *)(data_end)) return -1

/* 安全的内存复制（有界循环） */
static __always_inline void suanzi_memcpy_safe(void *dst, const void *src,
                                                __u32 size, __u32 max_size)
{
    if (size > max_size)
        size = max_size;

    __u8 *d = dst;
    const __u8 *s = src;

    #pragma unroll
    for (__u32 i = 0; i < 64 && i < size; i++) {
        d[i] = s[i];
    }
}

/* 安全的数组清零 */
static __always_inline void suanzi_memzero_safe(void *dst, __u32 size,
                                                 __u32 max_size)
{
    if (size > max_size)
        size = max_size;

    __u8 *d = dst;

    #pragma unroll
    for (__u32 i = 0; i < 64 && i < size; i++) {
        d[i] = 0;
    }
}

#endif /* __SUANZI_BPF_HELPERS_H */
