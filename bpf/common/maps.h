// SPDX-License-Identifier: GPL-2.0
/* BPF Map definitions for Suanzi */

#ifndef __SUANZI_BPF_MAPS_H
#define __SUANZI_BPF_MAPS_H

#include <linux/bpf.h>

/* 模型配置 */
struct suanzi_model_config {
    __u32 model_id;
    __u32 input_size;
    __u32 output_size;
    __u32 num_layers;
    __u8 quant_format;
    __u8 enabled;
    __u16 version;
};

/* 统计信息 */
struct suanzi_stats {
    __u64 inference_count;
    __u64 total_latency_ns;
    __u64 max_latency_ns;
    __u64 error_count;
};

/* 训练样本 */
struct suanzi_sample {
    __u64 timestamp;
    __u32 model_id;
    __s32 features[32];
    __s32 output[8];
    __u32 label;
    __u32 context;
};

/* 临时缓冲区（避免栈限制） */
struct suanzi_temp_buf {
    __s32 input[64];
    __s32 output[16];
    __u32 in_use;
};

#endif /* __SUANZI_BPF_MAPS_H */
