// SPDX-License-Identifier: GPL-2.0
// Auto-generated Suanzi snapshot - Model UUID: 2
// Generated for App ID: 1

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/init.h>

#define MODEL_UUID 2
#define APP_ID 1
#define INPUT_SIZE 8
#define OUTPUT_SIZE 4
#define NUM_LAYERS 3

// Model weights and biases (quantized)
static s32 layer_0_weights[16][8] = {
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0},
};

static s32 layer_0_bias[16] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

static s32 layer_2_weights[4][16] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
};

static s32 layer_2_bias[4] = {
    0, 0, 0, 0
};


// Layer definitions
// Layer 0: linear
#define LAYER_0_IN_SIZE 8
#define LAYER_0_OUT_SIZE 16

// Layer 1: relu

// Layer 2: linear
#define LAYER_2_IN_SIZE 16
#define LAYER_2_OUT_SIZE 4


// Inference function
static int suanzi_snapshot_2_inference(s32 *input, s32 *output)
{
    s32 layer_buf_0[16];
    s32 layer_buf_1[16];
    s32 *curr_input = input;
    s32 *curr_output = layer_buf_0;
    s32 *temp;
    int i, j;

    // Layer 0: linear
    // Linear layer: 8 -> 16
    for (i = 0; i < 16; i++) {
        s64 acc = layer_0_bias[i];
        for (j = 0; j < 8; j++) {
            acc += (s64)curr_input[j] * layer_0_weights[i][j];
        }
        curr_output[i] = (s32)(acc >> 8); // Q8.8 format
    }
    // Swap buffers
    temp = curr_input;
    curr_input = curr_output;
    curr_output = (curr_output == layer_buf_0) ? layer_buf_1 : layer_buf_0;

    // Layer 1: relu
    // ReLU activation
    for (i = 0; i < 16; i++) {
        if (curr_output[i] < 0) curr_output[i] = 0;
    }
    // Swap buffers
    temp = curr_input;
    curr_input = curr_output;
    curr_output = (curr_output == layer_buf_0) ? layer_buf_1 : layer_buf_0;

    // Layer 2: linear
    // Linear layer: 16 -> 4
    for (i = 0; i < 4; i++) {
        s64 acc = layer_2_bias[i];
        for (j = 0; j < 16; j++) {
            acc += (s64)curr_input[j] * layer_2_weights[i][j];
        }
        curr_output[i] = (s32)(acc >> 8); // Q8.8 format
    }


    // Copy final output
    for (i = 0; i < OUTPUT_SIZE; i++) {
        output[i] = curr_output[i];
    }

    return 0;
}

static int __init suanzi_snapshot_2_init(void)
{
    s32 test_input[INPUT_SIZE] = {0};
    s32 test_output[OUTPUT_SIZE] = {0};

    pr_info("Suanzi Snapshot 2: Loaded for App %d\n", APP_ID);
    pr_info("  Input size: %d, Output size: %d, Layers: %d\n",
            INPUT_SIZE, OUTPUT_SIZE, NUM_LAYERS);

    // Test inference to avoid unused function warning
    suanzi_snapshot_2_inference(test_input, test_output);
    pr_info("Suanzi Snapshot 2: Test inference completed\n");

    return 0;
}

static void __exit suanzi_snapshot_2_exit(void)
{
    pr_info("Suanzi Snapshot 2: Unloaded\n");
}

module_init(suanzi_snapshot_2_init);
module_exit(suanzi_snapshot_2_exit);

MODULE_LICENSE("GPL v2");
MODULE_DESCRIPTION("Suanzi Neural Network Snapshot - UUID 2");
MODULE_AUTHOR("Suanzi");
