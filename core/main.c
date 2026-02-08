/* SPDX-License-Identifier: GPL-2.0 */
/* suanzi main module - Entry point and initialization */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/init.h>

#include "../include/suanzi.h"
#include "ops.h"
#include "bpf_iface.h"
#include "../include/suanzi_model.h"
#include "../include/suanzi_weight.h"
#include "../include/suanzi_data.h"
#include "../include/suanzi_nl.h"

int suanzi_model_init(void);
void suanzi_model_exit(void);
int suanzi_weight_init(void);
void suanzi_weight_exit(void);
int suanzi_data_init(void);
void suanzi_data_exit(void);

static int __init suanzi_init(void)
{
	int ret;

	pr_info("suanzi: eBPF neural network infrastructure initializing\n");

	ret = suanzi_bpf_kfuncs_register();
	if (ret) {
		pr_err("suanzi: failed to register kfuncs\n");
		goto err_kfunc;
	}

	ret = suanzi_model_init();
	if (ret) {
		pr_err("suanzi: failed to init model management\n");
		goto err_model;
	}

	ret = suanzi_weight_init();
	if (ret) {
		pr_err("suanzi: failed to init weight management\n");
		goto err_weight;
	}

	ret = suanzi_data_init();
	if (ret) {
		pr_err("suanzi: failed to init data channel\n");
		goto err_data;
	}

	ret = suanzi_nl_init(NULL);
	if (ret) {
		pr_err("suanzi: failed to initialize netlink interface\n");
		goto err_nl;
	}

	pr_info("suanzi: initialized successfully\n");
	return 0;

err_nl:
	suanzi_data_exit();
err_data:
	suanzi_weight_exit();
err_weight:
	suanzi_model_exit();
err_model:
	suanzi_bpf_kfuncs_unregister();
err_kfunc:
	return ret;
}

static void __exit suanzi_exit(void)
{
	suanzi_nl_exit();
	suanzi_data_exit();
	suanzi_weight_exit();
	suanzi_model_exit();
	suanzi_bpf_kfuncs_unregister();
	pr_info("suanzi: exited\n");
}

module_init(suanzi_init);
module_exit(suanzi_exit);

/* When built-in, run init/exit explicitly as needed. */

MODULE_DESCRIPTION("suanzi - eBPF-based Neural Network Infrastructure");
MODULE_LICENSE("GPL v2");
MODULE_AUTHOR("suanzi");
MODULE_VERSION("0.1");