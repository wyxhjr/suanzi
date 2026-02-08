// SPDX-License-Identifier: GPL-2.0
/* suanzi NNOS kfunc registration for BPF callers (kernel 6.6 API) */

#include <linux/bpf.h>
#include <linux/btf.h>
#include <linux/btf_ids.h>
#include <linux/module.h>
#include "bpf_iface.h"
#include "../include/nnos.h"

BTF_SET8_START(suanzi_nnos_kfunc_ids)
BTF_ID_FLAGS(func, bpf_nnos_linear, 0)
BTF_ID_FLAGS(func, bpf_nnos_relu, 0)
BTF_ID_FLAGS(func, bpf_nnos_leaky_relu, 0)
BTF_ID_FLAGS(func, bpf_nnos_quant_int, 0)
BTF_ID_FLAGS(func, bpf_nnos_dequant_int, 0)
BTF_ID_FLAGS(func, bpf_nnos_requant, 0)
BTF_ID_FLAGS(func, bpf_nnos_elemwise_add, 0)
BTF_ID_FLAGS(func, bpf_nnos_elemwise_mul, 0)
BTF_ID_FLAGS(func, bpf_nnos_elemwise_max, 0)
BTF_ID_FLAGS(func, bpf_nnos_clamp, 0)
BTF_ID_FLAGS(func, bpf_nnos_softmax_lite, 0)
BTF_ID_FLAGS(func, bpf_nnos_layer_norm_lite, 0)
BTF_ID_FLAGS(func, bpf_nnos_pool_max_1d, 0)
BTF_ID_FLAGS(func, bpf_nnos_pool_avg_1d, 0)
BTF_SET8_END(suanzi_nnos_kfunc_ids)

static const struct btf_kfunc_id_set suanzi_nnos_kfunc_set = {
	.owner = THIS_MODULE,
	.set = &suanzi_nnos_kfunc_ids,
};

int suanzi_bpf_kfuncs_register(void)
{
	int ret;
	int registered_count = 0;

	ret = register_btf_kfunc_id_set(BPF_PROG_TYPE_SCHED_CLS, &suanzi_nnos_kfunc_set);
	if (ret) {
		pr_err("suanzi: failed to register kfuncs for SCHED_CLS: %d\n", ret);
		return ret;
	}
	registered_count++;

	ret = register_btf_kfunc_id_set(BPF_PROG_TYPE_SCHED_ACT, &suanzi_nnos_kfunc_set);
	if (ret) {
		pr_err("suanzi: failed to register kfuncs for SCHED_ACT: %d\n", ret);
		pr_warn("suanzi: partial registration - %d prog types registered\n", registered_count);
		/* Cannot unregister in 6.6, but module cleanup will handle it */
		return ret;
	}
	registered_count++;

	ret = register_btf_kfunc_id_set(BPF_PROG_TYPE_XDP, &suanzi_nnos_kfunc_set);
	if (ret) {
		pr_err("suanzi: failed to register kfuncs for XDP: %d\n", ret);
		pr_warn("suanzi: partial registration - %d prog types registered\n", registered_count);
		return ret;
	}
	registered_count++;

	ret = register_btf_kfunc_id_set(BPF_PROG_TYPE_TRACING, &suanzi_nnos_kfunc_set);
	if (ret) {
		pr_err("suanzi: failed to register kfuncs for TRACING: %d\n", ret);
		pr_warn("suanzi: partial registration - %d prog types registered\n", registered_count);
		return ret;
	}
	registered_count++;


	pr_info("suanzi: kfuncs registered successfully for %d prog types\n", registered_count);
	return 0;
}

void suanzi_bpf_kfuncs_unregister(void)
{
	/*
	 * Note: Linux 6.6 doesn't provide unregister_btf_kfunc_id_set()
	 * The BTF kfunc registrations are automatically cleaned up when
	 * the module is unloaded through the module's BTF cleanup path.
	 *
	 * The kernel tracks kfunc registrations by module owner (THIS_MODULE)
	 * and removes them during module unload via btf_module_notify().
	 *
	 * Workaround for "id already occupied" on reload:
	 * - Ensure module is fully unloaded before reloading
	 * - Use 'rmmod suanzi_nnos && sleep 1 && insmod suanzi_nnos.ko'
	 * - Or use 'modprobe -r suanzi_nnos && modprobe suanzi_nnos'
	 *
	 * If explicit unregistration becomes available in future kernels,
	 * add the calls here in reverse order of registration.
	 */
	pr_debug("suanzi: kfuncs will be cleaned up by module BTF cleanup\n");
}
