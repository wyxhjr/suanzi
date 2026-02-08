# SPDX-License-Identifier: GPL-2.0
#
# Makefile for Suanzi neural network infrastructure
#

obj-$(CONFIG_SUANZI) += suanzi_nnos.o

suanzi_nnos-y := \
	core/ops.o \
	core/ops_extra.o \
	core/bpf_iface.o \
	core/suanzi_model.o \
	core/suanzi_weight.o \
	core/suanzi_data.o \
	core/suanzi_nl.o \
	core/main.o

ccflags-$(CONFIG_SUANZI_DEBUG) += -DSUANZI_DEBUG
