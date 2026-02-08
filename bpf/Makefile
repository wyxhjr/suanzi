# Makefile for Suanzi eBPF programs (Simplified)

CLANG ?= clang
LLVM_STRIP ?= llvm_strip
BPFTOOL ?= bpftool

ARCH := x86

# 简化的包含路径
INCLUDES := -I. -I./common

CFLAGS := -g -O2 -target bpf -D__TARGET_ARCH_$(ARCH) \
          -D__BPF_TRACING__ \
          -Wall \
          $(INCLUDES)

# TC programs
TC_PROGS := tc/tc_qos_minimal.bpf.o tc/tc_qos_simple.bpf.o tc/tc_qos_kfunc.bpf.o tc/tc_qos_with_kfunc.bpf.o tc/tc_qos_mlp_kfunc.bpf.o tc/tc_qos_mlp_bpfonly.bpf.o tc/tc_qos_mlp4_8_1_bpfonly.bpf.o tc/tc_qos_mlp4_8_1_kfunc.bpf.o tc/tc_qos_mlp4_8_1_kfunc_policy.bpf.o tc/tc_qos_nf6_2_kfunc_policy.bpf.o

TRACE_PROGS := trace/tp_mlp4_8_1_bpfonly.bpf.o trace/tp_mlp4_8_1_kfunc.bpf.o trace/tp_mlp4_8_1_kfunc_mm.bpf.o

ALL_PROGS := $(TC_PROGS) $(TRACE_PROGS)

.PHONY: all clean

all: $(ALL_PROGS)

%.bpf.o: %.bpf.c
	@echo "Compiling $<..."
	$(CLANG) $(CFLAGS) -c $< -o $@
	@if [ -x "$(LLVM_STRIP)" ]; then \
		$(LLVM_STRIP) -g $@; \
	fi
	@echo "✓ $@ compiled successfully"

clean:
	rm -f $(ALL_PROGS)
	rm -f */*.bpf.o

# 显示程序信息
info: $(ALL_PROGS)
	@for prog in $(ALL_PROGS); do \
		echo "=== $$prog ==="; \
		ls -lh $$prog; \
	done
