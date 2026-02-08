# Makefile for Suanzi snapshots
obj-m += suanzi_snapshot_1.o
obj-m += suanzi_snapshot_2.o
obj-m += suanzi_snapshot_3.o

KDIR := /lib/modules/$(shell uname -r)/build
PWD := $(shell pwd)

all:
	$(MAKE) -C $(KDIR) M=$(PWD) modules

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean
	rm -f *.o *.ko *.mod.c *.mod *.order *.symvers .*.cmd
	rm -rf .tmp_versions
