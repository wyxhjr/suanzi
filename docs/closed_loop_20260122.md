# Suanzi closed-loop run (2026-01-22)

This document captures a complete end-to-end run of the suanzi pipeline:
data -> training -> quantization -> kernel deploy -> BPF weight load ->
tc hook -> ringbuf inference samples.

## Environment

- Repo: /home/wangyuexiang/kernel
- Target: drivers/suanzi
- Kernel module: drivers/suanzi/suanzi_nnos.ko
- BPF program: drivers/suanzi/bpf/tc/tc_qos_with_kfunc.bpf.o

## Input data

- Dataset: /home/wangyuexiang/kernel/drivers/suanzi/data/suanzi_data_20260122_071914.npz

## Step 1: Train (NumPy)

Command:

```bash
python3 /home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts/suanzi_train_simple.py \
  --data /home/wangyuexiang/kernel/drivers/suanzi/data/suanzi_data_20260122_071914.npz \
  --output /home/wangyuexiang/kernel/drivers/suanzi/build
```

Outputs:

- /home/wangyuexiang/kernel/drivers/suanzi/build/qos_classifier_simple.npz
- /home/wangyuexiang/kernel/drivers/suanzi/build/qos_classifier_simple.json

## Step 2: Quantize

Command:

```bash
python3 /home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts/suanzi_quantize.py \
  --model /home/wangyuexiang/kernel/drivers/suanzi/build/qos_classifier_simple.npz \
  --output /home/wangyuexiang/kernel/drivers/suanzi/build
```

Outputs:

- /home/wangyuexiang/kernel/drivers/suanzi/build/qos_classifier_q8_8.npz
- /home/wangyuexiang/kernel/drivers/suanzi/build/qos_classifier_q8_8.bin
- /home/wangyuexiang/kernel/drivers/suanzi/build/qos_classifier_q8_8.json

## Step 3: Deploy model to kernel (netlink)

Command (update mode):

```bash
sudo python3 /home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts/suanzi_deploy.py \
  -m /home/wangyuexiang/kernel/drivers/suanzi/build/qos_classifier_q8_8.npz \
  --model-id 1 \
  --model-name qos_classifier \
  --update
```

Observed result:

- Staged update and committed weights for model 1, version 2.

## Step 4: Load weights into BPF map

Command:

```bash
sudo python3 /home/wangyuexiang/kernel/drivers/suanzi/userspace/scripts/suanzi_load_weights.py \
  --model /home/wangyuexiang/kernel/drivers/suanzi/build/qos_classifier_q8_8.npz \
  --map-name weight_map
```

Observed result:

- weight_map updated with 114 values.

## Step 5: Pin ringbuf map

Commands:

```bash
sudo bpftool map show
sudo rm -f /sys/fs/bpf/suanzi/sample_ringbuf
sudo bpftool map pin id 106 /sys/fs/bpf/suanzi/sample_ringbuf
```

## Step 6: Generate traffic and read ringbuf

Command:

```bash
sudo /home/wangyuexiang/kernel/drivers/suanzi/build/ringbuf_reader \
  --map /sys/fs/bpf/suanzi/sample_ringbuf \
  --count 10 \
  --out /home/wangyuexiang/kernel/drivers/suanzi/build/ringbuf_samples_full.txt &
sleep 1
sudo ping -f -c 5000 127.0.0.1 >/dev/null
wait
```

Output samples:

- /home/wangyuexiang/kernel/drivers/suanzi/build/ringbuf_samples_full.txt

Example rows (showing non-zero inference output):

```
27912079485962,1,1.000,1.000,6.000,0.086,6.238,2.512,0,0
27912941454022,1,1.000,1.000,1.000,0.062,0.477,-0.484,0,0
27921458898847,1,1.000,1.000,6.000,0.168,6.195,2.621,0,0
28071396873407,1,1.000,1.000,6.000,0.094,-9.277,2.879,1,0
```

## Notes

- The BPF program was already built and attached (tc classifier on lo).
- The model update returned version 2; inference outputs are non-zero.

## Optional verification

- Check tc attach: sudo tc filter show dev lo ingress
- Check module logs: dmesg | grep suanzi
- Check map contents: sudo bpftool map dump name weight_map
