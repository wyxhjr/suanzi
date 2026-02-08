# Suanzi 测试说明

本目录包含 Suanzi 项目的测试代码和示例。

## 测试结构

```
test/
├── basic/          # 基础功能测试
├── ops/            # 算子功能测试
├── model/          # 模型管理测试
├── examples/       # 使用示例
└── stress/         # 压力测试
```

## 快速测试

### 测试模块加载

```bash
# 1. 编译模块
make O=out -C /home/wangyuexiang/kernel M=drivers/suanzi modules

# 2. 加载模块
sudo insmod /home/wangyuexiang/kernel/drivers/suanzi/suanzi_nnos.ko

# 3. 检查日志
dmesg | tail -50 | grep suanzi

# 4. 检查模块是否加载
lsmod | grep suanzi

# 5. 卸载模块
sudo rmmod suanzi_nnos
```

### 测试算子

创建一个简单的测试模块来调用 suanzi 算子。

### 测试模型管理

创建一个测试程序来测试模型的注册、查询和删除。

## 预期输出

成功的模块加载应该在内核日志中看到：

```
suanzi: eBPF neural network infrastructure initializing
suanzi: BPF kfuncs registered successfully
suanzi: model management initialized
suanzi: weight management initialized
suanzi: data channel initialized
suanzi: netlink interface registered
suanzi: initialized successfully
```

## 测试清单

- [ ] 模块编译成功
- [ ] 模块加载成功
- [ ] 模块卸载成功
- [ ] BPF kfunc 可用
- [ ] Netlink 接口工作
- [ ] 算子计算正确
- [ ] 模型管理正常
- [ ] 权重管理正常
- [ ] 数据通道正常

## 故障排除

### 模块加载失败

```bash
# 查看详细错误
dmesg | tail -50

# 检查内核版本
uname -r

# 检查模块信息
modinfo suanzi_nnos.ko
```

### 符号错误

```
error: "symbol_name" undefined
```

检查是否所有依赖都已链接到内核。

## 性能测试

创建压力测试来验证在高负载下的稳定性。

测试完成时间：$(date)
