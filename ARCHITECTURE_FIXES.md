# Suanzi 架构问题修复方案

## 问题总结

### 1. bpf_nnos_linear 缓冲区布局问题
**问题**: bpf_nnos_linear 期望 input_output_buf 包含输入和输出（input 在前，output 在后），但 suanzi_layer_execute 传递分离的 input/output 指针。

**影响**: 推理结果丢失，后续层读取到旧数据。

**解决方案**:
- 修改 suanzi_model_inference 使用统一的 scratch buffer
- 在 scratch buffer 中布局：[input][layer1_output][layer2_output]...
- 每层执行前将输入复制到正确位置

### 2. 快照和量化问题
**问题**:
- suanzi_model_snapshot_apply 只输出日志
- suanzi_quantize_layer 只用 min/max 估计，不记录 nnos_qparams
- 训练后权重无法与算子保持一致的 scale/zero-point

**影响**: 无法进行在线学习和模型更新。

**解决方案**:
- 实现完整的快照生成：收集激活值统计
- 实现 per-layer 量化参数记录
- 实现量化参数持久化到 BPF maps

### 3. 模型更新版本控制问题
**问题**:
- 版本号写死为 1
- active/standby 切换只在 refcnt==1 时发生
- 长时间推理会阻塞更新

**影响**: 无法进行热更新。

**解决方案**:
- 实现自动递增版本号
- 使用 RCU grace period 而不是 refcnt 检查
- 实现异步切换机制

### 4. 用户态训练流水线缺失
**问题**:
- 缺少完整的数据收集 → 训练 → 部署流程
- 缺少 DSL 和训练脚本
- 缺少负载挂载点管理

**影响**: 无法完成端到端的在线学习。

**解决方案**:
- 实现 Ring Buffer 数据收集
- 实现 Python 训练脚本
- 实现模型部署工具
- 实现挂载点管理

## 修复优先级

1. **P0 (Critical)**: 缓冲区布局问题 - 影响推理正确性
2. **P1 (High)**: 模型更新机制 - 影响热更新能力
3. **P2 (Medium)**: 量化参数管理 - 影响训练精度
4. **P3 (Low)**: 用户态流水线 - 影响易用性

## 实施计划

### Phase 1: 修复推理正确性 (P0)
- [ ] 修改 suanzi_model_inference 使用统一 scratch buffer
- [ ] 修改 bpf_nnos_linear 支持 in-place 操作
- [ ] 添加缓冲区布局验证

### Phase 2: 实现热更新 (P1)
- [ ] 实现版本号自动递增
- [ ] 实现 RCU-based 模型切换
- [ ] 添加更新状态机

### Phase 3: 完善量化支持 (P2)
- [ ] 实现激活值统计收集
- [ ] 实现 per-layer 量化参数计算
- [ ] 实现量化参数持久化

### Phase 4: 构建训练流水线 (P3)
- [ ] 实现 Ring Buffer 数据收集工具
- [ ] 实现 Python 训练脚本
- [ ] 实现模型部署工具
- [ ] 实现端到端示例

## 参考实现

参考 LiteFlow 的实现：
- `liteflow/datapath/liteflow.c` - 数据收集和推理
- `script/snapshot_generation.sh` - 快照生成
- `script/training.py` - 训练流程
- `script/deployment.sh` - 模型部署
