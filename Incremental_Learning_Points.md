# 复现规划中的增量学习点

> 本文件记录在制定 8×3090 复现计划过程中，对比前两轮文档新发现/新理解的技术细节

---

## 1. 原始项目的 GPU 使用模式解析

### 1.1 每个模型尺寸的 GPU 需求差异巨大

通过逐个阅读 `scripts/train/` 下的训练脚本，发现原项目并非统一配置：

| 模型 | 卡数 | gen_tp | sp_size | batch_size | 序列乘数 | 关键差异 |
|------|------|--------|---------|------------|---------|---------|
| 0.5B | 4 | 1 | 1 | 512 | 12/14 | 最宽松 |
| 1.5B | 4 | 1 | 1 | 512 | 12/14 | 同上 |
| 3B | 4 | 1 | 1 | 512 | 8/10 | 乘数降了 |
| 7B | 4 | 1 | 1 | 512 | 6/6 | 乘数再降 |
| 14B | 8 | 1 | 1 | 512 | 8/10 | 卡数翻倍 |
| 32B | 8 | 8 | 8 | 32 | 1/1 | gen_tp=8 |
| 72B | 32(4节点) | 8 | - | 256 | - | 4节点 |

**新理解：** `actor_seq_multiplier` 和 `rollout_seq_multiplier` 是 vLLM 推理时每 GPU 的最大 token 数的乘数。公式是：
```
actor_ppo_max_token_len = (max_prompt_length + max_response_length) × actor_seq_multiplier
```
这个值决定了 vLLM 一次能处理多少 token。小模型可以设大（因为每个 token 占用的 KV cache 小），大模型必须设小。

### 1.2 32B 和 72B 的关键区别

32B 脚本（`run_grpo_qwen2.5_32B_math_full_cl.sh`）虽然文件名写 32B，但实际 `MODEL_NAME=Qwen2.5-72B-Instruct`，说明 32B 和 72B 共用了一个脚本模板。

**关键发现：**
- 32B: `gen_tp=8, sp_size=8`，用 8 张卡做 tensor parallel，每卡放 1/8 模型
- 72B: `gen_tp=8, gen_pp=4`，用 tensor parallel + pipeline parallel，32 卡
- 72B 用的是 `sglang` 而不是 `vllm` 作为推理引擎
- 72B 的 `max_num_seqs=1`，一次只处理 1 个 sequence（极省内存）

**新理解：** VeRL 框架支持多种推理引擎（vLLM, SGLang），大模型用 SGLang 可能更稳定。`max_num_seqs` 控制同时处理的 sequence 数，设为 1 可以大幅减少 KV cache 内存，但会降低吞吐。

### 1.3 vLLM gpu_memory_utilization 的含义

```python
# 0.5B-7B: gpu_memory_utilization=0.60-0.65
# 32B: gpu_memory_utilization=0.80
# 72B: gpu_memory_utilization=0.70
```

**新理解：** 这个参数控制 vLLM 预分配的 GPU 显存比例。设 0.65 意味着 vLLM 用 65% 的 GPU 显存做 KV cache，剩下 35% 留给 FSDP 的权重/梯度/优化器。

在 3090 上：
- 24GB × 0.3 = 7.2GB 给 vLLM（0.5B-3B 足够）
- 24GB × 0.5 = 12GB 给 vLLM（7B 需要更多）
- 必须留足空间给 FSDP 的 all-gather 操作

---

## 2. FSDP 的内存机制深入理解

### 2.1 FSDP 分片 vs 全量加载

FSDP (Fully Sharded Data Parallel) 的工作方式：
1. **存储时**：每个 GPU 只存 1/N 的参数（分片）
2. **计算时**：通过 all-gather 临时收集完整参数，计算完立即释放
3. **梯度**：同样分片存储

**关键公式：**
```
单卡内存 = 权重/N + 优化器状态/N + 梯度/N + all-gather临时缓冲
         = (2 + 4 + 2) × 参数量 / N + max_layer_size × 2
```

对于 7B 模型，8 卡 FSDP：
```
每卡 = (2+4+2) × 7e9 / 8 / 1e9 = 7 GB（理论值）
实际 ≈ 10-12 GB（含临时缓冲和碎片）
```

### 2.2 optimizer_offload 的作用

```python
actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
```

**新理解：** 开启后，优化器状态（Adam 的 m 和 v，每个参数 8 字节）会被卸载到 CPU 内存。这意味着：
- 节省约 40-50% 的 GPU 显存
- 但每次参数更新需要 CPU→GPU 传输，增加延迟
- 对于 14B 模型在 3090 上是必要的

### 2.3 param_offload vs optimizer_offload

```python
param_offload=False   # 不卸载模型参数（默认）
optimizer_offload=False  # 不卸载优化器状态（默认）
```

**新理解：**
- `param_offload=True`：将模型参数也卸载到 CPU，只在计算时加载。极端省内存但极慢
- `optimizer_offload=True`：只卸载 Adam 的 m/v 状态。省内存且速度影响相对小
- 通常只开 optimizer_offload 就够了，param_offload 是最后手段

---

## 3. Batch Size 的多层含义

### 3.1 三个 batch size 的关系

```bash
train_prompt_bsz=512        # 每个训练 step 采样的 prompt 数
train_prompt_mini_bsz=128   # PPO 更新时的 mini-batch 数
n_resp_per_prompt=8         # 每个 prompt 生成的 response 数
```

**新理解：**
- 实际每个 step 处理的 response 数 = `train_prompt_bsz × n_resp_per_prompt = 512 × 8 = 4096`
- PPO 更新时每个 mini-batch 处理的 prompt 数 = `train_prompt_mini_bsz = 128`
- PPO 更新次数 = `train_prompt_bsz / train_prompt_mini_bsz = 512 / 128 = 4`
- 每个 PPO mini-batch 处理的 response 数 = `128 × 8 = 1024`

**在 3090 上需要减小的原因：**
- `train_prompt_bsz` 大 → 每步生成的 response 多 → vLLM 需要更多 KV cache
- `train_prompt_mini_bsz` 大 → 每次 PPO 更新的 batch 大 → 需要更多显存存梯度

### 3.2 Dynamic Batch Size

```python
use_dynamic_bsz=True
actor_ppo_max_token_len = max_seq_length × actor_seq_multiplier = 6144 × 8 = 49152
```

**新理解：** 开启 dynamic batch size 后，PPO 更新不再按 prompt 数分 batch，而是按 token 总数。每个 mini-batch 的 token 总数不超过 `actor_ppo_max_token_len`。

好处：
- 短 response 可以更多地塞进一个 batch
- 避免 padding 浪费
- 更均匀地利用 GPU

---

## 4. vLLM 在 RL 训练中的角色

### 4.1 vLLM 不只是推理引擎

在 VeRL 中，vLLM 承担三个任务：
1. **Rollout**：生成 responses（主要用途）
2. **Log Prob 计算**：计算 `old_log_prob`（用于 importance sampling）
3. **Ref Log Prob 计算**：计算 reference policy 的 log prob（用于 KL 惩罚）

**新理解：** vLLM 在训练过程中需要反复切换模式：
- 生成模式：用当前策略采样
- 评估模式：计算给定 sequence 的 log prob
- 这种切换有开销，是 VeRL 的一个性能瓶颈

### 4.2 gen_tp (Tensor Parallel) 的意义

```python
# 小模型: gen_tp=1（单卡推理）
# 32B: gen_tp=8（8卡推理，每卡放1/8模型）
```

**新理解：** `gen_tp` 控制 vLLM 的 tensor parallel 大小。设为 1 意味着整个模型在一张卡上推理；设为 8 意味着 8 张卡各放 1/8 模型，通过通信协作推理。

对于 3090：
- 0.5B-7B：`gen_tp=1` 即可
- 14B：如果单卡放不下，需要 `gen_tp=2` 或更高

---

## 5. Scaling Law 拟合的工程细节

### 5.1 CMA-ES 的参数归一化

```python
# analysis/src/common/fit_utils.py:512-518
if normalize_params:
    scales, offsets = upper_bounds - lower_bounds, lower_bounds
    to_norm = lambda p: (p - offsets) / scales
    from_norm = lambda p: p * scales + offsets
```

**新理解：** CMA-ES 对参数尺度敏感。如果一个参数范围是 [1e9, 1e12]，另一个是 [0.1, 2.0]，直接优化会很困难。归一化到 [0,1] 后，所有参数在同一个尺度上，CMA-ES 的协方差矩阵更容易收敛。

### 5.2 加权拟合的策略

```python
# gen_grouped_inv_weights: 每个模型尺寸的权重相等，内部按 1/x 加权
weights = gen_grouped_inv_weights(x_group=x_data[0], x=x_data[1], power=1.0)
```

**新理解：** 这个权重策略确保：
1. 每个模型尺寸（0.5B, 1.5B, ...）对拟合的总贡献相等（避免大模型主导）
2. 在每个模型内部，小 compute 的点权重更高（因为小 compute 的 loss 变化更剧烈，信息量更大）

### 5.3 R² 的计算方式

```python
# analysis/src/common/fit_utils.py:310-341
def calculate_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / ss_tot
```

**新理解：** 这是标准的 R² 定义。R² > 0.99 意味着模型解释了 99% 的方差。但需要注意：
- 这是 log-log 坐标下的 R²，不是原始坐标
- log-log 坐标压缩了差异，所以 R² 天然偏高
- 真正的验证是 out-of-sample 预测

---

## 6. 3090 适配的关键工程决策

### 6.1 PCIe 带宽对 FSDP 的影响

RTX 3090 没有 NVLink，GPU 间通信走 PCIe：
- PCIe 3.0 x16: ~16 GB/s
- PCIe 4.0 x16: ~32 GB/s
- NVLink (H200): ~900 GB/s

**影响：** FSDP 的 all-gather 和 reduce-scatter 操作需要大量 GPU 间通信。在 PCIe 下，这些操作会成为瓶颈。

**应对：**
- 减小 FSDP 通信量（减小 batch size）
- 用 `fsdp_size=-1`（默认，所有卡一个组）可能不是最优
- 可以尝试 `fsdp_size=4`（4卡一组），减少通信范围

### 6.2 Gradient Checkpointing 的 trade-off

```python
enable_gradient_checkpointing=True
```

**新理解：**
- 不开：前向传播保存所有中间激活，反向传播直接用 → 省时间，费显存
- 开了：前向传播只保存部分激活，反向传播时重新计算 → 费时间（约 30% 额外计算），省显存（约 60-70%）

在 3090 上必须开，因为 24GB 显存太小。

### 6.3 max_num_seqs 的重要性

```python
# 原项目: max_num_seqs=64（小模型）或 1（72B）
# 3090 建议: max_num_seqs=16-32
```

**新理解：** `max_num_seqs` 控制 vLLM 同时处理的 sequence 数。设太大 → KV cache 内存不够；设太小 → 推理吞吐低。在 3090 上需要根据实际显存调整。

---

## 7. 训练稳定性相关

### 7.1 为什么 KL 系数只有 0.001

通过阅读代码和论文，理解了 KL 系数的选择逻辑：
- KL 惩罚在本项目中是通过 `kl_loss`（loss 中的一项）实现的，不是 `kl_in_reward`（reward 中扣除）
- `kl_loss_coef=0.001` 意味着 KL 项只占总 loss 的 0.1%
- 数学推理的 reward 是 binary 的（0 或 1），signal 本身就很弱
- 如果 KL 太大 → 会"淹没"RL 的学习信号

### 7.2 Entropy Coefficient 为 0 的原因

```python
actor_rollout_ref.actor.entropy_coeff=0
```

**新理解：** Entropy bonus 通常用于鼓励探索。设为 0 意味着不额外鼓励探索，完全靠 GRPO 的组内归一化来提供探索信号。这是因为：
- temperature=1.0 已经提供了足够的随机性
- Entropy loss 的计算本身有额外开销
- 在数学推理中，"探索"主要靠采样多样性，不需要额外的 entropy bonus

### 7.3 val_before_train=True 的意义

```python
trainer.val_before_train=True
```

**新理解：** 训练前先跑一次 validation，记录初始性能。这对于 scaling law 分析很重要——需要知道"零训练步"时的 loss（即 E(N) 的初始值）。

---

## 8. 数据流完整路径

通过分析代码，梳理了完整的数据流：

```
parquet 文件
  ↓
RLHFDataset.__getitem__()     # verl/utils/dataset/rl_dataset.py
  ↓ (prompt + ground_truth)
DataProto.from_single_dict()  # 打包成 DataProto
  ↓
batch.pop() → gen_batch       # 分离 prompt 和生成所需的字段
  ↓
actor_rollout_wg.generate_sequences(gen_batch)  # vLLM 生成 responses
  ↓ (responses + log_probs)
batch.union(gen_batch_output)  # 合并 prompt 和 responses
  ↓
compute_reward(batch)          # 计算 reward
  ↓ (token_level_rewards)
apply_kl_penalty()             # KL 惩罚（可选）
  ↓ (token_level_rewards - KL)
compute_advantage()            # GRPO 优势估计
  ↓ (advantages)
actor_rollout_wg.update_actor(batch)  # PPO 更新
```

**新理解：** 整个数据流中，`DataProto` 是核心数据结构，它包含：
- `batch`: tensor 数据（input_ids, attention_mask, responses, log_probs, rewards, advantages）
- `non_tensor_batch`: 非 tensor 数据（data_source, reward_model, extra_info）
- `meta_info`: 元信息（eos_token_id, pad_token_id）
