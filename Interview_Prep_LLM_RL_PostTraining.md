# LLM RL Post-Training 面试准备文档

> 基于 ACL 2026 论文 *"Scaling Behaviors of LLM Reinforcement Learning Post-Training: An Empirical Study in Mathematical Reasoning"* 项目整理
> 适用方向: LLM 后训练 / RL 对齐 / Agent 应用 / Scaling Law / 数学推理

---

## 目录

1. [项目总览与核心贡献](#1-项目总览与核心贡献)
2. [核心技术栈速查](#2-核心技术栈速查)
3. [论文核心内容深度解析](#3-论文核心内容深度解析)
4. [GRPO 算法原理与实现细节](#4-grpo-算法原理与实现细节)
5. [Scaling Law 理论与拟合方法](#5-scaling-law-理论与拟合方法)
6. [VeRL 框架架构解析](#6-verl-框架架构解析)
7. [面试高频问题与深度拆解](#7-面试高频问题与深度拆解)
8. [LLM & Agent 应用方向考察点](#8-llm--agent-应用方向考察点)
9. [自我介绍模板（基于本项目）](#9-自我介绍模板基于本项目)
10. [延伸阅读与关联论文](#10-延伸阅读与关联论文)

---

## 1. 项目总览与核心贡献

### 1.1 一句话总结

> 系统性地研究了 LLM 强化学习后训练（RL post-training）中的 Scaling 行为，在 Qwen2.5 全系列（0.5B-72B）上跑了 63 个实验，发现了预测性的 power-law 关系、学习效率饱和趋势、以及数据复用的有效性。

### 1.2 四大核心发现

| # | 发现 | 核心公式/结论 | 面试价值 |
|---|------|-------------|---------|
| 1 | **预测性 Scaling Law** | `log L(N, X) = -k(N) · log X + E(N)` | ⭐⭐⭐ 可以用小模型预测大模型性能 |
| 2 | **学习效率饱和** | `k(N) = K_max / (1 + N_0/N)` | ⭐⭐⭐ 边际收益递减，32B+后显著 |
| 3 | **数据复用有效** | τ ≤ 25 无显著退化 | ⭐⭐ 数据受限场景的实用策略 |
| 4 | **跨架构泛化** | Llama3 上同样成立 (R² > 0.99) | ⭐⭐ 不是 Qwen 特有的 |

### 1.3 实验规模

- **模型**: Qwen2.5 系列 7 个尺寸 (0.5B, 1.5B, 3B, 7B, 14B, 32B, 72B) × Base + Instruct = 14 个模型
- **训练**: 每个配置跑 3 次 = 42 个主实验 + 数据复用/GRPO ablation = 63 个实验
- **数据**: guru-RL-92k 数学子集 54.4k 题，按难度排序（Curriculum Learning）
- **评估**: 8 个 benchmark 跨数学/代码/逻辑/STEM

---

## 2. 核心技术栈速查

### 2.1 RL 算法

```
GRPO (Group Relative Policy Optimization)
├── 无 Critic Model（省内存）
├── 组内相对优势估计: Â_i = (r_i - mean(r)) / std(r)
├── PPO-style clipped objective
├── KL penalty (low_var_kl)
└── Rollout: 8 responses per prompt, temperature=1.0
```

### 2.2 训练框架

```
VeRL (by ByteDance) v0.3.1
├── FSDP 分布式训练
├── vLLM 推理加速 (rollout)
├── Ray 单控制器架构
├── Hydra 配置管理
└── WandB 日志
```

### 2.3 关键超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| Batch Size | 512 | 每步 prompt 数 |
| n_resp_per_prompt | 8 | GRPO 每题采样数 |
| Learning Rate | 1e-6 | 固定学习率 |
| KL Loss Coef | 0.001 | KL 惩罚系数 |
| KL Loss Type | low_var_kl | Schulman 近似 KL |
| Clip Ratio | 0.2 (双侧) | PPO clipping |
| Max Prompt Len | 2048 | 输入长度 |
| Max Response Len | 4096 | 输出长度 |
| Temperature (train) | 1.0 | 训练采样温度 |
| Temperature (eval) | 0.7 | 评估采样温度 |

---

## 3. 论文核心内容深度解析

### 3.1 Scaling Law 公式体系

#### 主公式（log-linear 形式）

```
log L(N, X) = -k(N) · log X + E(N)
```

- `L` = Test Loss = 1 - Pass@1
- `N` = 模型参数量
- `X` = Compute (C) 或 Data (D)
- `k(N)` = 学习效率系数（越大模型学得越快）
- `E(N)` = 截距（模型的初始"天赋"）

#### 学习效率饱和公式

```
k(N) = K_max / (1 + N_0 / N)
```

- `K_max` = 理论最大效率（渐近上界）
- `N_0` = 饱和尺度参数
- 当 N → ∞ 时，k(N) → K_max
- 当 N 较小时，k(N) ≈ K_max · N / N_0（近似线性）

**面试关键点**: 这个公式揭示了"越大越好"是有上限的。32B 之后边际效率收益显著递减。

#### Compute 与 Data 的一致性证明

论文证明了 `C = N · D · φ` 时：
- `k_C(N) = k_D(N)`（斜率一致）
- `E_C(N) = E_D(N) + k(N) · ln(Nφ)`（截距有确定性偏移）

**面试关键点**: 这说明 compute 和 data 两个维度的 scaling law 本质上是等价的，只是换了个坐标系。

### 3.2 两种预测能力

#### Inter-model Extrapolation（跨模型外推）

- 用 0.5B-32B 拟合参数 → 预测 72B 的学习效率
- R² = 0.81-0.88（仅用 1 个补偿参数 E0_72）
- **意义**: 可以用小模型实验预算来预测大模型的 RL 训练效果

#### Intra-model Prediction（模型内预测）

- 用前 25%-40% 的训练步数 → 预测完整训练轨迹
- **意义**: 早期就可以判断训练是否值得继续

### 3.3 数据复用实验

- 将 53.9k 训练数据分成子集，保持总数据量不变，改变复用因子 τ
- τ = 1~25: 性能基本不变
- τ = 100: 出现过拟合
- **结论**: RL 训练中，总优化步数比数据独特性更重要

### 3.4 Loss Decomposition Model（附录中的进阶模型）

```
L(N, D) = L_∞ + G(N) + λ(N) · P(N, D)
```

- `L_∞`: 不可约损失（任务内在噪声）
- `G(N) = (N_0/N)^α`: 模型容量限制的损失
- `λ(N)`: 可学习容量（模型通过 RL 能获得的最大提升）
- `P(N, D) = 1 / (1 + (D/D_0(N))^β)`: 学习进度（S 形曲线）

**面试关键点**: 这个分解比 log-linear 更精细，能解释为什么学习曲线在 log-log 坐标下呈 S 形。

### 3.5 Domain Transfer 结论

- **域内泛化**: 数学 RL 训练在 GSM8K, MATH-500, AMC2023, AIME2024 上都有提升
- **域外泛化**: 代码 (HumanEval)、STEM (SuperGPQA) 提升微弱
- **退化现象**: 逻辑推理 (Zebra Puzzle) 在大模型上反而变差
- **面试关键点**: RL 后训练是高度特化的，不能指望数学 RL 提升所有能力

---

## 4. GRPO 算法原理与实现细节

### 4.1 GRPO vs PPO 核心区别

| 特性 | PPO | GRPO |
|------|-----|------|
| Critic Model | 需要（额外内存） | 不需要 |
| 优势估计 | GAE (需要 value function) | 组内归一化 |
| 信号来源 | Token-level value | Outcome-level reward |
| 内存占用 | 高（Actor + Critic + Ref） | 低（Actor + Ref） |
| 适用场景 | 通用 RL | LLM RL（答案可验证） |

### 4.2 GRPO 数学公式

对每个问题 q，采样 G 个回答 {o_1, ..., o_G}：

```
L_GRPO = (1/G) Σ_i (1/|o_i|) Σ_t {
    min[ρ(θ) · Â_{i,t}, clip(ρ(θ), 1-ε, 1+ε) · Â_{i,t}] - β · D_KL
}
```

其中：
- `ρ(θ) = π_θ(o_{i,t} | q, o_{i,<t}) / π_{θ_old}(o_{i,t} | q, o_{i,<t})` = 重要性采样权重
- `Â_{i,t} = (r_i - mean(r)) / std(r)` = 归一化优势
- `ε` = clip ratio (0.2)
- `β` = KL 惩罚系数 (0.001)

### 4.3 代码实现关键路径

```
verl/trainer/main_ppo.py          # 入口
  └─ RayPPOTrainer.fit()          # 训练循环
      ├─ actor.generate()         # Rollout: vLLM 采样
      ├─ reward_fn(data)          # 计算 reward
      ├─ ref_policy.log_prob()    # 参考模型 log prob
      ├─ apply_kl_penalty()       # KL 惩罚
      ├─ compute_advantage()      # GRPO 优势估计
      └─ actor.update()           # 策略更新
```

### 4.4 GRPO Advantage 计算代码精读

```python
# verl/trainer/ppo/core_algos.py:compute_grpo_outcome_advantage
def compute_grpo_outcome_advantage(token_level_rewards, response_mask, index, ...):
    scores = token_level_rewards.sum(dim=-1)  # 每个 response 的总 reward
    
    id2score = defaultdict(list)
    for i in range(bsz):
        id2score[index[i]].append(scores[i])  # 按 prompt 分组
    
    for idx in id2score:
        id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
        id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
    
    for i in range(bsz):
        scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
    
    scores = scores.unsqueeze(-1) * response_mask  # 广播到 token level
    return scores, scores
```

**面试关键点**:
1. GRPO 的优势是 outcome-level 的（整个 response 共享同一个 advantage）
2. `index` 数组记录每个 response 属于哪个 prompt（用于分组）
3. 只有一个 response 时，mean=0, std=1，advantage 就是原始 score
4. `norm_adv_by_std_in_grpo=False` 时退化为 Dr.GRPO

### 4.5 KL 惩罚实现

```python
# 使用 low_var_kl (Schulman 2020 近似)
def kl_penalty(logprob, ref_logprob, kl_penalty):
    if kl_penalty in ("low_var_kl", "k3"):
        kl = ref_logprob - logprob
        ratio = torch.exp(kl)
        kld = (ratio - kl - 1)  # 二阶 Taylor 展开
        return torch.clamp(kld, min=-10, max=10)
```

**面试关键点**: 为什么用 low_var_kl 而不是直接 `logprob - ref_logprob`？
- 直接差值是 KL 的一阶近似，方差大
- `exp(kl) - kl - 1` 是 KL 散度的二阶近似，更稳定
- clamp 到 [-10, 10] 防止梯度爆炸

### 4.6 其他 Advantage Estimator 对比

VeRL 框架支持多种 estimator，面试时可提及：

| Estimator | 特点 | 代码位置 |
|-----------|------|---------|
| GAE | 经典 PPO，需要 Critic | `compute_gae_advantage_return` |
| GRPO | 无 Critic，组内归一化 | `compute_grpo_outcome_advantage` |
| GRPO Pass@k | 只奖励最好的回答 | `compute_grpo_passk_outcome_advantage` |
| REINFORCE++ | 带 baseline 的 REINFORCE | `compute_reinforce_plus_plus_baseline_outcome_advantage` |
| RLOO | Leave-one-out baseline | `compute_rloo_outcome_advantage` |
| OPO | 长度加权 baseline | `compute_opo_outcome_advantage` |
| ReMax | 用 greedy 解作为 baseline | `compute_remax_outcome_advantage` |

---

## 5. Scaling Law 理论与拟合方法

### 5.1 为什么 RL 后训练的 Scaling Law 与预训练不同？

| 维度 | 预训练 | RL 后训练 |
|------|--------|----------|
| 数据 | 海量无标注文本 | 相对少量的题目+答案 |
| 目标 | 最小化 cross-entropy | 最大化 reward（Pass Rate） |
| Loss 曲线 | 平滑下降 | 可能有先升后降、S 形 |
| 知识获取 | 从零学语言 | 在已有知识上"激发"推理 |
| 评估指标 | Perplexity | Pass@1 / Test Loss |

### 5.2 拟合方法（CMA-ES）

项目使用 CMA-ES（Covariance Matrix Adaptation Evolution Strategy）进行曲线拟合，而非传统的 least squares：

```python
# analysis/src/fit/fit.py
fitted_params, best_loss, r2 = cma_curve_fit(
    FitterClass.model,
    x_data, y_data,
    p0=p0, bounds=bounds,
    n_trials=5,       # 多次随机初始化
    max_iters=1600,
    weights=inv_weights  # 加权拟合
)
```

**面试关键点**: 为什么用 CMA-ES 而不是 scipy.optimize.curve_fit？
- CMA-ES 是无梯度优化，对非凸问题更鲁棒
- 不需要计算 Jacobian
- 可以处理复杂的参数边界
- 多次随机初始化 (n_trials=5) 提高稳定性

### 5.3 拟合模型对比

| 模型名 | 公式 | 参数量 | 适用场景 |
|--------|------|--------|---------|
| loglinear | `log L = -k·log X + E` | 2-3/模型 | 简单基准 |
| loglinear_kn | `log L = -k(N)·log X + E(N)` | 2 + N个E0 | 跨模型预测 |
| invexp | `L = (S/X)^k(N)` | 少量 | 不变交叉点 |
| powlawmul | `L = ((C0·N^r)/C)^(k_max·N/(N+N0))` | 4 | 精细拟合 |
| postopenai | `L = [(N0/N)^β + B0(N)/(C+C0(N))]^α` | 17 | 最高精度 R²>0.995 |

### 5.4 FLOPs 计算

```
FLOPs_per_step = 6 × N × T_step
```

- `N` = 非 embedding 参数量
- `T_step` = 该步处理的 token 数
- `6` = forward (2NT) + backward (4NT)
- 累积 FLOPs = Σ FLOPs_per_step

**代码实现**: `verl/utils/flops_counter.py` 根据模型配置精确计算，区分 dense/MoE 架构。

### 5.5 评估指标定义

```
Test Loss L = 1 - (R / R_max) = 1 - Pass@1
```

- `R` = 正确解答数
- `R_max` = 总题数
- 与预训练的 cross-entropy loss 类比，都是"越小越好"
- 这个定义使得 RL 的 reward 最大化等价于 test loss 最小化

---

## 6. VeRL 框架架构解析

### 6.1 整体架构

```
VeRL (Hybrid Flow)
├── Single Controller (Ray)
│   ├── RayPPOTrainer          # 训练主循环
│   ├── ResourcePoolManager    # GPU 资源管理
│   └── Role → Worker 映射
├── Workers
│   ├── ActorRolloutRefWorker  # 策略 + 生成 + 参考
│   ├── CriticWorker           # Value function (GRPO 不用)
│   ├── RewardModelWorker      # 奖励模型 (可选)
│   └── FSDP / Megatron 后端
├── Rollout
│   ├── vLLM 推理引擎
│   ├── 采样参数 (temperature, n)
│   └── Async mode 支持
└── Utils
    ├── Reward Score (rule-based)
    ├── Dataset (parquet format)
    ├── FLOPs Counter
    └── Checkpoint Manager
```

### 6.2 训练循环核心流程

```python
# verl/trainer/ppo/ray_trainer.py - RayPPOTrainer.fit()
for epoch in range(total_epochs):
    for batch in train_dataloader:
        # 1. Rollout: 用当前策略生成 responses
        gen_batch = actor_rollout_ref.generate(batch)
        
        # 2. 计算 reward (rule-based for math)
        reward_tensor = reward_fn(gen_batch)
        
        # 3. 计算 reference log prob
        ref_log_prob = ref_policy.compute_log_prob(gen_batch)
        
        # 4. KL 惩罚
        token_level_rewards = scores - beta * kl_divergence
        
        # 5. 计算 GRPO advantage
        advantages = compute_grpo_advantage(rewards, uid_index)
        
        # 6. PPO 更新
        actor.update(old_log_prob, log_prob, advantages)
        
        # 7. 验证 & checkpoint
        if step % test_freq == 0:
            validate_on_benchmarks()
```

### 6.3 Reward 计算流程

```
Reward Manager
├── NaiveRewardManager     # 逐条计算
├── BatchRewardManager     # 批量计算
├── DAPORewardManager      # DAPO 风格
└── PrimeRewardManager     # PRIME 风格

Math Reward: binary (0 or 1)
├── 提取 \boxed{} 中的答案
├── 字符串归一化 (strip_string)
├── 等价性检查 (is_equiv)
└── 返回 1.0 (正确) 或 0.0 (错误)
```

### 6.4 分布式策略

- **FSDP**: Fully Sharded Data Parallel，参数/梯度/优化器状态分片
- **vLLM Rollout**: 推理时用 vLLM 加速，支持 tensor parallel
- **动态 batch**: `use_dynamic_bsz=True`，根据 token 数动态调整
- **梯度检查点**: `enable_gradient_checkpointing=True`，省内存
- **参数卸载**: `offload=True` 可选，将优化器状态卸载到 CPU

---

## 7. 面试高频问题与深度拆解

### Q1: 为什么选择 GRPO 而不是 PPO？

**标准答案**:
1. **省内存**: GRPO 不需要 Critic Model，对于 72B 模型来说内存节省巨大
2. **适合数学推理**: 数学题有明确的对错判断（binary reward），不需要 learned value function
3. **稳定性**: 组内归一化天然提供了 baseline，降低了方差
4. **DeepSeek 验证**: DeepSeek-R1 已经证明 GRPO 在大规模数学推理上有效

**深挖点**:
- GRPO 的局限是什么？→ Outcome-level reward 无法区分"部分正确"的 reasoning
- 什么时候必须用 Critic？→ 需要 process supervision 时（如 PRIME, Math-Shepherd）
- GRPO vs Dr.GRPO？→ Dr.GRPO 不除以 std，advantage 更大但方差也更大

### Q2: 解释 Scaling Law 公式的含义

**标准答案**:
```
log L(N, X) = -k(N) · log X + E(N)
```
- 在 log-log 坐标下，test loss 与资源 (compute/data) 是线性关系
- `k(N)` 是斜率，代表学习效率——越大模型学得越快
- `E(N)` 是截距，代表模型的"起点"
- `k(N)` 服从饱和曲线 `K_max / (1 + N_0/N)`，不是无限增长的

**深挖点**:
- 为什么是 log-log 线性而不是其他形式？→ 类比 pre-training scaling law (Kaplan 2020)
- `k(N)` 饱和的物理解释？→ 模型越大，已经从 pre-training 获得的知识越多，RL 能"激发"的增量越有限
- 与 Chinchilla (Hoffmann 2022) 的关系？→ Chinchilla 说预训练中 N 和 D 要等比增长；本文发现 RL 后训练中大模型更高效但有饱和

### Q3: 数据复用为什么有效？

**标准答案**:
1. RL 训练的核心是"探索-利用"，而不是"记忆"
2. 每次采样 (temperature=1.0) 会产生不同的 response，即使同一道题
3. 总优化步数（梯度更新次数）比数据独特性更重要
4. 但过度复用 (τ=100) 会导致过拟合——模型开始"背答案"而不是"学推理"

**深挖点**:
- 与 NLP 中的 epoch 数对比？→ 预训练中重复数据通常有害 (Muennighoff 2023)
- 为什么 RL 中重复数据没那么有害？→ 因为每次 rollout 是随机采样的，相当于"数据增强"
- 实际应用中怎么用？→ 当高质量数学题不够时，可以放心复用 20+ 次

### Q4: Curriculum Learning 在这里怎么用的？

**标准答案**:
- 按 Qwen2.5-7B 的 pass rate 排序，简单的题先训练
- 分类标准: pass rate ≥ 0.3 为 easy，< 0.3 为 hard
- 训练时保持这个顺序不变（不 shuffle）

**深挖点**:
- 为什么用 Qwen2.5-7B 的 pass rate 而不是其他模型？→ 7B 是"中等"尺寸，排序更公平
- Curriculum 对 Scaling Law 有影响吗？→ 有，但论文控制了这个变量（所有实验都用同样的排序）
- 与 anti-curriculum 对比？→ 没有做这个 ablation，但通常 curriculum 对小模型帮助更大

### Q5: 为什么 RL 后训练不能泛化到域外任务？

**标准答案**:
1. RL 优化的是"特定 reward function 下的策略"，不是"通用推理能力"
2. 数学 reward (binary correct/incorrect) 只奖励正确的数学答案，不奖励好的代码或逻辑
3. 这与 pre-training 的泛化不同——pre-training 学的是语言和知识，是通用的
4. 数学推理可能涉及特定的 "思维模式"（如符号推导），与代码/逻辑推理有差异

**深挖点**:
- 有什么办法提升泛化？→ 多 domain 混合训练 (Cheng 2025 Revisiting)；tool use (Agent RL)
- 为什么逻辑推理反而退化？→ 可能是 "catastrophic forgetting" 或 reward hacking
- 对 Agent 场景的启示？→ 需要 multi-domain reward 设计

### Q6: 解释 VeRL 框架的 Actor-Rollout 分离

**标准答案**:
- Actor: 负责策略梯度计算和参数更新（FSDP 分布式）
- Rollout: 负责生成 responses（vLLM 推理引擎）
- 分离的好处: 可以用不同的并行策略（FSDP for training, TP for inference）
- `ActorRolloutRefWorker` 是一个 worker 里同时包含 Actor、Rollout 和 RefPolicy

**深挖点**:
- 为什么不把 Actor 和 Rollout 放在不同 GPU 上？→ 可以省内存（共享参数），但 VeRL 也支持 colocated mode
- vLLM 推理的优势？→ PagedAttention, continuous batching, prefix caching
- `async mode` 是什么？→ rollout 和 training 可以重叠执行

### Q7: 你的数据处理流程是什么？

**标准答案**:
1. 从 guru-RL-92k 取数学子集 (54.4k 题)
2. 用 Qwen2.5-7B-Instruct 跑 pass rate，作为难度指标
3. 按 pass rate 降序排列（简单→难）
4. 分层抽样 500 题作为 test set
5. 添加 CoT prompt 前缀: "You are a knowledgeable math assistant..."
6. 格式转换为 VeRL 的 parquet 格式

**深挖点**:
- 为什么要加 CoT prompt？→ 稳定 RL 训练，引导模型使用 step-by-step 推理
- `\boxed{}` 格式的重要性？→ Reward 函数依赖它来提取答案
- parquet 格式的优势？→ 列式存储，高效读取，支持复杂嵌套结构

### Q8: CMA-ES 拟合 vs 最小二乘法

**标准答案**:
- CMA-ES 是进化策略，不需要梯度信息
- 对非凸优化问题更鲁棒（scaling law 拟合通常是非凸的）
- 通过多次随机初始化 (n_trials=5) 避免局部最优
- 支持复杂的参数边界
- 缺点: 比 least squares 慢

**深挖点**:
- R² > 0.99 的含义？→ 模型解释了 99% 以上的方差
- 拟合失败怎么办？→ 重新运行（CMA-ES 有随机性），或调整初始值和边界
- 加权拟合的作用？→ `gen_grouped_inv_weights` 确保每个模型尺寸的贡献均衡

---

## 8. LLM & Agent 应用方向考察点

### 8.1 RL 后训练核心知识

#### 基础概念

- **On-policy vs Off-policy**: GRPO 是 on-policy（用当前策略采样，但 importance sampling 可以用旧数据）
- **Exploration vs Exploitation**: temperature=1.0 鼓励探索，clip ratio 限制 exploitation
- **Credit Assignment**: GRPO 只有 outcome reward，无法做 fine-grained credit assignment
- **Reward Hacking**: 模型可能学会"猜答案"而不是"真正推理"

#### 进阶问题

1. **Process Reward vs Outcome Reward**
   - 本文用的是 outcome reward (binary)
   - Process reward (如 Math-Shepherd) 给每步推理打分
   - Process reward 更贵但能提供更好的信号
   - PRIME (process reinforcement through implicit rewards) 是另一种方案

2. **Reward Model vs Rule-based Reward**
   - 本文用 rule-based (答案匹配)
   - Reward model 可以处理开放式问题
   - 但 reward model 本身可能有 bias

3. **KL 惩罚的作用**
   - 防止策略偏离 reference policy 太远
   - 避免 reward hacking
   - `low_var_kl` 是 Schulman 2020 提出的低方差近似
   - 系数 0.001 很小——说明实验中 KL 约束不强

### 8.2 Scaling Law 相关

#### 预训练 Scaling Law (Kaplan 2020, Chinchilla)

```
L(N, D) = (N_c/N)^α_N + (D_c/D)^α_D + L_∞
```

- Kaplan: N 和 D 应该同步增长，但 N 更重要
- Chinchilla: N 和 D 应该等比增长 (N ∝ D)
- 本文: RL 后训练中，k(N) 有饱和趋势，意味着超大模型的边际收益递减

#### 关键区别

| 维度 | 预训练 | RL 后训练 |
|------|--------|----------|
| Loss 组成 | 交叉熵 | 1 - Pass Rate |
| 数据量 | 万亿 token | 万级题目 |
| 模型行为 | 从零学习 | 激发已有能力 |
| Scaling 趋势 | 持续改善 | 效率饱和 |
| Data 重复 | 有害 | 可接受 (τ≤25) |

### 8.3 Agent 方向相关

#### 本项目中的 Agent 元素

1. **Tool Use**: 代码中包含 `SearchTool`, `SandboxFusionTool`, `GSM8KTool`
   - `SearchTool`: 基于 Ray 的分布式搜索工具，支持速率限制
   - `SandboxFusionTool`: 代码执行沙箱
   - `BaseTool` 接口: create → execute → calc_reward → release

2. **Multi-turn**: 代码中支持 `multi_turn` 参数
   - `loss_mask` 区分不同 turn 的 token
   - 支持工具调用的多轮对话

3. **Agentic RL Scaling Law (论文 Discussion 提到)**:
   - Tool use 可以 offload 确定性计算，让 RL 专注于高层决策
   - Agent 机制可能显著改善 scaling behavior
   - 多智能体协作 (RESO, CoMAS) 可以超越单模型

#### Agent 面试考察点

1. **ReAct 范式**: Reason + Act 的循环
   - 与 GRPO 的结合方式: 每次 tool call 是一个 action，最终 answer 的正确性作为 reward
   - 长 horizon 问题: 多轮 tool call 的 credit assignment 更困难

2. **Tool-augmented Reasoning**:
   - 代码执行: 模型生成代码 → sandbox 执行 → 结果反馈
   - 搜索增强: 模型生成 query → 检索 → 结果整合
   - 计算器: 模型识别需要精确计算的部分 → 调用 calculator

3. **Agent RL 的 Scaling 特性**:
   - 论文预测: Agent 机制会向上移动 performance frontier
   - 但引入了新的 scaling 维度: tool call 频率、memory 大小、多轮深度

### 8.4 常见考察方向

#### 方向 1: "给你一个新任务，怎么设计 RL 训练？"

考察点:
- Reward 设计: rule-based vs model-based
- 数据准备: 如何构建训练集和评估集
- 算法选择: PPO vs GRPO vs REINFORCE++
- 超参数: batch size, learning rate, KL coefficient
- Scaling: 如何用小模型实验预测大模型效果

#### 方向 2: "训练 loss 不下降怎么办？"

考察点:
- 检查 reward function 是否正确
- 检查数据质量（是否有 label 错误）
- 调整 KL coefficient（太大→学不动，太小→reward hacking）
- 检查 rollout temperature（太低→探索不足）
- 检查 learning rate（太大→不稳定，太小→学不动）
- Curriculum learning: 先简单后难

#### 方向 3: "如何评估 RL 训练的效果？"

考察点:
- In-domain: 训练集上的 pass rate 变化
- Out-of-domain: 其他 benchmark 的表现
- 域外退化: 是否有 catastrophic forgetting
- Response length: 是否出现异常增长/缩短
- Reasoning quality: 抽样检查模型的推理过程

---

## 9. 自我介绍模板（基于本项目）

### 版本 1: 简短版（1分钟）

> 我是 [名字]，[学校] 在读硕士。我最近的工作是研究 LLM 强化学习后训练的 Scaling 行为。我们在 Qwen2.5 全系列（0.5B 到 72B）上跑了 63 个 GRPO 实验，发现 RL 后训练遵循预测性的 power-law，且学习效率存在饱和趋势。这项工作已被 ACL 2026 主会接收。我对 RL 对齐、LLM 推理和 Agent 应用都很感兴趣。

### 版本 2: 详细版（3分钟）

> 我是 [名字]，[学校] 在读硕士，研究方向是 LLM 的强化学习后训练。
>
> 我最近参与的工作是系统性地研究 RL 后训练的 Scaling 行为，发表在 ACL 2026。我们用 GRPO 算法在 Qwen2.5 全系列上做了 63 个实验，主要发现三点：
>
> 第一，RL 后训练的 test loss 和 compute/data 之间存在 log-linear 的 power-law 关系，可以用 `log L = -k(N)·log X + E(N)` 描述。这意味着我们可以用小模型的实验来预测大模型的训练效果。
>
> 第二，学习效率 `k(N)` 遵循饱和曲线 `K_max / (1 + N_0/N)`，32B 之后边际效率收益显著递减。这揭示了模型规模和训练步数之间的 trade-off。
>
> 第三，在数据受限场景下，数据复用是有效的策略。复用 25 次以内性能基本不变。
>
> 在技术实现上，我熟悉 GRPO/PPO 的训练流程、VeRL 框架的分布式架构、以及 scaling law 的拟合方法（CMA-ES）。我也了解 tool-augmented RL 的设计，比如项目中的 SearchTool 和 SandboxFusionTool。

---

## 10. 延伸阅读与关联论文

### 必读论文

| 论文 | 关联点 | 优先级 |
|------|--------|--------|
| Kaplan et al. 2020 - Scaling Laws for Neural LMs | 预训练 scaling law 基础 | ⭐⭐⭐ |
| Hoffmann et al. 2022 (Chinchilla) | Compute-optimal training | ⭐⭐⭐ |
| Shao et al. 2024 (DeepSeekMath) | GRPO 算法原始论文 | ⭐⭐⭐ |
| Guo et al. 2025 (DeepSeek-R1) | 大规模 RL 后训练实践 | ⭐⭐⭐ |
| Schulman et al. 2017 (PPO) | PPO 算法基础 | ⭐⭐ |
| Sheng et al. 2024 (VeRL/HybridFlow) | 训练框架 | ⭐⭐ |

### 推荐阅读

| 论文 | 主题 | 关联 |
|------|------|------|
| Muennighoff et al. 2023 | 数据重复对预训练的影响 | 数据复用对比 |
| Hilton et al. 2023 | CNN RL 的 Scaling Law | 理论基础 |
| Snell et al. 2024 | Test-time Compute Scaling | 推理时 scaling |
| Kimi 2025 (k1.5) | 长 CoT RL 训练 | 实践参考 |
| Mai et al. 2025 | Agent RL Scaling Law | Agent 方向 |
| Zeng et 2025 (SimpleRL Zoo) | RL 训练不稳定性分析 | 训练调参 |
| Yue et al. 2025 | "Does RL Incentivize Reasoning?" | 深层思考 |

### 工具与框架

| 资源 | 链接/说明 |
|------|----------|
| VeRL | github.com/volcengine/verl |
| GURU-MATH-CL | HuggingFace: Artemis0430/GURU-MATH-CL |
| math_verify | 答案验证库 |
| vLLM | 高效推理引擎 |
| Ray | 分布式计算框架 |
| Hydra | 配置管理 |

---

## 附录: 代码阅读指南

### 推荐阅读顺序

1. `README.md` → 了解项目结构和使用方法
2. `scripts/train/run_grpo_qwen2.5_7b_math_full_cl.sh` → 理解训练配置
3. `verl/trainer/main_ppo.py` → 训练入口
4. `verl/trainer/ppo/core_algos.py` → GRPO/PPO 核心算法
5. `verl/trainer/ppo/reward.py` → Reward 计算
6. `verl/utils/reward_score/math.py` → 数学答案验证
7. `src/data/prepare_math_by_difficulty_full.py` → 数据处理
8. `analysis/src/fit/models/loglinear_kn.py` → Scaling law 拟合
9. `overleaf-paper/latex/sections/scaling_law.tex` → 核心实验结果
10. `overleaf-paper/latex/sections/appendix/LossDecompositionModel.tex` → 进阶理论

### 关键代码路径速查

```
训练流程:
  verl/trainer/main_ppo.py → run_ppo()
  verl/trainer/ppo/ray_trainer.py → RayPPOTrainer.fit()

算法核心:
  verl/trainer/ppo/core_algos.py
    ├── compute_grpo_outcome_advantage()   # GRPO 优势
    ├── compute_policy_loss()              # PPO clipped loss
    ├── kl_penalty()                       # KL 散度计算
    └── compute_gae_advantage_return()     # GAE (for PPO)

Reward 系统:
  verl/trainer/ppo/reward.py → load_reward_manager()
  verl/utils/reward_score/math.py → compute_score()
  verl/workers/reward_manager/naive.py → NaiveRewardManager

Scaling Law:
  analysis/src/fit/models/loglinear_kn.py  # 主要拟合模型
  analysis/src/fit/fit.py                  # 拟合流程
  analysis/src/scaling_analysis.py         # 分析入口

数据处理:
  src/data/prepare_math_by_difficulty_full.py  # 数据准备
```
