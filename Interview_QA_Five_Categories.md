# 技术面试五类问题深度应对指南

> 基于 RL Scaling Law 项目的代码、论文、实验全流程，覆盖面试官最关注的五类能力考察

---

## 目录

- [第一类：底层原理深度理解](#第一类底层原理深度理解)
- [第二类：实验与方案验证能力](#第二类实验与方案验证能力)
- [第三类：问题定位能力](#第三类问题定位能力)
- [第四类：工程落地能力](#第四类工程落地能力)
- [第五类：业务与实际场景理解](#第五类业务与实际场景理解)

---

## 第一类：底层原理深度理解

> 面试官考察：不是背概念，而是能否讲清楚**解决什么问题、为什么这么设计、局限在哪、怎么改进**

---

### Q1-1: 为什么用 GRPO 而不是 PPO？请从问题本质讲清楚。

**回答框架：讲问题 → 讲设计 → 讲局限 → 讲改进**

**问题本质：**
PPO 用于 LLM RL 后训练时有一个核心矛盾——需要一个 Critic Model 来估计 value function，但 LLM 的 value function 非常难学。原因有二：
1. 数学推理的 reward 是 outcome-level 的（最终答案对不对），不是 token-level 的，所以 token-level value 信号极其稀疏
2. Critic Model 和 Actor 一样大，72B 模型需要额外 72B 参数的 GPU 内存

**GRPO 怎么解决的：**
直接去掉 Critic，用"同组内多个 response 的相对表现"来代替 value function 的作用。

```python
# core_algos.py:146-165 — 核心设计
for i in range(bsz):
    id2score[index[i]].append(scores[i])  # 同一 prompt 的多个 response 分到一组

for idx in id2score:
    id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))  # 组内均值当 baseline
    id2std[idx] = torch.std(torch.tensor([id2score[idx]]))   # 组内标准差做归一化

scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
```

关键洞察：**同一个问题的多个回答天然形成了一个"mini-batch baseline"**。如果 8 个回答中 3 个对、5 个错，正确的那 3 个 advantage > 0，错的 5 个 advantage < 0，不需要 Critic 来估计"这个回答好不好"。

**局限性：**
1. **Outcome-level 信号太粗**：整个 response 共享同一个 advantage，无法区分"思路对但算错了"和"完全胡说"
2. **方差问题**：当组内所有回答都对或都错时，std ≈ 0，advantage 会爆炸（代码里用 epsilon=1e-6 缓解）
3. **组大小敏感**：n_resp_per_prompt=8 是经验值，太小则 baseline 不准，太大则 compute 开销大
4. **与 PPO 相比缺少 trust region 精细控制**：PPO 的 value function 提供了更精细的 per-token baseline

**改进方向：**
- Process Reward Model (PRIME, Math-Shepherd)：给每步推理打分，提供更细粒度的信号
- Dr.GRPO：不除以 std，避免 std→0 时的数值问题
- GRPO Pass@k：只奖励组内最好的回答，鼓励"至少有一个解对"
- 混合方案：小模型用 Critic 辅助，大模型用 GRPO 省内存

---

### Q1-2: KL 惩罚为什么用 low_var_kl 而不是直接 logprob 相减？

**回答：**

**问题本质：**
KL 惩罚的目的是防止策略偏离 reference policy 太远。最直观的 KL 估计是 `KL ≈ log π(a|s) - log π_ref(a|s)`，但这只是一阶近似，方差大。

**low_var_kl 的设计（代码位置 `core_algos.py:596-600`）：**
```python
if kl_penalty in ("low_var_kl", "k3"):
    kl = ref_logprob - logprob
    ratio = torch.exp(kl)          # π_ref / π
    kld = (ratio - kl - 1)         # KL 散度的二阶 Taylor 展开
    return torch.clamp(kld, min=-10, max=10)
```

数学原理：KL(p||q) 的 Taylor 展开到二阶：
```
KL ≈ (p-q)² / (2q)  ≈  exp(log_p - log_q) - (log_p - log_q) - 1
```
这个近似在 `log_p ≈ log_q` 时非常准确，且梯度方差更小。`clamp(-10, 10)` 防止极端值导致梯度爆炸。

**为什么这个项目 KL 系数只有 0.001（很小）：**
- 数学推理任务的 reward 是 binary 的（0 或 1），signal 本身就弱
- KL 太大会"压住"RL 的学习信号，模型学不动
- 实际上这个实验中 `use_kl_in_reward=False, use_kl_loss=True`，KL 只作为 loss 的一部分，不在 reward 中

**局限与改进：**
- low_var_kl 仍然是近似，当策略偏移大时近似不准
- 可以用 adaptive KL controller（代码中已实现 `AdaptiveKLController`）动态调节系数
- 更先进的方案：DAPO 用 clip 代替 KL，完全避免 reference model

---

### Q1-3: PPO 的 dual-clip 是什么？为什么需要？

**代码位置：`core_algos.py:496-515`**

**问题本质：**
标准 PPO 只 clip 了 ratio 的上界和下界（`1-ε, 1+ε`），但当 advantage < 0 时，ratio 很大的情况（策略大幅改变去"避免坏回答"）没有被约束。

**dual-clip 设计：**
```python
pg_losses1 = -advantages * ratio                              # 无 clip
pg_losses2 = -advantages * clamp(ratio, 1-ε, 1+ε)            # 标准 clip
clip_pg_losses1 = max(pg_losses1, pg_losses2)                 # 取较大者（更保守）

pg_losses3 = -advantages * clip_ratio_c                       # 第二层 clip（c=3.0）
clip_pg_losses2 = min(pg_losses3, clip_pg_losses1)            # 取较小者

pg_losses = where(advantages < 0, clip_pg_losses2, clip_pg_losses1)  # 只对负 advantage 应用
```

核心思想：当 advantage < 0（这个 action 不好）时，额外限制 ratio 不能超过 `clip_ratio_c=3.0`，防止模型"过度纠正"。

**为什么需要：**
- 数学推理中，某些 response 的 reward=0，advantage 为负
- 如果 ratio 太大（模型大幅降低这个 response 的概率），可能导致梯度爆炸
- dual-clip 提供了一个"安全网"

---

### Q1-4: Scaling Law 公式 `log L = -k(N)·log X + E(N)` 的物理含义是什么？为什么不是其他形式？

**回答框架：从现象到公式，从公式到含义**

**现象：**
把 RL 训练过程中每一步的 test loss 和累积 compute 画在 log-log 坐标上，发现是直线。这和预训练 scaling law (Kaplan 2020) 的观察一致。

**为什么是 log-log 线性：**
这不是随意选的函数形式，而是反映了"学习的边际收益递减"——每增加一倍 compute，loss 减少的比例是固定的。这在很多增长/学习过程中都出现（幂律分布）。

**k(N) 的含义——学习效率：**
- k(N) 越大，log-log 斜率越陡，意味着同样的 compute 增量带来更大的 loss 下降
- 大模型的 k(N) 更大 → 大模型学得更快
- 但 k(N) 服从饱和曲线 `K_max / (1 + N_0/N)` → 超大模型边际效率收益递减

**E(N) 的含义——起点：**
- E(N) 是 log-log 图的截距，代表"零 compute 时的 log loss"
- 物理上对应模型从 pre-training 继承的"初始能力"
- 大模型的 E(N) 更小（初始 loss 更低）

**为什么不是其他形式：**
- `L = a·N^α + b·D^β`（Chinchilla 形式）：对 RL 后训练数据拟合不好，因为 RL 的 loss 曲线有更明显的幂律特征
- `L = exp(-k·X)`：指数衰减在 log-log 坐标上不是直线
- 论文附录中尝试了 Loss Decomposition Model（S 形曲线），R² 更高但参数更多

---

### Q1-5: 数据复用为什么在 RL 中有效但在预训练中有害？

**回答：**

**本质区别在于采样随机性：**

预训练中，同一个数据重复多次，模型看到的输入完全相同 → 容易过拟合到具体 token pattern。

RL 中（本项目）：
```python
# ray_trainer.py:1074-1080 — 每次 rollout 都重新采样
gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
# temperature=1.0，所以同一道题每次生成的 response 不同
```

即使 prompt 相同，由于 temperature=1.0 的采样，每次生成的 response 不同，相当于"隐式数据增强"。模型学到的是"对这类问题的推理策略"，而不是"记住这道题的答案"。

**τ=100 过拟合的原因：**
- 复用次数太多 → 某些 prompt 的采样空间被"穷尽"了
- 模型开始 memorize 特定 prompt 的特定 response pattern
- 等价于预训练中的数据重复

**实际应用：**
- 高质量数学题不够时，放心复用 20-25 次
- 但要监控 validation loss，如果开始上升就停
- 更好的策略：增大 rollout 数（n_resp_per_prompt）而不是重复 epoch

---

## 第二类：实验与方案验证能力

> 面试官考察：怎么证明有效？实验细节是什么？能不能讲清楚 ablation 和 baseline？

---

### Q2-1: 你这个 Scaling Law 怎么证明是"预测性的"而不只是"拟合得好"？

**回答：两层验证，层层递进**

**第一层：Intra-model Prediction（模型内预测）**
- 用某模型前 25-40% 的训练步拟合公式 → 预测剩余训练轨迹
- 具体做法：拿 7B 模型前 100 步的数据拟合 `log L = -k·log X + E`，然后用拟合的公式外推到第 200、300、... 步
- 结果：预测轨迹和实际训练曲线高度吻合

**第二层：Inter-model Extrapolation（跨模型外推）**
- 用 0.5B-32B 的 k(N) 和 E(N) 拟合饱和曲线 → 预测 72B 的 k(72B)
- 具体做法：
  1. 对 0.5B, 1.5B, 3B, 7B, 14B, 32B 各自拟合出 k 和 E
  2. 用 `k(N) = K_max / (1 + N_0/N)` 拟合这 6 个 k 值
  3. 外推得到 k(72B) 的预测值
  4. 与 72B 实际训练数据对比
- 结果：R² = 0.81-0.88，仅用 1 个补偿参数 E0_72

**关键细节（面试追问点）：**
- 为什么要补偿 E0_72？因为 72B 的"初始能力"（E 值）不能简单从小模型外推，需要单独标定
- R² = 0.81-0.88 意味着什么？解释了 81-88% 的方差，对于跨 10x 参数量的外推来说相当好
- 为什么不直接用 72B 拟合？因为实际场景中你可能没有 72B 的训练资源，需要用小模型预算预测

---

### Q2-2: 实验中每个配置跑 3 次，为什么？怎么处理随机性？

**回答：**

**为什么要 3 次：**
- RL 训练的随机性很大：采样温度、数据顺序、初始化都有随机性
- 1 次实验的结论可能只是"运气好"
- 3 次可以计算 mean ± std，判断结果是否稳定

**不确定性分析（论文 Table 10）：**
| 模型 | Test Loss | Avg Std | SEM |
|------|-----------|---------|-----|
| 7B Base | 0.7148 | 0.0147 | 0.0085 |
| 7B Instruct | 0.6777 | 0.0142 | 0.0082 |
| 32B Base | 0.4937 | 0.0056 | 0.0032 |

- SEM (Standard Error of Mean) = std / √3
- 32B 的 std 更小 → 大模型训练更稳定
- 所有结论都在 3 次独立实验上验证过

**面试追问：如果某次实验结果和另外两次差异很大怎么办？**
- 检查是否有训练异常（loss spike、reward 全为 0）
- 检查 checkpoint 是否正确恢复
- 检查数据是否有 shuffle 问题（本项目 `shuffle=False`，按 curriculum 顺序）
- 如果确认是随机性导致的，跑第 4 次

---

### Q2-3: 你怎么选择 curriculum learning 的排序标准？为什么不 shuffle？

**回答：**

**排序标准：**
用 Qwen2.5-7B-Instruct 的 pass rate 作为难度指标，按降序排列（简单→难）。阈值 0.3 区分 easy/hard。

**为什么用 7B 的 pass rate 而不是其他模型：**
- 7B 是"中等"尺寸，排序结果对大小模型都有参考价值
- 如果用 0.5B 的 pass rate → 大部分题都是"hard"，区分度不够
- 如果用 72B 的 pass rate → 大部分题都是"easy"，也不好

**为什么不 shuffle：**
- Curriculum learning 的假设：先学简单的再学难的，训练更稳定
- 如果 shuffle，小模型可能一上来就被难题"卡住"
- 这是一个实验设计选择，不是绝对真理

**面试追问：有没有做 curriculum vs shuffle 的 ablation？**
- 论文中没有做这个 ablation
- 但所有实验都用同样的 curriculum，所以 scaling law 结论不受影响
- 如果要验证 curriculum 的效果，需要在同一个模型上跑 curriculum 和 shuffle 的对比

---

### Q2-4: CMA-ES 拟合的具体流程是什么？为什么 R² > 0.99？

**回答：**

**拟合流程（`analysis/src/fit/fit.py` + `analysis/src/common/fit_utils.py`）：**

1. **数据准备**：从 parquet 文件提取每个模型每个训练步的 (N, C, test_loss) 三元组
2. **参数归一化**：将参数映射到 [0,1] 区间，提高 CMA-ES 稳定性
3. **多轮优化**：
   ```python
   for trial in range(n_trials=5):  # 5 轮独立优化
       es = cma.CMAEvolutionStrategy(initial_params, sigma0, {...})
       for iteration in range(max_iters=1600):
           xs = es.ask()           # 生成候选参数
           vals = [objective(x) for x in xs]  # 计算 loss
           es.tell(xs, vals)       # 更新分布
   ```
4. **损失函数**：加权 MSE，`weights = 1/x^power`（对小 compute 的点权重更高）
5. **模型选择**：loglinear_kn 模型（12 个参数：k_max, N0, 10 个 E0 值）

**为什么 R² > 0.99：**
- loglinear 在 log-log 坐标下就是直线，天然适合幂律数据
- 每个模型有独立的 E0 截距 → 12 个参数足够拟合 7 个模型的曲线
- k(N) 的饱和函数形式与数据高度吻合

**面试追问：R² = 0.99 是不是 overfitting？**
- 不是。因为这是 in-sample R²（拟合优度），不是 out-of-sample
- 真正的验证是 Inter-model Extrapolation（用小模型预测大模型）
- 拟合用的参数虽然多（12 个），但每个参数都有明确物理含义，不是无脑增加参数

---

## 第三类：问题定位能力

> 面试官考察：遇到问题怎么排查？优化思路是什么？

---

### Q3-1: 训练过程中 reward 一直是 0，怎么排查？

**回答框架：分层排查，从数据到模型到 reward 函数**

**第一步：检查数据**
```python
# 检查 prompt 是否正确
print(tokenizer.decode(batch.batch["prompts"][0]))
# 检查 ground_truth 是否存在
print(batch.non_tensor_batch["reward_model"][0]["ground_truth"])
```
常见问题：
- prompt 中没有 `\boxed{}` 指令 → 模型不知道要输出什么格式
- ground_truth 为空或格式不对

**第二步：检查模型输出**
```python
# 检查 response 是否正常
response_str = tokenizer.decode(batch.batch["responses"][0])
print(response_str[:500])
```
常见问题：
- response 全是 padding → 生成配置错误（max_response_length=0）
- response 是乱码 → tokenizer 不匹配
- response 很短就结束了 → EOS token 提前出现

**第三步：检查 reward 函数**
```python
# 手动测试 reward 函数
from verl.utils.reward_score.math import compute_score
score = compute_score("The answer is \\boxed{42}", "42")
print(score)  # 应该输出 1.0
```
常见问题：
- `last_boxed_only_string` 返回 None → 模型输出中没有 `\boxed`
- `strip_string` 归一化后答案不匹配 → 例如 `1/2` vs `0.5`
- `is_equiv` 的比较逻辑有 bug → 某些特殊格式答案判断错误

**第四步：检查 reward 计算流程**
```python
# NaiveRewardManager 中逐条计算 reward
# verl/workers/reward_manager/naive.py:71-77
score = self.compute_score(
    data_source=data_source,
    solution_str=response_str,
    ground_truth=ground_truth,
    extra_info=extra_info,
)
```
- 检查 `data_source` 是否正确路由到对应的 reward 函数
- 检查 `extra_info` 中是否有必要信息

**第五步：检查训练配置**
```bash
# 检查 reward_model.enable 是否正确设置
# 检查 reward_fn_key 是否匹配数据中的字段
```

---

### Q3-2: 训练 loss 突然 spike（尖峰），怎么定位原因？

**回答：**

**可能原因与排查顺序：**

**1. 学习率过大**
- 现象：loss 突然飙升然后恢复
- 排查：检查 grad_norm 是否突然变大
- 代码中 `grad_clip=1.0` 已经做了梯度裁剪
- 解决：降低 lr 或增大 grad_clip

**2. Rollout 生成了异常 response**
- 现象：某些 response 极长或极短
- 排查：检查 `max_response_length=4096` 是否被用满
- 代码中 `use_dynamic_bsz=True` 会根据 token 数动态调整 batch
- 解决：检查 `actor_ppo_max_token_len` 设置

**3. Reward 异常**
- 现象：reward 突然全为 0 或全为 1
- 排查：检查 reward distribution（`compute_data_metrics` 会记录）
- 解决：检查数据是否被 shuffle 或 curriculum 排序是否正确

**4. KL 惩罚突然变大**
- 现象：`actor/reward_kl_penalty` 突然飙升
- 排查：检查 `kl_loss_coef=0.001` 是否合适
- 代码中 `kl_penalty` 会被 clamp 到 [-10, 10]
- 解决：降低 KL 系数或用 adaptive KL controller

**5. 内存溢出（OOM）**
- 现象：训练直接 crash
- 排查：检查 `gpu_memory_utilization=0.65` 是否合适
- 代码中 `actor_seq_multiplier=6` 决定了每 GPU 的最大 token 数
- 解决：降低 batch size 或增大 seq_multiplier

**实际经验：**
在本项目中，最常见的是"某些大模型在 curriculum 后期遇到特别难的题，生成极长的 response，导致 OOM"。解决方法是 `filter_overlong_prompts=True` 和合理的 `max_response_length`。

---

### Q3-3: 72B 模型的预测值和实际值偏差较大，怎么分析？

**回答：**

**排查步骤：**

**1. 检查 k(N) 外推质量**
- 对比 k_predict(72B) 和 k_actual(72B)
- 如果偏差大 → 说明 `K_max / (1 + N_0/N)` 的函数形式不适合 72B
- 论文中 k(72B) 的预测和实际很接近，说明饱和函数是合适的

**2. 检查 E0 补偿**
- E0_72 是单独优化的参数，不参与 k(N) 拟合
- 如果 E0_72 偏差大 → 说明 72B 的"初始能力"和小模型的关系不是线性的
- 论文中用 `optimize_e072_compensation.py` 单独优化这个参数

**3. 检查训练数据量**
- 72B 的训练步数是否和小模型一致？
- 如果 72B 训练时间短 → 数据量不足，预测自然不准

**4. 检查评估数据**
- 500 题的 holdout set 是否有代表性？
- 如果某些题特别难/简单 → 可能影响整体指标

**实际结果：**
论文中 72B 的预测 R² = 0.81-0.88，已经很好了。剩余的 12-19% 方差来自：
- 72B 的训练动态和小模型有本质差异（更大的模型探索空间不同）
- curriculum 对不同大小模型的效果不同
- 随机性（3 次实验的 std 约 0.01-0.02）

---

## 第四类：工程落地能力

> 面试官考察：理论可行的方案，实际工程怎么做？系统怎么保持稳定？

---

### Q4-1: VeRL 框架的分布式架构是怎么设计的？为什么这么设计？

**回答：**

**架构核心：Single Controller + Ray Worker Group**

```
Driver Process (CPU)
├── RayPPOTrainer        # 训练循环主逻辑
├── ResourcePoolManager  # GPU 资源管理
└── Advantage 计算       # 轻量计算在 driver 上

GPU Workers (通过 Ray 调度)
├── ActorRolloutRefWorker  # Actor + Rollout + Ref 三合一
├── CriticWorker           # Critic（GRPO 不用）
└── RewardModelWorker      # Reward Model（可选）
```

**为什么这么设计：**

**1. 为什么 Actor/Rollout/Ref 合成一个 Worker？**
- 三者共享同一个模型参数（或同架构不同权重）
- 合成一个 Worker 可以省内存（FSDP 分片共享）
- 但推理时用 vLLM，训练时用 FSDP，需要切换模式

**2. 为什么用 Ray 而不是 PyTorch DDP？**
- Ray 支持异构任务调度（Actor 和 Rollout 的并行策略不同）
- 支持动态资源分配
- 支持 fault tolerance（worker crash 自动重启）
- Single controller 模式简化了分布式逻辑（driver 统一调度）

**3. 为什么轻量计算在 driver 上？**
- Advantage 计算（GRPO）只需要 numpy/tensor 操作，不需要 GPU
- 放在 driver 上避免了 worker 之间的通信开销
- 但 driver 是单点瓶颈（实际瓶颈在 GPU 计算，不在 driver）

**面试追问：这个架构的瓶颈在哪？**
- Driver 是单进程，所有 RPC 调用都是串行的
- 如果 GPU 计算很快（小模型），driver 可能成为瓶颈
- 解决：async rollout mode（代码中已支持）

---

### Q4-2: 训练中怎么处理不同长度的 sequence？内存怎么优化？

**回答：**

**问题：** 512 个 prompt 生成的 response 长度差异很大（有的 100 token，有的 4000 token），直接 padding 到 max_length 会浪费大量内存。

**解决方案 1：Sequence Length Balancing**
```python
# ray_trainer.py:986-997
def _balance_batch(self, batch, metrics):
    global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()
    global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
    global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
    batch.reorder(global_idx)
```
- 使用 Karmarkar-Karp 算法（大差分法）将 sequence 按长度分组
- 保证每个 GPU 的总 token 数接近相等
- 效果：某些 GPU 不需要 padding 到最长 sequence

**解决方案 2：Remove Padding**
```python
# 配置中 use_remove_padding=True
# 将所有 sequence 的有效 token 拼接成一个长 sequence
# 用 position_ids 和 attention_mask 区分不同 sequence
```

**解决方案 3：Dynamic Batch Size**
```python
# use_dynamic_bsz=True
# 根据 token 总数而不是 sequence 数来控制 batch
# actor_ppo_max_token_len = max_seq_length * actor_seq_multiplier = 6144 * 6 = 36864
```

**解决方案 4：Gradient Checkpointing**
```python
# enable_gradient_checkpointing=True
# 用时间换空间：前向传播时不保存中间激活，反向传播时重新计算
```

**解决方案 5：参数/优化器卸载**
```python
# offload=True
# 将优化器状态卸载到 CPU
# 牺牲速度换内存
```

---

### Q4-3: Checkpoint 怎么管理？训练中断怎么恢复？

**回答：**

**Checkpoint 保存策略（`ray_trainer.py:897-933`）：**

```python
def _save_checkpoint(self):
    # 1. 保存 actor 权重
    actor_local_path = os.path.join(local_global_step_folder, "actor")
    self.actor_rollout_wg.save_checkpoint(actor_local_path, ...)
    
    # 2. 保存 critic 权重（如果用 PPO）
    if self.use_critic:
        critic_local_path = os.path.join(local_global_step_folder, "critic")
        self.critic_wg.save_checkpoint(critic_local_path, ...)
    
    # 3. 保存 dataloader 状态（当前 epoch 和 batch 位置）
    dataloader_state_dict = self.train_dataloader.state_dict()
    torch.save(dataloader_state_dict, dataloader_local_path)
    
    # 4. 记录最新 checkpoint 位置（原子写入）
    with open(local_latest_checkpointed_iteration, "w") as f:
        f.write(str(self.global_steps))
```

**恢复流程（`ray_trainer.py:935-984`）：**
```python
def _load_checkpoint(self):
    # 1. 找到最新的 checkpoint
    global_step_folder = find_latest_ckpt_path(checkpoint_folder)
    
    # 2. 恢复 global_steps
    self.global_steps = int(global_step_folder.split("global_step_")[-1])
    
    # 3. 恢复 actor 权重
    self.actor_rollout_wg.load_checkpoint(actor_path)
    
    # 4. 恢复 dataloader 状态
    dataloader_state_dict = torch.load(dataloader_local_path)
    self.train_dataloader.load_state_dict(dataloader_state_dict)
```

**关键设计：**
- `max_actor_ckpt_to_keep=2`：只保留最近 2 个 checkpoint，自动清理旧的
- `resume_mode=auto`：自动找最新 checkpoint，如果没有就从头训练
- `WandB run_id` 也保存在 checkpoint 中，恢复时继续同一个 run

**面试追问：如果 checkpoint 保存过程中机器 crash 了怎么办？**
- `latest_checkpointed_iteration.txt` 是最后写入的
- 如果这个文件写入成功 → checkpoint 完整
- 如果写入失败 → 回退到上一个完整的 checkpoint
- 这是一个"最终一致"的设计，不是严格的原子操作

---

### Q4-4: Reward 计算怎么做并行化？怎么处理 timeout？

**回答：**

**数学 Reward 的特点：** 计算量小（字符串匹配），但批量调用时有 I/O 开销。

**并行化方案（`NaiveRewardManager`）：**
```python
# verl/workers/reward_manager/naive.py:47-95
for i in range(len(data)):
    # 逐条解码 → 计算 reward
    response_str = self.tokenizer.decode(valid_response_ids)
    score = self.compute_score(data_source=data_source, solution_str=response_str, ground_truth=ground_truth)
    reward_tensor[i, valid_response_length - 1] = reward
```
- 当前是逐条计算，没有并行
- 但 reward 计算在 CPU 上，rollout 在 GPU 上，可以重叠执行

**代码执行的并行化（`SandboxFusionTool`）：**
```python
# verl/tools/sandbox_fusion_tools.py — 代码执行沙箱
# 使用 Ray 远程调用，支持并发控制
_concurrent_semaphore = sandbox_manager.Semaphore(sandbox_config.get("max_concurrent", 64))
```

**Timeout 处理（`SearchTool`）：**
```python
# verl/tools/search_tool.py:56-66
@ray.remote(concurrency_groups={"acquire": 1, "release": 10})
class TokenBucketWorker:
    """Ray actor for rate limiting using token bucket algorithm."""
    def __init__(self, rate_limit: int):
        self._semaphore = threading.Semaphore(rate_limit)
```
- 使用 Ray 的 token bucket 做全局速率限制
- 每个 search 有 timeout（默认 30s）
- 超时返回错误结果，不影响整体训练

**异步 Reward 计算（代码中已支持）：**
```python
# ray_trainer.py:1130-1131
if self.config.reward_model.launch_reward_fn_async:
    future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
```
- 用 Ray remote function 异步计算 reward
- 在等待 reward 结果的同时，可以做其他计算（如 old_log_prob）

---

## 第五类：业务与实际场景理解

> 面试官考察：这个方案适合什么场景？成本多高？资源有限时先优化什么？

---

### Q5-1: 这个 Scaling Law 对实际业务有什么用？

**回答：**

**核心价值：用小模型实验预测大模型效果，节省 90%+ 的实验成本。**

**场景 1：资源规划**
- 假设你需要训练一个 72B 的数学推理模型
- 直接跑 72B 实验需要 4×H200 × 数天
- 用本项目的 scaling law：先跑 0.5B-14B 的实验（成本约 1/10），拟合 k(N) 和 E(N)，预测 72B 的最终效果
- 如果预测效果不达标 → 不用浪费 72B 的计算资源

**场景 2：数据需求评估**
- 假设你有 1 万道高质量数学题
- 用 scaling law 的数据维度：`log L(N,D) = -k_D(N)·log D + E_D(N)`
- 预测需要多少数据才能达到目标 pass rate
- 如果数据不够 → 可以用数据复用策略（τ ≤ 25）

**场景 3：训练终止判断**
- 训练早期就能预测最终效果
- 如果前 25% 的训练步显示 loss 下降趋势不好 → 及时止损
- 不用等到训练完才知道效果

**场景 4：模型尺寸选择**
- 给定 compute budget C，优化问题：`argmin L(N, D) s.t. FLOPs(N, D) = C`
- Scaling law 告诉你：应该选多大的模型、训练多少步
- 论文发现：32B+ 后效率饱和 → 可能 32B + 更多训练步 > 72B + 更少训练步

---

### Q5-2: 如果公司只有 4 张 A100，要训练数学推理模型，你怎么规划？

**回答：**

**约束分析：**
- 4×A100 80GB ≈ 320GB GPU 内存
- 72B 模型需要 ~140GB 权重 + 优化器状态 → 放不下
- 32B 模型需要 ~64GB 权重 → 可以，但需要 FSDP + 梯度检查点

**推荐方案：**

**Step 1：选模型**
- 用 7B-Instruct 模型（14GB 权重，4×A100 轻松放下）
- 为什么不用 14B/32B？因为 4 张卡做 FSDP 效率不高，7B 可以用更大的 batch size

**Step 2：数据准备**
- 用 guru-RL-92k 数学子集（54k 题）
- 按 curriculum 排序
- 如果数据不够 → 复用 10-20 次（本项目验证有效）

**Step 3：训练配置**
```bash
n_gpus_per_node=4
train_prompt_bsz=256          # 比论文的 512 小，省内存
n_resp_per_prompt=4           # 比论文的 8 小，省内存
max_response_length=2048      # 比论文的 4096 小，省内存
gpu_memory_utilization=0.85   # 比论文的 0.65 大，多给 vLLM
offload=True                  # 卸载优化器到 CPU
```

**Step 4：评估**
- 用 500 题的 holdout set 评估
- 用 scaling law 预测如果换更大模型能提升多少
- 给老板一个"投入产出比"的量化分析

**成本估算：**
- 7B 模型，4×A100，约 2-3 天训练 100 epoch
- 如果要 14B → 需要 offload 或降低 batch size，训练时间约 5-7 天
- 如果要 32B → 需要 8 张卡或用 offload + gradient checkpointing

---

### Q5-3: 数学推理模型上线后，用户更关心什么？

**回答：**

**用户关心的不是 pass rate，而是：**

**1. 推理速度（延迟）**
- 用户问一道数学题，等 30 秒还是 2 秒？
- 72B 模型生成 2048 token 需要 ~10 秒（4×H200）
- 7B 模型只需要 ~1 秒
- **Trade-off**：大模型更准但更慢，用户愿意等吗？

**2. 推理过程的可读性**
- 用户不只关心答案对不对，还关心"怎么算的"
- CoT (Chain-of-Thought) 输出是否清晰？
- 有没有多余的"废话"？（RL 训练可能导致 response 变长但内容没用）

**3. 答案的可靠性**
- 如果模型答错了，用户能不能看出来？
- 需要附带"置信度"信息吗？
- 本项目用 binary reward，没有置信度

**4. 覆盖的题目范围**
- AIME/AMC 级别的竞赛题 vs 高中数学题
- 用户期望模型"什么都会"，但实际上模型可能在某些题型上很强、某些很弱
- 需要做域外评估（本项目做了 HumanEval、SuperGPQA 等）

**5. 成本**
- 每次推理的 GPU 成本
- 72B vs 7B：成本差 10x，效果差多少？
- Scaling law 告诉你：7B → 72B 的 pass rate 提升约 20-30%

---

### Q5-4: 如果资源有限，你应该首先优化哪些部分？

**回答：按投入产出比排序**

**优先级 1：数据质量（投入低，产出高）**
- 检查 ground truth 是否正确（人工抽检 100 题）
- 检查 prompt 格式是否一致（`\boxed{}` 指令）
- 去重（本项目已经做了 deduplication）
- 难度分层（curriculum learning）

**优先级 2：Reward 函数（投入低，产出高）**
- 检查 `compute_score` 是否正确处理所有答案格式
- 测试边界情况：分数、小数、负数、根号
- 代码中 `strip_string` 做了大量归一化（`tfrac→frac`, `去除空格` 等）

**优先级 3：超参数调优（投入中，产出中）**
- 最重要的 3 个超参数：
  1. `n_resp_per_prompt`：从 4 试到 16，看效果
  2. `kl_loss_coef`：从 0.0001 试到 0.01
  3. `learning_rate`：从 5e-7 试到 5e-6
- 用 7B 模型做 ablation，每个配置跑 1 次

**优先级 4：模型选择（投入高，产出中）**
- 用 scaling law 预测不同模型的效果
- 如果 7B 已经够用 → 不需要上 72B
- 如果需要更大模型 → 先试 14B，再考虑 32B

**优先级 5：算法改进（投入高，产出不确定）**
- Process Reward Model：需要额外标注数据
- Multi-domain 混合训练：需要更多类型的数据
- Tool Use：需要集成外部工具

---

### Q5-5: 这个方案的局限性是什么？什么场景下不适用？

**回答：**

**局限 1：只在数学推理上验证**
- 数学题有明确的对错标准（binary reward）
- 开放式问题（如"写一篇作文"）没有明确的 reward → 不适用
- 代码生成有 test case 可以验证 → 部分适用

**局限 2：只在 Qwen2.5 和 Llama3 上验证**
- 其他架构（MoE, 混合架构）的 scaling behavior 可能不同
- 但论文发现跨架构的 functional form 相同 → 有一定泛化性

**局限 3：72B 以下的模型**
- 超过 72B 的 scaling behavior 未知
- 效率饱和趋势在 32B+ 后显著 → 100B+ 可能更严重

**局限 4：Curriculum Learning 的依赖**
- 所有实验都用 curriculum → scaling law 包含了 curriculum 的效果
- 如果不用 curriculum → k(N) 和 E(N) 可能不同

**局限 5：单域训练**
- 只训练数学 → 域外能力可能退化（论文已验证）
- 如果需要多域能力 → 需要 multi-task RL，scaling law 可能不同

**不适用的场景：**
- 需要多轮交互的 Agent 场景（本项目主要是 single-turn）
- 需要 process supervision 的场景（本项目是 outcome reward）
- 数据量极大的场景（本项目是 54k 题，不是百万级）

---

## 附录：面试中可以主动提及的"亮点细节"

### 细节 1：FLOPs 计算的精确性
```
FLOPs_per_step = 6 × N × T_step
```
- 不是粗略估计，而是根据模型配置精确计算
- `verl/utils/flops_counter.py` 区分了 Qwen2/LLama/DeepSeek/MoE 等不同架构
- Attention 的 FLOPs 是 `12 × seq_len² × head_dim × num_heads × num_layers`，不是简单的 `2NT`

### 细节 2：Reward 放在 response 的最后一个 token
```python
# naive.py:95
reward_tensor[i, valid_response_length - 1] = reward
```
- Reward 是 outcome-level 的，只放在最后一个 token
- 通过 `response_mask` 和 `token_level_rewards` 的点乘实现

### 细节 3：Sequence Length Balancing 用的是 Karmarkar-Karp 算法
```python
# seqlen_balancing.py:23
def karmarkar_karp(seqlen_list, k_partitions, equal_size)
```
- 这是一个经典的 NP-hard 问题的近似算法
- 用于保证每个 GPU 的总 token 数接近相等
- 效果：减少 30-50% 的 padding 浪费

### 细节 4：Rollout 和 Training 的 log prob 差异监控
```python
# ray_trainer.py:1147-1168
rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
metrics.update({
    "training/rollout_probs_diff_max": rollout_probs_diff_max,
    "training/rollout_probs_diff_mean": rollout_probs_diff_mean,
})
```
- 如果 rollout 和 actor 的 log prob 差异大 → 说明策略更新太快
- 这是一个重要的训练稳定性监控指标

### 细节 5：WandB run_id 保存在 checkpoint 中
```python
# ray_trainer.py:913-916
wandb_run_id = self._current_logger.get_run_id()
self.actor_rollout_wg.save_checkpoint(..., wandb_run_id=wandb_run_id)
```
- 训练恢复时继续同一个 WandB run
- 避免恢复后出现"两个 run"的混乱
