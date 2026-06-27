# 8×RTX 3090 完整复现计划

## 一、资源评估与可行性分析

### 1.1 硬件对比

| 维度 | 原项目 (H200) | 你的资源 (RTX 3090) | 影响 |
|------|-------------|-------------------|------|
| 单卡显存 | 80-141 GB | 24 GB | 模型尺寸受限 |
| 互联带宽 | NVLink 900GB/s | PCIe 31.5GB/s (无NVLink) | FSDP通信慢 |
| FP16算力 | ~989 TFLOPS | ~35.6 TFLOPS | 训练速度慢~28x |
| 卡数 | 最多32卡(4节点) | 8卡 | 大模型跑不了 |
| BF16支持 | 原生 | 需确认（3090支持BF16） | 精度问题 |

### 1.2 模型尺寸可行性

每个模型在 FSDP 下的显存需求估算（FP16/BF16，含优化器状态）：

| 模型 | 参数量 | 权重(FP16) | 优化器状态 | 总需求/卡(8卡FSDP) | 8×3090可行性 |
|------|--------|-----------|-----------|-------------------|-------------|
| 0.5B | 0.5B | 1 GB | ~2 GB | ~0.4 GB | ✅ 轻松 |
| 1.5B | 1.5B | 3 GB | ~6 GB | ~1.1 GB | ✅ 轻松 |
| 3B | 3B | 6 GB | ~12 GB | ~2.3 GB | ✅ 轻松 |
| 7B | 7B | 14 GB | ~28 GB | ~5.3 GB | ✅ 可行 |
| 14B | 14B | 28 GB | ~56 GB | ~10.5 GB | ⚠️ 需优化+offload |
| 32B | 32B | 64 GB | ~128 GB | ~24 GB | ❌ 放不下 |
| 72B | 72B | 144 GB | ~288 GB | ~54 GB | ❌ 远超容量 |

> 注：以上为 FSDP 分片后每卡需求。实际还需加 vLLM KV cache、激活值、梯度等。

**结论：可复现 0.5B ~ 7B（完整），14B 需激进优化（offload+降batch），32B/72B 不可行。**

### 1.3 核心缩减策略

为保证 scaling law 结论仍然成立，需保持以下变量不变：

| 变量 | 原值 | 3090调整 | 是否影响结论 |
|------|------|---------|-------------|
| 训练数据 | 53,904 题 | 不变 | ❌ 不影响 |
| 评估数据 | 500 题 holdout + 8 benchmark | 不变 | ❌ 不影响 |
| GRPO超参 | lr=1e-6, kl=0.001, clip=0.2 | 不变 | ❌ 不影响 |
| n_resp_per_prompt | 8 | 8（0.5B-7B）/ 4（14B） | ⚠️ 14B可能影响 |
| train_prompt_bsz | 512 | 128（0.5B-7B）/ 32（14B） | ⚠️ 影响梯度稳定性 |
| max_response_length | 4096 | 2048（14B）/ 4096（其余） | ⚠️ 影响长推理 |
| 训练epoch | 100 | 100（0.5B-7B）/ 50（14B） | ⚠️ 14B训练不完全 |
| 模型尺寸点 | 0.5B-72B 共7个 | 0.5B-14B 共5个 | ⚠️ 缺少32B/72B |
| 每配置重复次数 | 3 | 1（初始验证）/ 3（正式） | ⚠️ 统计不确定性 |

---

## 二、分阶段复现计划

### Phase 0：环境搭建（Day 1-2）

#### Step 0.1：基础环境
```bash
# 确认 GPU 状态
nvidia-smi  # 确认8张3090都识别
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"

# 创建 conda 环境
conda create -n verl python=3.12 -y
conda activate verl

# 安装 PyTorch（确认 CUDA 版本）
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 安装项目依赖
cd /home/chenyizhou/The-Scaling-Law-for-Reinforcement-Learning
pip install -r requirements.txt
pip install -e .[gpu,test,math,vllm]
```

#### Step 0.2：验证 VeRL 安装
```bash
python -c "import verl; print(verl.__version__)"
python -c "from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage; print('OK')"
```

#### Step 0.3：下载模型
```bash
# 用 huggingface-cli 下载（按需下载，不要一次全下）
pip install huggingface_hub

# 先下载最小的 0.5B 验证流程
huggingface-cli download Qwen/Qwen2.5-0.5B --local-dir ./models/Qwen2.5-0.5B
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir ./models/Qwen2.5-0.5B-Instruct

# 后续按需下载
# huggingface-cli download Qwen/Qwen2.5-1.5B --local-dir ./models/Qwen2.5-1.5B
# huggingface-cli download Qwen/Qwen2.5-3B --local-dir ./models/Qwen2.5-3B
# huggingface-cli download Qwen/Qwen2.5-7B --local-dir ./models/Qwen2.5-7B
# huggingface-cli download Qwen/Qwen2.5-14B --local-dir ./models/Qwen2.5-14B
```

#### Step 0.4：准备数据
```bash
# 数据已经在项目中
ls data/math_curriculum/
# math__full_difficulty_ordered_train_53904.parquet
# math__full_difficulty_ordered_test_500.parquet

ls data/guru_verl/online_eval/
# aime2024.parquet, gsm8k.parquet, math__math_500.parquet, ...
```

---

### Phase 1：最小可行验证 — 0.5B × 1 epoch（Day 2-3）

**目标：** 验证整个训练流程能跑通，不追求效果。

#### Step 1.1：创建适配 3090 的训练脚本
```bash
# 创建脚本目录
mkdir -p scripts/train_3090
```

#### Step 1.2：0.5B 快速验证脚本
文件：`scripts/train_3090/run_grpo_0.5b_quick_test.sh`

```bash
#!/bin/bash
set -x

# =================== 环境配置 ===================
TRAINING_GPUS="0,1,2,3,4,5,6,7"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HYDRA_FULL_ERROR=1
export VLLM_USE_V1=0
export WANDB_MODE=offline
export WANDB_DIR=./wandb_0.5b_quick
mkdir -p $WANDB_DIR

# =================== 数据配置 ===================
TRAIN_FILE="data/math_curriculum/math__full_difficulty_ordered_train_53904.parquet"
TEST_FILE="data/math_curriculum/math__full_difficulty_ordered_test_500.parquet"
VAL_DATA_DIR="data/guru_verl/online_eval/"

train_files="['${TRAIN_FILE}']"
val_files="['${TEST_FILE}', '${VAL_DATA_DIR}/gsm8k.parquet']"

# =================== 关键参数（3090适配） ===================
train_prompt_bsz=64          # 原512，降到64减少显存
n_resp_per_prompt=8          # 保持8，这是GRPO核心
train_prompt_mini_bsz=16     # 原128，降到16

MODEL_NAME=Qwen2.5-0.5B-Instruct
BASE_MODEL=./models/${MODEL_NAME}

EPOCHS=1                     # 先跑1个epoch验证
max_prompt_length=2048
max_response_length=4096
use_dynamic_bsz=True

# =================== 启动训练 ===================
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=1.0 \
    algorithm.lam=0.95 \
    data.train_files="${train_files}" \
    data.val_files="${val_files}" \
    data.prompt_key=prompt \
    data.truncation='right' \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.train_batch_size=${train_prompt_bsz} \
    data.filter_overlong_prompts=True \
    data.shuffle=False \
    data.trust_remote_code=True \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.strategy="fsdp" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.optim.warmup_style=constant \
    actor_rollout_ref.actor.optim.min_lr_ratio=0. \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 8 )) \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 10 )) \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.max_num_seqs=32 \
    actor_rollout_ref.model.path=${BASE_MODEL} \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=rl_scaling_3090 \
    trainer.experiment_name=0.5b_quick_test \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=8 \
    trainer.test_freq=10 \
    trainer.save_freq=50 \
    trainer.total_epochs=${EPOCHS} \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.resume_mode=auto \
    trainer.default_local_dir=./outputs/0.5b_quick_test
```

#### Step 1.3：运行并验证
```bash
bash scripts/train_3090/run_grpo_0.5b_quick_test.sh 2>&1 | tee logs/0.5b_quick_test.log
```

**验证清单：**
- [ ] 训练能正常启动，不 OOM
- [ ] Rollout 能生成 response
- [ ] Reward 能正确计算（检查 console 输出的 score）
- [ ] Validation 能正常运行
- [ ] WandB 日志正常记录
- [ ] Checkpoint 能正常保存

---

### Phase 2：正式训练 — 0.5B / 1.5B / 3B（Day 3-7）

**目标：** 完成 3 个模型的正式训练，每配置 100 epoch。

#### 内存估算（FSDP + Gradient Checkpointing + vLLM）

| 模型 | 权重/卡 | 优化器/卡 | vLLM KV cache | 激活值 | 总计/卡 | 状态 |
|------|--------|----------|--------------|--------|---------|------|
| 0.5B | 0.1 GB | 0.2 GB | ~2 GB | ~1 GB | ~3.3 GB | ✅ |
| 1.5B | 0.4 GB | 0.8 GB | ~3 GB | ~2 GB | ~6.2 GB | ✅ |
| 3B | 0.8 GB | 1.5 GB | ~4 GB | ~3 GB | ~9.3 GB | ✅ |

#### 训练脚本模板（以 3B 为例）

```bash
#!/bin/bash
set -x
TRAINING_GPUS="0,1,2,3,4,5,6,7"
export WANDB_MODE=offline
export WANDB_DIR=./wandb_3b
mkdir -p $WANDB_DIR

TRAIN_FILE="data/math_curriculum/math__full_difficulty_ordered_train_53904.parquet"
TEST_FILE="data/math_curriculum/math__full_difficulty_ordered_test_500.parquet"
VAL_DATA_DIR="data/guru_verl/online_eval/"

train_files="['${TRAIN_FILE}']"
val_files="['${TEST_FILE}', '${VAL_DATA_DIR}/math__math_500.parquet', '${VAL_DATA_DIR}/gsm8k.parquet', '${VAL_DATA_DIR}/aime2024.parquet']"

train_prompt_bsz=128
n_resp_per_prompt=8
train_prompt_mini_bsz=32

MODEL_NAME=Qwen2.5-3B-Instruct
BASE_MODEL=./models/${MODEL_NAME}

EPOCHS=100
max_prompt_length=2048
max_response_length=4096

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=1.0 \
    algorithm.lam=0.95 \
    data.train_files="${train_files}" \
    data.val_files="${val_files}" \
    data.prompt_key=prompt \
    data.truncation='right' \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.train_batch_size=${train_prompt_bsz} \
    data.filter_overlong_prompts=True \
    data.shuffle=False \
    data.trust_remote_code=True \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.strategy="fsdp" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.optim.warmup_style=constant \
    actor_rollout_ref.actor.optim.min_lr_ratio=0. \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 6 )) \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 8 )) \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.max_num_seqs=32 \
    actor_rollout_ref.model.path=${BASE_MODEL} \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    trainer.critic_warmup=0 \
    trainer.logger='["console", "wandb"]' \
    trainer.project_name=rl_scaling_3090 \
    trainer.experiment_name=3B_full_run \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=8 \
    trainer.test_freq=5 \
    trainer.save_freq=20 \
    trainer.total_epochs=${EPOCHS} \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.resume_mode=auto \
    trainer.default_local_dir=./outputs/3B_full_run
```

#### 训练时间估算

| 模型 | 每步时间(估) | 总步数(100ep) | 总时间 |
|------|-------------|-------------|--------|
| 0.5B | ~15s | ~8,400 | ~35 小时 |
| 1.5B | ~30s | ~8,400 | ~70 小时 |
| 3B | ~60s | ~8,400 | ~140 小时 (~6天) |

> 注：3090 无 NVLink，FSDP 通信是瓶颈。实际时间可能更长。

---

### Phase 3：7B 训练（Day 7-14）

**目标：** 7B 模型完整训练，需要更多显存优化。

#### 7B 特殊配置

```bash
# 关键变化
train_prompt_bsz=64           # 进一步降低
n_resp_per_prompt=8           # 保持
train_prompt_mini_bsz=16
gpu_memory_utilization=0.5    # 给 vLLM 更多空间
offload=True                  # 开启优化器卸载到CPU
```

#### 内存估算

| 组件 | 显存占用 |
|------|---------|
| 权重 (FSDP分片) | ~1.8 GB/卡 |
| 优化器 (offload到CPU) | 0 GB |
| 梯度 | ~1.8 GB/卡 |
| vLLM KV cache | ~6 GB |
| 激活值 (gradient checkpointing) | ~3 GB |
| **总计** | **~12.6 GB** |

#### 训练时间估算
- 每步 ~120s（offload 加大了 CPU-GPU 通信开销）
- 总步数 ~8,400（100 epoch × 84 步/epoch）
- 总时间 ~280 小时 (~12天)

---

### Phase 4：14B 训练（Day 14-21）— 激进优化

**目标：** 在 8×3090 上跑通 14B，需要极限优化。

#### 14B 极限配置

```bash
train_prompt_bsz=32
n_resp_per_prompt=4           # 从8降到4，减少rollout内存
train_prompt_mini_bsz=8
max_response_length=2048      # 从4096降到2048
gpu_memory_utilization=0.5
offload=True
```

#### 内存估算

| 组件 | 显存占用 |
|------|---------|
| 权重 (FSDP分片) | ~3.5 GB/卡 |
| 优化器 (offload到CPU) | 0 GB |
| 梯度 | ~3.5 GB/卡 |
| vLLM KV cache | ~5 GB |
| 激活值 | ~4 GB |
| **总计** | **~16 GB** |

#### 训练时间估算
- 每步 ~300s
- 总步数 ~4,200（50 epoch × 84 步/epoch，batch更小步数更多）
- 总时间 ~350 小时 (~15天)

---

### Phase 5：Scaling Law 拟合与分析（Day 21-23）

**目标：** 用训练好的模型做 scaling law 分析。

#### Step 5.1：收集训练日志
```bash
# 从 WandB 或 checkpoint 中提取每个模型每个 step 的 test loss
# 格式：model_size, step, compute(FLOPs), data_size, test_loss
```

#### Step 5.2：安装分析依赖
```bash
cd analysis
pip install -e .  # 安装分析工具
```

#### Step 5.3：数据预处理
```bash
uv run -m src.extract_csv
```

#### Step 5.4：拟合 Scaling Law
```bash
# 拟合 loglinear_kn 模型
./scripts/exp1_fits_save.sh

# 绘图
./scripts/exp1_plot_fit.sh

# 生成参数表
uv run python scripts/generate_kn_e0_tables.py
```

#### Step 5.5：验证预测能力
- Intra-model：用每个模型前 25% 训练步预测剩余轨迹
- Inter-model：用 0.5B-3B 拟合，预测 7B/14B

---

### Phase 6：Instruct 模型对比（Day 23-28）

**目标：** 对 Base 和 Instruct 模型都做实验，验证 scaling law 的一致性。

每个尺寸需要跑 Base + Instruct 两个版本：
- 0.5B-Base, 0.5B-Instruct
- 1.5B-Base, 1.5B-Instruct
- 3B-Base, 3B-Instruct
- 7B-Base, 7B-Instruct
- 14B-Base, 14B-Instruct

这将使总训练量翻倍。可以优先只做 Instruct 系列（更实用），Base 作为可选。

---

## 三、关键风险与应对

| 风险 | 概率 | 影响 | 应对方案 |
|------|------|------|---------|
| 14B OOM | 高 | 无法训练14B | 降 n_resp=4, 降 batch, 开 offload |
| PCIe 带宽瓶颈 | 高 | FSDP 通信慢 | 减小 FSDP 通信量，用 gradient accumulation |
| vLLM OOM | 中 | Rollout 失败 | 降 gpu_memory_utilization 到 0.2-0.3 |
| 训练不稳定 | 中 | Loss spike | 降 lr, 加大 grad_clip, 加大 KL coef |
| 训练中断 | 中 | 丢失进度 | checkpoint 自动恢复 (resume_mode=auto) |
| 时间不够 | 中 | 无法完成所有实验 | 优先做 0.5B-3B，已有足够数据点拟合 |

---

## 四、时间线总览

```
Day 1-2:   环境搭建 + 模型下载 + 数据准备
Day 2-3:   Phase 1 - 0.5B 快速验证（1 epoch）
Day 3-7:   Phase 2 - 0.5B/1.5B/3B 正式训练（100 epoch）
Day 7-14:  Phase 3 - 7B 训练（100 epoch）
Day 14-21: Phase 4 - 14B 训练（50 epoch）
Day 21-23: Phase 5 - Scaling Law 拟合与分析
Day 23-28: Phase 6 - Instruct 对比（可选）
Day 28-30: 整理结果 + 文档
```

**总计：约 30 天（1 个月）**

如果时间紧张，可以只做 Phase 1-3 + Phase 5（约 2 周），得到 3 个数据点（0.5B/1.5B/3B）+ 1 个验证点（7B）。

---

## 五、核心学习路径

按时间顺序，在复现过程中同步学习：

### 阶段 1：理解数据流（Phase 0-1）
1. 读 `src/data/prepare_math_by_difficulty_full.py` → 理解数据格式
2. 读 `verl/utils/dataset/rl_dataset.py` → 理解数据加载
3. 读 `verl/workers/reward_manager/naive.py` → 理解 reward 计算

### 阶段 2：理解训练流程（Phase 1-2）
1. 读 `verl/trainer/main_ppo.py` → 入口
2. 读 `verl/trainer/ppo/ray_trainer.py` 的 `fit()` 方法 → 训练循环
3. 读 `verl/trainer/ppo/core_algos.py` → GRPO 算法实现
4. 对比代码和论文公式，确认理解一致

### 阶段 3：理解分布式（Phase 2-3）
1. 读 `verl/workers/fsdp_workers.py` → FSDP 分布式
2. 读 `verl/utils/seqlen_balancing.py` → 序列长度均衡
3. 理解 `param_offload` 和 `optimizer_offload` 的实现

### 阶段 4：理解分析流程（Phase 5）
1. 读 `analysis/src/fit/models/loglinear_kn.py` → Scaling law 拟合
2. 读 `analysis/src/common/fit_utils.py` → CMA-ES 优化
3. 读 `analysis/src/scaling_analysis.py` → 分析入口
4. 动手修改参数，观察拟合结果变化
