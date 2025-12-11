# veRL Framework 全局架构文档

本文档详细介绍了 veRL (Volcano Engine Reinforcement Learning) 框架的整体架构、数据流和使用方式。

## 目录

- [整体架构](#整体架构)
- [数据预处理阶段](#数据预处理阶段)
- [PPO训练架构](#ppo训练架构)
- [训练循环详细流程](#训练循环详细流程)
- [Worker分布式架构](#worker分布式架构)
- [数据协议DataProto](#数据协议dataproto)
- [奖励计算流程](#奖励计算流程)
- [文件结构映射](#文件结构映射)
- [完整使用流程](#完整使用流程)

---

## 整体架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           veRL Framework 全局架构                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

veRL 框架分为两个主要阶段：

1. **数据预处理阶段**：将原始数据转换为统一的标准格式
2. **PPO 训练阶段**：使用 Ray 分布式训练强化学习模型

---

## 数据预处理阶段

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  阶段 1: 数据预处理                                                           │
└──────────────────────────────────────────────────────────────────────────────┘

  Hugging Face 数据集               原始数据
  ┌─────────────────┐             ┌─────────────┐
  │ Countdown-Tasks │             │ 自定义数据  │
  │    GSM8K        │    或       │   源       │
  │  Multiply, etc  │             │            │
  └────────┬────────┘             └──────┬──────┘
           │                             │
           └──────────┬──────────────────┘
                      ↓
          ┌───────────────────────────┐
          │ 数据预处理脚本              │
          │ examples/data_preprocess/ │
          │ - countdown.py            │
          │ - multiply.py             │
          │ - gsm8k.py                │
          └───────────┬───────────────┘
                      ↓
          ┌───────────────────────────┐
          │   标准化数据格式           │
          │ {                         │
          │   "data_source": "...",   │
          │   "prompt": [...],        │
          │   "reward_model": {       │
          │     "ground_truth": ...   │
          │   }                       │
          │ }                         │
          └───────────┬───────────────┘
                      ↓
          ┌───────────────────────────┐
          │  保存为 Parquet 文件       │
          │  ~/data/{task}/           │
          └───────────────────────────┘
```

### 标准数据格式

所有任务必须遵循 veRL 规定的统一数据格式：

```python
{
    "data_source": "countdown",          # 任务标识，用于路由奖励函数
    "prompt": [{                         # 模型输入
        "role": "user",
        "content": "问题内容..."
    }],
    "ability": "math",                   # 能力分类
    "reward_model": {                    # 奖励计算配置
        "style": "rule",                 # "rule" 或 "model"
        "ground_truth": {                # 真值数据
            "target": 123,
            "numbers": [1, 2, 3, 4, 5, 6]
        }
    },
    "extra_info": {                      # 元信息
        "split": "train",
        "index": 0
    }
}
```

### 必需字段说明

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `data_source` | string | ✅ | 任务标识，用于选择奖励函数 |
| `prompt` | list | ✅ | 模型输入的对话格式 |
| `reward_model` | dict | ✅ | 奖励计算所需信息 |
| `reward_model.style` | string | ✅ | "rule" (规则) 或 "model" (模型) |
| `reward_model.ground_truth` | any | ✅ | 真值数据，格式因任务而异 |
| `ability` | string | ❌ | 能力分类 (math, nlp, etc.) |
| `extra_info` | dict | ❌ | 元信息 |

---

## PPO训练架构

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  阶段 2: PPO 训练架构 (Ray 分布式)                                            │
└──────────────────────────────────────────────────────────────────────────────┘

              ┌──────────────────────────────────┐
              │      Driver Process (主进程)      │
              │   verl/trainer/main_ppo.py       │
              │                                  │
              │  ┌─────────────────────────┐    │
              │  │  RayPPOTrainer          │    │
              │  │  - fit() 训练循环        │    │
              │  │  - RewardManager        │    │
              │  │  - KL Controller        │    │
              │  └───────┬─────────────────┘    │
              └──────────┼──────────────────────┘
                         │ 通过 Ray RPC 调用
                         ↓
    ┌────────────────────────────────────────────────────────┐
    │           Ray Resource Pool (GPU 集群)                  │
    └────────────────────────────────────────────────────────┘
              ↙          ↓          ↓          ↘
    ┌─────────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐
    │ Actor       │ │ Rollout  │ │ Critic   │ │ Ref Policy   │
    │ Worker      │ │ Worker   │ │ Worker   │ │ Worker       │
    │ Group       │ │ Group    │ │ Group    │ │ Group        │
    └─────────────┘ └──────────┘ └──────────┘ └──────────────┘
         │               │            │              │
         ↓               ↓            ↓              ↓
    ┌─────────────────────────────────────────────────────┐
    │        GPU 上的模型 (FSDP 或 Megatron 并行)         │
    │  - Actor Model (训练)                              │
    │  - Critic Model (训练)                             │
    │  - Reference Policy (冻结)                         │
    └─────────────────────────────────────────────────────┘
```

### 架构组件说明

1. **Driver Process (驱动进程)**
   - 运行在单个 CPU/GPU 节点
   - 协调整个训练流程
   - 执行轻量级计算（优势函数、指标统计等）

2. **Ray Resource Pool (资源池)**
   - 管理 GPU 集群资源
   - 分配 Worker 到不同节点
   - 支持动态扩缩容

3. **Worker Groups (工作组)**
   - **Actor Worker**: 策略模型，生成动作
   - **Rollout Worker**: 执行推理，生成样本
   - **Critic Worker**: 价值网络，估计状态价值
   - **Ref Policy Worker**: 参考策略（冻结），计算 KL 散度

---

## 训练循环详细流程

```
┌──────────────────────────────────────────────────────────────────────────┐
│  PPO Training Loop (每个训练步骤)                                         │
│  verl/trainer/ppo/ray_trainer.py:547-690                                │
└──────────────────────────────────────────────────────────────────────────┘

  1. 加载数据批次
     ↓
  ┌─────────────────────────────────────────────┐
  │ DataProto.from_single_dict(batch_dict)      │
  │ - prompt (tokenized)                        │
  │ - data_source, reward_model, etc.           │
  └──────────────────┬──────────────────────────┘
                     ↓
  2. 生成序列
     ┌─────────────────────────────────────────┐
     │ actor_rollout_wg.generate_sequences()   │  ← Actor + Rollout
     │ 模型根据 prompt 生成 response            │
     │ 输出: responses, log_probs              │
     └──────────────────┬──────────────────────┘
                        ↓
  3. 计算参考策略概率 (可选)
     ┌─────────────────────────────────────────┐
     │ ref_policy_wg.compute_ref_log_prob()    │  ← Reference Policy
     │ 冻结的参考模型计算 log_prob             │
     │ 输出: ref_log_prob                      │
     └──────────────────┬──────────────────────┘
                        ↓
  4. 计算价值函数 (可选)
     ┌─────────────────────────────────────────┐
     │ critic_wg.compute_values()              │  ← Critic
     │ Critic 模型预测状态价值                  │
     │ 输出: values                            │
     └──────────────────┬──────────────────────┘
                        ↓
  5. 计算奖励分数
     ┌─────────────────────────────────────────┐
     │ reward_fn(batch) - RewardManager        │  ← Driver Process
     │ ┌─────────────────────────────────────┐ │
     │ │ data_source → 选择奖励函数           │ │
     │ │ "countdown" → countdown.compute_score│ │
     │ │ 验证模型输出 vs ground_truth         │ │
     │ └─────────────────────────────────────┘ │
     │ 输出: token_level_scores (0.0 或 1.0)  │
     └──────────────────┬──────────────────────┘
                        ↓
  6. 应用 KL 惩罚
     ┌─────────────────────────────────────────┐
     │ apply_kl_penalty()                      │  ← Driver Process
     │ rewards = scores - β * KL(π || π_ref)   │
     │ 输出: token_level_rewards               │
     └──────────────────┬──────────────────────┘
                        ↓
  7. 计算优势函数
     ┌─────────────────────────────────────────┐
     │ compute_advantage()                     │  ← Driver Process
     │ 使用 GAE (Generalized Advantage Est.)  │
     │ 输出: advantages                        │
     └──────────────────┬──────────────────────┘
                        ↓
  8. 更新 Critic (可选)
     ┌─────────────────────────────────────────┐
     │ critic_wg.update_critic()               │  ← Critic
     │ 最小化价值函数损失                       │
     │ Loss = MSE(values, returns)            │
     └──────────────────┬──────────────────────┘
                        ↓
  9. 更新 Actor
     ┌─────────────────────────────────────────┐
     │ actor_rollout_wg.update_actor()         │  ← Actor
     │ PPO Clipped Objective:                  │
     │ L = min(ratio*A, clip(ratio,1±ε)*A)    │
     │ ratio = π_new / π_old                  │
     └──────────────────┬──────────────────────┘
                        ↓
  10. 验证和保存 (定期)
     ┌─────────────────────────────────────────┐
     │ _validate() & _save_checkpoint()        │
     └─────────────────────────────────────────┘
```

### 关键步骤说明

| 步骤 | 执行位置 | 说明 |
|------|----------|------|
| 1. 加载数据 | Driver | 从 DataLoader 获取批次数据 |
| 2. 生成序列 | GPU Worker | Actor 模型推理生成 response |
| 3. 参考概率 | GPU Worker | 参考模型计算 KL 散度基准 |
| 4. 价值估计 | GPU Worker | Critic 预测状态价值 |
| 5. 奖励计算 | Driver | 根据 ground_truth 评分 |
| 6. KL 惩罚 | Driver | 防止策略偏离参考策略过远 |
| 7. 优势函数 | Driver | 计算每个动作的优势 |
| 8. 更新 Critic | GPU Worker | 训练价值网络 |
| 9. 更新 Actor | GPU Worker | PPO 策略梯度更新 |
| 10. 验证保存 | Driver | 定期评估和保存模型 |

---

## Worker分布式架构

```
┌──────────────────────────────────────────────────────────────────────────┐
│  Worker Group 架构 (基于 Ray)                                             │
└──────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  ResourcePoolManager                                                    │
│  - 管理 GPU 资源池                                                       │
│  - 分配 Worker 到不同的 GPU 节点                                         │
└─────────────────────────────────────────────────────────────────────────┘
                              ↓
        ┌─────────────────────┬─────────────────────┐
        ↓                     ↓                     ↓
┌───────────────────┐ ┌───────────────────┐ ┌──────────────────┐
│ ActorRolloutRef   │ │ Critic Worker     │ │ RewardModel      │
│ Worker Group      │ │ Group             │ │ Worker Group     │
│                   │ │                   │ │ (可选)           │
│ - Actor Model     │ │ - Critic Model    │ │ - RM Model       │
│ - Rollout (生成)  │ │ - Value 预测      │ │ - 模型评分       │
│ - Ref Policy      │ │ - Critic 训练     │ │                  │
│   (可选,冻结)     │ │                   │ │                  │
└─────────┬─────────┘ └─────────┬─────────┘ └────────┬─────────┘
          │                     │                    │
          ↓                     ↓                    ↓
┌────────────────────────────────────────────────────────────────┐
│  RayWorkerGroup                                                │
│  - 每个 WorkerGroup 管理多个 GPU 进程                           │
│  - 支持 FSDP 或 Megatron 并行策略                               │
│  - 通过 Ray RPC 与 Driver 通信                                  │
└────────────────────────────────────────────────────────────────┘
          │                     │                    │
          ↓                     ↓                    ↓
┌────────────────────────────────────────────────────────────────┐
│  Worker (FSDP or Megatron)                                     │
│  verl/workers/fsdp_workers.py or megatron_workers.py           │
│                                                                │
│  - ActorRolloutRefWorker:                                      │
│    * generate_sequences(): 生成文本                             │
│    * update_actor(): 更新策略模型                               │
│                                                                │
│  - CriticWorker:                                               │
│    * compute_values(): 计算状态价值                             │
│    * update_critic(): 更新价值网络                              │
│                                                                │
│  - RewardModelWorker:                                          │
│    * compute_rm_score(): 基于模型的奖励                         │
└────────────────────────────────────────────────────────────────┘
```

### 并行策略

#### FSDP (Fully Sharded Data Parallel)
- **文件**: `verl/workers/fsdp_workers.py`
- **适用**: 中小型模型 (< 7B)
- **特点**:
  - 参数分片存储在多个 GPU
  - 内存效率高
  - 通信开销较小

#### Megatron (Tensor Parallelism + Pipeline Parallelism)
- **文件**: `verl/workers/megatron_workers.py`
- **适用**: 大型模型 (> 7B)
- **特点**:
  - 张量并行切分模型层
  - 流水线并行切分模型深度
  - 支持超大规模训练

---

## 数据协议DataProto

```
┌──────────────────────────────────────────────────────────────────────────┐
│  DataProto - veRL 的核心数据结构                                          │
│  verl/protocol.py:165                                                    │
└──────────────────────────────────────────────────────────────────────────┘

DataProto
├── batch: TensorDict (GPU 张量)
│   ├── input_ids          # Tokenized prompt
│   ├── attention_mask     # Attention mask
│   ├── responses          # 生成的 response tokens
│   ├── old_log_probs      # 旧策略的 log 概率
│   ├── ref_log_prob       # 参考策略的 log 概率
│   ├── values             # Critic 预测的价值
│   ├── token_level_scores # 奖励分数
│   ├── token_level_rewards# 带 KL 惩罚的奖励
│   └── advantages         # 优势函数
│
├── non_tensor_batch: Dict (CPU 对象)
│   ├── data_source        # "countdown", "gsm8k", etc.
│   ├── reward_model
│   │   ├── style          # "rule" or "model"
│   │   └── ground_truth   # 真值数据
│   ├── prompt             # [{"role": "user", "content": "..."}]
│   └── extra_info         # 元信息
│
└── meta_info: Dict
    └── metrics            # 训练指标
```

### DataProto 设计理念

1. **batch (TensorDict)**
   - 存储 GPU 张量数据
   - 支持批处理操作
   - 高效的内存管理

2. **non_tensor_batch (Dict)**
   - 存储 Python 对象（无法张量化）
   - 如 data_source, ground_truth 等
   - 使用 numpy array (dtype=object)

3. **meta_info (Dict)**
   - 存储元信息和指标
   - 不参与计算
   - 用于日志和追踪

---

## 奖励计算流程

```
┌──────────────────────────────────────────────────────────────────────────┐
│  奖励计算流程                                                             │
└──────────────────────────────────────────────────────────────────────────┘

模型生成的文本
    ↓
┌─────────────────────────────────────────────────────────────┐
│ "<think>Let me solve...</think><answer>1+2*3</answer>"     │
└───────────────────────┬─────────────────────────────────────┘
                        ↓
            ┌───────────────────────┐
            │  RewardManager        │  (main_ppo.py:37)
            └───────────┬───────────┘
                        ↓
         读取 data_source 字段
                        ↓
            ┌───────────────────────┐
            │ _select_rm_score_fn() │  (main_ppo.py:24)
            └───────────┬───────────┘
                        ↓
        ┌───────────────┼───────────────┐
        ↓               ↓               ↓
┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│ countdown.  │ │ multiply.   │ │ gsm8k.      │
│ compute_    │ │ compute_    │ │ compute_    │
│ score()     │ │ score()     │ │ score()     │
└──────┬──────┘ └──────┬──────┘ └──────┬──────┘
       │               │               │
       └───────────────┼───────────────┘
                       ↓
          verl/utils/reward_score/{task}.py
                       ↓
        ┌──────────────────────────────┐
        │ 1. extract_solution()        │  提取 <answer> 标签
        │ 2. validate_equation()       │  验证格式和约束
        │ 3. evaluate_equation()       │  计算结果
        │ 4. 与 ground_truth 对比     │
        └──────────────┬───────────────┘
                       ↓
            ┌──────────────────┐
            │  返回奖励分数     │
            │  1.0 (正确)      │
            │  0.1 (格式正确)   │
            │  0.0 (错误)      │
            └──────────────────┘
```

### 奖励函数选择

**文件**: `verl/trainer/main_ppo.py:24-34`

```python
def _select_rm_score_fn(data_source):
    if data_source == 'openai/gsm8k':
        return gsm8k.compute_score
    elif data_source == 'lighteval/MATH':
        return math.compute_score
    elif "multiply" in data_source or "arithmetic" in data_source:
        return multiply.compute_score
    elif "countdown" in data_source:
        return countdown.compute_score
    else:
        raise NotImplementedError
```

### Countdown 奖励函数示例

**文件**: `verl/utils/reward_score/countdown.py:59`

```python
def compute_score(solution_str, ground_truth, ...):
    """
    Args:
        solution_str: 模型生成的完整文本
        ground_truth: {"target": 123, "numbers": [1,2,3,4,5,6]}

    Returns:
        float: 0.0, 0.1 (format_score), 或 1.0 (完全正确)
    """
    # 1. 提取 <answer>...</answer> 中的算式
    equation = extract_solution(solution_str)
    if equation is None:
        return 0.0

    # 2. 验证是否只使用给定的数字
    if not validate_equation(equation, ground_truth['numbers']):
        return 0.1  # 格式正确但数字使用错误

    # 3. 计算算式结果
    result = evaluate_equation(equation)

    # 4. 检查是否等于目标
    if abs(result - ground_truth['target']) < 1e-5:
        return 1.0  # 完全正确
    else:
        return 0.1  # 格式正确但答案错误
```

---

## 文件结构映射

```
verl/
├── trainer/
│   ├── main_ppo.py              # 入口点, RewardManager
│   ├── ppo/
│   │   ├── ray_trainer.py       # RayPPOTrainer 核心训练循环
│   │   └── core_algos.py        # PPO 算法实现
│   └── config/
│       └── ppo_trainer.yaml     # Hydra 配置文件
│
├── workers/
│   ├── fsdp_workers.py          # FSDP 后端的 Worker 实现
│   │   ├── ActorRolloutRefWorker
│   │   ├── CriticWorker
│   │   └── RewardModelWorker
│   └── megatron_workers.py      # Megatron 后端的 Worker 实现
│
├── single_controller/
│   └── ray/                     # Ray 分布式协调
│       ├── base.py              # RayWorkerGroup
│       └── resource_pool.py     # RayResourcePool
│
├── utils/
│   ├── reward_score/            # 奖励函数
│   │   ├── countdown.py
│   │   ├── multiply.py
│   │   ├── gsm8k.py
│   │   └── math.py
│   └── tracking.py              # 日志和追踪
│
├── protocol.py                  # DataProto 数据协议
│
└── models/                      # 模型实现
    ├── transformers/            # HF 模型集成
    │   ├── llama.py
    │   └── qwen2.py
    └── llama/megatron/          # Megatron 并行实现

examples/
├── data_preprocess/             # 数据预处理脚本
│   ├── countdown.py
│   ├── multiply.py
│   ├── gsm8k.py
│   └── math_dataset.py
│
└── ppo_trainer/                 # 训练配置脚本
    ├── qwen/
    ├── deepseek/
    └── gemma/

scripts/
└── train_tiny_zero.sh          # 训练启动脚本
```

---

## 完整使用流程

### 1. 环境准备

```bash
# 创建环境
conda create -n zero python=3.9
conda activate zero

# 安装依赖
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip3 install vllm==0.6.3
pip3 install ray
pip install -e .
pip3 install flash-attn --no-build-isolation
pip install wandb IPython matplotlib
```

### 2. 数据预处理

```bash
# Countdown 任务（基础模型）
python ./examples/data_preprocess/countdown.py \
    --local_dir ~/data/countdown \
    --template_type base

# Countdown 任务（指令模型）
python ./examples/data_preprocess/countdown.py \
    --local_dir ~/data/countdown-instruct \
    --template_type qwen-instruct
```

### 3. 配置训练参数

```bash
# 设置环境变量
export N_GPUS=1                              # GPU 数量
export BASE_MODEL=Qwen/Qwen2.5-0.5B          # 基础模型路径
export DATA_DIR=~/data/countdown             # 数据集路径
export ROLLOUT_TP_SIZE=1                     # Rollout 张量并行大小
export EXPERIMENT_NAME=countdown-qwen2.5-0.5b
export VLLM_ATTENTION_BACKEND=XFORMERS      # vLLM 后端
```

### 4. 启动训练

```bash
bash ./scripts/train_tiny_zero.sh
```

训练脚本会：
1. 调用 `verl.trainer.main_ppo` (Hydra 入口)
2. 初始化 Ray 集群
3. 创建 Worker Groups
4. 启动 `RayPPOTrainer.fit()` 训练循环

### 5. 训练流程

```
启动脚本
    ↓
verl.trainer.main_ppo (Hydra 入口)
    ↓
初始化 Ray 集群
    ↓
创建 ResourcePoolManager
    ↓
初始化 Worker Groups
    ├── ActorRolloutRef Worker Group
    ├── Critic Worker Group (可选)
    └── RefPolicy Worker Group (可选)
    ↓
创建 RewardManager
    ↓
RayPPOTrainer.fit()
    ↓
PPO 训练循环 (如前所述)
    ├── 生成序列
    ├── 计算奖励
    ├── 更新模型
    └── 验证和保存
```

### 6. 监控训练

训练指标会自动记录到：
- **W&B**: 如果配置了 `wandb`
- **TensorBoard**: 如果配置了 `tensorboard`
- **控制台输出**: 实时打印关键指标

### 7. 保存和加载

```bash
# 模型自动保存到
{experiment_name}/checkpoints/step_{global_steps}/

# 加载 checkpoint
export BASE_MODEL=path/to/checkpoint
bash ./scripts/train_tiny_zero.sh
```

---

## 添加新任务

要添加新的强化学习任务，需要：

### 1. 创建数据预处理脚本

**文件**: `examples/data_preprocess/my_task.py`

```python
def make_prefix(example):
    # 生成问题 prompt
    return f"Solve this problem: {example['question']}"

def make_map_fn(split):
    def process_fn(example, idx):
        question = make_prefix(example)
        solution = example['answer']

        data = {
            "data_source": "my_task",  # 唯一标识
            "prompt": [{
                "role": "user",
                "content": question
            }],
            "ability": "reasoning",
            "reward_model": {
                "style": "rule",
                "ground_truth": solution
            },
            "extra_info": {
                'split': split,
                'index': idx
            }
        }
        return data
    return process_fn

# 加载数据集并转换
dataset = load_dataset("my_dataset")
train_dataset = dataset['train'].map(
    function=make_map_fn('train'),
    with_indices=True
)
```

### 2. 实现奖励函数

**文件**: `verl/utils/reward_score/my_task.py`

```python
def extract_solution(solution_str):
    """提取模型输出中的答案"""
    # 提取 <answer>...</answer>
    match = re.search(r'<answer>(.*?)</answer>', solution_str)
    if match:
        return match.group(1).strip()
    return None

def compute_score(solution_str, ground_truth, ...):
    """
    Args:
        solution_str: 模型生成的文本
        ground_truth: 正确答案

    Returns:
        float: 奖励分数 (0.0 ~ 1.0)
    """
    answer = extract_solution(solution_str)
    if answer is None:
        return 0.0

    # 比较答案
    if answer == ground_truth:
        return 1.0
    else:
        return 0.0
```

### 3. 注册奖励函数

**文件**: `verl/trainer/main_ppo.py`

```python
# 在文件开头导入
from verl.utils.reward_score import my_task

# 在 _select_rm_score_fn 中添加
def _select_rm_score_fn(data_source):
    # ... 现有代码 ...
    elif "my_task" in data_source:
        return my_task.compute_score
    else:
        raise NotImplementedError
```

### 4. 运行训练

```bash
# 预处理数据
python examples/data_preprocess/my_task.py --local_dir ~/data/my_task

# 设置环境变量
export DATA_DIR=~/data/my_task

# 启动训练
bash ./scripts/train_tiny_zero.sh
```

---

## 核心设计理念

1. **统一数据协议 (DataProto)**
   - 所有组件间使用标准化的数据格式
   - 分离张量数据和非张量数据
   - 支持高效的批处理和并行

2. **分布式 Worker 架构**
   - 基于 Ray 的分布式协调
   - 灵活的资源管理
   - 支持多种并行策略 (FSDP, Megatron)

3. **模块化奖励系统**
   - 通过 `data_source` 字段自动路由
   - 支持规则奖励和模型奖励
   - 易于扩展新任务

4. **灵活的并行策略**
   - FSDP: 适合中小型模型
   - Megatron: 适合大型模型
   - 支持混合并行

5. **可扩展性**
   - 易于添加新任务
   - 支持自定义 Worker
   - 插件化的奖励函数

---

## 常见问题

### Q1: 如何处理 OOM 错误？

**A**: 在训练脚本中添加梯度检查点：

```bash
bash ./scripts/train_tiny_zero.sh \
    critic.model.enable_gradient_checkpointing=True
```

### Q2: 如何调整训练超参数？

**A**: 修改 `verl/trainer/config/ppo_trainer.yaml` 或通过命令行覆盖：

```bash
bash ./scripts/train_tiny_zero.sh \
    algorithm.kl_ctrl.kl_coef=0.1 \
    trainer.total_epochs=5
```

### Q3: 如何使用多 GPU 训练？

**A**: 设置 `N_GPUS` 和 `ROLLOUT_TP_SIZE`：

```bash
export N_GPUS=2              # 使用 2 个 GPU
export ROLLOUT_TP_SIZE=2     # 张量并行度为 2
```

### Q4: 如何更改模型并行策略？

**A**: 在配置文件中修改 `strategy`：

```yaml
actor_rollout_ref:
  actor:
    strategy: fsdp  # 或 megatron
```

---

## 参考资源

- **veRL 文档**: [官方文档链接]
- **PPO 论文**: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- **Ray 文档**: https://docs.ray.io/
- **FSDP 文档**: https://pytorch.org/docs/stable/fsdp.html
- **Megatron-LM**: https://github.com/NVIDIA/Megatron-LM

---

## 许可证

本文档基于 veRL 框架代码生成，遵循 Apache 2.0 许可证。

---

**最后更新**: 2025-12-11