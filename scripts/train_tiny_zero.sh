#!/bin/bash

# ============================================
# 配置区域 - 根据你的环境修改这些路径
# ============================================
BASE_MODEL="root/autodl-tmp/models/Qwen2.5-0.5B" # 模型路径（HuggingFace 或本地路径）
DATA_DIR="root/autodl-tmp/data/countdown"        # 数据目录
N_GPUS=1                                         # GPU 数量
ROLLOUT_TP_SIZE=1                                # 张量并行大小
EXPERIMENT_NAME="countdown-qwen2.5-0.5b"         # 实验名称
PROJECT_NAME="TinyZero"                          # wandb 项目名称

# wandb 配置（填入你的 API Key）
export WANDB_API_KEY="1230cbb4c2170a6b2b3c77a7fe41f721e8ea78a9"
# export WANDB_ENTITY="your-username"    # 可选：指定用户名或团队名

# vLLM 配置
export VLLM_ATTENTION_BACKEND=XFORMERS

# ============================================
# 以下内容一般不需要修改
# ============================================

python3 -m verl.trainer.main_ppo \
    data.train_files=$DATA_DIR/train.parquet \
    data.val_files=$DATA_DIR/test.parquet \
    data.train_batch_size=256 \
    data.val_batch_size=1312 \
    data.max_prompt_length=256 \
    data.max_response_length=1024 \
    actor_rollout_ref.model.path=$BASE_MODEL \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size=8 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP_SIZE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=4 \
    critic.optim.lr=1e-5 \
    critic.model.path=$BASE_MODEL \
    critic.ppo_micro_batch_size=8 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.logger=['wandb'] \
    +trainer.val_before_train=False \
    trainer.default_hdfs_dir=null \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=100 \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.total_epochs=15 2>&1 | tee verl_demo.log
