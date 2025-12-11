# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

TinyZero is a reproduction of DeepSeek R1 Zero for countdown and multiplication tasks, built on the veRL (Volcano Engine Reinforcement Learning) framework. It enables base language models (3B+) to develop self-verification and reasoning abilities through reinforcement learning.

## Common Commands

### Installation
```bash
conda create -n zero python=3.9
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip3 install vllm==0.6.3
pip3 install ray
pip install -e .
pip3 install flash-attn --no-build-isolation
pip install wandb IPython matplotlib
```

### Data Preparation
```bash
# Countdown task (base model)
python ./examples/data_preprocess/countdown.py --local_dir {path_to_dataset}

# Countdown task (instruct model with chat template)
python examples/data_preprocess/countdown.py --template_type=qwen-instruct --local_dir={path_to_dataset}
```

### Training
```bash
# Set environment variables first
export N_GPUS=1  # or 2 for 3B+ models
export BASE_MODEL={path_to_model}
export DATA_DIR={path_to_dataset}
export ROLLOUT_TP_SIZE=1  # or 2 for 3B+ models
export EXPERIMENT_NAME=countdown-qwen2.5-0.5b
export VLLM_ATTENTION_BACKEND=XFORMERS

# Run training
bash ./scripts/train_tiny_zero.sh
```

For OOM issues, add `critic.model.enable_gradient_checkpointing=True` to the training script.

### Code Formatting
```bash
bash ./scripts/format.sh  # Uses yapf with Google style, 120 column limit
```

### Running Tests
```bash
pip install pytest yapf
pytest tests/
```

## Architecture

### Core Framework (verl/)

- **trainer/**: PPO training orchestration
  - `main_ppo.py`: Entry point using Hydra config (`verl.trainer.main_ppo`)
  - `ppo/ray_trainer.py`: Ray-based distributed PPO trainer with `RayPPOTrainer` and `ResourcePoolManager`
  - `config/`: Hydra YAML configs (ppo_trainer.yaml, ppo_megatron_trainer.yaml)

- **workers/**: Distributed worker implementations
  - `fsdp_workers.py`: FSDP-based workers (ActorRolloutRefWorker, CriticWorker, RewardModelWorker)
  - `megatron_workers.py`: Megatron-based workers for larger scale training
  - Subdirs: actor/, critic/, reward_model/, rollout/, sharding_manager/

- **single_controller/**: Ray-based distributed coordination
  - Manages worker groups and resource pools across nodes
  - Supports both FSDP and Megatron backends

- **utils/reward_score/**: Task-specific reward functions
  - `countdown.py`, `multiply.py`, `gsm8k.py`, `math.py`
  - Each implements `compute_score(solution_str, ground_truth)` for rule-based rewards

- **models/**: Model implementations and utilities
  - transformers/: Llama, Qwen2 with monkey patches
  - llama/megatron/: Megatron parallel implementations

- **protocol.py**: DataProto class for handling batched data across workers

### Examples (examples/)

- **data_preprocess/**: Dataset generation scripts (countdown.py, multiply.py, gsm8k.py)
- **ppo_trainer/**: Training scripts for various models (Qwen, DeepSeek, Gemma)
- **grpo_trainer/**: GRPO (Group Relative Policy Optimization) examples

### Key Patterns

1. **Reward Functions**: Located in `verl/utils/reward_score/`. The `RewardManager` in `main_ppo.py` selects the appropriate scoring function based on `data_source` field.

2. **Prompt Templates**: Data preprocessing scripts define prompt templates. For countdown, there's `base` (any model) and `qwen-instruct` (chat format).

3. **Worker Strategies**: Training supports both `fsdp` and `megatron` strategies, configured via Hydra.

4. **Expected Response Format**: Models should output thinking in `<think>...</think>` tags and final answers in `<answer>...</answer>` tags.