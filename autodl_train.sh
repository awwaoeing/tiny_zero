#!/bin/bash
# AutoDL 训练启动脚本
# 在 AutoDL 服务器上运行此脚本

set -e  # 遇到错误立即退出

echo "======================================"
echo "  TinyZero Training on AutoDL"
echo "======================================"
echo ""

# ============ 配置区域 ============
# 模型和数据路径
export BASE_MODEL=/root/autodl-tmp/models/Qwen2.5-3B
export DATA_DIR=/root/autodl-tmp/data/countdown

# GPU 配置（根据你租用的实例修改）
export N_GPUS=2  # 1 = 单 GPU, 2 = 双 GPU
export ROLLOUT_TP_SIZE=2  # 与 N_GPUS 保持一致

# 实验名称（自动添加时间戳）
export EXPERIMENT_NAME=countdown-qwen2.5-3b-$(date +%Y%m%d-%H%M)

# vLLM 后端
export VLLM_ATTENTION_BACKEND=XFORMERS
# ==================================

echo "📋 训练配置："
echo "  - 模型: ${BASE_MODEL}"
echo "  - 数据: ${DATA_DIR}"
echo "  - GPU 数量: ${N_GPUS}"
echo "  - 实验名称: ${EXPERIMENT_NAME}"
echo ""

# 检查模型是否存在
if [ ! -d "${BASE_MODEL}" ]; then
    echo "❌ 错误：模型不存在 ${BASE_MODEL}"
    echo ""
    echo "请先下载模型："
    echo "  cd /root/autodl-tmp && mkdir -p models"
    echo "  pip install huggingface-hub"
    echo "  export HF_ENDPOINT=https://hf-mirror.com"
    echo "  huggingface-cli download Qwen/Qwen2.5-3B --local-dir ${BASE_MODEL}"
    exit 1
fi

# 检查数据是否存在
if [ ! -f "${DATA_DIR}/train.parquet" ] || [ ! -f "${DATA_DIR}/test.parquet" ]; then
    echo "❌ 错误：数据不存在 ${DATA_DIR}"
    echo ""
    echo "请先生成数据："
    echo "  mkdir -p ${DATA_DIR}"
    echo "  python examples/data_preprocess/countdown.py --local_dir ${DATA_DIR}"
    exit 1
fi

# 检查依赖
echo "🔍 检查依赖..."
python3 -c "import vllm" 2>/dev/null || {
    echo "❌ vllm 未安装，运行: pip install vllm==0.6.3"
    exit 1
}
python3 -c "import ray" 2>/dev/null || {
    echo "❌ ray 未安装，运行: pip install ray"
    exit 1
}
echo "✅ 依赖检查通过"
echo ""

# 清理之前的 Ray 进程
echo "🧹 清理旧的 Ray 进程..."
ray stop > /dev/null 2>&1 || true
sleep 2

# 显示 GPU 状态
echo "🎮 GPU 状态："
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
echo ""

# 询问是否继续
read -p "确认开始训练？(y/n) " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 0
fi

echo ""
echo "🚀 开始训练..."
echo "日志文件: verl_demo.log"
echo "可使用 'tail -f verl_demo.log' 查看实时日志"
echo ""
echo "按 Ctrl+C 停止训练（或使用 tmux 后台运行）"
echo ""

# 启动训练
bash ./scripts/train_tiny_zero.sh
