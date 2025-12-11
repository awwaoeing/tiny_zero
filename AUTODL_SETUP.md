# AutoDL 训练指南

## 🎯 工作流程：本地开发 → AutoDL 训练

```
Mac 本地机器           →    AutoDL GPU 服务器
├── 修改代码                ├── 安装环境
├── 调试脚本                ├── 下载模型/数据
└── 同步到远程              └── 运行训练
```

---

## 📋 硬件配置推荐

### 方案 1：小模型测试（Qwen2.5-0.5B/1.5B）
- **GPU**: 1x RTX 3090 (24GB)
- **成本**: ~2元/小时
- **训练时间**: 4-6小时

### 方案 2：完整训练（Qwen2.5-3B）✅ 推荐
- **GPU**: 2x RTX 3090 或 1x A100 (40GB)
- **成本**: ~3-5元/小时
- **训练时间**: 6-10小时
- **总成本**: 20-30元

---

## 🚀 第一部分：AutoDL 服务器配置（首次运行）

### 步骤 1：创建 AutoDL 实例

1. 登录 AutoDL
2. 选择镜像：`PyTorch 2.1.0` / `Python 3.10` / `CUDA 12.1`
3. 选择 GPU 配置
4. 开机

### 步骤 2：配置 SSH（用于文件同步）

在 AutoDL 控制台复制 SSH 命令，例如：
```bash
ssh -p 12345 root@connect.westb.seetacloud.com
```

**本地配置 SSH 快捷方式**（可选但推荐）：
```bash
# 编辑本地 ~/.ssh/config
vim ~/.ssh/config

# 添加：
Host autodl
    HostName connect.westb.seetacloud.com
    Port 12345
    User root
```

之后可以直接使用：`ssh autodl`

### 步骤 3：AutoDL 环境安装

登录 AutoDL 服务器后运行：

```bash
# 进入工作目录
cd /root/autodl-tmp

# 安装依赖
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip3 install vllm==0.6.3
pip3 install ray
pip3 install flash-attn --no-build-isolation
pip install wandb matplotlib datasets

# 配置 Hugging Face 镜像（加速下载）
export HF_ENDPOINT=https://hf-mirror.com
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc
```

### 步骤 4：下载模型

```bash
cd /root/autodl-tmp
mkdir -p models

# 安装下载工具
pip install huggingface-hub

# 下载 Qwen2.5-3B
huggingface-cli download Qwen/Qwen2.5-3B --local-dir /root/autodl-tmp/models/Qwen2.5-3B
```

### 步骤 5：准备数据集

```bash
# 先同步项目代码（见下方「同步方法」）
cd /root/autodl-tmp/TinyZero

# 运行数据预处理
mkdir -p /root/autodl-tmp/data/countdown
python examples/data_preprocess/countdown.py \
    --local_dir /root/autodl-tmp/data/countdown \
    --train_size 327680 \
    --test_size 1024
```

---

## 💻 第二部分：本地开发和同步

### 方法 1：rsync 同步（推荐 ✅）

**创建同步脚本**（在本地项目根目录）：

```bash
# 文件：sync_to_autodl.sh
#!/bin/bash

# AutoDL 服务器配置
REMOTE_HOST="root@connect.westb.seetacloud.com"
REMOTE_PORT="12345"
REMOTE_DIR="/root/autodl-tmp/TinyZero"

# 同步代码（排除大文件）
rsync -avz --progress \
    -e "ssh -p ${REMOTE_PORT}" \
    --exclude='.git' \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    --exclude='checkpoints/' \
    --exclude='*.log' \
    --exclude='wandb/' \
    --exclude='data/' \
    --exclude='models/' \
    ./ ${REMOTE_HOST}:${REMOTE_DIR}/

echo "✅ 同步完成！"
```

**使用方法**：
```bash
chmod +x sync_to_autodl.sh
./sync_to_autodl.sh
```

### 方法 2：Git 同步（适合团队协作）

```bash
# 本地提交
git add .
git commit -m "Update training script"
git push

# AutoDL 服务器拉取
ssh autodl
cd /root/autodl-tmp/TinyZero
git pull
```

### 方法 3：scp 手动同步单个文件

```bash
# 同步单个文件
scp -P 12345 scripts/train_tiny_zero.sh root@connect.westb.seetacloud.com:/root/autodl-tmp/TinyZero/scripts/

# 同步整个目录
scp -P 12345 -r examples/ root@connect.westb.seetacloud.com:/root/autodl-tmp/TinyZero/
```

---

## 🎯 第三部分：启动训练

### 创建训练启动脚本

在本地创建 `autodl_train.sh`：

```bash
#!/bin/bash
# 文件：autodl_train.sh

# 模型和数据路径
export BASE_MODEL=/root/autodl-tmp/models/Qwen2.5-3B
export DATA_DIR=/root/autodl-tmp/data/countdown

# GPU 配置
export N_GPUS=2  # 根据你的实例调整
export ROLLOUT_TP_SIZE=2

# 实验配置
export EXPERIMENT_NAME=countdown-qwen2.5-3b-$(date +%Y%m%d-%H%M)
export VLLM_ATTENTION_BACKEND=XFORMERS

# 启动训练
bash ./scripts/train_tiny_zero.sh
```

### 在 AutoDL 上运行

```bash
# SSH 登录
ssh autodl

# 进入项目目录
cd /root/autodl-tmp/TinyZero

# 后台运行训练（使用 tmux 防止断线）
tmux new -s tinyzero
chmod +x autodl_train.sh
./autodl_train.sh

# 按 Ctrl+B 然后按 D 断开 tmux
# 重新连接：tmux attach -t tinyzero
```

---

## 📊 监控训练

### 1. 查看实时日志
```bash
ssh autodl
cd /root/autodl-tmp/TinyZero
tail -f verl_demo.log
```

### 2. 查看 wandb 面板
- 访问：https://wandb.ai/your-username/TinyZero
- 关键指标：`train/reward_mean`, `val/reward_mean`

### 3. 检查 GPU 占用
```bash
ssh autodl
watch -n 1 nvidia-smi
```

---

## ⚠️ 常见问题

### 1. CUDA OOM（显存不足）

编辑本地的 `scripts/train_tiny_zero.sh`，添加：
```bash
critic.model.enable_gradient_checkpointing=True \
```

然后重新同步到 AutoDL。

### 2. 端口占用（Ray 错误）

在 AutoDL 上运行：
```bash
ray stop
pkill -9 ray
```

### 3. 同步太慢

使用 AutoDL 的文件管理功能，或者压缩后传输：
```bash
# 本地压缩
tar -czf tinyzero.tar.gz --exclude='.git' .

# 上传
scp -P 12345 tinyzero.tar.gz root@connect.westb.seetacloud.com:/root/autodl-tmp/

# AutoDL 解压
ssh autodl
cd /root/autodl-tmp
tar -xzf tinyzero.tar.gz -C TinyZero
```

### 4. 下载模型/数据慢

**方案 A**：使用 AutoDL 的数据集功能
- 在控制台选择「公共数据集」搜索 Qwen 模型

**方案 B**：使用国内镜像
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

---

## 💾 结果回传（从 AutoDL 下载）

### 下载检查点
```bash
# 从 AutoDL 下载到本地
scp -P 12345 -r root@connect.westb.seetacloud.com:/root/autodl-tmp/TinyZero/checkpoints ./
```

### 下载日志
```bash
scp -P 12345 root@connect.westb.seetacloud.com:/root/autodl-tmp/TinyZero/verl_demo.log ./
```

---

## 🔧 开发技巧

### 1. 本地测试数据处理
```bash
# 在 Mac 上生成小数据集测试
python examples/data_preprocess/countdown.py \
    --local_dir ~/data/countdown_test \
    --num_samples 100 \
    --train_size 80 \
    --test_size 20
```

### 2. 修改训练参数

编辑 `scripts/train_tiny_zero.sh`：
```bash
# 学习率
actor_rollout_ref.actor.optim.lr=1e-6
critic.optim.lr=1e-5

# 批次大小
data.train_batch_size=256

# 训练轮数
trainer.total_epochs=15

# 保存频率
trainer.save_freq=100
```

### 3. 快速迭代
```bash
# 本地修改代码
vim examples/data_preprocess/countdown.py

# 同步
./sync_to_autodl.sh

# 远程执行
ssh autodl "cd /root/autodl-tmp/TinyZero && python examples/data_preprocess/countdown.py --local_dir /root/autodl-tmp/data/countdown"
```

---

## 📁 完整目录结构

### 本地（Mac）
```
/Users/charles_chx/llm_project/TinyZero/
├── verl/                  # 核心代码
├── examples/              # 数据处理脚本
├── scripts/               # 训练脚本
├── sync_to_autodl.sh      # 同步脚本 ⭐
└── autodl_train.sh        # 启动脚本 ⭐
```

### 远程（AutoDL）
```
/root/autodl-tmp/
├── TinyZero/              # 项目代码（同步自本地）
├── models/
│   └── Qwen2.5-3B/       # 下载的模型
├── data/
│   └── countdown/        # 训练数据
└── checkpoints/          # 训练检查点
```

---

## 💡 工作流程总结

```bash
# 1. 本地修改代码
vim scripts/train_tiny_zero.sh

# 2. 同步到 AutoDL
./sync_to_autodl.sh

# 3. SSH 登录启动训练
ssh autodl
cd /root/autodl-tmp/TinyZero
tmux new -s train
./autodl_train.sh

# 4. 查看日志
tail -f verl_demo.log

# 5. 训练完成后下载结果
scp -P 12345 -r root@xxx:/root/autodl-tmp/TinyZero/checkpoints ./
```

---

## 🎯 预期结果

- **Epoch 1-3**: 学习格式，生成标签
- **Epoch 5-8**: 准确率提升到 20-40%
- **Epoch 10-15**: 准确率达到 60-80%，出现推理能力

---

## 💰 省钱技巧

1. **开发时先关机**：在本地调试好再上传
2. **使用小数据集**：先用 1000 样本测试流程
3. **关闭 wandb**：改用本地日志
4. **及时关机**：训练完立即关机

---

## 📞 需要帮助？

- GitHub Issues: https://github.com/Jiayi-Pan/TinyZero/issues
- 原始项目: https://github.com/deepseek-ai/DeepSeek-R1
