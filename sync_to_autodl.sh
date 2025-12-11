#!/bin/bash
# 同步本地代码到 AutoDL 服务器

# ============ 配置区域 ============
# 修改为你的 AutoDL 服务器信息
REMOTE_HOST="root@connect.westb.seetacloud.com"
REMOTE_PORT="12345"  # 修改为你的端口
REMOTE_DIR="/root/autodl-tmp/TinyZero"
# ==================================

echo "🚀 开始同步到 AutoDL..."
echo "目标: ${REMOTE_HOST}:${REMOTE_DIR}"
echo ""

# 检查是否能连接
if ! ssh -p ${REMOTE_PORT} -o ConnectTimeout=5 ${REMOTE_HOST} "echo 'connected'" > /dev/null 2>&1; then
    echo "❌ 无法连接到 AutoDL 服务器"
    echo "请检查："
    echo "  1. AutoDL 实例是否开机"
    echo "  2. REMOTE_HOST 和 REMOTE_PORT 是否正确"
    echo "  3. SSH 密钥是否配置正确"
    exit 1
fi

echo "✅ 连接成功"
echo ""

# 如果远程目录不存在，创建它
ssh -p ${REMOTE_PORT} ${REMOTE_HOST} "mkdir -p ${REMOTE_DIR}"

# 同步代码
echo "📦 正在同步文件..."
rsync -avz --progress \
    -e "ssh -p ${REMOTE_PORT}" \
    --exclude='.git' \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    --exclude='checkpoints/' \
    --exclude='*.log' \
    --exclude='verl_demo.log' \
    --exclude='wandb/' \
    --exclude='data/' \
    --exclude='models/' \
    --exclude='.DS_Store' \
    --exclude='*.egg-info' \
    --exclude='build/' \
    --exclude='dist/' \
    ./ ${REMOTE_HOST}:${REMOTE_DIR}/

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ 同步完成！"
    echo ""
    echo "下一步："
    echo "  1. SSH 登录: ssh -p ${REMOTE_PORT} ${REMOTE_HOST}"
    echo "  2. 进入目录: cd ${REMOTE_DIR}"
    echo "  3. 启动训练: ./autodl_train.sh"
else
    echo ""
    echo "❌ 同步失败"
    exit 1
fi
