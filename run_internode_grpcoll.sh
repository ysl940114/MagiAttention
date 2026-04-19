#!/bin/bash
# =============================================================================
# MagiAttention Internode Group Collective 测试脚本
#
# 使用方法:
#   Node0 (master, 10.83.77.77):  bash run_internode_grpcoll.sh 0
#   Node1 (10.83.73.161):         bash run_internode_grpcoll.sh 1
#
# 两个节点都需要同时运行（先跑 Node1 再跑 Node0 也行，会自动 rendezvous）
# =============================================================================

set -e

NODE_RANK=${1:?"Usage: $0 <node_rank: 0 or 1>"}

# ---- 配置 ----
MAGI_DIR=/ytech_m2v4_hdd/yangsile/aio_moe/moe_latent/online/baseline/torchtitan/MagiAttention
MASTER_ADDR=10.83.77.77
MASTER_PORT=23471
NNODES_VAL=2
NPROC_PER_NODE_VAL=8

# 测试参数（可调）
NUM_TOKENS=4096
HIDDEN_SIZE=8192

# ---- 一次性修复: triton cuda.h symlink（首次运行需要，已存在会跳过） ----
TRITON_INC=/usr/local/lib/python3.12/dist-packages/triton/backends/nvidia/include
if [ ! -f "$TRITON_INC/cuda.h" ]; then
    echo "[setup] Creating triton cuda.h symlink..."
    mkdir -p "$TRITON_INC"
    ln -sf /usr/local/cuda/include/cuda.h "$TRITON_INC/cuda.h"
fi

# ---- 环境变量 ----
export PATH=/usr/local/cuda/bin:$PATH
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export PYTHONPATH=$MAGI_DIR:$PYTHONPATH
export OMP_NUM_THREADS=1

# MagiAttention setup_dist_env 需要（读 env var，不读 torchrun CLI）
export NNODES=$NNODES_VAL
export NPROC_PER_NODE=$NPROC_PER_NODE_VAL

# NCCL（关键修复：禁用 ECE + 明确 HCA/GID，解决 NVSHMEM 内部 NCCL 传输卡死到 0.01 GB/s）
export NCCL_IB_DISABLE=0
export NCCL_IB_ECE_ENABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5
export NCCL_SOCKET_IFNAME=bond0

# NVSHMEM RoCE 配置
export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=bond0
export NVSHMEM_IB_ADDR_FAMILY=AF_INET
export NVSHMEM_IB_ADDR_RANGE=0.0.0.0/0
export NVSHMEM_IB_GID_INDEX=3
export NVSHMEM_HCA_LIST=mlx5_10,mlx5_11,mlx5_12,mlx5_13,mlx5_14,mlx5_15,mlx5_16,mlx5_17
export NVSHMEM_IB_TRAFFIC_CLASS=128

# ---- 启动 ----
cd $MAGI_DIR

LOG=/tmp/internode_grpcoll_n${NODE_RANK}.log
echo "[launch] NODE_RANK=$NODE_RANK MASTER=$MASTER_ADDR:$MASTER_PORT"
echo "[launch] num_tokens=$NUM_TOKENS hidden_size=$HIDDEN_SIZE"
echo "[launch] log: $LOG"
echo ""

torchrun \
    --nproc_per_node=$NPROC_PER_NODE_VAL \
    --nnodes=$NNODES_VAL \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    $MAGI_DIR/exps/grpcoll/test_internode_grpcoll.py \
    --num-tokens $NUM_TOKENS \
    --hidden_size $HIDDEN_SIZE \
    2>&1 | tee $LOG

# ---- 打印关键结果 ----
echo ""
echo "========== Test Results =========="
grep -E 'Passed|Failed|Best' $LOG | head -20 || true
