#!/bin/bash
# =============================================================================
# MagiAttention Internode Group Collective 测试脚本 (mpirun 版本)
#
# 使用方法: 在 master 节点上执行一次即可，mpirun 会自动 ssh 到 hostfile 其他节点
#   bash run_internode_grpcoll_mpi.sh
# =============================================================================

set -e

# ---- 配置 ----
MAGI_DIR=/ytech_m2v4_hdd/yangsile/aio_moe/moe_latent/online/baseline/torchtitan/MagiAttention
HOSTFILE=${HOSTFILE:-/etc/mpi/hostfile}
NP=${NP:-16}
MASTER_ADDR=${MASTER_ADDR:-10.83.77.77}
MASTER_PORT=${MASTER_PORT:-23471}
NNODES_VAL=${NNODES_VAL:-2}
NPROC_PER_NODE_VAL=${NPROC_PER_NODE_VAL:-8}

# 测试参数
NUM_TOKENS=${NUM_TOKENS:-4096}
HIDDEN_SIZE=${HIDDEN_SIZE:-8192}

# OpenMPI 路径（hpcx 自带的 OpenMPI，需要 OPAL_PREFIX）
export OPAL_PREFIX=/opt/hpcx/ompi
MPIRUN=$OPAL_PREFIX/bin/mpirun

# ---- 一次性修复: triton cuda.h symlink ----
setup_triton_on_host() {
    local host=$1
    ssh -o StrictHostKeyChecking=no "$host" "
        TRITON_INC=/usr/local/lib/python3.12/dist-packages/triton/backends/nvidia/include
        if [ ! -f \"\$TRITON_INC/cuda.h\" ]; then
            mkdir -p \"\$TRITON_INC\"
            ln -sf /usr/local/cuda/include/cuda.h \"\$TRITON_INC/cuda.h\"
            echo \"[setup] $host: symlink created\"
        fi
    " 2>/dev/null || true
}

TRITON_INC=/usr/local/lib/python3.12/dist-packages/triton/backends/nvidia/include
if [ ! -f "$TRITON_INC/cuda.h" ]; then
    echo "[setup] Creating triton cuda.h symlink on master..."
    mkdir -p "$TRITON_INC"
    ln -sf /usr/local/cuda/include/cuda.h "$TRITON_INC/cuda.h"
fi
if [ -f "$HOSTFILE" ]; then
    for host in $(awk '{print $1}' "$HOSTFILE" | grep -v '^$'); do
        setup_triton_on_host "$host"
    done
fi

cd $MAGI_DIR

LOG=/tmp/internode_grpcoll_mpi.log
echo "[launch] mpirun=$MPIRUN NP=$NP hostfile=$HOSTFILE master=$MASTER_ADDR:$MASTER_PORT"
echo "[launch] num_tokens=$NUM_TOKENS hidden_size=$HIDDEN_SIZE"
echo "[launch] log: $LOG"
echo ""

# ---- mpirun 启动 ----
$MPIRUN \
    --allow-run-as-root \
    --mca orte_abort_on_non_zero_status 1 \
    -np $NP \
    -hostfile $HOSTFILE \
    -bind-to none -map-by slot \
    --mca btl tcp,self \
    --mca btl_tcp_if_include bond0 \
    --mca oob_tcp_if_include bond0 \
    --mca btl_openib_allow_ib 0 \
    --mca pml ob1 \
    --mca coll_ucc_enable 0 \
    -x OPAL_PREFIX=$OPAL_PREFIX \
    -x PATH=/opt/hpcx/ompi/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    -x LD_LIBRARY_PATH \
    -x PYTHONPATH=$MAGI_DIR \
    -x OMP_NUM_THREADS=1 \
    -x NNODES=$NNODES_VAL \
    -x NPROC_PER_NODE=$NPROC_PER_NODE_VAL \
    -x MASTER_ADDR=$MASTER_ADDR \
    -x MASTER_PORT=$MASTER_PORT \
    -x TORCH_CUDA_ARCH_LIST="10.0" \
    -x TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    -x CPATH=/usr/local/cuda/include \
    -x PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -x NCCL_IB_DISABLE=0 \
    -x NCCL_IB_ECE_ENABLE=0 \
    -x NCCL_IB_GID_INDEX=3 \
    -x NCCL_IB_HCA=mlx5 \
    -x NCCL_SOCKET_IFNAME=bond0 \
    -x NCCL_NET_PLUGIN=none \
    -x NCCL_NVLS_ENABLE=0 \
    -x NCCL_IB_TIMEOUT=21 \
    -x NCCL_IB_QPS_PER_CONNECTION=8 \
    -x NCCL_MIN_NCHANNELS=32 \
    -x NCCL_NCHANNELS_PER_NET_PEER=2 \
    -x NCCL_DEBUG=WARN \
    -x NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=bond0 \
    -x NVSHMEM_IB_ADDR_FAMILY=AF_INET \
    -x NVSHMEM_IB_ADDR_RANGE=0.0.0.0/0 \
    -x NVSHMEM_IB_GID_INDEX=3 \
    -x NVSHMEM_HCA_LIST=mlx5_10,mlx5_11,mlx5_12,mlx5_13,mlx5_14,mlx5_15,mlx5_16,mlx5_17 \
    -x NVSHMEM_IB_TRAFFIC_CLASS=128 \
    bash -c 'export LOCAL_RANK=$OMPI_COMM_WORLD_LOCAL_RANK; export RANK=$OMPI_COMM_WORLD_RANK; export WORLD_SIZE=$OMPI_COMM_WORLD_SIZE; python3 '$MAGI_DIR'/exps/grpcoll/test_internode_grpcoll.py --num-tokens '$NUM_TOKENS' --hidden_size '$HIDDEN_SIZE 2>&1 | tee $LOG

# ---- 打印关键结果 ----
echo ""
echo "========== Test Results =========="
grep -E 'Passed|Failed|Best|tuning' $LOG | tail -20 || true
