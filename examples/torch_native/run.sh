# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

export GPUS_PER_NODE=${GPUS_PER_NODE:-8} # just set this to 1 to enable the non-dist training
export NNODES=${NNODES:-1}
export NODE_RANK=${NODE_RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-16989}

export MAGI_EXAMPLE_CP_SIZE=${MAGI_EXAMPLE_CP_SIZE:-2}
export MAGI_EXAMPLE_CP_LAYOUT=${MAGI_EXAMPLE_CP_LAYOUT:-contiguous}
export MAGI_EXAMPLE_TRAIN_ITERS=${MAGI_EXAMPLE_TRAIN_ITERS:-10}
export MAGI_ATTENTION_KERNEL_BACKEND=${MAGI_ATTENTION_KERNEL_BACKEND:-fa4}
export MAGI_ATTENTION_NATIVE_GRPCOLL=${MAGI_ATTENTION_NATIVE_GRPCOLL:-1}
export MAGI_EXAMPLE_NUM_NVL_BYTES=${MAGI_EXAMPLE_NUM_NVL_BYTES:-2000000000}
export MAGI_EXAMPLE_NUM_RDMA_BYTES=${MAGI_EXAMPLE_NUM_RDMA_BYTES:-0}

echo "[torch_native] GPUS_PER_NODE=$GPUS_PER_NODE NNODES=$NNODES NODE_RANK=$NODE_RANK"
echo "[torch_native] CP_SIZE=$MAGI_EXAMPLE_CP_SIZE CP_LAYOUT=$MAGI_EXAMPLE_CP_LAYOUT TRAIN_ITERS=$MAGI_EXAMPLE_TRAIN_ITERS"
echo "[torch_native] KERNEL_BACKEND=$MAGI_ATTENTION_KERNEL_BACKEND NATIVE_GRPCOLL=$MAGI_ATTENTION_NATIVE_GRPCOLL"
echo "[torch_native] NUM_NVL_BYTES=$MAGI_EXAMPLE_NUM_NVL_BYTES NUM_RDMA_BYTES=$MAGI_EXAMPLE_NUM_RDMA_BYTES"

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

TORCHRUN_CMD="torchrun $DISTRIBUTED_ARGS main.py"
$TORCHRUN_CMD 
