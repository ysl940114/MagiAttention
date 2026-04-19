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

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from configuration_llama import LlamaConfig
from llama_pretrain_config import data_config, parallel_config, train_config
from modeling_llama import LlamaDecoderLayer, LlamaModel, build_llama3_1b_model
from torch.distributed._composable.fsdp import fully_shard
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Shard, distribute_tensor
from torch.optim.lr_scheduler import LinearLR

from magi_attention.api import (
    DistAttnConfig,
    GrpCollConfig,
    compute_pad_size,
    dispatch,
    dist_attn_runtime_dict_mgr,
    infer_varlen_mask_from_batch,
    magi_attn_varlen_key,
    squash_batch_dim,
    undispatch,
)
from magi_attention.dist_attn_runtime_mgr import DistAttnRuntimeKey

SEED = 42
CHUNK_SIZE = 512  # chunk_size for magiattention
_LOGGED_RUNTIME_KEYS: set[int] = set()


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return default if value is None else int(value)


def _cp_layout() -> str:
    return os.environ.get("MAGI_EXAMPLE_CP_LAYOUT", "contiguous").lower()


def _gpus_per_node() -> int:
    return _env_int("GPUS_PER_NODE", torch.cuda.device_count())


def _get_group_ranks(group: dist.ProcessGroup) -> list[int]:
    ranks: list[int | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(ranks, dist.get_rank(), group=group)
    return [int(rank) for rank in ranks]


def _build_rank_order(world_size: int) -> torch.Tensor:
    layout = _cp_layout()
    if layout == "contiguous":
        return torch.arange(world_size)

    if layout == "interleaved":
        gpus_per_node = _gpus_per_node()
        if world_size % gpus_per_node != 0:
            raise ValueError(
                f"world_size={world_size} must be divisible by GPUS_PER_NODE={gpus_per_node} "
                "when MAGI_EXAMPLE_CP_LAYOUT=interleaved"
            )
        num_nodes = world_size // gpus_per_node
        if num_nodes < 2:
            raise ValueError(
                "MAGI_EXAMPLE_CP_LAYOUT=interleaved requires at least 2 nodes"
            )
        rank_grid = torch.arange(world_size).reshape(num_nodes, gpus_per_node)
        return rank_grid.transpose(0, 1).reshape(-1)

    raise ValueError(
        f"Unsupported MAGI_EXAMPLE_CP_LAYOUT={layout!r}. "
        "Expected one of {'contiguous', 'interleaved'}."
    )


def _build_dist_attn_config(cp_group: dist.ProcessGroup) -> DistAttnConfig:
    grpcoll_config = GrpCollConfig()

    if os.environ.get("MAGI_ATTENTION_NATIVE_GRPCOLL", "0") == "1":
        grpcoll_config = GrpCollConfig(
            num_sms=_env_int("MAGI_EXAMPLE_GRPCOLL_NUM_SMS", 24),
            nvl_chunk_size=_env_int("MAGI_EXAMPLE_NVL_CHUNK_SIZE", 8),
            nvl_buffer_size=_env_int("MAGI_EXAMPLE_NVL_BUFFER_SIZE", 256),
            rdma_chunk_size=_env_int("MAGI_EXAMPLE_RDMA_CHUNK_SIZE", 16),
            rdma_buffer_size=_env_int("MAGI_EXAMPLE_RDMA_BUFFER_SIZE", 128),
            num_nvl_bytes=_env_int("MAGI_EXAMPLE_NUM_NVL_BYTES", int(2e9)),
            num_rdma_bytes=_env_int("MAGI_EXAMPLE_NUM_RDMA_BYTES", 0),
        )

        cp_ranks = _get_group_ranks(cp_group)
        cp_nodes = sorted({rank // _gpus_per_node() for rank in cp_ranks})
        if len(cp_nodes) > 1 and grpcoll_config.num_rdma_bytes <= 0:
            raise ValueError(
                "Cross-node CP group detected with MAGI_ATTENTION_NATIVE_GRPCOLL=1, "
                "but MAGI_EXAMPLE_NUM_RDMA_BYTES=0. Set MAGI_EXAMPLE_NUM_RDMA_BYTES "
                "to a positive value to validate internode native grpcoll."
            )

    return DistAttnConfig(grpcoll_config=grpcoll_config)


def _log_runtime_state(
    cp_group: dist.ProcessGroup,
    dist_attn_runtime_key: DistAttnRuntimeKey,
    dist_attn_config: DistAttnConfig,
) -> None:
    key_hash = hash(dist_attn_runtime_key)
    if key_hash in _LOGGED_RUNTIME_KEYS:
        return

    runtime_mgr = dist_attn_runtime_dict_mgr.get(dist_attn_runtime_key)
    if runtime_mgr is None:
        raise RuntimeError("Failed to fetch DistAttnRuntimeMgr for runtime logging")

    cp_ranks = _get_group_ranks(cp_group)
    cp_nodes = sorted({rank // _gpus_per_node() for rank in cp_ranks})
    if dist.get_rank(cp_group) == 0:
        logger(
            "MagiAttention runtime: "
            f"cp_group_ranks={cp_ranks}, "
            f"cp_nodes={cp_nodes}, "
            f"cp_layout={_cp_layout()}, "
            f"native_env={os.environ.get('MAGI_ATTENTION_NATIVE_GRPCOLL', '0')}, "
            f"key.native_grpcoll={dist_attn_runtime_key.is_native_grpcoll_enable}, "
            f"runtime.use_native_grpcoll={runtime_mgr.dist_attn_runtime.use_native_grpcoll}, "
            f"grpcoll_config={dist_attn_config.grpcoll_config!r}, "
            f"kernel_backend={dist_attn_runtime_key.kernel_backend}"
        )
    _LOGGED_RUNTIME_KEYS.add(key_hash)


def _reduce_mean_among_cp(
    partial_tensor: torch.Tensor,
    device_mesh: DeviceMesh,
    in_place: bool = False,
) -> torch.Tensor:
    reduced_tensor = partial_tensor.clone().detach()
    reduced_tensor = (
        reduced_tensor.to_local()
        if isinstance(reduced_tensor, DTensor)
        else reduced_tensor
    )

    if device_mesh["cp"].size() > 1:
        reduced_tensor = DTensor.from_local(
            reduced_tensor,
            device_mesh=device_mesh["cp"],
            placements=[Partial(reduce_op="avg")],
        ).full_tensor()

    if in_place:
        if isinstance(partial_tensor, DTensor):
            partial_tensor._local_tensor.copy_(reduced_tensor)
        else:
            partial_tensor.copy_(reduced_tensor)
        return partial_tensor

    return reduced_tensor


def _reduce_mean_among_dp(
    partial_tensor: torch.Tensor,
    device_mesh: DeviceMesh,
    in_place: bool = False,
) -> torch.Tensor:
    reduced_tensor = partial_tensor.clone().detach()
    reduced_tensor = (
        reduced_tensor.to_local()
        if isinstance(reduced_tensor, DTensor)
        else reduced_tensor
    )

    if device_mesh["dp"].size() > 1:
        reduced_tensor = DTensor.from_local(
            reduced_tensor,
            device_mesh=device_mesh["dp"],
            placements=[Partial(reduce_op="avg")],
        ).full_tensor()

    if in_place:
        if isinstance(partial_tensor, DTensor):
            partial_tensor._local_tensor.copy_(reduced_tensor)
        else:
            partial_tensor.copy_(reduced_tensor)
        return partial_tensor

    return reduced_tensor


def logger(message: str, rank=None):
    if rank is None:
        print(f"rank{dist.get_rank()}:   " + message)
    else:
        if dist.get_rank() == rank:
            print(f"rank{rank}:   " + message)


def _shard_along_batch_dim_among_dp(
    global_tensor: torch.Tensor,
    device_mesh: DeviceMesh,
) -> torch.Tensor:
    sharded_tensor = global_tensor.clone().detach()

    if device_mesh["dp"].size() > 1:
        sharded_tensor = distribute_tensor(
            sharded_tensor,
            device_mesh["dp"],  # group for fsdp
            placements=[Shard(0)],  # shard batchsize at dim 0
        ).to_local()

    return sharded_tensor


def init_env(backend):
    """
    Init distributed environment
    """
    assert torch.cuda.is_available(), "cuda is not available"
    device_count = torch.cuda.device_count()

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))

    dist.init_process_group(
        backend=backend,
        init_method="env://",
        world_size=world_size,
        rank=rank,
    )

    device_id = dist.get_rank() % device_count
    torch.cuda.set_device(device_id)


def build_mesh():
    world_size = dist.get_world_size()
    cp_size = parallel_config["context_parallel_size"]
    if world_size % cp_size != 0:
        raise ValueError(
            f"world_size={world_size} must be divisible by context_parallel_size={cp_size}"
        )

    device_mesh = _build_rank_order(world_size).reshape(
        world_size // cp_size,
        cp_size,
    )

    device_mesh = DeviceMesh(
        device_type="cuda",
        mesh=device_mesh,
        mesh_dim_names=("dp", "cp"),  # set dp-cp 2-dim parallel
    )

    # build the dp_cp mesh from flatten dp mesh and cp mesh
    device_mesh["dp", "cp"]._flatten("dp_cp")
    logger(
        f"{device_mesh=}, cp_layout={_cp_layout()}, gpus_per_node={_gpus_per_node()}",
        rank=0,
    )

    return device_mesh


def apply_fsdp(model, device_mesh):
    """
    apply fsdp2 for llama model.
    """
    for module in model.modules():
        if isinstance(module, LlamaDecoderLayer):
            fully_shard(module, mesh=device_mesh)
    fully_shard(model, mesh=device_mesh)

    return model


def parallize_model(model, device_mesh):
    # pass dp_cp mesh to fsdp, fsdp will handle the gradient sync of both dp and cp.
    apply_fsdp(model, device_mesh["dp_cp"])


def build_optimizer(model, optimizer_config):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"],
    )

    lr_schedulers = LinearLR(optimizer=optimizer)
    return optimizer, lr_schedulers


def prepare_data(device_mesh, train_iter):
    seqlen = data_config["seqlen"]
    batch_size = data_config["batch_size"]
    vocab_size = LlamaConfig().vocab_size
    dp_size = device_mesh["dp"].size()

    # set different seed for each iter to ensure different random data.
    torch.manual_seed(SEED + train_iter)

    # ---   prepare and shard input data and label   --- #
    global_input = torch.randint(
        size=(batch_size, seqlen),
        high=vocab_size,
        device=torch.cuda.current_device(),
    )

    logger(f"global data: {global_input.shape=}", rank=0)

    global_label = torch.randint_like(
        global_input,
        high=vocab_size,
    )

    local_input = _shard_along_batch_dim_among_dp(global_input, device_mesh)

    local_label = _shard_along_batch_dim_among_dp(global_label, device_mesh)

    logger(f"data after dp shard: {local_input.shape=}", rank=0)

    # ---   prepare data for magi_attention   --- #
    # We do not need to shard data along seqdim among cp manually.
    # magi_attention do not support data with batch dim.
    local_input = squash_batch_dim(local_input)
    cp_size = parallel_config["context_parallel_size"]

    logger(f"data after squash batch dim: {local_input.shape=}", rank=0)
    # pad seqlen of input data for better performance.
    pad_size = compute_pad_size(local_input.size(0), cp_size, CHUNK_SIZE)
    logger(f"{pad_size=}", rank=0)

    cu_seqlens_q, cu_seqlens_k = infer_varlen_mask_from_batch(
        batch_size // dp_size, seqlen
    )

    local_label = squash_batch_dim(local_label)

    return local_input, local_label, cu_seqlens_q, cu_seqlens_k, pad_size


def prepare_magi_attention(
    input: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    pad_size: int,
    cp_group: dist.ProcessGroup,
):
    # ---   magi_attn_varlen_dispatch   --- #

    dist_attn_config = _build_dist_attn_config(cp_group)

    dist_attn_runtime_key = magi_attn_varlen_key(
        cu_seqlens_q,
        cu_seqlens_k,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
        pad_size=pad_size,
        chunk_size=CHUNK_SIZE,
        cp_group_or_mesh=cp_group,
        causal=LlamaConfig().is_causal,
        dist_attn_config=dist_attn_config,
    )

    _log_runtime_state(cp_group, dist_attn_runtime_key, dist_attn_config)

    x_padded = dispatch(input, key=dist_attn_runtime_key)

    return x_padded, dist_attn_runtime_key


def loss_func(
    output, label, device_mesh, magi_attention_runtime_key: DistAttnRuntimeKey | None
):
    # since input's dispatched but not label,
    # we need to undispatch the ouput
    # along seqlen among cp group using magi_attention undispatch
    if magi_attention_runtime_key is not None:
        output = undispatch(
            output, magi_attention_runtime_key
        )  # output shape is (s, v)

    vocab_size = LlamaConfig().vocab_size
    loss = F.cross_entropy(
        output.view(-1, vocab_size),
        label.view(-1),
        reduction="mean",
    )

    # ---   reducemean loss and print   --- #
    loss_reduced = _reduce_mean_among_cp(
        loss,
        device_mesh,
    )

    loss_reduced = _reduce_mean_among_dp(
        loss_reduced,
        device_mesh,
    )

    logger(f"{loss_reduced=}", rank=0)

    return loss


def train(model: LlamaModel, optimizer, lr_scheduler, device_mesh, train_iter):
    """main training loop"""
    model.train()

    for iter in range(train_iter):
        logger(f" -----   iter{iter}   ---  ", rank=0)
        logger("", rank=0)
        input, label, cu_seqlens_q, cu_seqlens_k, pad_size = prepare_data(
            device_mesh, train_iter
        )

        dist_attn_runtime_key = None

        if (
            parallel_config["context_parallel_size"] > 1  # type: ignore[operator]
            and parallel_config["context_parallel_backend"] == "magi_attention"
        ):
            # dispatched input
            input, dist_attn_runtime_key = prepare_magi_attention(
                input=input,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                num_heads_q=model.config.num_attention_heads,
                num_heads_kv=model.config.num_key_value_heads,
                head_dim=model.config.head_dim,
                pad_size=pad_size,
                cp_group=device_mesh.get_group("cp"),
            )

        output = model(input, dist_attn_runtime_key)

        loss = loss_func(output, label, device_mesh, dist_attn_runtime_key)

        loss.backward()

        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

        logger("", rank=0)


def clean():
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    # ---   initialize distributed env   --- #
    init_env(backend="nccl")

    # ---   build device mesh  --- #
    device_mesh = build_mesh()

    # ---   set seed   --- #
    torch.manual_seed(SEED)

    # ---   build llama model  --- #
    model = build_llama3_1b_model()
    model = model.to(torch.cuda.current_device())
    logger(f"Llama model: {model=}", rank=0)

    # --   apply parallisim(fsdp + magi_attention)   --- #
    parallize_model(model, device_mesh)
    logger(f"Llama parallize model: {model=}", rank=0)

    # ---   build optimizer and lr_scheduler   --- #
    optimizer, lr_scheduler = build_optimizer(model, train_config["optimizer_config"])

    # ---   main training loop   --- #
    train(model, optimizer, lr_scheduler, device_mesh, train_config["train_iters"])

    clean()
