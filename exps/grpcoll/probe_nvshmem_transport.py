import os
import sys
import torch
import torch.distributed as dist

def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    if rank == 0:
        print(f"dist init ok: {world_size=} {rank=} {local_rank=}", flush=True)

    dist.barrier()

    # Now init grpcoll buffer with RDMA bytes to trigger NVSHMEM
    from magi_attention.comm.primitive.grpcoll._config import GrpCollConfig
    from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr
    from magi_attention.common.enum import GrpCollBufferName

    group = dist.distributed_c10d._get_default_group()
    config = GrpCollConfig(
        num_sms=8,
        num_nvl_bytes=int(1e9),
        num_rdma_bytes=int(1e9),
    )

    if rank == 0:
        print(f"Initializing grpcoll buffer with num_rdma_bytes=1GB ...", flush=True)

    try:
        grpcoll_buffer_mgr.initialize(
            group=group,
            config=config,
            low_latency_mode=False,
            num_qps_per_rank=8,
            explicitly_destroy=True,
        )
        buffer = grpcoll_buffer_mgr.get_buffer(group, GrpCollBufferName.GroupCastDefault)
        if rank == 0:
            print(f"Buffer created ok: num_rdma_bytes={buffer.num_rdma_bytes}, num_nvl_bytes={buffer.num_nvl_bytes}", flush=True)
        dist.barrier()
        grpcoll_buffer_mgr.release_buffer(group, GrpCollBufferName.GroupCastDefault)
    except Exception as e:
        print(f"[rank {rank}] Buffer init FAILED: {e}", flush=True)

    dist.barrier()
    if rank == 0:
        print("probe done.", flush=True)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
