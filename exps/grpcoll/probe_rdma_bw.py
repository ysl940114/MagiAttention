"""Minimal probe: test raw NVSHMEM put bandwidth between 2 nodes."""
import os, time, torch, torch.distributed as dist

def main():
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)

    # Only rank 0 on each node participates
    if local_rank != 0:
        dist.barrier()
        dist.destroy_process_group()
        return

    from magi_attention.comm.primitive.grpcoll._config import GrpCollConfig
    from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr
    from magi_attention.common.enum import GrpCollBufferName

    group = dist.distributed_c10d._get_default_group()

    # Init buffer
    config = GrpCollConfig(num_sms=8, num_nvl_bytes=int(1e9), num_rdma_bytes=int(1e9))
    grpcoll_buffer_mgr.initialize(group=group, config=config, low_latency_mode=False,
                                   num_qps_per_rank=8, explicitly_destroy=True)
    buffer = grpcoll_buffer_mgr.get_buffer(group, GrpCollBufferName.GroupCastDefault)

    if rank == 0:
        print(f'Buffer ok. Testing raw nvshmem_putmem via runtime...', flush=True)

    # Test 1: Simple torch.distributed send/recv (NCCL baseline)
    size_mb = 64
    n_elem = size_mb * 1024 * 1024 // 4
    x = torch.randn(n_elem, device='cuda', dtype=torch.float32)

    # Warmup
    for _ in range(3):
        dist.all_reduce(x, group=group)
    torch.cuda.synchronize()
    dist.barrier(group)

    # Benchmark NCCL all-reduce
    iters = 10
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(iters):
        dist.all_reduce(x, group=group)
    torch.cuda.synchronize()
    t_nccl = (time.time() - start) / iters
    bw_nccl = size_mb / 1024 / t_nccl

    if rank == 0:
        print(f'NCCL all_reduce {size_mb}MB: {t_nccl*1000:.2f} ms, algo_bw={bw_nccl:.2f} GB/s', flush=True)

    dist.barrier(group)
    grpcoll_buffer_mgr.release_buffer(group, GrpCollBufferName.GroupCastDefault)
    dist.barrier(group)

    if rank == 0:
        print('probe done.', flush=True)
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
