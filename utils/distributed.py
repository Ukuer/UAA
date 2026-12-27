import os

import torch
import torch.distributed as dist


def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    initialized = False
    if world_size > 1 or (world_size == 1 and "RANK" in os.environ):
        backend = "nccl" if use_cuda else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://")
        initialized = True
    return rank, local_rank, world_size, device, initialized


def cleanup_distributed(initialized: bool) -> None:
    if initialized and dist.is_initialized():
        dist.destroy_process_group()
