from pathlib import Path

from easydict import EasyDict

import yaml
import os

import torch
import numpy as np
import random
import torch.distributed as dist


def parse_config(config_path):
    with open(config_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    config = EasyDict(config)
    return config


def is_using_distributed():
    return True


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_master():
    return not is_using_distributed() or get_rank() == 0


def wandb_record():
    if not 'WANDB_PROJECT' in os.environ:
        return False
    return not is_using_distributed() or get_rank() == 0


def init_distributed_mode(config):
    if is_using_distributed():
        if not dist.is_initialized():
            if os.name == 'nt':
                os.environ.setdefault('USE_LIBUV', '0')
                if 'RANK' not in os.environ:
                    os.environ.setdefault('RANK', '0')
                    os.environ.setdefault('WORLD_SIZE', '1')
                    os.environ.setdefault('LOCAL_RANK', '0')
                    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
                    os.environ.setdefault('MASTER_PORT', '29500')
            config.distributed.rank = int(os.environ['RANK'])
            config.distributed.world_size = int(os.environ['WORLD_SIZE'])
            config.distributed.local_rank = int(os.environ['LOCAL_RANK'])
            backend = config.distributed.backend
            if os.name == 'nt' and backend == 'nccl':
                backend = 'gloo'
                config.distributed.backend = backend
            torch.distributed.init_process_group(backend=backend,
                                                 init_method=config.distributed.url)
        else:
            config.distributed.rank = dist.get_rank()
            config.distributed.world_size = dist.get_world_size()
            config.distributed.local_rank = int(os.environ.get('LOCAL_RANK', config.distributed.rank))
        used_for_printing(get_rank() == 0)

    if torch.cuda.is_available():
        if is_using_distributed():
            device = f'cuda:{get_rank()}'
        else:
            device = f'cuda:{d}' if str(d := config.device).isdigit() else d
        torch.cuda.set_device(device)
    else:
        device = 'cpu'
    config.device = device


def used_for_printing(is_master):
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def set_seed(config):
    seed = config.misc.seed

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count