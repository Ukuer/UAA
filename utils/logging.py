import logging
import sys


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def init_logging(output: str, rank: int, filename: str = "train.log") -> logging.Logger:
    logger = logging.getLogger("uaa")
    logger.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    if rank == 0:
        file_handler = logging.FileHandler(f"{output}/{filename}")
        stream_handler = logging.StreamHandler(sys.stdout)
        for handler in (file_handler, stream_handler):
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    return logger
