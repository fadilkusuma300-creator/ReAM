"""Epoch-stable batches for branch training and the matching correctness-target pass."""
import math
import random

from torch.utils.data import Sampler


class DegradationBatches(Sampler):
    def __init__(self, dataset, batch_size, config, seed):
        self.dataset = dataset
        self.batch_size = batch_size
        self.config = config
        self.seed = seed

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + 97_409 * self.dataset.epoch)
        order = list(range(len(self.dataset)))
        rng.shuffle(order)
        degraded_so_far = 0
        for start in range(0, len(order), self.batch_size):
            indices = order[start:start + self.batch_size]
            n_clean = round(len(indices) * self.config.clean_fraction)
            n_degraded = len(indices) - n_clean
            # Cumulative rounding distributes fractional single/compound quotas across batches.
            rate = self.config.single_fraction_of_degraded
            n_single = round((degraded_so_far + n_degraded) * rate) - round(degraded_so_far * rate)
            degraded_so_far += n_degraded
            operations = [0] * n_clean + [1] * n_single + [2] * (n_degraded - n_single)
            rng.shuffle(operations)
            yield list(zip(indices, operations))
