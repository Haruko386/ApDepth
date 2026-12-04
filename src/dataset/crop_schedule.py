"""Attach the Hypersim crop probability to each prefetched training sample."""

from bisect import bisect_right
from math import isfinite

from torch.utils.data import Dataset

from .hypersim_dataset import HypersimDataset


class CropScheduledDataset(Dataset):
    def __init__(self, datasets):
        self.datasets = datasets
        hypersim = [ds for ds in datasets if isinstance(ds, HypersimDataset)]
        if not hypersim or any(ds.resize_to_hw is None for ds in hypersim):
            raise ValueError("Scheduled crops need a Hypersim training split with resize_to_hw")

    def __len__(self):
        return sum(map(len, self.datasets))

    def __getitem__(self, request):
        source, index, probability = request
        dataset = self.datasets[source]
        if isinstance(dataset, HypersimDataset):
            return dataset.get_sample(index, crop_probability=probability)
        return dataset[index]


class CropSchedule:
    def __init__(self, knots, accumulation_steps):
        self.steps = [step for step, _ in knots]
        self.probabilities = [float(p) for _, p in knots]
        if not self.steps or self.steps[0] != 0 or any(
            type(step) is not int for step in self.steps
        ) or any(b <= a for a, b in zip(self.steps, self.steps[1:])):
            raise ValueError("Crop schedule steps must start at zero and increase strictly")
        if any(not isfinite(p) or not 0 <= p <= 1 for p in self.probabilities):
            raise ValueError("Crop probabilities must be in [0, 1]")
        self.accumulation_steps = accumulation_steps
        self.epoch_start_microbatch = 0

    def probability(self, batch_in_epoch):
        step = (self.epoch_start_microbatch + batch_in_epoch) // self.accumulation_steps
        i = bisect_right(self.steps, step) - 1
        if i == len(self.steps) - 1:
            return self.probabilities[i]
        fraction = (step - self.steps[i]) / (self.steps[i + 1] - self.steps[i])
        return self.probabilities[i] + fraction * (self.probabilities[i + 1] - self.probabilities[i])
