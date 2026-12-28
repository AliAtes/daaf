import random
from functools import partial
from itertools import islice
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, get_worker_info
from torch.utils.data._utils.worker import _generate_state
from ultralytics.data.build import InfiniteDataLoader


def cpu_rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def set_cpu_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


def collate_with_state(samples, collate):
    return collate(samples), get_worker_info().id, cpu_rng()


def init_worker(worker_id, states, offset, workers, base_seed):
    logical_id = (worker_id + offset) % workers
    if logical_id in states:
        set_cpu_rng(states[logical_id])
    else:
        random.seed(base_seed + logical_id)
        torch.manual_seed(base_seed + logical_id)
        np.random.seed(_generate_state(base_seed, logical_id))


class ResumableBatchSampler:
    def __init__(self, sampler, generator):
        self.sampler, self.generator = sampler, generator
        self.starts, self.pending = {}, None

    def __iter__(self):
        epoch, skip = 0, 0
        if self.pending:
            epoch, skip, rng = self.pending
            self.generator.set_state(rng)
        while True:
            self.starts[epoch] = self.generator.get_state()
            yield from islice(self.sampler, skip, None)
            epoch, skip = epoch + 1, 0

    def position(self, consumed):
        epoch, index = divmod(consumed - 1, len(self.sampler))
        return epoch, index + 1, self.starts[epoch]


class ResumableDataLoader(InfiniteDataLoader):
    def __init__(self, *args, **kwargs):
        DataLoader.__init__(self, *args, **kwargs)
        self.consumed, self.offset, self.worker_states = 0, 0, {}
        self.collate_fn = partial(collate_with_state, collate=self.collate_fn)
        object.__setattr__(self, "batch_sampler", ResumableBatchSampler(self.batch_sampler, self.generator))
        self.iterator = DataLoader.__iter__(self)
        self.base_seed = self.iterator._base_seed

    def __iter__(self):
        for _ in range(len(self)):
            batch, worker_id, state = next(self.iterator)
            self.worker_states[(worker_id + self.offset) % self.num_workers] = state
            self.consumed += 1
            yield batch

    def state_dict(self):
        return {
            "consumed": self.consumed,
            "base_seed": self.base_seed,
            "position": self.batch_sampler.position(self.consumed),
            "worker_states": self.worker_states.copy(),
        }

    def load_state_dict(self, state):
        self.iterator._shutdown_workers()
        self.consumed, self.base_seed = state["consumed"], state["base_seed"]
        self.offset = self.consumed % self.num_workers
        self.batch_sampler.pending = state["position"]
        self.worker_states = state["worker_states"].copy()
        self.worker_init_fn = partial(
            init_worker,
            states=self.worker_states,
            offset=self.offset,
            workers=self.num_workers,
            base_seed=self.base_seed,
        )
        self.iterator = DataLoader.__iter__(self)


class ExactResume:
    resume_state = None

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        loader = ResumableDataLoader if mode == "train" else InfiniteDataLoader
        with patch("ultralytics.data.build.InfiniteDataLoader", loader):
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

    def save_model(self):
        last, self.last = self.last, self.last.with_suffix(".tmp")
        super().save_model()
        ckpt = torch.load(self.last, map_location="cpu", weights_only=False)
        ckpt["ema"] = self.ema.ema
        ckpt["optimizer"] = self.optimizer.state_dict()
        ckpt["resume"] = {
            "model": self.model.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "stopper": vars(self.stopper).copy(),
            "criterion": {k: v for k, v in vars(self.model.criterion).items() if isinstance(v, (int, float))},
            "rng": cpu_rng(),
            "cuda_rng": torch.cuda.get_rng_state(),
            "loader": self.train_loader.state_dict(),
        }
        torch.save(ckpt, self.last)
        self.last.replace(last)
        self.last = last

    def _load_checkpoint_state(self, ckpt):
        super()._load_checkpoint_state(ckpt)
        state = self.resume_state = ckpt["resume"]
        self.model.load_state_dict(state["model"])
        self.model.criterion = self.model.init_criterion()
        vars(self.model.criterion).update(state["criterion"])
        self.scheduler.load_state_dict(state["scheduler"])
        vars(self.stopper).update(state["stopper"])
        header, *rows = self.csv.read_text().splitlines(keepends=True)
        self.csv.write_text(header + "".join(r for r in rows if int(r.split(",")[0]) <= ckpt["epoch"] + 1))

    def restore_streams(self):
        if self.resume_state:
            self.train_loader.load_state_dict(self.resume_state["loader"])
            set_cpu_rng(self.resume_state["rng"])
            torch.cuda.set_rng_state(self.resume_state["cuda_rng"])
