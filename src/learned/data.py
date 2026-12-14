"""On-the-fly synthetic superpositions for training amortized decoders.

Each example is one target atom embedded in a superposition of ``C`` atoms.
The model sees the probe matrix ``Y = S Q`` and the target query ``q`` and must
recover the target value.  This is the training distribution for the learned
decoder; it is deliberately the same distribution used by the synthetic phase
diagram so the comparison is direct.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from src.codes import sample_atoms
from src.states import build_state, make_probes, probe_state


@dataclass(frozen=True)
class SuperpositionSpec:
    d: int
    sparsity: int
    num_probes: int
    mode: str = "random"
    min_atoms: int = 8
    max_atoms: int = 64
    seed: int = 0

    def __post_init__(self) -> None:
        if self.d <= 0:
            raise ValueError("d must be positive")
        if not (1 <= self.sparsity <= self.d):
            raise ValueError("sparsity must be in [1, d]")
        if not (1 <= self.num_probes <= self.d):
            raise ValueError("num_probes must be in [1, d]")
        if self.min_atoms < 1 or self.max_atoms < self.min_atoms:
            raise ValueError("require 1 <= min_atoms <= max_atoms")
        if self.mode not in {"random", "block"}:
            raise ValueError("mode must be 'random' or 'block'")


class SuperpositionDataset(Dataset):
    """Virtual dataset: each item is generated from a deterministic seed.

    ``num_atoms`` is sampled uniformly from ``[min_atoms, max_atoms]`` for each
    item when ``vary_atoms`` is true, otherwise it is fixed to ``max_atoms``.
    """

    def __init__(
        self,
        spec: SuperpositionSpec,
        length: int,
        *,
        vary_atoms: bool = True,
        fixed_atoms: int | None = None,
        return_atoms: bool = True,
    ) -> None:
        self.spec = spec
        self.length = int(length)
        self.vary_atoms = vary_atoms
        self.fixed_atoms = fixed_atoms
        self.return_atoms = return_atoms

    def __len__(self) -> int:
        return self.length

    def _sample_atoms(self, rng: np.random.Generator) -> int:
        if self.fixed_atoms is not None:
            return int(self.fixed_atoms)
        if self.vary_atoms:
            return int(rng.integers(self.spec.min_atoms, self.spec.max_atoms + 1))
        return int(self.spec.max_atoms)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # Mix the index into a stable seed so item order is independent of
        # DataLoader worker count.
        seed = int(self.spec.seed) + 1_000_003 * int(index)
        rng = np.random.default_rng(seed)
        num_atoms = self._sample_atoms(rng)

        atoms = sample_atoms(
            self.spec.d,
            num_atoms,
            self.spec.sparsity,
            mode=self.spec.mode,
            seed=seed,
        )
        state = build_state(atoms.keys, atoms.values)
        probes = make_probes(
            self.spec.d,
            self.spec.num_probes,
            query=atoms.keys[:, 0],
            rng=rng,
            orthonormal=True,
        )
        y = probe_state(state, probes)

        target_value = atoms.values[:, 0]
        target_support = np.zeros(self.spec.d, dtype=np.float32)
        target_support[atoms.value_supports[0]] = 1.0

        item = {
            "Y": torch.from_numpy(y.astype(np.float32)),
            "q": torch.from_numpy(atoms.keys[:, 0].astype(np.float32)),
            "value": torch.from_numpy(target_value.astype(np.float32)),
            "support": torch.from_numpy(target_support),
            "num_atoms": torch.tensor(num_atoms, dtype=torch.long),
        }
        if self.return_atoms:
            item.update(
                {
                    "probes": torch.from_numpy(probes.astype(np.float32)),
                    "keys": torch.from_numpy(atoms.keys.astype(np.float32)),
                    "values": torch.from_numpy(atoms.values.astype(np.float32)),
                }
            )
        return item


def iter_batches(
    dataset: SuperpositionDataset,
    batch_size: int,
    *,
    shuffle: bool = True,
    generator: torch.Generator | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Small dependency-free batch iterator (avoids DataLoader workers)."""
    import torch

    order = torch.randperm(len(dataset), generator=generator) if shuffle else torch.arange(len(dataset))
    for start in range(0, len(dataset), batch_size):
        indices = order[start : start + batch_size].tolist()
        items = [dataset[i] for i in indices]
        yield {
            key: torch.stack([item[key] for item in items], dim=0)
            for key in items[0]
        }


def fixed_cell_dataset(
    d: int,
    num_atoms: int,
    sparsity: int,
    num_probes: int,
    *,
    mode: str = "random",
    length: int = 256,
    seed: int = 10_000,
    return_atoms: bool = True,
) -> SuperpositionDataset:
    spec = SuperpositionSpec(
        d=d,
        sparsity=sparsity,
        num_probes=num_probes,
        mode=mode,
        min_atoms=num_atoms,
        max_atoms=num_atoms,
        seed=seed,
    )
    return SuperpositionDataset(
        spec,
        length,
        vary_atoms=False,
        fixed_atoms=num_atoms,
        return_atoms=return_atoms,
    )
