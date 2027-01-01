"""Memory for the output of one launch after another.

The pages of new memory are set up when they are first written to, which takes
longer than decoding into them. A stream of launches therefore renders into memory
that it used before, as soon as no tensor uses it any more.
"""

from __future__ import annotations

import math
import weakref
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import numpy as np


class RecycledMemory:
    """Makes tensors, in memory of earlier ones that are gone.

    It keeps the memory of the last two: a loop over the groups still holds the last
    group of one launch while the next launch is rendered.
    """

    _KEPT = 2

    def __init__(self) -> None:
        # memory, and a reference to the array that the tensors in it hold
        self._blocks: list[tuple[np.ndarray, weakref.ref[np.ndarray]]] = []

    def empty(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """A tensor like ``torch.empty``, on the CPU."""
        nbytes = math.prod(shape) * dtype.itemsize
        if nbytes == 0:
            return torch.empty(shape, dtype=dtype)
        memory = None
        for i, (block, user) in enumerate(self._blocks):
            if user() is None and block.size >= nbytes:
                memory = block
                del self._blocks[i]
                break
        if memory is None:
            # not numpy's: it asks for huge pages, and Linux can take seconds to
            # find them for blocks of some GB
            memory = torch.empty(nbytes, dtype=torch.uint8).numpy()
        # the storage of the tensor, which all its views share, holds `part`: once
        # that is gone, so are they
        part = memory[:nbytes]
        kept = self._blocks[len(self._blocks) - self._KEPT + 1 :]
        self._blocks = [*kept, (memory, weakref.ref(part))]
        return torch.from_numpy(part).view(dtype).view(shape)
