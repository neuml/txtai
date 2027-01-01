"""
Torch multi-vector module
"""

from functools import partial

from .numpy import NumPy

# Core library imports
from ..util import Library

library = Library()
np = library.numpy()
torch = library.torch()


class Torch(NumPy):
    """
    Stores quantized token rows on the late encoder's device.
    """

    def __init__(self, embeddings, config):
        super().__init__(embeddings, config)

        # Define array functions
        self.empty, self.promote = partial(torch.empty, device=self.encoder.device), torch.promote_types

    def tensor(self, array):
        return torch.as_tensor(array, device=self.encoder.device)

    def numpy(self, array):
        return array.cpu().numpy()

    def unpack(self, indices, queries):
        indices = np.asarray(indices)
        starts = self.offsets[indices]
        counts = self.offsets[indices + 1] - starts
        positions = np.arange(max(counts))
        keep = positions < counts[:, None]
        rows = (starts[:, None] + positions)[keep]
        rows = torch.from_numpy(rows).to(self.encoder.device)
        values = self.tokens[rows].float() * (self.scales[rows, None].float() / 127)
        data = torch.zeros((*keep.shape, self.tokens.shape[1]), dtype=torch.float32, device=self.encoder.device)
        data[torch.from_numpy(keep).to(self.encoder.device)] = values
        return data.to(queries)
