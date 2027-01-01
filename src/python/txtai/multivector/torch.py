"""
Torch multi-vector module
"""

from functools import partial

from .numpy import NumPy

# Core library imports
from ..util import Library

library = Library()
torch = library.torch()


class Torch(NumPy):
    """
    Stores quantized token rows on the late encoder's device.
    """

    def __init__(self, embeddings, config):
        super().__init__(embeddings, config)

        # Define array functions
        self.cat, self.empty, self.promote = torch.cat, partial(torch.empty, device=self.encoder.device), torch.promote_types

    def tensor(self, array):
        return torch.as_tensor(array, device=self.encoder.device)

    def numpy(self, array):
        return array.cpu().numpy()

    def encode(self, queries):
        return self.encoder.flatten(self.encoder.encode(queries, "query"))

    def interact(self, queries, tokens, scales, offsets):
        # Score on the encoder's device
        tokens, scales = tokens.to(queries[0]), scales.to(queries[0]) / 127
        return self.encoder.interact(queries, tokens, torch.from_numpy(offsets), scales)
