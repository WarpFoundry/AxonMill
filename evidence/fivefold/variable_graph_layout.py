"""Keep packed FlashAttention storage fixed as real per-lane token counts change."""

import torch


class VariableLayout:
    def __init__(self, mask):
        self.mask = mask.clone()
        self.order = torch.empty(mask.numel(), dtype=torch.int64, device=mask.device)
        self.offsets = torch.empty(2 * mask.size(0) + 1, dtype=torch.int32, device=mask.device)
        self.columns = torch.arange(mask.size(1), device=mask.device)
        self.triangle = self.columns[:, None] >= self.columns
        self.masks = {}
        self.update(mask)

    def remember(self, mask):
        if mask is not None:
            self.masks[id(mask)] = mask

    def update(self, mask):
        self.mask.copy_(mask)
        batch, width = mask.shape
        lengths = mask.sum(1, dtype=torch.int32)
        pads = width - lengths
        lengths = torch.cat((lengths, pads))
        self.offsets[0].zero_()
        torch.cumsum(lengths, 0, dtype=torch.int32, out=self.offsets[1:])
        # The tail holds the original pad rows as independent dummy sequences.
        # All scatter destinations are unique, including when a lane has no pads.
        offsets = self.offsets
        real = self.columns >= pads[:, None]
        valid_index = offsets[:batch, None] + self.columns - pads[:, None]
        pad_index = offsets[batch:-1, None] + self.columns
        inverse = torch.where(real, valid_index, pad_index).reshape(-1)
        self.order.scatter_(0, inverse, torch.arange(mask.numel(), device=mask.device))
        for dest in self.masks.values():
            self.update_mask(dest, mask)

    def update_mask(self, dest, mask):
        if dest.ndim == 2:
            dest.copy_(mask)
        elif dest.ndim == 4 and dest.dtype == torch.bool:
            dest.copy_(self.triangle & mask[:, None, None, :].bool())
        else:
            raise ValueError(f"unexpected decoder mask {dest.shape} {dest.dtype}")

    def layout(self, _mask):
        return self.mask.shape, self.order, self.offsets, self.mask.size(1)

    def wrap(self, attend):
        def run(layout, q, k, v, scaling):
            out = attend(layout, q, k, v, scaling)
            return out.masked_fill(~self.mask[:, :, None, None].bool(), 0)

        return run
