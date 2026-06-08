"""Static CP packed synthetic dataloader.

This is a minimal static baseline used by ``pretrain_vlm.py`` when
``STATIC_PACK=true``.  It reuses ``SyntheticDataLoader`` to generate identical
raw batches on every rank, then deterministically packs samples into DP buckets
with first-fit decreasing.  Each rank returns the bucket for its DP rank as a
single TND-style packed sample plus a ``seqlens`` field consumed by
``pretrain_vlm.get_batch``.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import torch

from synthetic_dataloader import build_synthetic_dataloader


def _pad_len_to(length: int, align: int) -> int:
    return ((int(length) + align - 1) // align) * align


def _ffd_pack(lengths: Sequence[int], num_bins: int, capacity: int,
              align: int) -> List[List[int]]:
    """Pack sample ids into ``num_bins`` bins by first-fit decreasing."""
    bins: List[List[int]] = [[] for _ in range(num_bins)]
    loads = [0 for _ in range(num_bins)]
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))

    for idx in order:
        padded = _pad_len_to(lengths[idx], align)
        best_bin = None
        best_load = None
        for bin_id in range(num_bins):
            new_load = loads[bin_id] + padded
            if new_load > capacity:
                continue
            if best_load is None or new_load < best_load:
                best_bin = bin_id
                best_load = new_load

        if best_bin is None:
            best_bin = min(range(num_bins), key=lambda b: loads[b])

        bins[best_bin].append(idx)
        loads[best_bin] += padded

    return bins


class StaticBalancedPackLoader:
    def __init__(self, base_loader: Iterable[Dict[str, torch.Tensor]],
                 dp_size: int, dp_rank: int, cp_size: int,
                 max_pack_seqlen: int) -> None:
        self.base_loader = base_loader
        self.dp_size = int(dp_size)
        self.dp_rank = int(dp_rank)
        self.cp_size = int(cp_size)
        self.max_pack_seqlen = int(max_pack_seqlen)
        self.align = max(1, self.cp_size * 2)
        self._base_iter = None

    def __iter__(self) -> "StaticBalancedPackLoader":
        self._base_iter = iter(self.base_loader)
        return self

    def __len__(self) -> int:
        return len(self.base_loader)

    def __next__(self) -> Dict[str, torch.Tensor]:
        if self._base_iter is None:
            self._base_iter = iter(self.base_loader)
        batch = next(self._base_iter)

        attention_mask = batch["attention_mask"]
        lengths = attention_mask.sum(dim=1).long().tolist()
        bins = _ffd_pack(lengths, self.dp_size, self.max_pack_seqlen, self.align)
        sample_ids = bins[self.dp_rank]
        return self._pack_bucket(batch, sample_ids, lengths)

    def _pack_bucket(self, batch: Dict[str, torch.Tensor], sample_ids: List[int],
                     lengths: Sequence[int]) -> Dict[str, torch.Tensor]:
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        device = input_ids.device

        out_ids = torch.zeros((1, self.max_pack_seqlen), dtype=input_ids.dtype, device=device)
        out_labels = torch.full((1, self.max_pack_seqlen), -100, dtype=labels.dtype, device=device)
        out_mask = torch.zeros((1, self.max_pack_seqlen), dtype=batch["attention_mask"].dtype, device=device)

        seqlens = []
        offset = 0
        for sample_id in sample_ids:
            real_len = int(lengths[sample_id])
            padded_len = _pad_len_to(real_len, self.align)
            if offset + padded_len > self.max_pack_seqlen:
                break
            out_ids[0, offset:offset + real_len] = input_ids[sample_id, :real_len]
            out_labels[0, offset:offset + real_len] = labels[sample_id, :real_len]
            out_mask[0, offset:offset + real_len] = True
            seqlens.append(padded_len)
            offset += padded_len

        if offset < self.max_pack_seqlen:
            seqlens.append(self.max_pack_seqlen - offset)

        packed = {
            "input_ids": out_ids,
            "labels": out_labels,
            "attention_mask": out_mask,
            "seqlens": torch.tensor(seqlens, dtype=torch.int32, device=device),
        }

        if "pixel_values" in batch:
            packed["pixel_values"] = None
            packed["image_flags"] = torch.zeros(0, dtype=torch.long, device=device)

        return packed


def build_static_pack_dataloader(inflated_batch_size: int, dp_size: int,
                                 dp_rank: int, cp_size: int,
                                 max_pack_seqlen: int) -> StaticBalancedPackLoader:
    base_loader = build_synthetic_dataloader(inflated_batch_size)
    return StaticBalancedPackLoader(
        base_loader=base_loader,
        dp_size=dp_size,
        dp_rank=dp_rank,
        cp_size=cp_size,
        max_pack_seqlen=max_pack_seqlen,
    )
