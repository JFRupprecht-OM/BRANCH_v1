"""Closed legacy-to-owner state-key mappings used during conversion."""

from __future__ import annotations

from collections import OrderedDict
import re
from typing import Mapping, Sequence

import torch


class MappingError(ValueError):
    """Raised when independent conversion mappings or tensor signatures differ."""


_BRIDGE = re.compile(r"^bridge\.bridge\.(\d+)\.(conv|bn)\.(.+)$")
_UP = re.compile(
    r"^up_blocks\.(\d+)\.conv_block_([12])\.(conv|bn)\.(.+)$"
)
_OWNERS = frozenset({"branch.seg", "branch.bud", "branch.age"})


def map_legacy_key(source_key: str, owner: str) -> str:
    """Apply only the explicit wrapper-family rules approved by the plan."""
    if owner not in _OWNERS:
        raise MappingError(f"Unsupported conversion owner {owner!r}")
    if not isinstance(source_key, str) or not source_key:
        raise MappingError("Legacy state keys must be non-empty strings")

    bridge = _BRIDGE.fullmatch(source_key)
    if bridge:
        index, kind, suffix = bridge.groups()
        member = "0" if kind == "conv" else "1"
        if owner == "branch.age":
            return f"bridge.{index}.block.{member}.{suffix}"
        return f"bridge.block.{index}.block.{member}.{suffix}"

    up = _UP.fullmatch(source_key)
    if up:
        index, block, kind, suffix = up.groups()
        member = "0" if kind == "conv" else "1"
        if owner == "branch.age":
            return (
                f"up_blocks.{index}.conv.{int(block) - 1}.block."
                f"{member}.{suffix}"
            )
        return f"up_blocks.{index}.conv{block}.block.{member}.{suffix}"

    if owner == "branch.age" and source_key.startswith("out."):
        return "output." + source_key[len("out.") :]
    return source_key


def derive_mapping(
    source_keys: Sequence[str],
    target_keys: Sequence[str],
    *,
    owner: str,
) -> OrderedDict[str, str]:
    """Require explicit-name and independent ordered-list derivations to agree."""
    source = list(source_keys)
    target = list(target_keys)
    if len(source) != len(target):
        raise MappingError(
            f"State-entry count mismatch for {owner}: source={len(source)}, target={len(target)}"
        )
    if len(source) != len(set(source)):
        raise MappingError(f"Legacy state for {owner} contains duplicate keys")
    if len(target) != len(set(target)):
        raise MappingError(f"Target state for {owner} contains duplicate keys")

    by_name = OrderedDict((key, map_legacy_key(key, owner)) for key in source)
    mapped_names = list(by_name.values())
    if len(mapped_names) != len(set(mapped_names)):
        duplicates = sorted({key for key in mapped_names if mapped_names.count(key) > 1})
        raise MappingError(
            f"Explicit name rules for {owner} produce duplicate target key(s): {duplicates}"
        )
    missing = sorted(set(target) - set(mapped_names))
    unexpected = sorted(set(mapped_names) - set(target))
    if missing or unexpected:
        raise MappingError(
            f"Explicit name mapping for {owner} disagrees with target keyspace; "
            f"missing={missing}, unexpected={unexpected}"
        )

    by_position = OrderedDict(zip(source, target))
    disagreements = [
        (key, by_name[key], by_position[key])
        for key in source
        if by_name[key] != by_position[key]
    ]
    if disagreements:
        key, named, positioned = disagreements[0]
        raise MappingError(
            f"Name and position mappings disagree for {owner} key {key!r}: "
            f"name={named!r}, position={positioned!r}; "
            f"total disagreements={len(disagreements)}"
        )
    return by_name


def _portable_tensor(value: object, key: str, owner: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise MappingError(
            f"Legacy state value {key!r} for {owner} is {type(value).__name__}, not a tensor"
        )
    if value.layout != torch.strided:
        raise MappingError(f"Legacy state tensor {key!r} for {owner} is not dense strided")
    if value.device.type != "cpu":
        raise MappingError(
            f"Legacy state tensor {key!r} for {owner} is on {value.device}, not CPU"
        )
    if value.is_sparse or value.is_quantized:
        raise MappingError(f"Legacy state tensor {key!r} for {owner} is sparse or quantized")
    result = value.detach().contiguous()
    if result.dtype not in (torch.float32, torch.int64):
        raise MappingError(
            f"Legacy state tensor {key!r} for {owner} uses unsupported dtype {result.dtype}"
        )
    return result


def map_state_dict(
    source_state: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
    *,
    owner: str,
) -> OrderedDict[str, torch.Tensor]:
    """Map without casting, dropping, filling, or shape-only matching."""
    if not isinstance(source_state, Mapping) or not isinstance(target_state, Mapping):
        raise MappingError("Source and target states must be mappings")
    mapping = derive_mapping(list(source_state), list(target_state), owner=owner)
    result: OrderedDict[str, torch.Tensor] = OrderedDict()
    for source_key, target_key in mapping.items():
        source = _portable_tensor(source_state[source_key], source_key, owner)
        target = target_state[target_key]
        if not isinstance(target, torch.Tensor):
            raise MappingError(f"Target state value {target_key!r} is not a tensor")
        if source.shape != target.shape or source.dtype != target.dtype:
            raise MappingError(
                f"Tensor signature mismatch for {owner}: {source_key!r} -> {target_key!r}; "
                f"source={tuple(source.shape)}/{source.dtype}, "
                f"target={tuple(target.shape)}/{target.dtype}"
            )
        result[target_key] = source
    return result
