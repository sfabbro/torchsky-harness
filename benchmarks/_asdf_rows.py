"""Some rows of the images in an ASDF file on a web server, without the rest of the file.

A raw file of Roman holds a gigabyte, and its reference files up to another one. The comparison of
ramps needs a quarter of the rows of two arrays.
"""

from __future__ import annotations

import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

AGENT = {"User-Agent": "python-urllib"}
BLOCK = b"\xd3BLK"
KINDS = {
    "int32": "i4",
    "uint16": "u2",
    "uint32": "u4",
    "float32": "f4",
    "float64": "f8",
}


class _Plain(yaml.SafeLoader):
    """Tags say which class of a library a node belongs to. Here all stay plain."""


def _untagged(loader, _, node):
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_Plain.add_multi_constructor("", _untagged)


def _part(url: str, first: int, last: int, tries: int = 4) -> bytes:
    """The bytes from ``first`` up to ``last``."""
    headers = AGENT | {"Range": f"bytes={first}-{last - 1}"}
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as answer:
                if answer.status != 206:
                    raise ValueError(f"{url}: the server gives whole files only")
                return answer.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    raise AssertionError("unreachable")


class RemoteAsdf:
    """The tree of a file, and rows of its uncompressed arrays."""

    def __init__(self, url: str):
        self.url = url
        size = 1 << 18
        head = _part(url, 0, size)
        while (start := head.find(b"\n" + BLOCK) + 1) == 0:
            if len(head) < size:
                raise ValueError(f"{url} has no blocks of data")
            size *= 2
            head = _part(url, 0, size)
        self.tree = yaml.load(head[:start], _Plain)  # noqa: S506 - it is a SafeLoader
        self._starts = [start]  # of the blocks' headers
        self._data: list[int] = []

    def _block(self, number: int) -> int:
        """Where the data of a block begins."""
        while len(self._data) <= number:
            at = self._starts[-1]
            head = _part(self.url, at, at + 54)
            if head[:4] != BLOCK:
                raise ValueError(f"{self.url} has no block {number}")
            size, _, packed, allocated = struct.unpack(">HI4sQ", head[4:22])
            if packed != b"\0" * 4:
                raise ValueError(f"block {len(self._data)} of {self.url} is compressed")
            self._data.append(at + 6 + size)
            self._starts.append(at + 6 + size + allocated)
        return self._data[number]

    def rows(self, node: dict, first: int, last: int) -> np.ndarray:
        """``(..., last - first, W)`` of an array of images, in any order and direction."""
        kind = np.dtype(
            {"little": "<", "big": ">"}[node["byteorder"]] + KINDS[node["datatype"]]
        )
        *planes, height, width = node["shape"]
        steps = node.get("strides")
        if steps is None:
            steps = kind.itemsize * np.cumprod([1, *node["shape"][:0:-1]])[::-1]
        *between, down, across = map(int, steps)
        start = self._block(node["source"]) + node.get("offset", 0) + first * down
        ends = [(last - first - 1) * down, (width - 1) * across]
        before = -sum(min(0, e) for e in ends)
        size = before + sum(max(0, e) for e in ends) + kind.itemsize

        def one(place: tuple[int, ...]) -> np.ndarray:
            at = start - before + sum(p * s for p, s in zip(place, between))
            data = _part(self.url, at, at + size)
            shape = (last - first, width)
            plane = np.ndarray(shape, kind, data, before, (down, across))
            return plane.astype(kind.newbyteorder("="))

        with ThreadPoolExecutor(6) as pool:
            images = list(pool.map(one, np.ndindex(*planes)))
        return np.stack(images).reshape(*planes, last - first, width)
