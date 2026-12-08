"""Write robustness to TensorBoard, beside the reward curve, with no TensorBoard installed.

``robots watch --tensorboard DIR`` adds one point per checkpoint: the share of the suite it passes
(``creature_lab/pass_rate``) and each case as 1 (passed) or 0 (``creature_lab/case/<name>``), at
the checkpoint's training iteration. Point TensorBoard at the training run's log folder and this
one together, and robustness sits under the reward.

The file is TensorBoard's own event format (a TFRecord of ``Event`` protocol buffers), written
here by hand: a length, its checksum, the record and its checksum, with CRC-32C.
"""

from __future__ import annotations

import re
import socket
import struct
import time
from pathlib import Path

_TABLE: list[int] = []


def _crc32c(data: bytes) -> int:
    if not _TABLE:
        for byte in range(256):
            crc = byte
            for _ in range(8):
                crc = (crc >> 1) ^ 0x82F63B78 if crc & 1 else crc >> 1
            _TABLE.append(crc)
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _masked(data: bytes) -> int:
    crc = _crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        part = value & 0x7F
        value >>= 7
        out.append(part | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number: int, wire: int, payload: bytes) -> bytes:
    key = _varint((number << 3) | wire)
    if wire == 2:
        return key + _varint(len(payload)) + payload
    return key + payload


def _event(wall_time: float, step: int | None = None, **content: bytes) -> bytes:
    """An ``Event``: wall_time (1, double), step (2, int64), file_version (3) or summary (5)."""
    data = _field(1, 1, struct.pack("<d", wall_time))
    if step is not None:
        data += _field(2, 0, _varint(step))
    if "file_version" in content:
        data += _field(3, 2, content["file_version"])
    if "summary" in content:
        data += _field(5, 2, content["summary"])
    return data


def _summary(scalars: dict[str, float]) -> bytes:
    """A ``Summary`` of ``Value``s: tag (1, string), simple_value (2, float)."""
    return b"".join(
        _field(1, 2, _field(1, 2, tag.encode("utf-8")) + _field(2, 5, struct.pack("<f", value)))
        for tag, value in scalars.items()
    )


def _record(data: bytes) -> bytes:
    length = struct.pack("<Q", len(data))
    return length + struct.pack("<I", _masked(length)) + data + struct.pack("<I", _masked(data))


class EventWriter:
    """Appends scalars to one TensorBoard events file in ``logdir``."""

    def __init__(self, logdir: Path) -> None:
        self.logdir = Path(logdir)
        self.logdir.mkdir(parents=True, exist_ok=True)
        now = time.time()
        name = f"events.out.tfevents.{int(now)}.{socket.gethostname()}.creature-lab"
        self.path = self.logdir / name
        with self.path.open("ab") as handle:
            handle.write(_record(_event(now, file_version=b"brain.Event:2")))

    def scalars(self, step: int, values: dict[str, float], wall_time: float | None = None) -> None:
        with self.path.open("ab") as handle:
            data = _event(wall_time or time.time(), step, summary=_summary(values))
            handle.write(_record(data))


def read_scalars(path: Path) -> list[tuple[int, dict[str, float]]]:
    """The scalars in an events file this module wrote, checksums checked (for tests)."""
    data = Path(path).read_bytes()
    out, index = [], 0
    while index < len(data):
        (length,) = struct.unpack_from("<Q", data, index)
        (crc,) = struct.unpack_from("<I", data, index + 8)
        if crc != _masked(data[index : index + 8]):
            raise ValueError("bad length checksum")
        body = data[index + 12 : index + 12 + length]
        (crc,) = struct.unpack_from("<I", data, index + 12 + length)
        if crc != _masked(body):
            raise ValueError("bad record checksum")
        index += 16 + length
        step, values = _parse_event(body)
        if values:
            out.append((step, values))
    return out


def _parse_event(body: bytes) -> tuple[int, dict[str, float]]:
    from creature_lab.robots.policies import _fields
    from creature_lab.robots.policies import _varint as read_varint

    step = 0
    index = 0
    while index < len(body):
        key, index = read_varint(body, index)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, index = read_varint(body, index)
            if number == 2:
                step = value
        elif wire == 1:
            index += 8
        elif wire == 5:
            index += 4
        elif wire == 2:
            length, index = read_varint(body, index)
            index += length
    values: dict[str, float] = {}
    for number, summary in _fields(body):
        if number != 5:
            continue
        for field, value in _fields(summary):
            if field != 1:
                continue
            tag = next((p for f, p in _fields(value) if f == 1), b"").decode("utf-8")
            float_at = value.find(b"\x15")
            values[tag] = struct.unpack_from("<f", value, float_at + 1)[0]
    return step, values


def iteration(label: str, fallback: int) -> int:
    """A checkpoint's training iteration from its label (``model_1500``, ``step_01400``)."""
    match = re.search(r"(\d+)$", label)
    return int(match.group(1)) if match else fallback
