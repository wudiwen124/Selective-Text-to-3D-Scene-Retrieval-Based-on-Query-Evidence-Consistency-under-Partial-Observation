"""Minimal, dependency-light ScanNet readers used by the Gate-0 pilot.

The official ScanNet SensorData reader is Python-2-oriented and loads every
compressed frame into memory.  This module indexes frame offsets instead, so a
multi-gigabyte ``.sens`` file can be sampled without holding it in RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import re
import struct
import zlib

import numpy as np


COLOR_COMPRESSION = {-1: "unknown", 0: "raw", 1: "png", 2: "jpeg"}
DEPTH_COMPRESSION = {-1: "unknown", 0: "raw_ushort", 1: "zlib_ushort", 2: "occi_ushort"}

_VOXEL_BITS = 21
_VOXEL_BIAS = 1 << (_VOXEL_BITS - 1)
_VOXEL_MASK = (1 << _VOXEL_BITS) - 1


@dataclass(frozen=True)
class SensFrame:
    camera_to_world: np.ndarray
    timestamp_color: int
    timestamp_depth: int
    color_offset: int
    color_size: int
    depth_offset: int
    depth_size: int


class SensReader:
    """Index a ScanNet ``.sens`` file and decode selected depth frames."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.frames: list[SensFrame] = []
        self._load_index()

    @staticmethod
    def _read_exact(handle, size: int) -> bytes:
        data = handle.read(size)
        if len(data) != size:
            raise EOFError(f"expected {size} bytes, received {len(data)}")
        return data

    def _load_index(self) -> None:
        with self.path.open("rb") as handle:
            version = struct.unpack("<I", self._read_exact(handle, 4))[0]
            if version != 4:
                raise ValueError(f"unsupported .sens version {version}: {self.path}")

            name_length = struct.unpack("<Q", self._read_exact(handle, 8))[0]
            self.sensor_name = self._read_exact(handle, name_length).decode("utf-8", errors="replace")

            def matrix() -> np.ndarray:
                return np.asarray(
                    struct.unpack("<16f", self._read_exact(handle, 64)), dtype=np.float32
                ).reshape(4, 4)

            self.intrinsic_color = matrix()
            self.extrinsic_color = matrix()
            self.intrinsic_depth = matrix()
            self.extrinsic_depth = matrix()
            color_code = struct.unpack("<i", self._read_exact(handle, 4))[0]
            depth_code = struct.unpack("<i", self._read_exact(handle, 4))[0]
            self.color_compression = COLOR_COMPRESSION[color_code]
            self.depth_compression = DEPTH_COMPRESSION[depth_code]
            (
                self.color_width,
                self.color_height,
                self.depth_width,
                self.depth_height,
            ) = struct.unpack("<4I", self._read_exact(handle, 16))
            self.depth_shift = struct.unpack("<f", self._read_exact(handle, 4))[0]
            frame_count = struct.unpack("<Q", self._read_exact(handle, 8))[0]

            for _ in range(frame_count):
                pose = matrix()
                timestamp_color, timestamp_depth, color_size, depth_size = struct.unpack(
                    "<4Q", self._read_exact(handle, 32)
                )
                color_offset = handle.tell()
                depth_offset = color_offset + color_size
                self.frames.append(
                    SensFrame(
                        camera_to_world=pose,
                        timestamp_color=timestamp_color,
                        timestamp_depth=timestamp_depth,
                        color_offset=color_offset,
                        color_size=color_size,
                        depth_offset=depth_offset,
                        depth_size=depth_size,
                    )
                )
                handle.seek(color_size + depth_size, 1)

            # ScanNet files may append an IMU block after all RGB-D frames.
            # The official SensorData reader stops here as well; keep the byte
            # count for auditing but do not mistake valid IMU data for damage.
            file_size = self.path.stat().st_size
            if handle.tell() > file_size:
                raise ValueError(
                    f".sens RGB-D index ended past EOF at {handle.tell()} (size={file_size})"
                )
            self.trailing_bytes = file_size - handle.tell()

    def read_depth(self, frame_index: int) -> np.ndarray:
        frame = self.frames[frame_index]
        with self.path.open("rb") as handle:
            handle.seek(frame.depth_offset)
            payload = self._read_exact(handle, frame.depth_size)
        if self.depth_compression == "zlib_ushort":
            payload = zlib.decompress(payload)
        elif self.depth_compression != "raw_ushort":
            raise NotImplementedError(f"depth compression: {self.depth_compression}")
        expected = self.depth_width * self.depth_height
        depth = np.frombuffer(payload, dtype="<u2", count=expected)
        if depth.size != expected:
            raise ValueError(f"bad depth frame {frame_index}: {depth.size} pixels, expected {expected}")
        return depth.reshape(self.depth_height, self.depth_width)

    def aligned_points(
        self,
        frame_index: int,
        axis_alignment: np.ndarray,
        pixel_stride: int = 8,
        min_depth_m: float = 0.1,
        max_depth_m: float = 5.0,
    ) -> np.ndarray:
        frame = self.frames[frame_index]
        pose = frame.camera_to_world
        if not np.isfinite(pose).all() or np.allclose(pose, 0):
            return np.empty((0, 3), dtype=np.float32)

        depth = self.read_depth(frame_index)[::pixel_stride, ::pixel_stride].astype(np.float32)
        depth /= float(self.depth_shift)
        vv, uu = np.indices(depth.shape, dtype=np.float32)
        uu *= pixel_stride
        vv *= pixel_stride
        valid = (depth >= min_depth_m) & (depth <= max_depth_m) & np.isfinite(depth)
        if not np.any(valid):
            return np.empty((0, 3), dtype=np.float32)

        z = depth[valid]
        intrinsic = self.intrinsic_depth
        x = (uu[valid] - intrinsic[0, 2]) * z / intrinsic[0, 0]
        y = (vv[valid] - intrinsic[1, 2]) * z / intrinsic[1, 1]
        camera = np.column_stack((x, y, z, np.ones_like(z)))
        transform = axis_alignment @ pose
        aligned = (transform @ camera.T).T[:, :3]
        return aligned.astype(np.float32, copy=False)


def read_axis_alignment(path: str | Path) -> np.ndarray:
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(r"^axisAlignment\s*=\s*(.+)$", text, flags=re.MULTILINE)
    if not match:
        raise ValueError(f"axisAlignment missing from {path}")
    values = np.fromstring(match.group(1), sep=" ", dtype=np.float64)
    if values.size != 16:
        raise ValueError(f"axisAlignment has {values.size} values in {path}")
    return values.reshape(4, 4)


def read_ply_vertices(path: str | Path) -> np.ndarray:
    """Read x/y/z vertices from an ASCII or binary little-endian PLY."""

    path = Path(path)
    scalar_types = {
        "char": "i1",
        "uchar": "u1",
        "int8": "i1",
        "uint8": "u1",
        "short": "<i2",
        "ushort": "<u2",
        "int16": "<i2",
        "uint16": "<u2",
        "int": "<i4",
        "uint": "<u4",
        "int32": "<i4",
        "uint32": "<u4",
        "float": "<f4",
        "float32": "<f4",
        "double": "<f8",
        "float64": "<f8",
    }
    with path.open("rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {path}")
        fmt = None
        vertex_count = None
        current_element = None
        vertex_properties: list[tuple[str, str]] = []
        while True:
            raw = handle.readline()
            if not raw:
                raise EOFError(f"unterminated PLY header: {path}")
            line = raw.decode("ascii").strip()
            tokens = line.split()
            if tokens[:1] == ["format"]:
                fmt = tokens[1]
            elif tokens[:1] == ["element"]:
                current_element = tokens[1]
                if current_element == "vertex":
                    vertex_count = int(tokens[2])
            elif tokens[:1] == ["property"] and current_element == "vertex":
                if tokens[1] == "list":
                    raise ValueError("list property in vertex element is unsupported")
                vertex_properties.append((tokens[2], tokens[1]))
            elif line == "end_header":
                data_offset = handle.tell()
                break

    if vertex_count is None or fmt is None:
        raise ValueError(f"incomplete PLY header: {path}")
    names = [name for name, _ in vertex_properties]
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError(f"PLY has no x/y/z vertex properties: {path}")

    if fmt == "binary_little_endian":
        dtype = np.dtype([(name, scalar_types[kind]) for name, kind in vertex_properties])
        with path.open("rb") as handle:
            handle.seek(data_offset)
            data = np.fromfile(handle, dtype=dtype, count=vertex_count)
        return np.column_stack((data["x"], data["y"], data["z"])).astype(np.float32)
    if fmt == "ascii":
        data = np.loadtxt(path, skiprows=sum(1 for _ in path.open("rb") if _ != b"end_header\n"))
        index = {name: i for i, name in enumerate(names)}
        return data[:vertex_count, [index["x"], index["y"], index["z"]]].astype(np.float32)
    raise NotImplementedError(f"PLY format: {fmt}")


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to an (N, 3) point array."""
    homogeneous = np.column_stack((points, np.ones(points.shape[0], dtype=points.dtype)))
    return (transform @ homogeneous.T).T[:, :3].astype(np.float32, copy=False)


def read_ply_vertices_rgb(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read xyz plus rgb from a binary little-endian PLY.

    ScanNet 的 `_vh_clean_2.ply` 里带 `red/green/blue/alpha`（都是 uchar），
    但 `read_ply_vertices` 只返回 xyz。OpenShape 的点云塔是 rgb 变体，
    需要颜色，因此单独提供这个 reader（返回值归一到 [0,1]）。
    """
    path = Path(path)
    scalar_types = {
        "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
        "short": "<i2", "ushort": "<u2", "int16": "<i2", "uint16": "<u2",
        "int": "<i4", "uint": "<u4", "int32": "<i4", "uint32": "<u4",
        "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    }
    with path.open("rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {path}")
        fmt = None
        vertex_count = None
        current_element = None
        vertex_properties: list[tuple[str, str]] = []
        while True:
            raw = handle.readline()
            if not raw:
                raise EOFError(f"unterminated PLY header: {path}")
            line = raw.decode("ascii").strip()
            tokens = line.split()
            if tokens[:1] == ["format"]:
                fmt = tokens[1]
            elif tokens[:1] == ["element"]:
                current_element = tokens[1]
                if current_element == "vertex":
                    vertex_count = int(tokens[2])
            elif tokens[:1] == ["property"] and current_element == "vertex":
                vertex_properties.append((tokens[2], tokens[1]))
            elif line == "end_header":
                data_offset = handle.tell()
                break

    if fmt != "binary_little_endian":
        raise NotImplementedError(f"only binary_little_endian PLY is supported here: {fmt}")
    names = [name for name, _ in vertex_properties]
    needed = {"x", "y", "z", "red", "green", "blue"}
    if not needed.issubset(names):
        raise ValueError(f"PLY lacks {sorted(needed - set(names))}: {path}")

    dtype = np.dtype([(name, scalar_types[kind]) for name, kind in vertex_properties])
    with path.open("rb") as handle:
        handle.seek(data_offset)
        data = np.fromfile(handle, dtype=dtype, count=vertex_count)
    xyz = np.column_stack((data["x"], data["y"], data["z"])).astype(np.float32)
    rgb = np.column_stack((data["red"], data["green"], data["blue"])).astype(np.float32)
    return xyz, rgb / 255.0


def voxel_indices(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if points.size == 0:
        return np.empty((0, 3), dtype=np.int32)
    return np.floor(points / voxel_size).astype(np.int32)


def pack_voxels(indices: np.ndarray) -> np.ndarray:
    """Pack signed 3-D voxel coordinates into unique uint64 keys."""

    if indices.size == 0:
        return np.empty(0, dtype=np.uint64)
    shifted = indices.astype(np.int64) + _VOXEL_BIAS
    if np.any(shifted < 0) or np.any(shifted > _VOXEL_MASK):
        raise ValueError("voxel coordinate exceeds 21-bit packing range")
    packed = (
        (shifted[:, 0].astype(np.uint64) << np.uint64(2 * _VOXEL_BITS))
        | (shifted[:, 1].astype(np.uint64) << np.uint64(_VOXEL_BITS))
        | shifted[:, 2].astype(np.uint64)
    )
    return np.unique(packed)


def unpack_voxels(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint64)
    x = (packed >> np.uint64(2 * _VOXEL_BITS)) & np.uint64(_VOXEL_MASK)
    y = (packed >> np.uint64(_VOXEL_BITS)) & np.uint64(_VOXEL_MASK)
    z = packed & np.uint64(_VOXEL_MASK)
    return np.column_stack((x, y, z)).astype(np.int64) - _VOXEL_BIAS


def load_instances(
    mesh_points_aligned: np.ndarray,
    segs_path: str | Path,
    aggregation_path: str | Path,
    voxel_size: float,
) -> list[dict]:
    seg_indices = np.asarray(
        json.loads(Path(segs_path).read_text(encoding="utf-8"))["segIndices"], dtype=np.int32
    )
    if seg_indices.size != mesh_points_aligned.shape[0]:
        raise ValueError(
            f"segIndices={seg_indices.size}, mesh vertices={mesh_points_aligned.shape[0]}"
        )
    groups = json.loads(Path(aggregation_path).read_text(encoding="utf-8"))["segGroups"]
    max_seg = int(seg_indices.max(initial=-1))
    seg_to_group = np.full(max_seg + 1, -1, dtype=np.int32)
    for group_index, group in enumerate(groups):
        for segment in group.get("segments", []):
            if 0 <= int(segment) <= max_seg:
                seg_to_group[int(segment)] = group_index
    vertex_group = seg_to_group[seg_indices]

    instances: list[dict] = []
    for group_index, group in enumerate(groups):
        points = mesh_points_aligned[vertex_group == group_index]
        codes = pack_voxels(voxel_indices(points, voxel_size))
        instances.append(
            {
                "instance_id": int(group.get("objectId", group.get("id", group_index))),
                "label": str(group.get("label", "unknown")).strip().lower(),
                "vertex_count": int(points.shape[0]),
                "voxel_codes": codes,
            }
        )
    return instances
