"""三角形面片深度渲染（R2：深度对照重建的核心组件）。

为什么需要：原来的 mesh-depth 对照把 **mesh 顶点**投影到像素栅格再做 z-buffer
（`scripts/make_mesh_depth_clouds.py`）。如果射线从三角形**内部**穿过、而该像素里
没有顶点落进去，这块表面就被漏掉——于是"只换深度来源"不成立：有效像素集合、
覆盖区域与采样密度会同时变化（第四轮外审 R2）。

本模块做正确的事：把 mesh 的**三角面片**投到像素栅格，用重心坐标判定像素是否落在
三角形内，深度按**透视正确**方式插值（屏幕空间线性插值 1/z），再做 z-buffer 消隐。

两个工程要点：
1. **只在抽样栅格上光栅化**：下游本来就按 `pixel_stride` 抽样（默认 8），
   所以只需算抽样像素上的深度，测试点数比全分辨率少 64 倍；
2. **按包围盒分流**：绝大多数三角形覆盖 1–4 个抽样像素 → 批量向量化；
   少数大三角形（墙、地板）逐个循环，数量少、成本可控。

正确性由 `scripts/test_mesh_depth_geometry.py` 用合成几何逐像素验证（平面/遮挡/
透视正确性/大三角形），不允许"渲染出来像"就上线。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SMALL = 4          # 包围盒 ≤ SMALL×SMALL 个抽样像素走向量化路径
EDGE_EPS = 1e-9    # 边界像素也算命中，避免面片之间出现细缝


def read_ply_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读 binary little-endian PLY 的 (顶点 xyz, 颜色 rgb/255, 三角面片)。"""
    scalar_types = {"char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
                    "short": "<i2", "ushort": "<u2", "int16": "<i2", "uint16": "<u2",
                    "int": "<i4", "uint": "<u4", "int32": "<i4", "uint32": "<u4",
                    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}
    path = Path(path)
    with path.open("rb") as fh:
        if fh.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {path}")
        fmt, element = None, None
        n_vertex = n_face = 0
        vprops: list[tuple[str, str]] = []
        while True:
            raw = fh.readline()
            if not raw:
                raise EOFError(f"unterminated PLY header: {path}")
            tok = raw.decode("ascii").strip().split()
            if tok[:1] == ["format"]:
                fmt = tok[1]
            elif tok[:1] == ["element"]:
                element = tok[1]
                n_vertex, n_face = ((int(tok[2]), n_face) if element == "vertex"
                                    else (n_vertex, int(tok[2])))
            elif tok[:1] == ["property"] and tok[1] != "list" and element == "vertex":
                vprops.append((tok[2], tok[1]))
            elif tok[:1] == ["end_header"]:
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"expect binary_little_endian PLY, got {fmt}")
        vdtype = np.dtype([(n, scalar_types[t]) for n, t in vprops])
        verts = np.frombuffer(fh.read(vdtype.itemsize * n_vertex), dtype=vdtype)
        xyz = np.stack([verts["x"], verts["y"], verts["z"]], -1).astype(np.float64)
        if all(n in (verts.dtype.names or ()) for n in ("red", "green", "blue")):
            rgb = np.stack([verts["red"], verts["green"], verts["blue"]], -1)
            rgb = rgb.astype(np.float32) / 255.0
        else:
            rgb = np.zeros((n_vertex, 3), np.float32)
        faces = np.zeros((0, 3), np.int64)
        if n_face:
            # face = list uchar int vertex_indices：1 字节计数 + 3×int32
            raw = np.frombuffer(fh.read(13 * n_face), dtype=np.uint8).reshape(n_face, 13)
            if not np.all(raw[:, 0] == 3):
                raise ValueError("only triangle faces are supported")
            faces = raw[:, 1:].copy().view("<i4").reshape(n_face, 3).astype(np.int64)
        return xyz, rgb, faces


def project(verts_cam: np.ndarray, intrinsic: np.ndarray,
            pixel_stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """相机坐标 → 抽样栅格坐标。返回 (抽样栅格下的 u、v, 深度 z)。"""
    z = verts_cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (intrinsic[0, 0] * verts_cam[:, 0] / z + intrinsic[0, 2]) / pixel_stride
        v = (intrinsic[1, 1] * verts_cam[:, 1] / z + intrinsic[1, 2]) / pixel_stride
    return u, v, z


def _barycentric(pu: np.ndarray, pv: np.ndarray, uu: np.ndarray, vv: np.ndarray):
    """屏幕空间重心坐标（pu/pv 是三角形三个顶点，uu/vv 是待测像素）。"""
    den = ((pv[1] - pv[2]) * (pu[0] - pu[2]) + (pu[2] - pu[1]) * (pv[0] - pv[2]))
    den = np.where(np.abs(den) < 1e-12, np.nan, den)
    w0 = ((pv[1] - pv[2]) * (uu - pu[2]) + (pu[2] - pu[1]) * (vv - pv[2])) / den
    w1 = ((pv[2] - pv[0]) * (uu - pu[2]) + (pu[0] - pu[2]) * (vv - pv[2])) / den
    return w0, w1, 1.0 - w0 - w1


def render_depth_at_stride(verts_cam: np.ndarray, faces: np.ndarray,
                           intrinsic: np.ndarray, shape: tuple[int, int],
                           pixel_stride: int) -> tuple[np.ndarray, np.ndarray]:
    """在抽样栅格上光栅化。返回 (深度图, 三角形 id 图)；无表面处为 inf / -1。"""
    h, w = shape
    gw, gh = len(range(0, w, pixel_stride)), len(range(0, h, pixel_stride))
    depth = np.full((gh, gw), np.inf, np.float64)
    tri_id = np.full((gh, gw), -1, np.int64)
    if faces.size == 0:
        return depth, tri_id

    u, v, z = project(verts_cam, intrinsic, pixel_stride)
    pu, pv, pz = u[faces], v[faces], z[faces]              # (F,3)
    ok = (pz > 0).all(1) & np.isfinite(pu).all(1) & np.isfinite(pv).all(1)

    lo_u = np.floor(np.where(ok, pu.min(1), 0)).astype(np.int64)
    hi_u = np.ceil(np.where(ok, pu.max(1), -1)).astype(np.int64)
    lo_v = np.floor(np.where(ok, pv.min(1), 0)).astype(np.int64)
    hi_v = np.ceil(np.where(ok, pv.max(1), -1)).astype(np.int64)
    ok &= (hi_u >= 0) & (lo_u <= gw - 1) & (hi_v >= 0) & (lo_v <= gh - 1)
    keep = np.flatnonzero(ok)
    if keep.size == 0:
        return depth, tri_id

    size_u, size_v = hi_u[keep] - lo_u[keep] + 1, hi_v[keep] - lo_v[keep] + 1
    is_small = (size_u <= SMALL) & (size_v <= SMALL)
    small_idx, large_idx = keep[is_small], keep[~is_small]

    if small_idx.size:
        du = np.arange(SMALL)[None, None, :]
        dv = np.arange(SMALL)[None, :, None]
        cu = lo_u[small_idx][:, None, None] + du
        cv = lo_v[small_idx][:, None, None] + dv
        su_small, sv_small = size_u[is_small], size_v[is_small]
        valid = ((du < su_small[:, None, None]) & (dv < sv_small[:, None, None]) &
                 (cu >= 0) & (cu <= gw - 1) & (cv >= 0) & (cv <= gh - 1))
        cu_c = np.clip(cu, 0, gw - 1)
        cv_c = np.clip(cv, 0, gh - 1)
        a_u, a_v = pu[small_idx, 0][:, None, None], pv[small_idx, 0][:, None, None]
        b_u, b_v = pu[small_idx, 1][:, None, None], pv[small_idx, 1][:, None, None]
        c_u, c_v = pu[small_idx, 2][:, None, None], pv[small_idx, 2][:, None, None]
        den = ((b_v - c_v) * (a_u - c_u) + (c_u - b_u) * (a_v - c_v))
        den = np.where(np.abs(den) < 1e-12, np.nan, den)
        w0 = ((b_v - c_v) * (cu - c_u) + (c_u - b_u) * (cv - c_v)) / den
        w1 = ((c_v - a_v) * (cu - c_u) + (a_u - c_u) * (cv - c_v)) / den
        w2 = 1.0 - w0 - w1
        inside = valid & (w0 >= -EDGE_EPS) & (w1 >= -EDGE_EPS) & (w2 >= -EDGE_EPS)
        if inside.any():
            iz = 1.0 / pz[small_idx]                         # (n,3)
            cand = 1.0 / (w0 * iz[:, 0:1, None] + w1 * iz[:, 1:2, None]
                          + w2 * iz[:, 2:3, None])
            flat_inside = inside.ravel()                     # (n*SMALL*SMALL,)
            flat_pix = (cv_c * gw + cu_c).ravel()[flat_inside]
            flat_z = cand.ravel()[flat_inside]
            flat_tri = np.repeat(small_idx, SMALL * SMALL)[flat_inside]
            # 同一像素可能有多个候选：取最近的那个（scatter-min）
            order = np.lexsort((flat_z, flat_pix))
            pix_s, z_s, tri_s = flat_pix[order], flat_z[order], flat_tri[order]
            first = np.ones(pix_s.size, bool)
            first[1:] = pix_s[1:] != pix_s[:-1]
            depth.ravel()[pix_s[first]] = z_s[first]
            tri_id.ravel()[pix_s[first]] = tri_s[first]

    for t in large_idx:                                      # 大三角形：逐个光栅化
        if not np.isfinite(pu[t]).all():
            continue
        l_u, h_u = max(0, int(lo_u[t])), min(gw - 1, int(hi_u[t]))
        l_v, h_v = max(0, int(lo_v[t])), min(gh - 1, int(hi_v[t]))
        if h_u < l_u or h_v < l_v:
            continue
        uu, vv = np.meshgrid(np.arange(l_u, h_u + 1), np.arange(l_v, h_v + 1))
        w0, w1, w2 = _barycentric(pu[t], pv[t], uu, vv)
        inside = ((w0 >= -EDGE_EPS) & (w1 >= -EDGE_EPS) & (w2 >= -EDGE_EPS))
        if not inside.any():
            continue
        iz = 1.0 / pz[t]
        cand = 1.0 / (w0 * iz[0] + w1 * iz[1] + w2 * iz[2])
        cur = depth[l_v:h_v + 1, l_u:h_u + 1]
        better = inside & (cand < cur)
        cur[better] = cand[better]
        tri_id[l_v:h_v + 1, l_u:h_u + 1][better] = t
    return depth, tri_id


def vertex_zbuffer_depth(verts_cam: np.ndarray, intrinsic: np.ndarray,
                         shape: tuple[int, int], pixel_stride: int) -> np.ndarray:
    """旧口径（用于对照）：顶点投影 + 每像素 z-buffer，等价于 make_mesh_depth_clouds.py。"""
    h, w = shape
    gw, gh = len(range(0, w, pixel_stride)), len(range(0, h, pixel_stride))
    u, v, z = project(verts_cam, intrinsic, pixel_stride)
    ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    keep = (z > 0) & np.isfinite(u) & np.isfinite(v) & \
           (ui >= 0) & (ui < gw) & (vi >= 0) & (vi < gh)
    depth = np.full((gh, gw), np.inf, np.float64)
    if not keep.any():
        return depth
    pix = vi[keep] * gw + ui[keep]
    zz = z[keep]
    order = np.lexsort((zz, pix))
    pix_s, z_s = pix[order], zz[order]
    first = np.ones(pix_s.size, bool)
    first[1:] = pix_s[1:] != pix_s[:-1]
    depth.ravel()[pix_s[first]] = z_s[first]
    return depth
