"""R2：三角形深度渲染器的**合成几何**验证（上线前必须全过）。

外审明确要求：自写光栅化不能"看起来像"就用，必须通过已知几何的逐像素测试。
这里四个测试，全部有解析解：

  T1 正对平面   ：z = 2.0 的大三角形铺满视野 → 每个被覆盖像素的深度必须**精确** = 2.0；
                  同时验证"顶点 z-buffer"在这个例子里只能命中 3 个像素（即旧口径的漏洞）。
  T2 遮挡       ：前后两个平行面（z=1.5 小面 / z=3.0 大面）→ 前面区域内深度 = 1.5，
                  其余 = 3.0；这是 z-buffer 的消隐测试。
  T3 透视正确性 ：斜面 z = a·x_cam + b·y_cam + c → 逐像素与解析值比对（阈值 1e-6 相对误差）。
                  朴素地在屏幕空间线性插值 z 会在这里失败，所以这条专门盯插值公式。
  T4 近平面/越界 ：部分顶点在相机后方的三角形必须被丢弃，不能产生伪深度。

用法：python scripts/test_mesh_depth_geometry.py   （退出码 0 = 全过）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.mesh_raster import render_depth_at_stride, vertex_zbuffer_depth  # noqa: E402

INTRINSIC = np.array([[570.0, 0.0, 319.5], [0.0, 570.0, 239.5], [0.0, 0.0, 1.0]])
SHAPE = (480, 640)
STRIDE = 8


def backproject(uu: np.ndarray, vv: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """抽样栅格像素 + 深度 → 相机坐标（与 pipeline 的反投影公式一致）。"""
    x = (uu * STRIDE - INTRINSIC[0, 2]) * depth / INTRINSIC[0, 0]
    y = (vv * STRIDE - INTRINSIC[1, 2]) * depth / INTRINSIC[1, 1]
    return np.stack([x, y, depth], -1)


def big_tri(z: float, margin: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """一个正对相机、**完整覆盖视野**的大三角形（顶点都在画面之外）。

    这样既测"三角形内部覆盖"（顶点投影命中 0 个像素，旧口径全漏），
    又保证遮挡测试里整幅抽样栅格都有表面。
    """
    verts = np.array([[-margin, -margin, z], [margin * 3, -margin, z],
                      [-margin, margin * 3, z]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    return verts, faces


def test_plane_and_hole() -> list[str]:
    """T1：正对平面深度必须精确；同时量化旧口径的漏洞。"""
    errs = []
    verts, faces = big_tri(2.0)
    depth, tri = render_depth_at_stride(verts, faces, INTRINSIC, SHAPE, STRIDE)
    hit = np.isfinite(depth)
    total = depth.size
    if hit.sum() != total:
        errs.append(f"T1 覆盖不足：{hit.sum()}/{total} 个抽样像素命中（三角形应覆盖全画面）")
    if not np.allclose(depth[hit], 2.0, atol=1e-9):
        errs.append(f"T1 深度不精确：最大偏差 {np.max(np.abs(depth[hit] - 2.0)):.3e}")
    old = vertex_zbuffer_depth(verts, INTRINSIC, SHAPE, STRIDE)
    old_hit = int(np.isfinite(old).sum())
    if old_hit > 3:
        errs.append(f"T1 旧口径预期几乎全漏（≤3 个顶点像素），实测 {old_hit}")
    print(f"  T1 正对平面：三角形渲染命中 {hit.sum()}/{total} 像素（深度精确）；"
          f"顶点 z-buffer 命中 {old_hit} 像素 → 旧口径在这种大面积三角形上漏掉全部覆盖")
    return errs


def test_occlusion() -> list[str]:
    """T2：前后两个**都覆盖全画面**的平面，前面必须完全挡住后面。"""
    errs = []
    v_back, _ = big_tri(3.0, margin=10.0)
    v_front, _ = big_tri(1.5, margin=5.0)
    verts = np.concatenate([v_back, v_front], 0)
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    depth, tri = render_depth_at_stride(verts, faces, INTRINSIC, SHAPE, STRIDE)
    hit = np.isfinite(depth)
    if hit.sum() != depth.size:
        errs.append(f"T2 覆盖不足：{hit.sum()}/{depth.size}")
    if not np.allclose(depth[hit], 1.5):
        n_back = int((depth[hit] != 1.5).sum())
        errs.append(f"T2 消隐失败：有 {n_back} 个像素没有被前面的平面遮挡")
    # faces = [[0,1,2] 后面, [3,4,5] 前面] → 获胜的三角形 id 必须是 1
    if not np.all(tri[hit] == 1):
        errs.append(f"T2 获胜三角形 id 不只来自前面的三角形（实测 {np.unique(tri[hit])}）")
    print(f"  T2 遮挡：{int(hit.sum())}/{depth.size} 像素全部为前面的 1.5（后面 3.0 完全被挡）")
    return errs


def test_perspective_correct() -> list[str]:
    """T3：斜面深度必须与解析解一致（这条专门抓"朴素线性插值 z"的错误）。"""
    errs = []
    # 斜面 z = 1 + 0.8 x_cam + 0.3 y_cam（斜率大到足以让"屏幕空间线性插值 z"明显出错）
    a, b = 0.8, 0.3
    pts_cam = []
    for uu, vv in ((-200, -150), (900, -150), (-200, 700)):
        # 先在 z=1 平面上取像素位置，再解出落在目标平面上的点
        x1 = (uu - INTRINSIC[0, 2]) / INTRINSIC[0, 0]
        y1 = (vv - INTRINSIC[1, 2]) / INTRINSIC[1, 1]
        # z = 1 + a x + b y，x = x1*z, y = y1*z ⇒ z(1 − a x1 − b y1) = 1
        z = 1.0 / (1.0 - a * x1 - b * y1)
        pts_cam.append([x1 * z, y1 * z, z])
    verts = np.asarray(pts_cam, np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    depth, _ = render_depth_at_stride(verts, faces, INTRINSIC, SHAPE, STRIDE)
    hit = np.isfinite(depth)
    vv_i, uu_i = np.nonzero(hit)
    pts = backproject(uu_i.astype(float), vv_i.astype(float), depth[hit])
    analytic = 1.0 + a * pts[:, 0] + b * pts[:, 1]
    rel = np.max(np.abs(depth[hit] - analytic) / analytic)
    if rel > 1e-6:
        errs.append(f"T3 透视正确性失败：最大相对误差 {rel:.3e}")
    # 反例检查：如果在屏幕空间线性插值 z（错误做法），误差应当明显
    gu, gv, gz = verts[:, 0] / verts[:, 2], verts[:, 1] / verts[:, 2], verts[:, 2]
    pu = INTRINSIC[0, 0] * gu + INTRINSIC[0, 2]
    pv = INTRINSIC[1, 1] * gv + INTRINSIC[1, 2]
    from t3sr.mesh_raster import _barycentric  # noqa: PLC0415
    w0, w1, w2 = _barycentric(pu, pv, uu_i * STRIDE, vv_i * STRIDE)
    w2 = 1 - w0 - w1
    naive = w0 * gz[0] + w1 * gz[1] + w2 * gz[2]
    naive_rel = np.max(np.abs(naive - analytic) / analytic)
    if naive_rel < 1e-3:
        errs.append("T3 反例无效：朴素线性插值的误差太小，说明这个测试区分不出两种做法")
    print(f"  T3 透视正确：最大相对误差 {rel:.2e}；"
          f"（对照）朴素线性插值 z 的误差 {naive_rel:.2e} → 测试确实能区分")
    return errs


def test_behind_camera() -> list[str]:
    """T4：相机后方的三角形必须被丢弃。"""
    errs = []
    verts = np.array([[0.0, 0.0, 2.0], [0.2, 0.0, -1.0], [0.0, 0.2, 2.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    depth, _ = render_depth_at_stride(verts, faces, INTRINSIC, SHAPE, STRIDE)
    if np.isfinite(depth).any():
        errs.append("T4 含负深度顶点的三角形没有被丢弃")
    print("  T4 近平面：含相机后方顶点的三角形已全部丢弃")
    return errs


def main() -> int:
    print("R2 合成几何验证：")
    errs: list[str] = []
    for fn in (test_plane_and_hole, test_occlusion, test_perspective_correct,
               test_behind_camera):
        errs += fn()
    if errs:
        print("\n失败项：")
        for e in errs:
            print("  ✗ " + e)
        return 1
    print("\n全部通过（4/4）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
