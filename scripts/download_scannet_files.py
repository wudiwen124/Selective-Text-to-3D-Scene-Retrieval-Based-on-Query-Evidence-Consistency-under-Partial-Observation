"""批量下载 ScanNet v2 原始文件（按场景 / 按文件类型 / 可先探测体积）。

为什么不用官方 ``download-scannet.py``：官方脚本一次只能 ``--id`` 一个场景加
``--type`` 一种文件，下 705 个场景的标注要起 1400 多个进程。这里复用同一个
URL 规则（``BASE_URL + '<scanId>/<scanId><suffix>'``），支持并发、断点续传、
体积校验，并且能 ``--dry-run`` 只发 HEAD 请求拿 Content-Length 做容量规划。

典型用法（在工程根目录执行）：

    # 1) 只探测体积，不下载
    python scripts/download_scannet_files.py --splits train val --types aggregation --dry-run

    # 2) 下全部 SceneDepict 场景的标注（约几 MB），解锁 Gate-0 的 query audit
    python scripts/download_scannet_files.py --splits train val --types aggregation txt

    # 3) 下指定场景的几何文件（几十 GB / 20 个场景）
    python scripts/download_scannet_files.py --scenes-file configs/prototype_scenes.txt \
        --types sens ply segs aggregation txt

每次运行都会把结果追加写入 outputs/tables/scannet_download_manifest.csv。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


# Windows 控制台默认 GBK，直接 print 中文会抛 UnicodeEncodeError。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:  # Python < 3.7
    pass


# ScanNet 的分发路径有个坑：v2 release 里没有 .sens，原始 RGB-D 序列仍然放在
# v1/scans 下（官方 download-scannet.py 的 use_v1_sens 开关就是干这个的），
# 其余 mesh / 标注文件都在 v2/scans。
BASE_V2 = "http://kaldir.vc.cit.tum.de/scannet/v2/scans/"
BASE_V1 = "http://kaldir.vc.cit.tum.de/scannet/v1/scans/"

# 各文件类型的基线路径
TYPE_BASE = {
    "aggregation": BASE_V2,
    "txt": BASE_V2,
    "segs": BASE_V2,
    "ply": BASE_V2,
    "labels": BASE_V2,
    "sens": BASE_V1,
}
ROOT = Path(__file__).resolve().parents[1]

# 本项目需要的文件类型。键是命令行里用的短名，值是 <scanId> 后面的后缀。
FILE_TYPES = {
    "aggregation": ".aggregation.json",           # instance 类别标注，算 |C_ann| 只要它
    "txt": ".txt",                                # axisAlignment + 场景元数据
    "segs": "_vh_clean_2.0.010000.segs.json",      # vertex -> superpoint segment
    "ply": "_vh_clean_2.ply",                     # 完整重建 mesh
    "sens": ".sens",                              # RGB-D / 位姿 / 内参
    "labels": "_vh_clean_2.labels.ply",           # 本课题不用，备查
}

TIMEOUT = 60
HEAD_RETRIES = 3

# 可通过 --proxy 替换。2026-09-25 实测：BIT-Web 晚高峰直连 TUM 只有 0.15 MB/s，
# 经本地代理 2.44 MB/s（快 16 倍），因为绕开了 CERNET 拥堵的国际出口。
OPENER = urllib.request.build_opener()


def scene_list_from_descriptions(split: str) -> list[str]:
    """从 SceneDepict 文本 json 里取该 split 的场景 id（升序、去重）。"""
    names = {
        "train": "3D_Text_Retrv_train_final_sorted.json",
        "val": "3D_Text_Retrv_val_final_sorted.json",
    }
    path = ROOT / "data" / "scenedepict" / names[split]
    records = json.loads(path.read_text(encoding="utf-8"))
    return sorted({r["scene_id"] for r in records})


def head_size(url: str) -> int | None:
    """HEAD 取 Content-Length。

    返回：字节数 / 0（服务器未给长度）/ None（404，文件确实不存在）/
    -1（重试后仍然失败，例如 502、超时等暂时性错误）。

    2026-09-25 踩坑：服务器偶发 502，早期版本对非 404 的 HTTPError 直接
    re-raise，导致整个批量下载崩掉、manifest 也没写成。
    """
    for attempt in range(HEAD_RETRIES):
        try:
            request = urllib.request.Request(url, method="HEAD")
            with OPENER.open(request, timeout=TIMEOUT) as response:
                length = response.headers.get("Content-Length")
                return int(length) if length is not None else 0
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if attempt == HEAD_RETRIES - 1:
                return -1
        except Exception:  # noqa: BLE001 - 暂时性网络错误，退避重试
            if attempt == HEAD_RETRIES - 1:
                return -1
        time.sleep(2 * (attempt + 1))
    return -1


def download(url: str, target: Path, expected: int | None) -> str:
    """下载到 .part 再改名；已存在且体积一致则跳过。"""
    if target.exists() and expected and target.stat().st_size == expected:
        return "skipped"

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        try:
            with OPENER.open(url, timeout=TIMEOUT) as response:
                with part.open("wb") as handle:
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        handle.write(chunk)
            actual = part.stat().st_size
            if expected and actual != expected:
                part.unlink(missing_ok=True)
                raise IOError(
                    f"size mismatch: got {actual}, expected {expected}"
                )
            part.replace(target)
            return "downloaded"
        except Exception as exc:  # noqa: BLE001 - 重试后统一上报
            if attempt == 2:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"{url} -> {exc}") from exc
    return "failed"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val"],
        help="用 SceneDepict 的 split 决定场景集合",
    )
    group.add_argument(
        "--scenes-file",
        type=Path,
        help="每行一个 scene id 的文本文件（# 开头为注释）",
    )
    group.add_argument("--scenes", nargs="+", help="直接给出 scene id")

    parser.add_argument(
        "--types",
        nargs="+",
        required=True,
        choices=sorted(FILE_TYPES),
        help="要下载的文件类型",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "scannet" / "raw" / "scans",
        help="落地目录，默认 data/scannet/raw/scans/<scene>/",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="只发 HEAD 探测体积，不下载"
    )
    parser.add_argument("--workers", type=int, default=12, help="并发数")
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="要排除的 scene id（例如已经下好的场景）",
    )
    parser.add_argument(
        "--exclude-existing-dirs",
        action="store_true",
        help="排除 out 目录下已存在同名子目录的场景",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "outputs" / "tables" / "scannet_download_manifest.csv",
        help="结果清单 CSV",
    )
    parser.add_argument(
        "--proxy",
        help="HTTP 代理，例如 http://127.0.0.1:7891（绕开拥塞的国际出口）",
    )
    return parser.parse_args(argv)


def resolve_scenes(args: argparse.Namespace) -> list[str]:
    if args.splits:
        scenes: list[str] = []
        for split in args.splits:
            scenes.extend(scene_list_from_descriptions(split))
    elif args.scenes_file:
        # 名单文件是 "scene_id<TAB>split<TAB>sens_MB"，取第一列即可
        scenes = []
        for line in args.scenes_file.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            scenes.append(line.split()[0])
    else:
        scenes = list(args.scenes)

    excluded = set(args.exclude)
    if args.exclude_existing_dirs and args.out.exists():
        excluded |= {p.name for p in args.out.iterdir() if p.is_dir()}
    return [s for s in dict.fromkeys(scenes) if s not in excluded]


def main(argv: list[str] | None = None) -> int:
    global OPENER
    args = parse_args(argv)
    if args.proxy:
        OPENER = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": args.proxy, "https": args.proxy})
        )
        print(f"经由代理 {args.proxy}")
    scenes = resolve_scenes(args)
    if not scenes:
        print("没有待处理的场景（全被排除或不匹配）", file=sys.stderr)
        return 1

    jobs: list[tuple[str, str, Path]] = []
    for scene in scenes:
        for short in args.types:
            suffix = FILE_TYPES[short]
            url = f"{TYPE_BASE[short]}{scene}/{scene}{suffix}"
            target = args.out / scene / f"{scene}{suffix}"
            jobs.append((scene, url, target))

    mode = "体积探测（不下载）" if args.dry_run else "下载"
    print(f"{mode}：{len(scenes)} 个场景 × {len(args.types)} 种文件 = {len(jobs)} 个任务")

    rows: list[dict] = []
    total_bytes = 0
    failures = 0

    def run(job: tuple[str, str, Path]) -> dict:
        scene, url, target = job
        size = head_size(url)
        if size is None:
            return {"scene_id": scene, "url": url, "path": str(target),
                    "bytes": 0, "status": "missing"}
        if size < 0:
            return {"scene_id": scene, "url": url, "path": str(target),
                    "bytes": 0, "status": "head_failed"}
        if args.dry_run:
            status = "exists" if target.exists() else "would_download"
            return {"scene_id": scene, "url": url, "path": str(target),
                    "bytes": size, "status": status}
        try:
            status = download(url, target, size)
        except RuntimeError as exc:
            return {"scene_id": scene, "url": url, "path": str(target),
                    "bytes": size, "status": f"failed: {exc}"}
        return {"scene_id": scene, "url": url, "path": str(target),
                "bytes": size, "status": status}

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run, job): job for job in jobs}
            done = 0
            for future in as_completed(futures):
                scene, url, target = futures[future]
                try:
                    row = future.result()
                except Exception as exc:  # noqa: BLE001 - 单个任务失败不能拖垮整批
                    row = {
                        "scene_id": scene,
                        "url": url,
                        "path": str(target),
                        "bytes": 0,
                        "status": f"failed: {type(exc).__name__}: {exc}",
                    }
                rows.append(row)
                done += 1
                if row["status"].startswith("failed") or row["status"] in {
                    "missing",
                    "head_failed",
                }:
                    failures += 1
                elif row["status"] != "skipped":
                    total_bytes += row["bytes"]
                if done % 100 == 0 or done == len(jobs):
                    print(
                        f"  {done}/{len(jobs)} ... 累计 {total_bytes / 1e6:.1f} MB"
                        f"，异常 {failures} 项",
                        flush=True,
                    )
    finally:
        # 无论中途是否抛错都要落盘，否则重跑时无法知道哪些已经完成
        rows.sort(key=lambda r: (r["scene_id"], r["url"]))
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["scene_id", "url", "path", "bytes", "status"]
            )
            writer.writeheader()
            writer.writerows(rows)

    print(f"\n合计 {total_bytes / 1e6:.2f} MB，异常 {failures} 项")
    print(f"清单已写入 {args.manifest}")
    if failures:
        print("异常项：")
        for row in rows:
            if row["status"].startswith("failed") or row["status"] in {"missing", "head_failed"}:
                print(f"  {row['scene_id']}  {row['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
