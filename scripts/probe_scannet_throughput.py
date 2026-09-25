"""测量 ScanNet 数据服务器的下载吞吐，用于诊断限速。

用法：
    python scripts/probe_scannet_throughput.py [--mb 15] [--workers 1]

分别测：
  1. 两个已知主机名（cit / in）的单连接吞吐；
  2. 当前主机在指定并发下的聚合吞吐。

背景：2026-09-25 批量下载累计约 60 GB 后，聚合吞吐从 1.05 GB/min 掉到
0.06 GB/min，需要区分是"服务器对我们限速"还是"并发数不合适"。
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


HOSTS = {
    "cit": "http://kaldir.vc.cit.tum.de/scannet/v1/scans",
    "in": "http://kaldir.vc.in.tum.de/scannet/v1/scans",
}
SCENES = [
    "scene0006_00", "scene0008_00", "scene0016_00", "scene0025_00",
    "scene0034_00", "scene0039_00", "scene0049_00", "scene0056_00",
]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


def measure(url: str, mb: int) -> tuple[float, int]:
    """读取前 mb 兆字节并返回 (MB/s, 实际字节数)。"""
    budget = mb * 1024 * 1024
    start = time.perf_counter()
    got = 0
    with urllib.request.urlopen(url, timeout=30) as response:
        while got < budget:
            chunk = response.read(min(1 << 20, budget - got))
            if not chunk:
                break
            got += len(chunk)
    elapsed = time.perf_counter() - start
    return (got / 1e6) / elapsed, got


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mb", type=int, default=15, help="每个连接读取的上限 MB")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--url", help="只测这一个 URL（用于基线对比）")
    parser.add_argument("--seconds", type=float, default=20.0, help="限时读取的秒数上限")
    parser.add_argument(
        "--family", choices=["4", "6"], help="强制只用 IPv4 或 IPv6"
    )
    parser.add_argument(
        "--proxy", help="通过该 HTTP 代理测试，例如 http://127.0.0.1:7891"
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="配合 --url 使用：同时开 N 条连接，测聚合吞吐",
    )
    args = parser.parse_args()

    if args.proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": args.proxy, "https": args.proxy})
        )
        urllib.request.install_opener(opener)
        print(f"（经由代理 {args.proxy}）")

    if args.family:
        # 注意用 socket.AF_INET / AF_INET6，直接传 4 / 6 会报 Errno 10047
        force_family(socket.AF_INET if args.family == "4" else socket.AF_INET6)
        print(f"（已强制 IPv{args.family}）")

    if args.url:
        if args.parallel > 1:
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.parallel) as pool:
                results = list(
                    pool.map(lambda _: measure_for(args.url, args.seconds), range(args.parallel))
                )
            elapsed = time.perf_counter() - start
            total = sum(got for _, got, _ in results)
            print(
                f"{args.url}\n  {args.parallel} 并发聚合 {total / 1e6 / elapsed:.2f} MB/s"
                f"（{total / 1e6:.0f} MB / {elapsed:.1f} s）；"
                f"单连接均值 {sum(r for r, _, _ in results) / len(results):.2f} MB/s"
            )
            return 0
        rate, got, elapsed = measure_for(args.url, args.seconds)
        print(f"{args.url}\n  {rate:.2f} MB/s（{got / 1e6:.1f} MB / {elapsed:.1f} s）")
        return 0

    print(f"单连接测试（每个连接最多读 {args.mb} MB）")
    for name, base in HOSTS.items():
        url = f"{base}/{SCENES[0]}/{SCENES[0]}.sens"
        try:
            rate, got = measure(url, args.mb)
            print(f"  {name:>3}  {rate:6.2f} MB/s  ({got / 1e6:.1f} MB)")
        except Exception as exc:  # noqa: BLE001
            print(f"  {name:>3}  失败: {type(exc).__name__}: {exc}")

    if args.workers > 1:
        base = HOSTS["cit"]
        urls = [f"{base}/{s}/{s}.sens" for s in SCENES[: args.workers]]
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(lambda u: measure(u, args.mb), urls))
        elapsed = time.perf_counter() - start
        total = sum(got for _, got in results)
        print(
            f"\n{args.workers} 并发聚合：{total / 1e6 / elapsed:6.2f} MB/s"
            f"（{total / 1e6:.0f} MB / {elapsed:.1f} s）"
        )
        print(f"  单连接均值 {sum(r for r, _ in results) / len(results):.2f} MB/s")
    return 0


def measure_for(url: str, seconds: float) -> tuple[float, int, float]:
    """限时读取：到 seconds 就停，返回 (MB/s, 字节数, 实际耗时)。"""
    start = time.perf_counter()
    got = 0
    with urllib.request.urlopen(url, timeout=10) as response:
        while time.perf_counter() - start < seconds:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            got += len(chunk)
    elapsed = time.perf_counter() - start
    return (got / 1e6) / elapsed, got, elapsed


def force_family(family: int) -> None:
    """强制 socket.getaddrinfo 只返回指定地址族，用于 IPv4 / IPv6 对比。

    2026-09-25：BIT-Web 晚高峰到 TUM 的 IPv4 路径只有 50 KB/s 而国内镜像有
    17 MB/s，需要判断 CERNET2（IPv6）是否为更快的路径。
    """
    original = socket.getaddrinfo

    def patched(host, port, fam=0, type=0, proto=0, flags=0):
        return original(host, port, family, type, proto, flags)

    socket.getaddrinfo = patched


if __name__ == "__main__":
    raise SystemExit(main())
