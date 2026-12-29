# -*- coding: utf-8 -*-
"""
run_benchmarks.py
大规模多维度路径规划性能基准实验脚本

实验设计（严格对照控制变量）：
1. 实验一（输入规模扩展性实验）：
   地图类型 Random(20%障碍)，规模梯度 32×32, 64×64, 128×128, 256×256, 512×512
   （总格点数 1,024 ~ 262,144）。对比全部 6 种算法：
   - Naive-Dijkstra（在 32×32、64×64 与 128×128 实测，256×256 起触发 >10s 安全超时保护并记录）
   - Heap-Dijkstra, A*, Bidirectional-A*, JPS, Weighted-A*(w=1.5)
2. 实验二（四类典型场景拓扑对比实验）：
   统一规模 256×256（65,536 格点），对比 Random(20%)、Room、City、Maze 四类拓扑，
   每类地图采样 15 组跨图查询并重复计时，采集均值、标准差、扩展节点数、操作次数、
   峰值开放集、峰值内存（tracemalloc）及路径最优性误差。
3. 实验三（障碍物密度敏感性实验）：
   统一规模 256×256，随机障碍密度 10%、20%、30%、40%，评估各算法在疏密障碍下的鲁棒性。
4. 实验四（Weighted-A* 权重-最优性帕累托权衡实验）：
   在 256×256 Room 与 City 地图上扫描权重 w ∈ {1.0, 1.1, 1.25, 1.5, 2.0, 3.0}，
   量化实时延迟降低与路径次优率之间的权衡曲线。
"""

import csv
import math
import os
import statistics
from typing import Dict, List, Tuple

from algorithms import (
    astar_search,
    bidirectional_astar,
    heap_dijkstra,
    jps_search,
    naive_dijkstra,
    run_with_memory_profile,
    weighted_astar,
)
from grid_map import (
    GridMap,
    generate_city_map,
    generate_maze_map,
    generate_random_map,
    generate_room_map,
    sample_valid_queries,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def benchmark_algorithm_on_queries(
    algo_name: str,
    algo_fn,
    gmap: GridMap,
    queries: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    ref_costs: List[float],
    repeats: int = 3,
    timeout_sec: float = 10.0,
    extra_kwargs: dict = None,
) -> Dict:
    """在统一查询集上对单个算法进行预热、多次重复计时与峰值内存测量。"""
    extra_kwargs = extra_kwargs or {}
    # 单次预热，消除 Python 字节码缓存与冷启动抖动
    _ = algo_fn(gmap, queries[0][0], queries[0][1], timeout_sec=timeout_sec, **extra_kwargs)

    times_ms: List[float] = []
    expanded_list: List[int] = []
    generated_list: List[int] = []
    ops_list: List[int] = []
    peak_open_list: List[int] = []
    gaps_pct: List[float] = []
    aborted_count = 0

    for q_idx, (s, t) in enumerate(queries):
        q_times = []
        last_res = None
        for _ in range(repeats):
            res = algo_fn(gmap, s, t, timeout_sec=timeout_sec, **extra_kwargs)
            last_res = res
            q_times.append(res.runtime_ms)
            if res.aborted_reason:
                aborted_count += 1
                break
        times_ms.append(statistics.median(q_times))
        expanded_list.append(last_res.expanded_nodes)
        generated_list.append(last_res.generated_nodes)
        ops_list.append(last_res.relax_ops)
        peak_open_list.append(last_res.peak_open_size)
        if last_res.found and ref_costs[q_idx] > 0 and math.isfinite(ref_costs[q_idx]):
            gap = max(0.0, (last_res.cost - ref_costs[q_idx]) / ref_costs[q_idx] * 100.0)
            gaps_pct.append(gap)

    # 在代表性查询（第 0 组）上使用 tracemalloc 采集真实峰值内存开销
    mem_res = run_with_memory_profile(
        algo_fn, gmap, queries[0][0], queries[0][1], timeout_sec=timeout_sec, **extra_kwargs
    )

    mean_t = statistics.mean(times_ms)
    std_t = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    return {
        "algorithm": algo_name,
        "num_queries": len(queries),
        "aborted_count": aborted_count,
        "mean_time_ms": round(mean_t, 3),
        "std_time_ms": round(std_t, 3),
        "mean_expanded": round(statistics.mean(expanded_list), 1),
        "mean_generated": round(statistics.mean(generated_list), 1),
        "mean_ops": round(statistics.mean(ops_list), 1),
        "mean_peak_open": round(statistics.mean(peak_open_list), 1),
        "peak_memory_kb": round(mem_res.peak_memory_kb, 1),
        "mean_opt_gap_pct": round(statistics.mean(gaps_pct), 4) if gaps_pct else 0.0,
        "max_opt_gap_pct": round(max(gaps_pct), 4) if gaps_pct else 0.0,
    }


def save_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_all_benchmarks() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_lines: List[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        summary_lines.append(msg)

    # 导出 4 张代表性 256x256 Moving AI .map 标准地图文件供复现
    maps_dir = os.path.join(RESULTS_DIR, "maps")
    os.makedirs(maps_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # 实验一：规模扩展性实验 (32^2 ~ 512^2, Random 20%)
    # -------------------------------------------------------------------------
    log("=== 实验一：输入规模扩展性实验 (Random 20% 障碍, 32×32 ~ 512×512) ===")
    scale_rows: List[Dict] = []
    scales = [32, 64, 128, 256, 512]
    algo_suite = [
        ("Naive-Dijkstra", naive_dijkstra, {}),
        ("Heap-Dijkstra", heap_dijkstra, {}),
        ("A*", astar_search, {}),
        ("Bidirectional-A*", bidirectional_astar, {}),
        ("JPS", jps_search, {}),
        ("Weighted-A*(1.5)", weighted_astar, {"weight": 1.5}),
    ]

    for sz in scales:
        gmap = generate_random_map(sz, sz, obstacle_density=0.20, seed=2026 + sz)
        nq = 12 if sz <= 256 else 8
        repeats = 3 if sz <= 256 else 2
        queries = sample_valid_queries(gmap, num_queries=nq, min_dist_ratio=0.50, seed=3000 + sz)
        # 获取精确基准代价（使用 A* 或 Heap-Dijkstra）
        ref_costs = [astar_search(gmap, s, t).cost for s, t in queries]

        heap_time_ref = None
        for algo_name, fn, kw in algo_suite:
            # 朴素 O(V^2) 算法在 128x128 需数秒/次，在 256x256 起仅测 1 次以安全验证超时边界
            if algo_name == "Naive-Dijkstra" and sz >= 256:
                res = naive_dijkstra(gmap, queries[0][0], queries[0][1], timeout_sec=3.0)
                row = {
                    "scale": f"{sz}x{sz}",
                    "vertices": sz * sz,
                    "algorithm": algo_name,
                    "num_queries": 1,
                    "aborted_count": 1 if res.aborted_reason else 0,
                    "mean_time_ms": round(res.runtime_ms, 3),
                    "std_time_ms": 0.0,
                    "mean_expanded": res.expanded_nodes,
                    "mean_generated": res.generated_nodes,
                    "mean_ops": res.relax_ops,
                    "mean_peak_open": res.peak_open_size,
                    "peak_memory_kb": 0.0,
                    "mean_opt_gap_pct": 0.0,
                    "max_opt_gap_pct": 0.0,
                    "speedup_vs_heap": 0.0,
                }
                scale_rows.append(row)
                log(f"  [{sz:3d}×{sz:<3d}] {algo_name:17s} | 触发安全超时保护 ({res.aborted_reason}, 已耗时 {res.runtime_ms:.1f} ms, 仅扩展 {res.expanded_nodes} 点)")
                continue

            q_sub = queries[:3] if (algo_name == "Naive-Dijkstra" and sz == 128) else queries
            r_sub = ref_costs[: len(q_sub)]
            rep_sub = 1 if (algo_name == "Naive-Dijkstra" and sz == 128) else repeats
            stats = benchmark_algorithm_on_queries(
                algo_name, fn, gmap, q_sub, r_sub, repeats=rep_sub, timeout_sec=12.0, extra_kwargs=kw
            )
            if algo_name == "Heap-Dijkstra":
                heap_time_ref = stats["mean_time_ms"]
            stats["scale"] = f"{sz}x{sz}"
            stats["vertices"] = sz * sz
            stats["speedup_vs_heap"] = (
                round(heap_time_ref / stats["mean_time_ms"], 2)
                if (heap_time_ref and stats["mean_time_ms"] > 0)
                else 1.0
            )
            scale_rows.append(stats)
            log(
                f"  [{sz:3d}×{sz:<3d}] {algo_name:17s} | 时间={stats['mean_time_ms']:8.2f}±{stats['std_time_ms']:6.2f} ms | "
                f"扩展={stats['mean_expanded']:8.1f} | 峰值堆={stats['mean_peak_open']:7.1f} | "
                f"内存={stats['peak_memory_kb']:7.1f} KB | 误差={stats['mean_opt_gap_pct']:.3f}%"
            )

        # 回填 Naive-Dijkstra 相对 Heap-Dijkstra 的加速比
        for row in scale_rows:
            if row["scale"] == f"{sz}x{sz}" and row["algorithm"] == "Naive-Dijkstra" and row["aborted_count"] == 0 and heap_time_ref:
                row["speedup_vs_heap"] = round(heap_time_ref / row["mean_time_ms"], 4)

    save_csv(os.path.join(RESULTS_DIR, "scale_benchmark.csv"), scale_rows)

    # -------------------------------------------------------------------------
    # 实验二：四类典型场景拓扑对比实验 (256×256)
    # -------------------------------------------------------------------------
    log("")
    log("=== 实验二：四类典型工程场景拓扑对比 (256×256, 每类 15 组跨图查询) ===")
    scenario_maps = [
        ("Random-20%", generate_random_map(256, 256, 0.20, seed=5001)),
        ("Room", generate_room_map(256, 256, room_size=16, seed=5002)),
        ("City", generate_city_map(256, 256, block_size=12, road_width=4, seed=5003)),
        ("Maze", generate_maze_map(256, 256, corridor_width=2, seed=5004)),
    ]
    scenario_rows: List[Dict] = []
    fast_algos = algo_suite[1:]  # 256x256 上重点对比 5 种高效算法

    for sc_name, gmap in scenario_maps:
        gmap.save_movingai_map(os.path.join(maps_dir, f"{sc_name.replace('%', 'pct')}_256x256.map"))
        queries = sample_valid_queries(gmap, num_queries=15, min_dist_ratio=0.50, seed=6000)
        ref_costs = [astar_search(gmap, s, t).cost for s, t in queries]
        log(f"--- 场景: {sc_name} (实际障碍率 {gmap.obstacle_ratio*100:.1f}%) ---")
        heap_ref = None
        for algo_name, fn, kw in fast_algos:
            stats = benchmark_algorithm_on_queries(
                algo_name, fn, gmap, queries, ref_costs, repeats=3, timeout_sec=15.0, extra_kwargs=kw
            )
            if algo_name == "Heap-Dijkstra":
                heap_ref = stats["mean_time_ms"]
            stats["scenario"] = sc_name
            stats["obstacle_pct"] = round(gmap.obstacle_ratio * 100.0, 2)
            stats["speedup_vs_heap"] = round(heap_ref / stats["mean_time_ms"], 2) if (heap_ref and stats["mean_time_ms"] > 0) else 1.0
            scenario_rows.append(stats)
            log(
                f"  {algo_name:17s} | 时间={stats['mean_time_ms']:7.2f}±{stats['std_time_ms']:5.2f} ms | "
                f"加速比={stats['speedup_vs_heap']:5.2f}× | 扩展={stats['mean_expanded']:7.1f} | "
                f"内存={stats['peak_memory_kb']:6.1f} KB | 误差={stats['mean_opt_gap_pct']:.3f}%"
            )

    save_csv(os.path.join(RESULTS_DIR, "scenario_benchmark.csv"), scenario_rows)

    # -------------------------------------------------------------------------
    # 实验三：障碍物密度敏感性实验 (256×256 Random, 10% ~ 40%)
    # -------------------------------------------------------------------------
    log("")
    log("=== 实验三：障碍物密度敏感性实验 (256×256 Random, 密度 10%~40%) ===")
    density_rows: List[Dict] = []
    for d in (0.10, 0.20, 0.30, 0.40):
        gmap = generate_random_map(256, 256, obstacle_density=d, seed=7000 + int(d * 100))
        queries = sample_valid_queries(gmap, num_queries=12, min_dist_ratio=0.45, seed=7500)
        ref_costs = [astar_search(gmap, s, t).cost for s, t in queries]
        for algo_name, fn, kw in fast_algos:
            stats = benchmark_algorithm_on_queries(
                algo_name, fn, gmap, queries, ref_costs, repeats=3, timeout_sec=15.0, extra_kwargs=kw
            )
            stats["density_pct"] = int(d * 100)
            density_rows.append(stats)
            log(
                f"  [密度 {int(d*100):2d}%] {algo_name:17s} | 时间={stats['mean_time_ms']:7.2f} ms | "
                f"扩展={stats['mean_expanded']:7.1f} | 操作={stats['mean_ops']:9.1f}"
            )

    save_csv(os.path.join(RESULTS_DIR, "density_benchmark.csv"), density_rows)

    # -------------------------------------------------------------------------
    # 实验四：Weighted-A* 权重-最优性帕累托权衡实验 (256×256 Room & City)
    # -------------------------------------------------------------------------
    log("")
    log("=== 实验四：Weighted-A* 启发权重 w 帕累托权衡实验 (256×256 Room & City) ===")
    tradeoff_rows: List[Dict] = []
    weights = [1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
    for sc_name, gmap in scenario_maps[1:3]:  # Room & City
        queries = sample_valid_queries(gmap, num_queries=15, min_dist_ratio=0.50, seed=6000)
        ref_costs = [astar_search(gmap, s, t).cost for s, t in queries]
        for w in weights:
            stats = benchmark_algorithm_on_queries(
                f"Weighted-A*(w={w:.2f})",
                weighted_astar,
                gmap,
                queries,
                ref_costs,
                repeats=3,
                timeout_sec=15.0,
                extra_kwargs={"weight": w},
            )
            stats["scenario"] = sc_name
            stats["weight"] = w
            tradeoff_rows.append(stats)
            log(
                f"  [{sc_name:4s}] w={w:4.2f} | 时间={stats['mean_time_ms']:6.2f} ms | "
                f"扩展={stats['mean_expanded']:7.1f} | 平均次优率={stats['mean_opt_gap_pct']:.3f}% | "
                f"最大次优率={stats['max_opt_gap_pct']:.3f}%"
            )

    save_csv(os.path.join(RESULTS_DIR, "weighted_tradeoff.csv"), tradeoff_rows)

    with open(os.path.join(RESULTS_DIR, "console_benchmark_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")
    log("\n所有基准实验完成，CSV 数据已保存至 results/ 目录。")


if __name__ == "__main__":
    run_all_benchmarks()
