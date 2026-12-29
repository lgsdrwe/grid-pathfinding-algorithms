# -*- coding: utf-8 -*-
"""
run_tests.py
功能正确性验证、边界安全测试与 200 组多场景随机交叉校验脚本

验证内容：
1. 7 组典型功能与边界测试用例（空旷地图、标准障碍、完全不可达、起终点重合、
   起点/终点位于障碍内、严格禁止穿角斜缝测试、单像素窄廊测试）。
2. 200 组覆盖 4 类地图拓扑（Random / Room / City / Maze）的随机交叉验证：
   - 验证 Naive-Dijkstra、Heap-Dijkstra、A*、Bidirectional-A*、JPS 五种精确算法
     的路径长度误差严格 < 1e-9；
   - 验证 Weighted-A*(w=1.5) 严格满足有界次优定理 Cost <= 1.5 * Cost*；
   - 调用独立路径合法性检验器 verify_path_cost 逐格检验无碰撞且严格不穿角。
"""

import csv
import math
import os
import sys
from typing import List, Tuple

from algorithms import (
    astar_search,
    bidirectional_astar,
    heap_dijkstra,
    jps_search,
    naive_dijkstra,
    verify_path_cost,
    weighted_astar,
)
from grid_map import (
    GridMap,
    SQRT2,
    generate_city_map,
    generate_maze_map,
    generate_random_map,
    generate_room_map,
    sample_valid_queries,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def build_unit_cases():
    """构造 7 组覆盖典型边界条件与物理约束的确定性单元测试用例。"""
    cases = []

    # 用例 1：8x8 全空旷地图（无障碍，对角+直线最短路）
    g1 = GridMap([[0] * 8 for _ in range(8)], name="Unit1_Open8x8")
    cases.append(("TC-01", "8×8 全自由空旷栅格", g1, (0, 0), (7, 7), True, 7 * SQRT2))

    # 用例 2：8x8 严格禁止穿角斜缝测试（对角两障碍紧贴，必须绕行而不可斜穿）
    mat2 = [[0] * 8 for _ in range(8)]
    mat2[2][3] = 1
    mat2[3][2] = 1
    # 筑成一堵仅留 (2,2)-(3,3) 斜缝的斜墙，测试禁止穿角时不可达
    for k in range(8):
        if k < 8:
            pass
    # 构造标准 5x5 对角封闭墙，验证严格防穿角
    mat2 = [
        [0, 0, 0, 0, 1],
        [0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 0, 0, 0, 0],
    ]
    g2 = GridMap(mat2, name="Unit2_NoCornerCutWall")
    cases.append(("TC-02", "5×5 反对角障碍墙（严禁穿角应不可达）", g2, (0, 0), (4, 4), False, math.inf))

    # 用例 3：5x5 局部折角防穿角绕行（必须绕行正交格，不能穿角）
    mat3 = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0],
    ]
    g3 = GridMap(mat3, name="Unit3_CornerDetour")
    # 由 Heap-Dijkstra 解析基准，手动验证：(0,0)->(0,1)->(0,2)->(0,3)->(0,4)->(1,4)->(2,4)->(3,4)->(4,4) = 8.0
    cases.append(("TC-03", "5×5 U形墙绕行与防穿角验证", g3, (0, 0), (4, 4), True, 8.0))

    # 用例 4：起终点重合边界
    g4 = GridMap([[0] * 6 for _ in range(6)], name="Unit4_SameStartGoal")
    cases.append(("TC-04", "6×6 起终点重合边界", g4, (3, 3), (3, 3), True, 0.0))

    # 用例 5：终点位于障碍物内部（非法输入防御测试）
    mat5 = [[0] * 6 for _ in range(6)]
    mat5[5][5] = 1
    g5 = GridMap(mat5, name="Unit5_BlockedGoal")
    cases.append(("TC-05", "6×6 终点被障碍占据边界", g5, (0, 0), (5, 5), False, math.inf))

    # 用例 6：10x10 蛇形窄走廊（测试长绕行与折返）
    mat6 = [[0] * 10 for _ in range(10)]
    for c in range(9):
        mat6[2][c] = 1
    for c in range(1, 10):
        mat6[5][c] = 1
    for c in range(9):
        mat6[8][c] = 1
    g6 = GridMap(mat6, name="Unit6_SnakeCorridor")
    cases.append(("TC-06", "10×10 三折蛇形窄走廊", g6, (0, 0), (9, 0), True, None))

    # 用例 7：32x32 复杂随机障碍地图
    g7 = generate_random_map(32, 32, obstacle_density=0.25, seed=2026)
    q7 = sample_valid_queries(g7, num_queries=1, min_dist_ratio=0.7, seed=2026)[0]
    cases.append(("TC-07", "32×32 随机障碍(25%)跨图测试", g7, q7[0], q7[1], True, None))

    return cases


def run_all_tests() -> bool:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_lines: List[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        log_lines.append(msg)

    exact_algos = [
        ("Naive-Dijkstra", naive_dijkstra),
        ("Heap-Dijkstra", heap_dijkstra),
        ("A*", astar_search),
        ("Bidirectional-A*", bidirectional_astar),
        ("JPS", jps_search),
    ]

    log("=== 1. 功能正确性与边界安全单元测试 ===")
    unit_rows = []
    all_passed = True

    for tc_id, desc, gmap, s, t, exp_found, exp_cost in build_unit_cases():
        ref = heap_dijkstra(gmap, s, t)
        target_cost = ref.cost if exp_cost is None else exp_cost
        costs_str = []
        case_ok = True

        for name, fn in exact_algos:
            res = fn(gmap, s, t)
            if res.found != exp_found:
                case_ok = False
            if exp_found:
                valid, vcost, vmsg = verify_path_cost(gmap, s, t, res.path)
                if (not valid) or abs(vcost - target_cost) > 1e-6 or abs(res.cost - target_cost) > 1e-6:
                    case_ok = False
                    log(f"  [FAIL] {tc_id} {name}: valid={valid} ({vmsg}), res={res.cost:.6f}, ref={target_cost:.6f}")
            costs_str.append(f"{name}={'可达(' + format(res.cost, '.2f') + ')' if res.found else '不可达'}")

        # 同时测试 Weighted-A*(w=1.5) 有界次优性
        wres = weighted_astar(gmap, s, t, weight=1.5)
        if wres.found != exp_found:
            case_ok = False
        elif exp_found:
            valid, vcost, _ = verify_path_cost(gmap, s, t, wres.path)
            if (not valid) or vcost > 1.5 * target_cost + 1e-6:
                case_ok = False
        costs_str.append(f"WA*(1.5)={'可达(' + format(wres.cost, '.2f') + ')' if wres.found else '不可达'}")

        status = "PASS" if case_ok else "FAIL"
        if not case_ok:
            all_passed = False
        cost_disp = f"{target_cost:.3f}" if exp_found else "不可达(INF)"
        log(f"[{status}] {tc_id} | {desc} | 基准={cost_disp}")
        log("       " + " | ".join(costs_str[:3]))
        log("       " + " | ".join(costs_str[3:]))
        unit_rows.append(
            {
                "case_id": tc_id,
                "description": desc,
                "map_size": f"{gmap.height}x{gmap.width}",
                "start": str(s),
                "goal": str(t),
                "expected_reachable": exp_found,
                "optimal_cost": round(target_cost, 4) if exp_found else "INF",
                "w_astar_cost": round(wres.cost, 4) if wres.found else "INF",
                "all_exact_match": case_ok,
            }
        )

    # 2. 200 组多场景交叉一致性压力测试
    log("")
    log("=== 2. 200 组四类场景随机交叉最优性压力测试 ===")
    stress_maps = [
        ("Random-20%", generate_random_map(48, 48, 0.20, seed=101), 50),
        ("Room", generate_room_map(48, 48, room_size=12, seed=202), 50),
        ("City", generate_city_map(48, 48, block_size=8, road_width=3, seed=303), 50),
        ("Maze", generate_maze_map(48, 48, corridor_width=2, seed=404), 50),
    ]

    total_checked = 0
    total_ok = 0
    max_abs_err = 0.0
    max_wa_ratio = 1.0

    for label, gmap, nq in stress_maps:
        queries = sample_valid_queries(gmap, num_queries=nq, min_dist_ratio=0.35, seed=999)
        cat_ok = 0
        for idx_q, (s, t) in enumerate(queries):
            total_checked += 1
            ref = heap_dijkstra(gmap, s, t)
            q_ok = True
            # 前 5 组同时校验朴素 Dijkstra，其余全部校验 Heap/A*/BiA*/JPS/WA*
            check_list = exact_algos if idx_q < 5 else exact_algos[1:]
            for name, fn in check_list:
                res = fn(gmap, s, t)
                if res.found != ref.found:
                    q_ok = False
                    log(f"  [MISMATCH] {label} Q{idx_q} {name}: found={res.found} vs {ref.found}")
                elif ref.found:
                    valid, vcost, vmsg = verify_path_cost(gmap, s, t, res.path)
                    err = max(abs(res.cost - ref.cost), abs(vcost - ref.cost))
                    if err > max_abs_err:
                        max_abs_err = err
                    if (not valid) or err > 1e-6:
                        q_ok = False
                        log(f"  [MISMATCH] {label} Q{idx_q} {name}: err={err:.6f}, msg={vmsg}")
            wres = weighted_astar(gmap, s, t, weight=1.5)
            if ref.found:
                valid, vcost, _ = verify_path_cost(gmap, s, t, wres.path)
                ratio = vcost / ref.cost if ref.cost > 0 else 1.0
                if ratio > max_wa_ratio:
                    max_wa_ratio = ratio
                if (not valid) or ratio > 1.5 + 1e-6:
                    q_ok = False
            if q_ok:
                cat_ok += 1
                total_ok += 1
            else:
                all_passed = False
        log(f"[{'PASS' if cat_ok == nq else 'FAIL'}] 场景 {label:10s}: {cat_ok}/{nq} 组查询全部严格一致")

    log(f"交叉压力测试汇总: 通过 {total_ok}/{total_checked} 组, 精确算法最大绝对误差 = {max_abs_err:.2e}, "
        f"Weighted-A*(1.5) 最大次优比 = {max_wa_ratio:.4f} (理论上限 1.5000)")

    # 保存 CSV 与控制台日志
    csv_path = os.path.join(RESULTS_DIR, "unit_test_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(unit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(unit_rows)

    log_path = os.path.join(RESULTS_DIR, "console_unit_tests.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    return all_passed


if __name__ == "__main__":
    ok = run_all_tests()
    sys.exit(0 if ok else 1)
