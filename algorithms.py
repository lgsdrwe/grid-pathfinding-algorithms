# -*- coding: utf-8 -*-
"""
algorithms.py
面向大规模二维栅格地图的最短路径规划多算法核心实现模块

本模块统一实现 6 种代表性算法（均遵循严格 8 邻域禁止穿角约束），并内置
统一的性能采集探针（运行时间、节点扩展次数、松弛/比较操作次数、开放集峰值规模、
峰值内存开销）与安全防崩溃护栏（最大扩展上限与超时保护）：
1. naive_dijkstra      : 朴素数组线性扫描 Dijkstra 算法 —— O(V^2) 朴素基线
2. heap_dijkstra       : 二叉堆优化 Dijkstra 算法 —— O((V+E) log V) 经典无启发式基线
3. astar_search        : 标准 A* 算法（Octile 启发函数） —— 启发式最优搜索基线
4. bidirectional_astar : 双向 A* 算法（一致性势函数） —— 同类优化算法一
5. jps_search          : 跳点搜索算法 JPS（迭代式防栈溢出） —— 同类优化算法二（核心对称性剪枝）
6. weighted_astar      : 加权 A* 算法（w >= 1.0） —— 面向强实时场景的有界次优可替代方案
"""

import heapq
import math
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from grid_map import GridMap, SQRT2, octile_distance

INF = float("inf")


@dataclass
class SearchResult:
    """统一算法执行结果与性能指标结构体。"""

    algorithm: str
    found: bool
    cost: float
    path: List[Tuple[int, int]]
    runtime_ms: float
    expanded_nodes: int
    generated_nodes: int
    relax_ops: int
    peak_open_size: int
    peak_memory_kb: float = 0.0
    aborted_reason: str = ""
    visited_cells: Optional[Set[Tuple[int, int]]] = field(default=None, repr=False)


def _validate_endpoints(
    gmap: GridMap, start: Tuple[int, int], goal: Tuple[int, int], algo_name: str
) -> Optional[SearchResult]:
    """前置边界与输入合法性检查（安全测试防御性校验）。"""
    sr, sc = start
    gr, gc = goal
    if not gmap.is_passable(sr, sc) or not gmap.is_passable(gr, gc):
        return SearchResult(
            algorithm=algo_name,
            found=False,
            cost=INF,
            path=[],
            runtime_ms=0.0,
            expanded_nodes=0,
            generated_nodes=0,
            relax_ops=0,
            peak_open_size=0,
            visited_cells=set(),
        )
    if start == goal:
        return SearchResult(
            algorithm=algo_name,
            found=True,
            cost=0.0,
            path=[start],
            runtime_ms=0.0,
            expanded_nodes=0,
            generated_nodes=1,
            relax_ops=0,
            peak_open_size=1,
            visited_cells={start},
        )
    return None


def _reconstruct_path(
    parent: List[int], goal_idx: int, width: int
) -> List[Tuple[int, int]]:
    """根据扁平父指针数组回溯完整网格路径。"""
    path: List[Tuple[int, int]] = []
    cur = goal_idx
    while cur != -1:
        path.append(divmod(cur, width))
        cur = parent[cur]
    path.reverse()
    return path


def _interpolate_jps_path(jump_path: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """将跳点序列线性插值还原为逐格连续的 8 邻域栅格路径。"""
    if len(jump_path) <= 1:
        return jump_path
    full: List[Tuple[int, int]] = [jump_path[0]]
    for i in range(1, len(jump_path)):
        r0, c0 = jump_path[i - 1]
        r1, c1 = jump_path[i]
        dr = 0 if r1 == r0 else (1 if r1 > r0 else -1)
        dc = 0 if c1 == c0 else (1 if c1 > c0 else -1)
        r, c = r0, c0
        while (r, c) != (r1, c1):
            r += dr
            c += dc
            full.append((r, c))
    return full


def verify_path_cost(
    gmap: GridMap,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    path: List[Tuple[int, int]],
) -> Tuple[bool, float, str]:
    """
    独立路径合法性与精确代价校验器：
    逐段验证起终点一致、无障碍碰撞、严格不穿角，并返回实际累计路径长度。
    """
    if not path:
        return False, INF, "空路径"
    if path[0] != start or path[-1] != goal:
        return False, INF, "起点或终点不匹配"
    total_cost = 0.0
    for r, c in path:
        if not gmap.is_passable(r, c):
            return False, INF, f"路径经过障碍格 {(r, c)}"
    for i in range(1, len(path)):
        r0, c0 = path[i - 1]
        r1, c1 = path[i]
        dr, dc = r1 - r0, c1 - c0
        if abs(dr) > 1 or abs(dc) > 1 or (dr == 0 and dc == 0):
            return False, INF, f"非法跳跃步长 {(r0, c0)} -> {(r1, c1)}"
        if dr != 0 and dc != 0:
            # 严格检查禁止穿角
            if not (gmap.is_passable(r0 + dr, c0) and gmap.is_passable(r0, c0 + dc)):
                return False, INF, f"违反禁止穿角约束 {(r0, c0)} -> {(r1, c1)}"
            total_cost += SQRT2
        else:
            total_cost += 1.0
    return True, total_cost, "OK"


# =============================================================================
# 算法 1：朴素基线 —— 数组线性扫描 Dijkstra 算法 O(V^2)
# =============================================================================
def naive_dijkstra(
    gmap: GridMap,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    record_visited: bool = False,
    timeout_sec: float = 10.0,
) -> SearchResult:
    """
    朴素数组线性扫描 Dijkstra 算法：
    不使用优先队列，每轮线性扫描全部已发现但未确定最短路的节点集合（或全顶点数组）
    寻找当前距离最小的顶点。时间复杂度 O(V^2)，空间复杂度 O(V)。
    """
    early = _validate_endpoints(gmap, start, goal, "Naive-Dijkstra")
    if early is not None:
        return early

    t0 = time.perf_counter()
    h, w = gmap.height, gmap.width
    n = h * w
    cells = gmap.cells
    s_idx = start[0] * w + start[1]
    g_idx = goal[0] * w + goal[1]

    dist = [INF] * n
    parent = [-1] * n
    visited = bytearray(n)
    dist[s_idx] = 0.0

    # 为避免大规模图卡死，在经典 O(V^2) 数组全扫描中同时统计精确扫描比较次数
    expanded = 0
    generated = 1
    relax_ops = 0
    peak_open = 1
    open_count = 1
    visited_set: Optional[Set[Tuple[int, int]]] = set() if record_visited else None
    aborted = ""

    while True:
        # 周期性超时安全护栏
        if (expanded & 63) == 0 and (time.perf_counter() - t0) > timeout_sec:
            aborted = f"TIMEOUT>{timeout_sec:.1f}s"
            break

        # 朴素核心：线性扫描全部 V 个顶点选取未访问且 dist 最小者
        u = -1
        best_d = INF
        for i in range(n):
            relax_ops += 1
            if not visited[i] and dist[i] < best_d:
                best_d = dist[i]
                u = i

        if u == -1:
            break

        visited[u] = 1
        expanded += 1
        open_count -= 1
        r, c = divmod(u, w)
        if visited_set is not None:
            visited_set.add((r, c))

        if u == g_idx:
            break

        up = r > 0 and cells[u - w] == 0
        down = r + 1 < h and cells[u + w] == 0
        left = c > 0 and cells[u - 1] == 0
        right = c + 1 < w and cells[u + 1] == 0

        # 展开 8 邻域松弛（严格不穿角）
        nbrs = []
        if up:
            nbrs.append((u - w, 1.0))
        if down:
            nbrs.append((u + w, 1.0))
        if left:
            nbrs.append((u - 1, 1.0))
        if right:
            nbrs.append((u + 1, 1.0))
        if up and left and cells[u - w - 1] == 0:
            nbrs.append((u - w - 1, SQRT2))
        if up and right and cells[u - w + 1] == 0:
            nbrs.append((u - w + 1, SQRT2))
        if down and left and cells[u + w - 1] == 0:
            nbrs.append((u + w - 1, SQRT2))
        if down and right and cells[u + w + 1] == 0:
            nbrs.append((u + w + 1, SQRT2))

        for v, cost_uv in nbrs:
            if visited[v]:
                continue
            nd = best_d + cost_uv
            relax_ops += 1
            if nd < dist[v]:
                if dist[v] == INF:
                    generated += 1
                    open_count += 1
                    if open_count > peak_open:
                        peak_open = open_count
                dist[v] = nd
                parent[v] = u

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    found = (not aborted) and (dist[g_idx] < INF)
    path = _reconstruct_path(parent, g_idx, w) if found else []
    return SearchResult(
        algorithm="Naive-Dijkstra",
        found=found,
        cost=dist[g_idx] if found else INF,
        path=path,
        runtime_ms=elapsed_ms,
        expanded_nodes=expanded,
        generated_nodes=generated,
        relax_ops=relax_ops,
        peak_open_size=peak_open,
        aborted_reason=aborted,
        visited_cells=visited_set,
    )


# =============================================================================
# 算法 2：经典基线 —— 二叉堆优化 Dijkstra 算法 O((V+E) log V)
# =============================================================================
def heap_dijkstra(
    gmap: GridMap,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    record_visited: bool = False,
    timeout_sec: float = 15.0,
) -> SearchResult:
    """
    二叉最小堆优化的经典 Dijkstra 算法（无启发式引导，采用懒删除策略）。
    时间复杂度 O((V + E) log V)，空间复杂度 O(V)。
    """
    early = _validate_endpoints(gmap, start, goal, "Heap-Dijkstra")
    if early is not None:
        return early

    t0 = time.perf_counter()
    h, w = gmap.height, gmap.width
    n = h * w
    cells = gmap.cells
    s_idx = start[0] * w + start[1]
    g_idx = goal[0] * w + goal[1]

    dist = [INF] * n
    parent = [-1] * n
    closed = bytearray(n)
    dist[s_idx] = 0.0

    pq: List[Tuple[float, int]] = [(0.0, s_idx)]
    expanded = 0
    generated = 1
    relax_ops = 0
    peak_open = 1
    visited_set: Optional[Set[Tuple[int, int]]] = set() if record_visited else None
    aborted = ""

    heappop = heapq.heappop
    heappush = heapq.heappush

    while pq:
        if (expanded & 4095) == 0 and (time.perf_counter() - t0) > timeout_sec:
            aborted = f"TIMEOUT>{timeout_sec:.1f}s"
            break

        d, u = heappop(pq)
        if closed[u]:
            continue
        closed[u] = 1
        expanded += 1
        r, c = divmod(u, w)
        if visited_set is not None:
            visited_set.add((r, c))

        if u == g_idx:
            break

        up = r > 0 and cells[u - w] == 0
        down = r + 1 < h and cells[u + w] == 0
        left = c > 0 and cells[u - 1] == 0
        right = c + 1 < w and cells[u + 1] == 0

        if up:
            v = u - w
            if not closed[v]:
                relax_ops += 1
                nd = d + 1.0
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heappush(pq, (nd, v))
                    generated += 1
        if down:
            v = u + w
            if not closed[v]:
                relax_ops += 1
                nd = d + 1.0
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heappush(pq, (nd, v))
                    generated += 1
        if left:
            v = u - 1
            if not closed[v]:
                relax_ops += 1
                nd = d + 1.0
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heappush(pq, (nd, v))
                    generated += 1
        if right:
            v = u + 1
            if not closed[v]:
                relax_ops += 1
                nd = d + 1.0
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heappush(pq, (nd, v))
                    generated += 1
        if up and left and cells[u - w - 1] == 0:
            v = u - w - 1
            if not closed[v]:
                relax_ops += 1
                nd = d + SQRT2
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heappush(pq, (nd, v))
                    generated += 1
        if up and right and cells[u - w + 1] == 0:
            v = u - w + 1
            if not closed[v]:
                relax_ops += 1
                nd = d + SQRT2
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heappush(pq, (nd, v))
                    generated += 1
        if down and left and cells[u + w - 1] == 0:
            v = u + w - 1
            if not closed[v]:
                relax_ops += 1
                nd = d + SQRT2
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heappush(pq, (nd, v))
                    generated += 1
        if down and right and cells[u + w + 1] == 0:
            v = u + w + 1
            if not closed[v]:
                relax_ops += 1
                nd = d + SQRT2
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heappush(pq, (nd, v))
                    generated += 1

        if len(pq) > peak_open:
            peak_open = len(pq)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    found = (not aborted) and (dist[g_idx] < INF)
    path = _reconstruct_path(parent, g_idx, w) if found else []
    return SearchResult(
        algorithm="Heap-Dijkstra",
        found=found,
        cost=dist[g_idx] if found else INF,
        path=path,
        runtime_ms=elapsed_ms,
        expanded_nodes=expanded,
        generated_nodes=generated,
        relax_ops=relax_ops,
        peak_open_size=peak_open,
        aborted_reason=aborted,
        visited_cells=visited_set,
    )


# =============================================================================
# 算法 3 & 6：标准 A*（w=1.0）与有界次优加权 A*（Weighted A*, w>1.0）
# =============================================================================
def astar_search(
    gmap: GridMap,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    weight: float = 1.0,
    record_visited: bool = False,
    timeout_sec: float = 15.0,
) -> SearchResult:
    """
    A* 算法（当 weight=1.0 时为标准精确最优 A*；当 weight>1.0 时为 Weighted A*）。
    使用 Octile 距离作为启发函数 h(n)，并采用微小 tie-breaking 倾向高 g 值节点以减少平台抖动。
    当 weight = 1.0 时，h(n) 可采纳且一致，严格保证找到全局最优路径；
    当 weight = w > 1.0 时，严格满足有界次优定理：Cost <= w * Cost*。
    """
    algo_name = "A*" if abs(weight - 1.0) < 1e-9 else f"Weighted-A*(w={weight:.1f})"
    early = _validate_endpoints(gmap, start, goal, algo_name)
    if early is not None:
        return early

    t0 = time.perf_counter()
    h, w = gmap.height, gmap.width
    n = h * w
    cells = gmap.cells
    sr, sc = start
    gr, gc = goal
    s_idx = sr * w + sc
    g_idx = gr * w + gc

    g_score = [INF] * n
    parent = [-1] * n
    closed = bytearray(n)
    g_score[s_idx] = 0.0

    # tie-breaking: 同 f 值优先扩展 h 更小（更靠近目标）的节点，提升开阔区域搜索效率
    h0 = octile_distance(sr, sc, gr, gc)
    pq: List[Tuple[float, float, int]] = [(weight * h0, h0, s_idx)]

    expanded = 0
    generated = 1
    relax_ops = 0
    peak_open = 1
    visited_set: Optional[Set[Tuple[int, int]]] = set() if record_visited else None
    aborted = ""

    heappop = heapq.heappop
    heappush = heapq.heappush
    diag_delta = SQRT2 - 1.0

    while pq:
        if (expanded & 4095) == 0 and (time.perf_counter() - t0) > timeout_sec:
            aborted = f"TIMEOUT>{timeout_sec:.1f}s"
            break

        _, _, u = heappop(pq)
        if closed[u]:
            continue
        closed[u] = 1
        expanded += 1
        r, c = divmod(u, w)
        if visited_set is not None:
            visited_set.add((r, c))

        if u == g_idx:
            break

        gu = g_score[u]
        up = r > 0 and cells[u - w] == 0
        down = r + 1 < h and cells[u + w] == 0
        left = c > 0 and cells[u - 1] == 0
        right = c + 1 < w and cells[u + 1] == 0

        # 局部内联 Octile 启发式以降低 Python 函数调用开销
        nbrs = []
        if up:
            nbrs.append((u - w, r - 1, c, 1.0))
        if down:
            nbrs.append((u + w, r + 1, c, 1.0))
        if left:
            nbrs.append((u - 1, r, c - 1, 1.0))
        if right:
            nbrs.append((u + 1, r, c + 1, 1.0))
        if up and left and cells[u - w - 1] == 0:
            nbrs.append((u - w - 1, r - 1, c - 1, SQRT2))
        if up and right and cells[u - w + 1] == 0:
            nbrs.append((u - w + 1, r - 1, c + 1, SQRT2))
        if down and left and cells[u + w - 1] == 0:
            nbrs.append((u + w - 1, r + 1, c - 1, SQRT2))
        if down and right and cells[u + w + 1] == 0:
            nbrs.append((u + w + 1, r + 1, c + 1, SQRT2))

        for v, nr, nc, step_cost in nbrs:
            if closed[v]:
                continue
            relax_ops += 1
            ng = gu + step_cost
            if ng < g_score[v]:
                g_score[v] = ng
                parent[v] = u
                dr = nr - gr if nr >= gr else gr - nr
                dc = nc - gc if nc >= gc else gc - nc
                hv = diag_delta * dr + dc if dr < dc else diag_delta * dc + dr
                heappush(pq, (ng + weight * hv, hv, v))
                generated += 1

        if len(pq) > peak_open:
            peak_open = len(pq)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    found = (not aborted) and (g_score[g_idx] < INF)
    path = _reconstruct_path(parent, g_idx, w) if found else []
    return SearchResult(
        algorithm=algo_name,
        found=found,
        cost=g_score[g_idx] if found else INF,
        path=path,
        runtime_ms=elapsed_ms,
        expanded_nodes=expanded,
        generated_nodes=generated,
        relax_ops=relax_ops,
        peak_open_size=peak_open,
        aborted_reason=aborted,
        visited_cells=visited_set,
    )


def weighted_astar(
    gmap: GridMap,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    weight: float = 1.5,
    record_visited: bool = False,
    timeout_sec: float = 15.0,
) -> SearchResult:
    """有界次优加权 A* 快捷入口（默认 w=1.5）。"""
    return astar_search(
        gmap,
        start,
        goal,
        weight=weight,
        record_visited=record_visited,
        timeout_sec=timeout_sec,
    )


# =============================================================================
# 算法 4：同类优化算法一 —— 一致性势函数双向 A* 算法（Bidirectional A*）
# =============================================================================
def bidirectional_astar(
    gmap: GridMap,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    record_visited: bool = False,
    timeout_sec: float = 15.0,
) -> SearchResult:
    """
    基于一致性对称势函数（Consistent Potential Function, Ikeda/Goldberg-Harrelson）的
    精确双向 A* 算法：
      p_f(u) = 0.5 * (h_f(u) - h_b(u)),   p_b(u) = -p_f(u)
    其中 h_f(u)=octile(u, goal), h_b(u)=octile(u, start)。
    由于 p_f(u) + p_b(u) = 0 且重加权边权恒非负，当 mu <= top_f + top_b 时
    严格保证相遇路径即为全局精确最优路径。
    """
    early = _validate_endpoints(gmap, start, goal, "Bidirectional-A*")
    if early is not None:
        return early

    t0 = time.perf_counter()
    h, w = gmap.height, gmap.width
    n = h * w
    cells = gmap.cells
    sr, sc = start
    gr, gc = goal
    s_idx = sr * w + sc
    g_idx = gr * w + gc

    g_f = [INF] * n
    g_b = [INF] * n
    parent_f = [-1] * n
    parent_b = [-1] * n
    closed_f = bytearray(n)
    closed_b = bytearray(n)

    g_f[s_idx] = 0.0
    g_b[g_idx] = 0.0

    diag_delta = SQRT2 - 1.0

    def pot_f(r: int, c: int) -> float:
        dr1 = r - gr if r >= gr else gr - r
        dc1 = c - gc if c >= gc else gc - c
        hf = diag_delta * dr1 + dc1 if dr1 < dc1 else diag_delta * dc1 + dr1
        dr2 = r - sr if r >= sr else sr - r
        dc2 = c - sc if c >= sc else sc - c
        hb = diag_delta * dr2 + dc2 if dr2 < dc2 else diag_delta * dc2 + dr2
        return 0.5 * (hf - hb)

    pf_s = pot_f(sr, sc)
    pb_g = -pot_f(gr, gc)
    pq_f: List[Tuple[float, int]] = [(pf_s, s_idx)]
    pq_b: List[Tuple[float, int]] = [(pb_g, g_idx)]

    mu = INF
    meet_idx = -1
    expanded = 0
    generated = 2
    relax_ops = 0
    peak_open = 2
    visited_set: Optional[Set[Tuple[int, int]]] = set() if record_visited else None
    aborted = ""

    heappop = heapq.heappop
    heappush = heapq.heappush

    def clean_top(pq: List[Tuple[float, int]], closed: bytearray) -> float:
        while pq and closed[pq[0][1]]:
            heappop(pq)
        return pq[0][0] if pq else INF

    while pq_f and pq_b:
        if (expanded & 4095) == 0 and (time.perf_counter() - t0) > timeout_sec:
            aborted = f"TIMEOUT>{timeout_sec:.1f}s"
            break

        top_f = clean_top(pq_f, closed_f)
        top_b = clean_top(pq_b, closed_b)
        if top_f == INF or top_b == INF:
            break
        # 严格全局最优终止判据：p_f(v) + p_b(v) = 0 => g_f(v) + g_b(v) >= top_f + top_b
        if mu <= top_f + top_b + 1e-9:
            break

        # 平衡扩展：优先扩展开放集较小的一侧以缩小搜索前沿
        expand_forward = len(pq_f) <= len(pq_b)

        if expand_forward:
            _, u = heappop(pq_f)
            if closed_f[u]:
                continue
            closed_f[u] = 1
            expanded += 1
            r, c = divmod(u, w)
            if visited_set is not None:
                visited_set.add((r, c))

            gu = g_f[u]
            if g_b[u] < INF and gu + g_b[u] < mu:
                mu = gu + g_b[u]
                meet_idx = u

            up = r > 0 and cells[u - w] == 0
            down = r + 1 < h and cells[u + w] == 0
            left = c > 0 and cells[u - 1] == 0
            right = c + 1 < w and cells[u + 1] == 0

            nbrs = []
            if up:
                nbrs.append((u - w, r - 1, c, 1.0))
            if down:
                nbrs.append((u + w, r + 1, c, 1.0))
            if left:
                nbrs.append((u - 1, r, c - 1, 1.0))
            if right:
                nbrs.append((u + 1, r, c + 1, 1.0))
            if up and left and cells[u - w - 1] == 0:
                nbrs.append((u - w - 1, r - 1, c - 1, SQRT2))
            if up and right and cells[u - w + 1] == 0:
                nbrs.append((u - w + 1, r - 1, c + 1, SQRT2))
            if down and left and cells[u + w - 1] == 0:
                nbrs.append((u + w - 1, r + 1, c - 1, SQRT2))
            if down and right and cells[u + w + 1] == 0:
                nbrs.append((u + w + 1, r + 1, c + 1, SQRT2))

            for v, nr, nc, step_cost in nbrs:
                if closed_f[v]:
                    continue
                relax_ops += 1
                ng = gu + step_cost
                if ng < g_f[v]:
                    g_f[v] = ng
                    parent_f[v] = u
                    heappush(pq_f, (ng + pot_f(nr, nc), v))
                    generated += 1
                    if g_b[v] < INF and ng + g_b[v] < mu:
                        mu = ng + g_b[v]
                        meet_idx = v
        else:
            _, u = heappop(pq_b)
            if closed_b[u]:
                continue
            closed_b[u] = 1
            expanded += 1
            r, c = divmod(u, w)
            if visited_set is not None:
                visited_set.add((r, c))

            gu = g_b[u]
            if g_f[u] < INF and gu + g_f[u] < mu:
                mu = gu + g_f[u]
                meet_idx = u

            up = r > 0 and cells[u - w] == 0
            down = r + 1 < h and cells[u + w] == 0
            left = c > 0 and cells[u - 1] == 0
            right = c + 1 < w and cells[u + 1] == 0

            nbrs = []
            if up:
                nbrs.append((u - w, r - 1, c, 1.0))
            if down:
                nbrs.append((u + w, r + 1, c, 1.0))
            if left:
                nbrs.append((u - 1, r, c - 1, 1.0))
            if right:
                nbrs.append((u + 1, r, c + 1, 1.0))
            if up and left and cells[u - w - 1] == 0:
                nbrs.append((u - w - 1, r - 1, c - 1, SQRT2))
            if up and right and cells[u - w + 1] == 0:
                nbrs.append((u - w + 1, r - 1, c + 1, SQRT2))
            if down and left and cells[u + w - 1] == 0:
                nbrs.append((u + w - 1, r + 1, c - 1, SQRT2))
            if down and right and cells[u + w + 1] == 0:
                nbrs.append((u + w + 1, r + 1, c + 1, SQRT2))

            for v, nr, nc, step_cost in nbrs:
                if closed_b[v]:
                    continue
                relax_ops += 1
                ng = gu + step_cost
                if ng < g_b[v]:
                    g_b[v] = ng
                    parent_b[v] = u
                    heappush(pq_b, (ng - pot_f(nr, nc), v))
                    generated += 1
                    if g_f[v] < INF and ng + g_f[v] < mu:
                        mu = ng + g_f[v]
                        meet_idx = v

        cur_open = len(pq_f) + len(pq_b)
        if cur_open > peak_open:
            peak_open = cur_open

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    found = (not aborted) and (meet_idx != -1) and (mu < INF)
    path: List[Tuple[int, int]] = []
    if found:
        # 拼接前向路径 s -> meet 与反向路径 meet -> t
        left_part = _reconstruct_path(parent_f, meet_idx, w)
        right_part: List[Tuple[int, int]] = []
        cur = parent_b[meet_idx]
        while cur != -1:
            right_part.append(divmod(cur, w))
            cur = parent_b[cur]
        path = left_part + right_part

    return SearchResult(
        algorithm="Bidirectional-A*",
        found=found,
        cost=mu if found else INF,
        path=path,
        runtime_ms=elapsed_ms,
        expanded_nodes=expanded,
        generated_nodes=generated,
        relax_ops=relax_ops,
        peak_open_size=peak_open,
        aborted_reason=aborted,
        visited_cells=visited_set,
    )


# =============================================================================
# 算法 5：同类优化算法二 —— 跳点搜索算法（Jump Point Search, JPS）
# =============================================================================
def jps_search(
    gmap: GridMap,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    record_visited: bool = False,
    timeout_sec: float = 15.0,
) -> SearchResult:
    """
    面向严格禁止穿角（No-Corner-Cutting）8 邻域均匀栅格地图的跳点搜索算法（JPS）。
    所有直线与对角跳跃扫描均采用迭代循环实现，彻底规避大规模地图上的递归栈溢出风险；
    通过自然邻居剪枝与强迫邻居识别，大幅消除栅格路径对称性，在保证 100% 精确最优的同时
    显著降低开放集维护规模与运行时间。
    """
    early = _validate_endpoints(gmap, start, goal, "JPS")
    if early is not None:
        return early

    t0 = time.perf_counter()
    h, w = gmap.height, gmap.width
    n = h * w
    cells = gmap.cells
    sr, sc = start
    gr, gc = goal
    s_idx = sr * w + sc
    g_idx = gr * w + gc

    diag_delta = SQRT2 - 1.0
    relax_ops = 0

    def is_free(r: int, c: int) -> bool:
        return 0 <= r < h and 0 <= c < w and cells[r * w + c] == 0

    def jump_straight(r: int, c: int, dr: int, dc: int) -> Optional[Tuple[int, int]]:
        """
        沿正交方向 (dr, dc) 迭代扫描直至遇到目标点、强迫邻居或障碍物边界。
        严格禁止穿角规则下的强迫邻居判据（以向右移动 dr=0, dc=+1 为例）：
        若后上方 (r-1, c-dc) 为障碍且正上方 (r-1, c) 可通行，则 (r, c) 必为跳点；
        后下方对称。
        """
        nonlocal relax_ops
        nr, nc = r + dr, c + dc
        if dr == 0:
            # 水平跳跃
            while 0 <= nc < w and cells[nr * w + nc] == 0:
                relax_ops += 1
                if nr == gr and nc == gc:
                    return (nr, nc)
                prev_c = nc - dc
                # 上侧强迫邻居：后上障碍且正上可通
                if nr > 0 and cells[(nr - 1) * w + prev_c] != 0 and cells[(nr - 1) * w + nc] == 0:
                    return (nr, nc)
                # 下侧强迫邻居：后下障碍且正下可通
                if nr + 1 < h and cells[(nr + 1) * w + prev_c] != 0 and cells[(nr + 1) * w + nc] == 0:
                    return (nr, nc)
                nc += dc
        else:
            # 垂直跳跃
            while 0 <= nr < h and cells[nr * w + nc] == 0:
                relax_ops += 1
                if nr == gr and nc == gc:
                    return (nr, nc)
                prev_r = nr - dr
                # 左侧强迫邻居：后左障碍且正左可通
                if nc > 0 and cells[prev_r * w + (nc - 1)] != 0 and cells[nr * w + (nc - 1)] == 0:
                    return (nr, nc)
                # 右侧强迫邻居：后右障碍且正右可通
                if nc + 1 < w and cells[prev_r * w + (nc + 1)] != 0 and cells[nr * w + (nc + 1)] == 0:
                    return (nr, nc)
                nr += dr
        return None

    def jump(r: int, c: int, dr: int, dc: int) -> Optional[Tuple[int, int]]:
        """沿任意合法方向 (dr, dc) 迭代跳跃，寻找下一个跳点。"""
        nonlocal relax_ops
        if dr == 0 or dc == 0:
            return jump_straight(r, c, dr, dc)

        # 对角跳跃（严格不穿角：每步前必须验证两正交邻格与目标对角格均为空）
        cr, cc = r, c
        while True:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < h and 0 <= nc < w):
                return None
            # 严格禁止穿角检查
            if (
                cells[nr * w + nc] != 0
                or cells[nr * w + cc] != 0
                or cells[cr * w + nc] != 0
            ):
                return None
            relax_ops += 1
            if nr == gr and nc == gc:
                return (nr, nc)
            # 沿分量方向探测正交跳点
            if jump_straight(nr, nc, dr, 0) is not None or jump_straight(nr, nc, 0, dc) is not None:
                return (nr, nc)
            cr, cc = nr, nc

    def pruned_directions(r: int, c: int, p_idx: int) -> List[Tuple[int, int]]:
        """根据父节点入方向计算剪枝后的搜索方向集合（自然邻居 + 强迫邻居）。"""
        if p_idx == -1:
            # 起点：返回所有合法 8 方向
            dirs: List[Tuple[int, int]] = []
            up = is_free(r - 1, c)
            down = is_free(r + 1, c)
            left = is_free(r, c - 1)
            right = is_free(r, c + 1)
            if up:
                dirs.append((-1, 0))
            if down:
                dirs.append((1, 0))
            if left:
                dirs.append((0, -1))
            if right:
                dirs.append((0, 1))
            if up and left and is_free(r - 1, c - 1):
                dirs.append((-1, -1))
            if up and right and is_free(r - 1, c + 1):
                dirs.append((-1, 1))
            if down and left and is_free(r + 1, c - 1):
                dirs.append((1, -1))
            if down and right and is_free(r + 1, c + 1):
                dirs.append((1, 1))
            return dirs

        pr, pc = divmod(p_idx, w)
        dr = 0 if r == pr else (1 if r > pr else -1)
        dc = 0 if c == pc else (1 if c > pc else -1)
        dirs = []

        if dr != 0 and dc != 0:
            # 对角进入（严格禁止穿角下仅需 3 个自然方向，无对角强迫邻居）
            vert_ok = is_free(r + dr, c)
            horiz_ok = is_free(r, c + dc)
            if vert_ok:
                dirs.append((dr, 0))
            if horiz_ok:
                dirs.append((0, dc))
            if vert_ok and horiz_ok and is_free(r + dr, c + dc):
                dirs.append((dr, dc))
        elif dr == 0:
            # 水平进入
            fwd_ok = is_free(r, c + dc)
            if fwd_ok:
                dirs.append((0, dc))
            # 上侧强迫方向
            if not is_free(r - 1, c - dc) and is_free(r - 1, c):
                dirs.append((-1, 0))
                if fwd_ok and is_free(r - 1, c + dc):
                    dirs.append((-1, dc))
            # 下侧强迫方向
            if not is_free(r + 1, c - dc) and is_free(r + 1, c):
                dirs.append((1, 0))
                if fwd_ok and is_free(r + 1, c + dc):
                    dirs.append((1, dc))
        else:
            # 垂直进入
            fwd_ok = is_free(r + dr, c)
            if fwd_ok:
                dirs.append((dr, 0))
            # 左侧强迫方向
            if not is_free(r - dr, c - 1) and is_free(r, c - 1):
                dirs.append((0, -1))
                if fwd_ok and is_free(r + dr, c - 1):
                    dirs.append((dr, -1))
            # 右侧强迫方向
            if not is_free(r - dr, c + 1) and is_free(r, c + 1):
                dirs.append((0, 1))
                if fwd_ok and is_free(r + dr, c + 1):
                    dirs.append((dr, 1))
        return dirs

    g_score = [INF] * n
    parent = [-1] * n
    closed = bytearray(n)
    g_score[s_idx] = 0.0

    h0 = octile_distance(sr, sc, gr, gc)
    pq: List[Tuple[float, float, int]] = [(h0, h0, s_idx)]

    expanded = 0
    generated = 1
    peak_open = 1
    visited_set: Optional[Set[Tuple[int, int]]] = set() if record_visited else None
    aborted = ""

    heappop = heapq.heappop
    heappush = heapq.heappush

    while pq:
        if (expanded & 1023) == 0 and (time.perf_counter() - t0) > timeout_sec:
            aborted = f"TIMEOUT>{timeout_sec:.1f}s"
            break

        _, _, u = heappop(pq)
        if closed[u]:
            continue
        closed[u] = 1
        expanded += 1
        r, c = divmod(u, w)
        if visited_set is not None:
            visited_set.add((r, c))

        if u == g_idx:
            break

        gu = g_score[u]
        for dr, dc in pruned_directions(r, c, parent[u]):
            jp = jump(r, c, dr, dc)
            if jp is None:
                continue
            jr, jc = jp
            v = jr * w + jc
            if closed[v]:
                continue
            # 跳点位于直线或 45° 对角线上，精确跳跃代价即为 Octile 距离
            step_r = jr - r if jr >= r else r - jr
            step_c = jc - c if jc >= c else c - jc
            step_cost = diag_delta * step_r + step_c if step_r < step_c else diag_delta * step_c + step_r
            ng = gu + step_cost
            if ng < g_score[v]:
                g_score[v] = ng
                parent[v] = u
                hdr = jr - gr if jr >= gr else gr - jr
                hdc = jc - gc if jc >= gc else gc - jc
                hv = diag_delta * hdr + hdc if hdr < hdc else diag_delta * hdc + hdr
                heappush(pq, (ng + hv, hv, v))
                generated += 1

        if len(pq) > peak_open:
            peak_open = len(pq)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    found = (not aborted) and (g_score[g_idx] < INF)
    jump_path = _reconstruct_path(parent, g_idx, w) if found else []
    full_path = _interpolate_jps_path(jump_path) if found else []

    return SearchResult(
        algorithm="JPS",
        found=found,
        cost=g_score[g_idx] if found else INF,
        path=full_path,
        runtime_ms=elapsed_ms,
        expanded_nodes=expanded,
        generated_nodes=generated,
        relax_ops=relax_ops,
        peak_open_size=peak_open,
        aborted_reason=aborted,
        visited_cells=visited_set,
    )


def run_with_memory_profile(
    algo_fn,
    gmap: GridMap,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    **kwargs,
) -> SearchResult:
    """使用 Python 标准库 tracemalloc 采集单次算法运行的峰值堆内存（KB）。"""
    tracemalloc.start()
    try:
        res = algo_fn(gmap, start, goal, **kwargs)
        _, peak_bytes = tracemalloc.get_traced_memory()
        res.peak_memory_kb = peak_bytes / 1024.0
        return res
    finally:
        tracemalloc.stop()
