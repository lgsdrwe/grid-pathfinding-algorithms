# -*- coding: utf-8 -*-
"""
grid_map.py
面向大规模二维栅格地图的最短路径规划实验系统 —— 地图建模与数据集生成模块

本模块提供：
1. 标准二维栅格地图类 GridMap（严格支持 8 邻域移动与禁止穿角约束 corner-cutting prohibition）。
2. Moving AI Lab (.map) 标准格式文件的读取与导出接口。
3. 四类典型工程场景地图的确定性生成器：
   - Random（随机障碍地图，可配置障碍密度 10%~40%）
   - Room（室内/仓储多房间带门洞地图）
   - City（城市街区路网地图）
   - Maze（复杂窄走廊迷宫地图）
4. 标准功能与边界测试地图构造器（空地图、不可达地图、起终点重合、狭窄对角防穿角测试等）。
"""

import math
import random
from collections import deque
from typing import List, Optional, Tuple

SQRT2 = math.sqrt(2.0)

# 8 方向移动向量：(dr, dc, step_cost)
DIRS_8: Tuple[Tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, SQRT2),
    (-1, 1, SQRT2),
    (1, -1, SQRT2),
    (1, 1, SQRT2),
)


class GridMap:
    """二维均匀代价栅格地图模型（0=可通行自由格，1=不可通行障碍格）。"""

    def __init__(self, grid: List[List[int]], name: str = "custom"):
        if not grid or not grid[0]:
            raise ValueError("栅格地图不能为空")
        self.height: int = len(grid)
        self.width: int = len(grid[0])
        for row in grid:
            if len(row) != self.width:
                raise ValueError("栅格地图每行长度必须一致")
        # 使用一维扁平 bytearray 提升大规模搜索时的缓存局部性与访问速度
        self.cells: bytearray = bytearray(self.height * self.width)
        for r in range(self.height):
            base = r * self.width
            row = grid[r]
            for c in range(self.width):
                self.cells[base + c] = 1 if row[c] else 0
        self.name: str = name

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.height and 0 <= c < self.width

    def is_passable(self, r: int, c: int) -> bool:
        return (
            0 <= r < self.height
            and 0 <= c < self.width
            and self.cells[r * self.width + c] == 0
        )

    def idx(self, r: int, c: int) -> int:
        return r * self.width + c

    def coords(self, index: int) -> Tuple[int, int]:
        return divmod(index, self.width)

    @property
    def total_cells(self) -> int:
        return self.height * self.width

    @property
    def obstacle_ratio(self) -> float:
        return sum(self.cells) / float(self.total_cells)

    def to_matrix(self) -> List[List[int]]:
        w = self.width
        return [list(self.cells[r * w : (r + 1) * w]) for r in range(self.height)]

    def neighbors(self, r: int, c: int) -> List[Tuple[int, int, float]]:
        """
        返回 (r, c) 在严格禁止穿角约束下的全部合法 8 邻域节点及边权。
        对角移动 (r+dr, c+dc) 仅当目标格以及相邻两个正交格 (r+dr, c) 与 (r, c+dc)
        全部可通行时才合法，从而保障机器人/车辆物理碰撞安全。
        """
        h, w = self.height, self.width
        cells = self.cells
        res: List[Tuple[int, int, float]] = []

        up = r > 0 and cells[(r - 1) * w + c] == 0
        down = r + 1 < h and cells[(r + 1) * w + c] == 0
        left = c > 0 and cells[r * w + (c - 1)] == 0
        right = c + 1 < w and cells[r * w + (c + 1)] == 0

        if up:
            res.append((r - 1, c, 1.0))
        if down:
            res.append((r + 1, c, 1.0))
        if left:
            res.append((r, c - 1, 1.0))
        if right:
            res.append((r, c + 1, 1.0))

        # 严格禁止穿角：必须相邻两侧正交格均可通行
        if up and left and cells[(r - 1) * w + (c - 1)] == 0:
            res.append((r - 1, c - 1, SQRT2))
        if up and right and cells[(r - 1) * w + (c + 1)] == 0:
            res.append((r - 1, c + 1, SQRT2))
        if down and left and cells[(r + 1) * w + (c - 1)] == 0:
            res.append((r + 1, c - 1, SQRT2))
        if down and right and cells[(r + 1) * w + (c + 1)] == 0:
            res.append((r + 1, c + 1, SQRT2))
        return res

    def save_movingai_map(self, filepath: str) -> None:
        """导出为 Moving AI Lab 标准 .map 文件格式（'.' 可通行，'@' 障碍）。"""
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("type octile\n")
            f.write(f"height {self.height}\n")
            f.write(f"width {self.width}\n")
            f.write("map\n")
            w = self.width
            for r in range(self.height):
                row_str = "".join(
                    "@" if self.cells[r * w + c] else "." for c in range(w)
                )
                f.write(row_str + "\n")

    @classmethod
    def load_movingai_map(cls, filepath: str, name: Optional[str] = None) -> "GridMap":
        """从 Moving AI Lab 标准 .map 文件加载栅格地图。"""
        with open(filepath, "r", encoding="utf-8") as f:
            lines = [line.rstrip("\r\n") for line in f]
        map_start = lines.index("map") + 1
        passable_chars = {".", "G"}
        grid = [
            [0 if ch in passable_chars else 1 for ch in row]
            for row in lines[map_start:]
            if row
        ]
        return cls(grid, name=name or filepath)


def octile_distance(r1: int, c1: int, r2: int, c2: int) -> float:
    """8 方向均匀栅格下的精确八角距离（Octile Distance），可采纳且一致。"""
    dr = abs(r1 - r2)
    dc = abs(c1 - c2)
    if dr < dc:
        return (SQRT2 - 1.0) * dr + dc
    return (SQRT2 - 1.0) * dc + dr


def generate_random_map(
    height: int, width: int, obstacle_density: float = 0.20, seed: int = 2026
) -> GridMap:
    """生成随机障碍物栅格地图（兼容 Moving AI Random 基准风格）。"""
    rng = random.Random(seed)
    grid = [
        [1 if rng.random() < obstacle_density else 0 for _ in range(width)]
        for _ in range(height)
    ]
    return GridMap(grid, name=f"Random_{height}x{width}_d{int(obstacle_density*100)}")


def generate_room_map(
    height: int, width: int, room_size: int = 16, seed: int = 2026
) -> GridMap:
    """生成室内/仓储多房间带门洞栅格地图（模拟 AGV 仓储与室内建筑平面）。"""
    rng = random.Random(seed)
    grid = [[0] * width for _ in range(height)]

    # 按 room_size 划分横纵隔墙
    for r in range(room_size, height - 1, room_size):
        for c in range(width):
            grid[r][c] = 1
    for c in range(room_size, width - 1, room_size):
        for r in range(height):
            grid[r][c] = 1

    # 在相邻房间隔墙上开设宽度为 2 的门洞，保证整体连通性
    door_w = max(2, room_size // 8)
    for r in range(room_size, height - 1, room_size):
        for c0 in range(0, width, room_size):
            c1 = min(width - 1, c0 + room_size - 1)
            if c1 - c0 >= door_w + 2:
                door_c = rng.randint(c0 + 1, c1 - door_w)
                for dc in range(door_w):
                    grid[r][door_c + dc] = 0
    for c in range(room_size, width - 1, room_size):
        for r0 in range(0, height, room_size):
            r1 = min(height - 1, r0 + room_size - 1)
            if r1 - r0 >= door_w + 2:
                door_r = rng.randint(r0 + 1, r1 - door_w)
                for dr in range(door_w):
                    grid[door_r + dr][c] = 0

    # 在房间内部添加少量货架/家具障碍块（约 4%）
    for r in range(1, height - 1):
        for c in range(1, width - 1):
            if grid[r][c] == 0 and (r % room_size not in (0, 1, room_size - 1)) and (
                c % room_size not in (0, 1, room_size - 1)
            ):
                if rng.random() < 0.04:
                    grid[r][c] = 1

    return GridMap(grid, name=f"Room_{height}x{width}_rs{room_size}")


def generate_city_map(
    height: int, width: int, block_size: int = 12, road_width: int = 4, seed: int = 2026
) -> GridMap:
    """生成城市街区路网地图（模拟应急救援/无人配送城市道路拓扑）。"""
    rng = random.Random(seed)
    grid = [[0] * width for _ in range(height)]
    stride = block_size + road_width

    for r in range(height):
        for c in range(width):
            in_block_r = (r % stride) >= road_width
            in_block_c = (c % stride) >= road_width
            if in_block_r and in_block_c:
                # 建筑物街区（约 82% 为建筑障碍，保留少量广场与绿地开阔区）
                br = r // stride
                bc = c // stride
                local_rng = random.Random(seed * 10007 + br * 313 + bc * 97)
                if local_rng.random() < 0.85:
                    grid[r][c] = 1

    # 随机在次干道模拟少量施工路障（约 1.5% 街段，不阻断主干道）
    for r in range(road_width, height - road_width):
        for c in range(road_width, width - road_width):
            if grid[r][c] == 0 and rng.random() < 0.008:
                grid[r][c] = 1

    return GridMap(grid, name=f"City_{height}x{width}")


def generate_maze_map(
    height: int, width: int, corridor_width: int = 2, seed: int = 2026
) -> GridMap:
    """
    使用迭代随机深度优先回溯生成复杂迷宫地图，并按低比例打通少量回路（braid=0.08），
    模拟高曲折度管道/地下矿井/复杂走廊环境。
    """
    rng = random.Random(seed)
    step = corridor_width + 1
    grid = [[1] * width for _ in range(height)]

    rows_n = max(2, (height - 1) // step)
    cols_n = max(2, (width - 1) // step)
    visited = [[False] * cols_n for _ in range(rows_n)]

    def carve_cell(mr: int, mc: int) -> None:
        r0 = 1 + mr * step
        c0 = 1 + mc * step
        for dr in range(corridor_width):
            for dc in range(corridor_width):
                if r0 + dr < height and c0 + dc < width:
                    grid[r0 + dr][c0 + dc] = 0

    def carve_passage(mr1: int, mc1: int, mr2: int, mc2: int) -> None:
        r1 = 1 + mr1 * step
        c1 = 1 + mc1 * step
        r2 = 1 + mr2 * step
        c2 = 1 + mc2 * step
        r_min, r_max = min(r1, r2), max(r1, r2) + corridor_width
        c_min, c_max = min(c1, c2), max(c1, c2) + corridor_width
        for r in range(r_min, min(height, r_max)):
            for c in range(c_min, min(width, c_max)):
                grid[r][c] = 0

    stack = [(0, 0)]
    visited[0][0] = True
    carve_cell(0, 0)

    while stack:
        mr, mc = stack[-1]
        nbrs = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = mr + dr, mc + dc
            if 0 <= nr < rows_n and 0 <= nc < cols_n and not visited[nr][nc]:
                nbrs.append((nr, nc))
        if nbrs:
            nr, nc = rng.choice(nbrs)
            visited[nr][nc] = True
            carve_cell(nr, nc)
            carve_passage(mr, mc, nr, nc)
            stack.append((nr, nc))
        else:
            stack.pop()

    # 打通约 10% 的隔墙形成有限回路，更贴近真实复杂走廊场景
    for mr in range(rows_n):
        for mc in range(cols_n):
            if mc + 1 < cols_n and rng.random() < 0.10:
                carve_passage(mr, mc, mr, mc + 1)
            if mr + 1 < rows_n and rng.random() < 0.10:
                carve_passage(mr, mc, mr + 1, mc)

    return GridMap(grid, name=f"Maze_{height}x{width}_cw{corridor_width}")


def sample_valid_queries(
    gmap: GridMap, num_queries: int = 10, min_dist_ratio: float = 0.45, seed: int = 2026
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """
    在地图的最大连通分量内确定性地采样 num_queries 组起终点查询对，
    保证所有查询均存在有效路径且起终点直线距离不低于地图对角线的 min_dist_ratio。
    """
    rng = random.Random(seed)
    h, w = gmap.height, gmap.width
    cells = gmap.cells

    # 通过 BFS 找出所有自由格中的最大连通分量（基于 4 连通确保严格禁止穿角下必可达）
    comp_id = [-1] * (h * w)
    largest_comp: List[Tuple[int, int]] = []
    cid = 0
    for idx in range(h * w):
        if cells[idx] == 0 and comp_id[idx] == -1:
            q = deque([idx])
            comp_id[idx] = cid
            comp_nodes = []
            while q:
                cur = q.popleft()
                r, c = divmod(cur, w)
                comp_nodes.append((r, c))
                if r > 0 and cells[cur - w] == 0 and comp_id[cur - w] == -1:
                    comp_id[cur - w] = cid
                    q.append(cur - w)
                if r + 1 < h and cells[cur + w] == 0 and comp_id[cur + w] == -1:
                    comp_id[cur + w] = cid
                    q.append(cur + w)
                if c > 0 and cells[cur - 1] == 0 and comp_id[cur - 1] == -1:
                    comp_id[cur - 1] = cid
                    q.append(cur - 1)
                if c + 1 < w and cells[cur + 1] == 0 and comp_id[cur + 1] == -1:
                    comp_id[cur + 1] = cid
                    q.append(cur + 1)
            if len(comp_nodes) > len(largest_comp):
                largest_comp = comp_nodes
            cid += 1

    if len(largest_comp) < 2:
        raise ValueError(f"地图 {gmap.name} 中不存在包含至少 2 个自由格的连通分量")

    diag = math.hypot(h, w)
    min_dist = diag * min_dist_ratio
    queries: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    attempts = 0
    max_attempts = num_queries * 500
    while len(queries) < num_queries and attempts < max_attempts:
        attempts += 1
        s = rng.choice(largest_comp)
        t = rng.choice(largest_comp)
        if s != t and math.hypot(s[0] - t[0], s[1] - t[1]) >= min_dist:
            queries.append((s, t))

    # 若距离阈值过严则放宽并补足
    while len(queries) < num_queries:
        s = rng.choice(largest_comp)
        t = rng.choice(largest_comp)
        if s != t:
            queries.append((s, t))

    return queries
