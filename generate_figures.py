# -*- coding: utf-8 -*-
"""
generate_figures.py
基于真实基准测试 CSV 与实时搜索轨迹，生成 10 张 300-DPI 论文级中文高清图表。
输出目录：results/figures/
"""

import csv
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import numpy as np

from algorithms import (
    astar_search,
    bidirectional_astar,
    heap_dijkstra,
    jps_search,
    weighted_astar,
)
from grid_map import (
    generate_city_map,
    generate_maze_map,
    generate_random_map,
    generate_room_map,
    sample_valid_queries,
)

# 配置中文字体与科研论文配色
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

PALETTE = {
    "Naive-Dijkstra": "#8E44AD",
    "Heap-Dijkstra": "#2C3E50",
    "A*": "#2980B9",
    "Bidirectional-A*": "#16A085",
    "JPS": "#E67E22",
    "Weighted-A*(1.5)": "#C0392B",
}

MARKERS = {
    "Naive-Dijkstra": "X",
    "Heap-Dijkstra": "o",
    "A*": "s",
    "Bidirectional-A*": "^",
    "JPS": "D",
    "Weighted-A*(1.5)": "v",
}


def load_csv(filename: str) -> List[Dict]:
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# =============================================================================
# 图 1-1：总体研究技术路线与实验系统架构图
# =============================================================================
def draw_fig1_1_roadmap() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    ax.text(
        5.25, 4.30,
        "面向大规模栅格地图路径规划的研究技术路线与实验系统架构",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1A252F"
    )

    stages = [
        ("阶段一\n文献调研与比选", "近3年文献占比60%\n对比6类候选范式\n明确适用条件与替代方案", "#2C5F8A"),
        ("阶段二\n形式化建模", "输入/输出严格定义\n8邻域禁止穿角约束\n四类基准地图生成", "#1E847F"),
        ("阶段三\n多算法实现", "朴素/堆 Dijkstra\nA* / 双向A* / JPS\n加权A*(有界次优)", "#D47A1E"),
        ("阶段四\n安全测试与基准", "7项边界+200组校验\n32²~512²规模扩展\n超时护栏与内存采样", "#B03A2E"),
        ("阶段五\n综合评价与反思", "复杂度推导与瓶颈剖析\n健康/安全/环境/法律\n经济社会可持续性评价", "#6C3483"),
    ]

    box_w = 1.78
    box_h = 2.45
    y0 = 1.40
    xs = [0.22, 2.28, 4.34, 6.40, 8.46]

    for i, (title, body, color) in enumerate(stages):
        x = xs[i]
        # 主卡片
        rect = patches.FancyBboxPatch(
            (x, y0), box_w, box_h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            linewidth=1.5, edgecolor=color, facecolor="#F8FAFC"
        )
        ax.add_patch(rect)
        # 顶栏标题块
        hdr = patches.FancyBboxPatch(
            (x, y0 + box_h - 0.72), box_w, 0.72,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            linewidth=0, facecolor=color
        )
        ax.add_patch(hdr)
        ax.text(x + box_w / 2, y0 + box_h - 0.36, title,
                ha="center", va="center", fontsize=9.8, fontweight="bold", color="white")
        ax.text(x + box_w / 2, y0 + 0.85, body,
                ha="center", va="center", fontsize=8.4, color="#222222", linespacing=1.55)

        if i < len(stages) - 1:
            ax.annotate(
                "", xy=(xs[i + 1] - 0.06, y0 + box_h / 2),
                xytext=(x + box_w + 0.06, y0 + box_h / 2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.8, color="#566573")
            )

    # 底层支撑栏：软件系统模块映射（双行居中，严控框内留白）
    sub_rect = patches.FancyBboxPatch(
        (0.22, 0.16), 10.02, 0.92,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.2, linestyle="--", edgecolor="#5D6D7E", facecolor="#EEF2F7"
    )
    ax.add_patch(sub_rect)
    ax.text(
        5.23, 0.62,
        "实验系统支撑层：grid_map.py（Moving AI 标准地图建模与生成）  →  algorithms.py（6 类核心算法与安全探针）\n"
        "run_tests.py（7 项边界 + 200 组校验）  →  run_benchmarks.py（四维基准评测）  →  generate_figures.py（300-DPI 绘图）",
        ha="center", va="center", fontsize=8.3, color="#2C3E50", fontweight="bold", linespacing=1.65
    )

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_1_research_roadmap.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 图 2-1：二维 8 邻域栅格转移规则与严格禁止穿角约束示意图
# =============================================================================
def draw_fig2_1_grid_constraints() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3))

    # 左图：8邻域转移代价与 Octile 启发距离几何含义
    ax = axes[0]
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 5)
    ax.set_aspect("equal")
    for r in range(5):
        for c in range(5):
            color = "#EBF5FB" if (r, c) != (2, 2) else "#F9E79F"
            ax.add_patch(patches.Rectangle((c, 4 - r), 1, 1, facecolor=color, edgecolor="#7F8C8D", lw=1.0))
    # 中心节点
    ax.text(2.5, 2.5, "当前格\n(r, c)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1A252F")
    # 8 方向箭头与权重
    dirs = [
        (0, 1, "1.0", "#2980B9"), (0, -1, "1.0", "#2980B9"),
        (1, 0, "1.0", "#2980B9"), (-1, 0, "1.0", "#2980B9"),
        (1, 1, "√2", "#D35400"), (1, -1, "√2", "#D35400"),
        (-1, 1, "√2", "#D35400"), (-1, -1, "√2", "#D35400"),
    ]
    for dx, dy, lbl, col in dirs:
        ax.annotate(
            "", xy=(2.5 + dx * 0.85, 2.5 + dy * 0.85), xytext=(2.5 + dx * 0.32, 2.5 + dy * 0.32),
            arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.22", lw=1.7, color=col)
        )
        ax.text(2.5 + dx * 1.0, 2.5 + dy * 1.0, lbl, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=col)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("(a) 8 邻域状态转移与正交/对角步长代价", fontsize=11, fontweight="bold", pad=8)

    # 右图：严格禁止穿角（No-Corner-Cutting）物理安全约束
    ax = axes[1]
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 5)
    ax.set_aspect("equal")
    obs = {(1, 2), (2, 1), (3, 3)}
    for r in range(5):
        for c in range(5):
            if (r, c) in obs:
                fc = "#34495E"
            elif (r, c) == (2, 2):
                fc = "#F9E79F"
            elif (r, c) in {(1, 1), (3, 2), (2, 3)}:
                fc = "#FADBD8" if (r, c) == (1, 1) else "#D5F5E3"
            else:
                fc = "#F8F9F9"
            ax.add_patch(patches.Rectangle((c, 4 - r), 1, 1, facecolor=fc, edgecolor="#7F8C8D", lw=1.0))
            if (r, c) in obs:
                ax.text(c + 0.5, 4 - r + 0.5, "障碍", ha="center", va="center", color="white", fontsize=9, fontweight="bold")

    ax.text(2.5, 2.5, "当前\n(2,2)", ha="center", va="center", fontsize=9, fontweight="bold")
    # 禁止穿角红色虚线 + 叉号（(2,2) -> (1,1) 以及 (2,2)->(3,4)等）
    ax.annotate(
        "", xy=(1.5, 3.5), xytext=(2.25, 2.75),
        arrowprops=dict(arrowstyle="-|>", lw=2.0, linestyle="--", color="#C0392B")
    )
    ax.text(1.92, 3.15, "× 禁止穿角", ha="center", va="center", fontsize=9, fontweight="bold",
            color="#C0392B", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#C0392B", alpha=0.9))

    # 合法绕行（对角目标 (1,3) 的正交邻格 (1,2) 被占 => 亦禁止）
    ax.annotate(
        "", xy=(3.5, 3.5), xytext=(2.75, 2.75),
        arrowprops=dict(arrowstyle="-|>", lw=1.8, linestyle="--", color="#C0392B")
    )
    ax.text(3.38, 3.22, "× 单侧擦角", ha="center", va="center", fontsize=8.3, fontweight="bold",
            color="#C0392B", bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#C0392B", alpha=0.9))

    # 合法移动：正交右/下，及两侧自由时的合法对角 (2,2)->(3,2)->... 或 (2,2)->(3,1)
    ax.annotate(
        "", xy=(2.5, 1.5), xytext=(2.5, 2.2),
        arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#1E8449")
    )
    ax.annotate(
        "", xy=(3.5, 2.5), xytext=(2.8, 2.5),
        arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#1E8449")
    )
    ax.text(3.5, 2.15, "[合法] 正交", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1E8449")
    ax.text(1.5, 1.5, "[合法] 两侧自由\n允许对角", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#1E8449")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("(b) 严格禁止穿角（No-Corner-Cutting）碰撞安全约束", fontsize=11, fontweight="bold", pad=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_1_grid_model_constraints.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 图 3-1：Heap-Dijkstra 与标准 A* 算法搜索波前对比图（真实执行轨迹）
# =============================================================================
def draw_fig3_1_dijkstra_vs_astar() -> None:
    gmap = generate_room_map(64, 64, room_size=16, seed=808)
    s, t = (4, 4), (58, 58)
    # 若恰好为障碍则微调至附近自由格
    if not gmap.is_passable(*s):
        s = (2, 2)
    if not gmap.is_passable(*t):
        t = (60, 60)

    r_dij = heap_dijkstra(gmap, s, t, record_visited=True)
    r_ast = astar_search(gmap, s, t, record_visited=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7))
    cmap = ListedColormap(["#FFFFFF", "#2C3E50", "#AED6F1"])

    for ax, res, title in [
        (axes[0], r_dij, f"(a) Heap-Dijkstra（无启发盲目扩散）\n扩展节点={res.expanded_nodes}，最优长度={res.cost:.2f}" if False else ""),
        (axes[1], r_ast, ""),
    ]:
        pass

    panels = [
        (axes[0], r_dij, f"(a) Heap-Dijkstra（无启发各向同性扩散）\n扩展节点 = {r_dij.expanded_nodes}，最优路径长 = {r_dij.cost:.2f}"),
        (axes[1], r_ast, f"(b) 标准 A*（Octile 启发式定向剪枝）\n扩展节点 = {r_ast.expanded_nodes}（减少 {(1-r_ast.expanded_nodes/r_dij.expanded_nodes)*100:.1f}%），路径长 = {r_ast.cost:.2f}"),
    ]

    for ax, res, title in panels:
        img = np.array(gmap.to_matrix(), dtype=np.int32)
        if res.visited_cells:
            for vr, vc in res.visited_cells:
                if img[vr, vc] == 0:
                    img[vr, vc] = 2
        ax.imshow(img, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        if res.path:
            pr = [p[0] for p in res.path]
            pc = [p[1] for p in res.path]
            ax.plot(pc, pr, color="#E74C3C", lw=2.3, label="全局最优路径")
        ax.scatter([s[1]], [s[0]], c="#27AE60", s=70, marker="o", edgecolors="white", zorder=5, label="起点 S")
        ax.scatter([t[1]], [t[0]], c="#8E44AD", s=85, marker="*", edgecolors="white", zorder=5, label="终点 T")
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_1_dijkstra_vs_astar_wave.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 图 4-1：跳点搜索（JPS）自然邻居剪枝、强迫邻居识别与跳点扫描示意图
# =============================================================================
def draw_fig4_1_jps_rules() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))

    # (a) 水平进入：自然邻居 + 强迫邻居（严格禁止穿角）
    ax = axes[0]
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_aspect("equal")
    colors_a = {
        (0, 0): "#34495E", (0, 1): "#F5B7B1", (0, 2): "#F5B7B1",
        (1, 0): "#D5F5E3", (1, 1): "#F9E79F", (1, 2): "#AED6F1",
        (2, 0): "#ECF0F1", (2, 1): "#ECF0F1", (2, 2): "#ECF0F1",
    }
    labels_a = {
        (0, 0): "障碍", (0, 1): "强迫\n正交", (0, 2): "强迫\n对角",
        (1, 0): "父节点\np", (1, 1): "跳点\nx", (1, 2): "自然\n邻居",
        (2, 0): "剪枝", (2, 1): "剪枝", (2, 2): "剪枝",
    }
    for (r, c), fc in colors_a.items():
        ax.add_patch(patches.Rectangle((c, 2 - r), 1, 1, facecolor=fc, edgecolor="#7F8C8D", lw=1.1))
        tc = "white" if fc == "#34495E" else ("#7F8C8D" if fc == "#ECF0F1" else "#1A252F")
        ax.text(c + 0.5, 2 - r + 0.5, labels_a[(r, c)], ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc)
    ax.annotate("", xy=(1.35, 1.5), xytext=(0.72, 1.5), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#1E8449"))
    ax.annotate("", xy=(2.25, 1.5), xytext=(1.70, 1.5), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#2980B9"))
    ax.annotate("", xy=(1.5, 2.25), xytext=(1.5, 1.72), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#C0392B"))
    ax.annotate("", xy=(2.25, 2.25), xytext=(1.72, 1.72), arrowprops=dict(arrowstyle="-|>", lw=1.8, linestyle="--", color="#C0392B"))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) 水平进入：自然与强迫邻居\n（严格禁止穿角规则）", fontsize=10, fontweight="bold", pad=6)

    # (b) 对角进入：3个自然分解方向（无额外强迫邻居）
    ax = axes[1]
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_aspect("equal")
    colors_b = {
        (0, 0): "#ECF0F1", (0, 1): "#AED6F1", (0, 2): "#AED6F1",
        (1, 0): "#ECF0F1", (1, 1): "#F9E79F", (1, 2): "#AED6F1",
        (2, 0): "#D5F5E3", (2, 1): "#ECF0F1", (2, 2): "#ECF0F1",
    }
    labels_b = {
        (0, 0): "剪枝", (0, 1): "自然\n正交", (0, 2): "自然\n对角",
        (1, 0): "剪枝", (1, 1): "当前\nx", (1, 2): "自然\n正交",
        (2, 0): "父节点\np", (2, 1): "剪枝", (2, 2): "剪枝",
    }
    for (r, c), fc in colors_b.items():
        ax.add_patch(patches.Rectangle((c, 2 - r), 1, 1, facecolor=fc, edgecolor="#7F8C8D", lw=1.1))
        tc = "#7F8C8D" if fc == "#ECF0F1" else "#1A252F"
        ax.text(c + 0.5, 2 - r + 0.5, labels_b[(r, c)], ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc)
    ax.annotate("", xy=(1.32, 1.32), xytext=(0.72, 0.72), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#1E8449"))
    ax.annotate("", xy=(1.5, 2.25), xytext=(1.5, 1.72), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#2980B9"))
    ax.annotate("", xy=(2.25, 1.5), xytext=(1.72, 1.5), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#2980B9"))
    ax.annotate("", xy=(2.25, 2.25), xytext=(1.72, 1.72), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#D35400"))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(b) 对角进入：三向自然分解\n（对称路径自动剪枝）", fontsize=10, fontweight="bold", pad=6)

    # (c) 对角+正交跳跃跳过大片对称空白格
    ax = axes[2]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 5)
    ax.set_aspect("equal")
    obs_c = {(1, 3), (1, 4)}
    for r in range(5):
        for c in range(6):
            fc = "#34495E" if (r, c) in obs_c else "#FFFFFF"
            if (r, c) == (4, 0):
                fc = "#D5F5E3"
            elif (r, c) == (2, 2):
                fc = "#F9E79F"
            elif (r, c) == (2, 5):
                fc = "#F5B7B1"
            elif (r, c) == (0, 5):
                fc = "#D7BDE2"
            ax.add_patch(patches.Rectangle((c, 4 - r), 1, 1, facecolor=fc, edgecolor="#BDC3C7", lw=0.9))
    ax.text(0.5, 0.5, "S", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E8449")
    ax.text(2.5, 2.5, "JP1", ha="center", va="center", fontsize=9, fontweight="bold", color="#B7950B")
    ax.text(5.5, 2.5, "JP2", ha="center", va="center", fontsize=9, fontweight="bold", color="#C0392B")
    ax.text(5.5, 4.5, "T", ha="center", va="center", fontsize=10, fontweight="bold", color="#6C3483")
    ax.text(4.0, 3.5, "障碍墙", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
    # 跳跃轨迹
    ax.annotate("", xy=(2.35, 2.35), xytext=(0.7, 0.7), arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#D35400"))
    ax.annotate("", xy=(5.28, 2.5), xytext=(2.75, 2.5), arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#2980B9"))
    ax.annotate("", xy=(5.5, 4.25), xytext=(5.5, 2.75), arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#C0392B"))
    ax.text(1.6, 1.0, "对角跳跃\n(不入堆)", fontsize=7.8, color="#D35400", fontweight="bold")
    ax.text(4.0, 2.08, "水平探测发现JP2", ha="center", fontsize=7.8, color="#2980B9", fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(c) 迭代跳跃定位关键跳点\n（仅 JP1/JP2 进入开放集）", fontsize=10, fontweight="bold", pad=6)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_1_jps_pruning_rules.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 图 5-1：真实控制台测试输出截图（功能边界与 200 组压力测试）
# =============================================================================
def draw_fig5_1_console_screenshot() -> None:
    log_path = os.path.join(RESULTS_DIR, "console_unit_tests.txt")
    with open(log_path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\r\n") for ln in f.readlines()]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    fig.patch.set_facecolor("#1E1E1E")
    ax.set_facecolor("#1E1E1E")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 模拟终端顶栏
    ax.add_patch(patches.Rectangle((0, 0.935), 1, 0.065, facecolor="#2D2D30", edgecolor="none"))
    for idx, col in enumerate(["#FF5F56", "#FFBD2E", "#27C93F"]):
        ax.add_patch(patches.Circle((0.025 + idx * 0.022, 0.968), 0.008, facecolor=col))
    ax.text(0.5, 0.968, "PowerShell — python run_tests.py (Windows 10 / Python 3.8.10)",
            ha="center", va="center", color="#CCCCCC", fontsize=9.0, family="Microsoft YaHei")

    y = 0.905
    dy = 0.87 / max(len(lines), 1)
    for ln in lines:
        if ln.startswith("==="):
            col = "#569CD6"
            fw = "bold"
        elif ln.startswith("[PASS]"):
            col = "#4EC9B0"
            fw = "bold"
        elif ln.startswith("交叉压力"):
            col = "#DCDCAA"
            fw = "bold"
        else:
            col = "#D4D4D4"
            fw = "normal"
        ax.text(0.018, y, ln, ha="left", va="top", color=col, fontsize=8.0, fontweight=fw, family="Microsoft YaHei")
        y -= dy

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    plt.savefig(os.path.join(FIG_DIR, "fig5_1_console_verification.png"), facecolor="#1E1E1E", bbox_inches="tight")
    plt.close()


# =============================================================================
# 图 5-2：四类典型工程场景下 4 种精确算法搜索空间可视化对比图（4×4 矩阵）
# =============================================================================
def draw_fig5_2_search_space_matrix() -> None:
    scenarios = [
        ("Random (20%)", generate_random_map(80, 80, 0.20, seed=5001)),
        ("Room (室内仓储)", generate_room_map(80, 80, room_size=16, seed=5002)),
        ("City (城市街区)", generate_city_map(80, 80, block_size=10, road_width=3, seed=5003)),
        ("Maze (复杂迷宫)", generate_maze_map(80, 80, corridor_width=2, seed=5004)),
    ]
    algos = [
        ("Heap-Dijkstra", heap_dijkstra),
        ("标准 A*", astar_search),
        ("Bidirectional-A*", bidirectional_astar),
        ("JPS (跳点搜索)", jps_search),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(11.6, 11.4))
    cmap = ListedColormap(["#FFFFFF", "#2C3E50", "#AED6F1"])

    for r_idx, (sc_name, gmap) in enumerate(scenarios):
        q = sample_valid_queries(gmap, num_queries=1, min_dist_ratio=0.72, seed=8888 + r_idx)[0]
        s, t = q
        for c_idx, (algo_name, fn) in enumerate(algos):
            ax = axes[r_idx, c_idx]
            res = fn(gmap, s, t, record_visited=True)
            img = np.array(gmap.to_matrix(), dtype=np.int32)
            if res.visited_cells:
                for vr, vc in res.visited_cells:
                    if img[vr, vc] == 0:
                        img[vr, vc] = 2
            ax.imshow(img, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
            # 对于 JPS，高亮展开的跳点位置（橙色圆点）以直观展示稀疏跳点优势
            if algo_name.startswith("JPS") and res.visited_cells:
                jrs = [p[0] for p in res.visited_cells]
                jcs = [p[1] for p in res.visited_cells]
                ax.scatter(jcs, jrs, c="#E67E22", s=9, alpha=0.85, zorder=4)
            if res.path:
                pr = [p[0] for p in res.path]
                pc = [p[1] for p in res.path]
                ax.plot(pc, pr, color="#E74C3C", lw=1.9, zorder=5)
            ax.scatter([s[1]], [s[0]], c="#27AE60", s=36, edgecolors="white", lw=0.6, zorder=6)
            ax.scatter([t[1]], [t[0]], c="#8E44AD", s=50, marker="*", edgecolors="white", lw=0.5, zorder=6)

            if r_idx == 0:
                ax.set_title(algo_name, fontsize=10.8, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(sc_name, fontsize=10.2, fontweight="bold")
            ax.set_xlabel(f"扩展={res.expanded_nodes} | {res.runtime_ms:.2f}ms", fontsize=8.5, color="#1A252F")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "四类典型场景（80×80）下四种精确算法搜索空间与最优路径可视化对比\n（浅蓝=扩展节点，橙点=JPS跳点，红线=精确最优路径，绿圆=起点，紫星=终点）",
        fontsize=11.5, fontweight="bold", y=0.992
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(os.path.join(FIG_DIR, "fig5_2_search_space_4scenarios.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 图 5-3：多规模输入下运行时间（对数曲线）与相对加速比分析
# =============================================================================
def draw_fig5_3_scale_runtime() -> None:
    rows = load_csv("scale_benchmark.csv")
    scales = ["32x32", "64x64", "128x128", "256x256", "512x512"]
    scale_labels = ["32²\n(1K)", "64²\n(4K)", "128²\n(16K)", "256²\n(65K)", "512²\n(262K)"]
    algos = ["Naive-Dijkstra", "Heap-Dijkstra", "A*", "Bidirectional-A*", "JPS", "Weighted-A*(1.5)"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))

    # (a) 运行时间随规模增长曲线（对数纵轴）
    ax = axes[0]
    for algo in algos:
        xs, ys = [], []
        for idx, sc in enumerate(scales):
            match = [r for r in rows if r["scale"] == sc and r["algorithm"] == algo]
            if match:
                aborted = int(match[0]["aborted_count"])
                t_ms = float(match[0]["mean_time_ms"])
                if aborted == 0:
                    xs.append(idx)
                    ys.append(t_ms)
                else:
                    # 标注触发安全超时护栏
                    ax.scatter([idx], [t_ms], color=PALETTE[algo], marker="x", s=70, zorder=6)
                    if idx == 3:
                        ax.annotate(
                            "超时保护\n(>3000 ms)",
                            xy=(idx, t_ms), xytext=(idx - 0.55, t_ms * 1.45),
                            fontsize=8.0, color=PALETTE[algo], fontweight="bold",
                            arrowprops=dict(arrowstyle="->", color=PALETTE[algo], lw=1.1)
                        )
        ax.plot(xs, ys, marker=MARKERS[algo], lw=2.0, ms=6.2, color=PALETTE[algo], label=algo)

    ax.set_yscale("log")
    ax.set_ylim(0.012, 35000)
    ax.set_xticks(range(len(scales)))
    ax.set_xticklabels(scale_labels, fontsize=9.2)
    ax.set_xlabel("栅格地图规模（总顶点数 V）", fontsize=10, fontweight="bold")
    ax.set_ylabel("平均单次查询耗时 (ms, 对数坐标)", fontsize=10, fontweight="bold")
    ax.set_title("(a) 不同规模下运行时间增长趋势", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.0, loc="lower right", ncol=2, framealpha=0.94)

    # (b) 大规模场景（256² 与 512²）下相对 Heap-Dijkstra 的加速比
    ax = axes[1]
    comp_algos = ["Heap-Dijkstra", "A*", "Bidirectional-A*", "JPS", "Weighted-A*(1.5)"]
    sp_256 = [float([r for r in rows if r["scale"] == "256x256" and r["algorithm"] == a][0]["speedup_vs_heap"]) for a in comp_algos]
    sp_512 = [float([r for r in rows if r["scale"] == "512x512" and r["algorithm"] == a][0]["speedup_vs_heap"]) for a in comp_algos]

    x = np.arange(len(comp_algos))
    w = 0.36
    b1 = ax.bar(x - w / 2, sp_256, width=w, color="#3498DB", edgecolor="#1A5276", label="256×256 规模")
    b2 = ax.bar(x + w / 2, sp_512, width=w, color="#E67E22", edgecolor="#935116", label="512×512 规模")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}×",
                    ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(["Heap-\nDijkstra", "A*", "Bi-A*", "JPS", "WA*\n(w=1.5)"], fontsize=9.0)
    ax.set_ylabel("相对 Heap-Dijkstra 加速比 (×)", fontsize=10, fontweight="bold")
    ax.set_title("(b) 大规模地图上的相对加速比对比", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(sp_256 + sp_512) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.8, loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_3_scale_runtime_speedup.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 图 5-4：不同规模下节点扩展次数与松弛/扫描操作数对比图
# =============================================================================
def draw_fig5_4_scale_expanded_ops() -> None:
    rows = load_csv("scale_benchmark.csv")
    scales = ["32x32", "64x64", "128x128", "256x256", "512x512"]
    scale_labels = ["32²", "64²", "128²", "256²", "512²"]
    algos = ["Heap-Dijkstra", "A*", "Bidirectional-A*", "JPS", "Weighted-A*(1.5)"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # (a) 平均扩展节点数（对数纵轴）
    ax = axes[0]
    for algo in algos:
        ys = [float([r for r in rows if r["scale"] == sc and r["algorithm"] == algo][0]["mean_expanded"]) for sc in scales]
        ax.plot(range(len(scales)), ys, marker=MARKERS[algo], lw=2.0, ms=6.2, color=PALETTE[algo], label=algo)
    ax.set_yscale("log")
    ax.set_xticks(range(len(scales)))
    ax.set_xticklabels(scale_labels, fontsize=9.5)
    ax.set_xlabel("栅格地图规模", fontsize=10, fontweight="bold")
    ax.set_ylabel("平均扩展节点数 (Expanded Nodes, 对数)", fontsize=9.8, fontweight="bold")
    ax.set_title("(a) 节点扩展规模随地图尺寸变化趋势", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper left")

    # (b) 松弛/比较操作次数（含 Naive-Dijkstra 32²~128² 的二次方爆炸对比）
    ax = axes[1]
    all_algos = ["Naive-Dijkstra"] + algos
    for algo in all_algos:
        xs, ys = [], []
        for idx, sc in enumerate(scales):
            m = [r for r in rows if r["scale"] == sc and r["algorithm"] == algo]
            if m and int(m[0]["aborted_count"]) == 0:
                xs.append(idx)
                ys.append(float(m[0]["mean_ops"]))
        ax.plot(xs, ys, marker=MARKERS[algo], lw=2.0, ms=6.2, color=PALETTE[algo], label=algo)
    ax.set_yscale("log")
    ax.set_ylim(12, 6e8)
    ax.set_xticks(range(len(scales)))
    ax.set_xticklabels(scale_labels, fontsize=9.5)
    ax.set_xlabel("栅格地图规模", fontsize=10, fontweight="bold")
    ax.set_ylabel("松弛/扫描操作总次数 (Ops, 对数)", fontsize=9.8, fontweight="bold")
    ax.set_title("(b) 基础操作次数复杂度验证（O(V²) vs O(V log V)）", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.9, loc="lower right", ncol=2, framealpha=0.94)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_4_scale_expanded_ops.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 图 5-5：四类场景拓扑、障碍密度敏感性与峰值内存对比综合图
# =============================================================================
def draw_fig5_5_scenario_density_memory() -> None:
    sc_rows = load_csv("scenario_benchmark.csv")
    dn_rows = load_csv("density_benchmark.csv")
    algos = ["Heap-Dijkstra", "A*", "Bidirectional-A*", "JPS", "Weighted-A*(1.5)"]
    short_labels = ["Heap-Dij", "A*", "Bi-A*", "JPS", "WA*(1.5)"]
    scenarios = ["Random-20%", "Room", "City", "Maze"]
    sc_cn = ["随机障碍\n(Random)", "室内仓储\n(Room)", "城市街区\n(City)", "复杂迷宫\n(Maze)"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.3))

    # (a) 四类场景运行时间分组柱状图
    ax = axes[0]
    x = np.arange(len(scenarios))
    bw = 0.15
    for idx, algo in enumerate(algos):
        vals = [float([r for r in sc_rows if r["scenario"] == sc and r["algorithm"] == algo][0]["mean_time_ms"]) for sc in scenarios]
        ax.bar(x + (idx - 2) * bw, vals, width=bw, color=PALETTE[algo], label=short_labels[idx])
    ax.set_xticks(x)
    ax.set_xticklabels(sc_cn, fontsize=8.8)
    ax.set_ylim(0, 122)
    ax.set_ylabel("平均运行时间 (ms)", fontsize=9.6, fontweight="bold")
    ax.set_title("(a) 四类拓扑场景平均耗时 (256²)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.6, ncol=3, loc="upper center", framealpha=0.94)

    # (b) 障碍密度 10%~40% 敏感性曲线
    ax = axes[1]
    densities = [10, 20, 30, 40]
    for idx, algo in enumerate(algos):
        vals = [float([r for r in dn_rows if int(r["density_pct"]) == d and r["algorithm"] == algo][0]["mean_time_ms"]) for d in densities]
        ax.plot(densities, vals, marker=MARKERS[algo], lw=2.0, ms=6.0, color=PALETTE[algo], label=short_labels[idx])
    ax.set_xticks(densities)
    ax.set_xticklabels([f"{d}%" for d in densities], fontsize=9.2)
    ax.set_xlabel("随机障碍物密度 ρ", fontsize=9.6, fontweight="bold")
    ax.set_ylabel("平均运行时间 (ms)", fontsize=9.6, fontweight="bold")
    ax.set_title("(b) 障碍密度敏感性曲线 (256²)", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.6, loc="upper right")

    # (c) 256×256 四类场景平均峰值开放集规模 & 峰值内存
    ax = axes[2]
    mean_open = []
    mean_mem = []
    for algo in algos:
        sub = [r for r in sc_rows if r["algorithm"] == algo]
        mean_open.append(np.mean([float(r["mean_peak_open"]) for r in sub]))
        mean_mem.append(np.mean([float(r["peak_memory_kb"]) for r in sub]))

    x3 = np.arange(len(algos))
    bars = ax.bar(x3, mean_mem, width=0.52, color=[PALETTE[a] for a in algos], alpha=0.88)
    for bar, op in zip(bars, mean_open):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 45, f"{h:.0f}KB\n(堆{op:.0f})",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylabel("平均峰值内存 (KB, tracemalloc)", fontsize=9.6, fontweight="bold")
    ax.set_title("(c) 峰值内存与开放集规模 (256²)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(mean_mem) * 1.28)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_5_scenario_density_memory.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 图 5-6：Weighted-A* 启发权重 w 的“运行时间—次优率”帕累托权衡曲线
# =============================================================================
def draw_fig5_6_weighted_pareto() -> None:
    rows = load_csv("weighted_tradeoff.csv")
    weights = [1.0, 1.1, 1.25, 1.5, 2.0, 3.0]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    configs = [
        ("Room", "室内仓储地图 (Room 256×256)", "#2980B9", "#C0392B"),
        ("City", "城市街区地图 (City 256×256)", "#16A085", "#D35400"),
    ]

    for ax, (sc, title, col_t, col_g) in zip(axes, configs):
        sub = [r for r in rows if r["scenario"] == sc]
        ts = [float([r for r in sub if abs(float(r["weight"]) - w) < 1e-6][0]["mean_time_ms"]) for w in weights]
        gaps = [float([r for r in sub if abs(float(r["weight"]) - w) < 1e-6][0]["mean_opt_gap_pct"]) for w in weights]
        max_gaps = [float([r for r in sub if abs(float(r["weight"]) - w) < 1e-6][0]["max_opt_gap_pct"]) for w in weights]

        xp = np.arange(len(weights))
        ln1 = ax.plot(xp, ts, marker="o", lw=2.2, ms=6.5, color=col_t, label="平均运行时间 (ms)")
        ax.set_xlabel("启发函数权重系数 w", fontsize=10, fontweight="bold")
        ax.set_ylabel("平均运行时间 (ms)", fontsize=10, fontweight="bold", color=col_t)
        ax.tick_params(axis="y", labelcolor=col_t)
        ax.set_xticks(xp)
        ax.set_xticklabels([f"{w:.2f}" if w == 1.25 else f"{w:.1f}" for w in weights], fontsize=9.4)
        ax.grid(True, linestyle="--", alpha=0.4)

        ax2 = ax.twinx()
        ln2 = ax2.plot(xp, gaps, marker="s", lw=2.0, ms=6.0, linestyle="--", color=col_g, label="平均路径次优误差 (%)")
        ln3 = ax2.plot(xp, max_gaps, marker="^", lw=1.4, ms=5.2, linestyle=":", color="#7F8C8D", label="最大路径次优误差 (%)")
        ax2.set_ylabel("路径长度次优误差率 (%)", fontsize=10, fontweight="bold", color=col_g)
        ax2.tick_params(axis="y", labelcolor=col_g)
        ax2.set_ylim(-0.3, max(max_gaps) * 1.25 + 1.0)

        # 合并图例
        lns = ln1 + ln2 + ln3
        labs = [l.get_label() for l in lns]
        ax.legend(lns, labs, loc="center right", fontsize=8.0, framealpha=0.92)
        ax.set_title(title, fontsize=10.8, fontweight="bold")

    fig.suptitle("Weighted-A* 启发权重 w 对响应延迟与路径最优性的帕累托权衡分析", fontsize=11.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_6_weighted_pareto.png"), bbox_inches="tight")
    plt.close()


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    print("正在生成 10 张 300-DPI 报告高清图表...")
    draw_fig1_1_roadmap()
    print("  [1/10] fig1_1_research_roadmap.png 完成")
    draw_fig2_1_grid_constraints()
    print("  [2/10] fig2_1_grid_model_constraints.png 完成")
    draw_fig3_1_dijkstra_vs_astar()
    print("  [3/10] fig3_1_dijkstra_vs_astar_wave.png 完成")
    draw_fig4_1_jps_rules()
    print("  [4/10] fig4_1_jps_pruning_rules.png 完成")
    draw_fig5_1_console_screenshot()
    print("  [5/10] fig5_1_console_verification.png 完成")
    draw_fig5_2_search_space_matrix()
    print("  [6/10] fig5_2_search_space_4scenarios.png 完成")
    draw_fig5_3_scale_runtime()
    print("  [7/10] fig5_3_scale_runtime_speedup.png 完成")
    draw_fig5_4_scale_expanded_ops()
    print("  [8/10] fig5_4_scale_expanded_ops.png 完成")
    draw_fig5_5_scenario_density_memory()
    print("  [9/10] fig5_5_scenario_density_memory.png 完成")
    draw_fig5_6_weighted_pareto()
    print("  [10/10] fig5_6_weighted_pareto.png 完成")
    print(f"全部图表已保存至: {FIG_DIR}")


if __name__ == "__main__":
    main()
