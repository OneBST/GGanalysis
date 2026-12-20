"""重返未来：1999 角色抽取与集齐分布。"""
from datetime import date
from functools import partial
from pathlib import Path

import matplotlib.cm as cm
import numpy as np

from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.gacha_plot import QuantileFunction, DrawDistribution
from GGanalysis.plot_tools import export_figure
import GGanalysis.games.reverse_1999 as RV


def RV_character(x: int) -> str:
    return f"{x - 1}塑"


def RV_collection(x: int) -> str:
    return f"{x}个角色"


def collection_description(item_name="角色", cost_name="抽", text_head=None, mark_exp=None,
                           direct_exchange=None, show_max_pull=None, is_finite=None,
                           text_tail=None) -> str:
    parts = [text_head]
    if mark_exp is not None:
        parts.append(f"集齐两个自选{item_name}平均要 {mark_exp:.2f} {cost_name}")
    return "\n".join(piece for piece in (*parts, text_tail) if piece)


def draw_figures(save_path: str | Path = "figure", dpi: int = 300) -> None:
    """从零进度绘制单 UP、自选、限定池及常驻图鉴的分布和分位图。"""
    tail = f"@一棵平衡树 {date.today()}"
    up = RV.up_6star(6, multi_dist=True)
    collection = [FiniteDist.delta(0)] + [
        RV.standard_character_collection(target_types=i) for i in range(1, 12)
    ]
    plot = partial(QuantileFunction, text_tail=tail,
                   mark_func=RV_character, y_base_gap=25)
    for chart in (
        plot(up, title="重返未来1999 UP六星角色抽取概率", item_name="UP六星角色",
             text_head="小保底起算，出六星有 50% 是 UP", max_pull=750,
             line_colors=cm.YlOrBr(np.linspace(0.4, 0.9, 7))),
        plot(RV.specific_up_5star.joint(6, True), title="重返未来1999 特定UP五星角色抽取概率",
             item_name="UP五星角色", text_head="零垫抽，指定 UP 占五星的 25%",
             max_pull=750, line_colors=cm.GnBu(np.linspace(0.4, 0.9, 7)), is_finite=False),
        plot(collection, title="重返未来1999集齐常驻6星角色概率", item_name="常驻6星角色",
             text_head="按 11 名常驻六星等概率计算", max_pull=3800, mark_func=RV_collection,
             line_colors=cm.PuRd(np.linspace(0.2, 0.9, 12)), mark_offset=-0.4,
             y2x_base=3, mark_exp=False, finite_count=1, mark_max_pull=False,
             quantile_pos=[.1, .5, .9, .99]),
        plot(up, title="重返未来1999新春限定六星角色概率（200井）", item_name="UP六星角色",
             text_head="满塑最多 560 抽", max_pull=560,
             line_colors=cm.YlOrBr(np.linspace(0.1, 0.95, 7)), direct_exchange=200,
             y2x_base=3, plot_direct_exchange=True, is_finite=False),
        plot(RV.dual_up_specific_6star(6, True), title="重返未来1999自选双常驻六星池获取特定六星角色",
             item_name="特定六星角色", text_head="两个自选角色平分 70% 的六星出率",
             max_pull=1400, line_colors=cm.YlOrBr(np.linspace(0.4, 0.9, 7)), is_finite=False),
    ):
        export_figure(chart.plot(), save_path, chart.title, dpi)

    dist = partial(DrawDistribution, text_tail=tail, item_name="角色")
    for chart in (
        dist(RV.both_up_5star(), title="重返未来1999集齐两个UP五星角色",
             text_head="按五星综合出率计算", max_pull=300, description_pos=200, is_finite=False),
        dist(RV.common_6star(), title="重返未来1999获取六星角色"),
        dist(RV.specific_standard_6star(), title="重返未来1999常驻获取特定六星角色",
             max_pull=2300, description_pos=1550, quantile_pos=[0.25, 0.5, 0.75, 0.9, 0.99],
             is_finite=False),
        dist(up[1], title="重返未来1999获取UP六星角色"),
    ):
        export_figure(chart.plot_pmf(), save_path, chart.title, dpi)
    chart = dist(
        RV.dual_up_both_6star(), title="重返未来1999自选双常驻六星池集齐自选六星角色",
        is_finite=False, max_pull=550, show_peak=False, description_func=collection_description,
    )
    export_figure(chart.plot_distribution(), save_path, chart.title, dpi)


if __name__ == "__main__":
    draw_figures()
