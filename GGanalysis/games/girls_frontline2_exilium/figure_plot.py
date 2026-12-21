"""少女前线2：追放抽卡分位图。"""
from datetime import date
from functools import partial
from pathlib import Path

import matplotlib.cm as cm
import numpy as np

import GGanalysis.games.girls_frontline2_exilium as GF2
from GGanalysis.gacha_plot import QuantileFunction
from GGanalysis.plot_tools import export_figure

def gf2_character(x: int) -> str:
    return str(x-1)+'椎'


def gf2_weapon(x: int) -> str:
    return str(x)+'校'


def draw_figures(save_path: str | Path = "figure", dpi: int = 300) -> None:
    """生成角色和武器分位图，低星从零进度联合计算。"""
    plot = partial(QuantileFunction, text_tail=f"采用 GGanalysis 库绘制 {date.today()}")
    for chart in (
        plot(
            GF2.up_elite(item_num=7, multi_dist=True),
            title='少前2追放UP精英人形抽取概率',
            item_name='UP精英人形',
            text_head='定向采购，零垫抽起算，首个精英有50%为UP',
            max_pull=900,
            line_colors=cm.Oranges(np.linspace(0.3, 0.9, 7+1)),
            mark_func=gf2_character,
            is_finite=True),
        plot(
            GF2.up_common_specific_character.joint(item_num=7, multi_dist=True, max_steps=1200, tail_tol=0),
            title='少前2追放特定UP标准人形抽取概率',
            item_name='特定UP标准人形',
            text_head='零垫抽起算，精英优先，标准保底顺延\n两名UP人形各占标准物品的12.5%',
            mark_func=gf2_character,
            line_colors=cm.Purples(np.linspace(0.5, 0.9, 7+1)),
            is_finite=False),
        plot(
            GF2.up_elite_weapon(item_num=6, multi_dist=True),
            title='少前2追放UP精英武器抽取概率',
            item_name='UP精英武器',
            text_head='军备提升，零垫抽起算，首把精英武器有75%为UP',
            max_pull=600,
            mark_func=gf2_weapon,
            line_colors=cm.Reds(np.linspace(0.5, 0.9, 6+1)),
            is_finite=True),
        plot(
            GF2.up_common_specific_weapon.joint(item_num=6, multi_dist=True, max_steps=500, tail_tol=0),
            title='少前2追放特定UP标准武器抽取概率',
            item_name='特定UP标准武器',
            text_head='零垫抽起算，精英优先，标准保底顺延\n三把UP武器各占标准物品的25%',
            mark_func=gf2_weapon,
            is_finite=False),
    ):
        export_figure(chart.plot(), save_path, chart.title, dpi)


if __name__ == "__main__":
    draw_figures()
