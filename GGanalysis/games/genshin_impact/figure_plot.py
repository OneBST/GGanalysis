"""原神抽卡分位图。"""
from datetime import date
from functools import partial
from pathlib import Path

import matplotlib.cm as cm
import numpy as np

import GGanalysis.games.genshin_impact as GI
from GGanalysis.gacha_plot import QuantileFunction
from GGanalysis.plot_tools import export_figure

def gi_character(x: int) -> str:
    return str(x-1)+'命'


def gi_weapon(x: int) -> str:
    return str(x)+'精'


def draw_figures(save_path: str | Path = "figure", dpi: int = 300) -> None:
    """生成角色和武器分位图，低星从零进度联合计算。"""
    plot = partial(QuantileFunction, text_tail=f"@一棵平衡树 {date.today()}")
    for chart in (
        plot(
            GI.up_5star_character(item_num=7, multi_dist=True),
            title='原神UP五星角色抽取概率',
            item_name='UP五星角色',
            text_head='角色活动祈愿，计入捕获明光',
            max_pull=1300,
            mark_func=gi_character,
            is_finite=True),
        plot(
            GI.up_4star_specific_character.joint(item_num=7, multi_dist=True),
            title='原神特定UP四星角色抽取概率',
            item_name='特定UP四星',
            text_head='零垫抽起算，五星优先，四星保底顺延\n四星小保底50%为UP，三名角色等概率',
            max_pull=600,
            mark_func=gi_character,
            line_colors=cm.Purples(np.linspace(0.5, 0.9, 7+1)),
            is_finite=False),
        plot(
            GI.up_5star_ep_weapon(item_num=5, multi_dist=True),
            title='原神5.0后定轨UP五星武器抽取概率',
            item_name='定轨五星武器',
            text_head='定轨上限 1 点命定值',
            max_pull=800,
            mark_func=gi_weapon,
            line_colors=cm.Reds(np.linspace(0.5, 0.9, 5+1)),
            is_finite=True),
        plot(
            GI.classic_up_5star_ep_weapon(item_num=5, multi_dist=True),
            title='旧版本-原神5.0前定轨UP五星武器抽取概率',
            item_name='定轨五星武器',
            text_head='旧版定轨上限 2 点命定值',
            max_pull=1200,
            mark_func=gi_weapon,
            line_colors=cm.Reds(np.linspace(0.5, 0.9, 5+1)),
            is_finite=True),
        plot(
            GI.classic_up_5star_specific_weapon(item_num=5, multi_dist=True),
            title='原神不定轨特定UP五星武器抽取概率',
            item_name='特定五星武器',
            text_head='不定轨，指定一把五星 UP 武器',
            max_pull=1600,
            y2x_base=1.6,
            mark_func=gi_weapon,
            line_colors=(cm.Greys(np.linspace(0.5, 0.9, 5+1))+cm.Reds(np.linspace(0.5, 0.9, 5+1)))/2,
            is_finite=False),
        plot(
            GI.up_4star_specific_weapon.joint(item_num=5, multi_dist=True),
            title='原神特定UP四星武器抽取概率',
            item_name='特定UP四星',
            text_head='零垫抽起算，五星优先，四星保底顺延\n四星小保底75%为UP，五把武器等概率',
            max_pull=600,
            mark_func=gi_weapon,
            line_colors=cm.Oranges(np.linspace(0.5, 0.9, 5+1)),
            is_finite=False),
    ):
        export_figure(chart.plot(), save_path, chart.title, dpi)


if __name__ == "__main__":
    draw_figures()
