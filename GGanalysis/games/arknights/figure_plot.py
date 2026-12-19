"""从项目根目录运行 python -m GGanalysis.games.arknights.figure_plot。"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

import GGanalysis.games.arknights as AK
from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.plot_tools import add_quantile_line, set_square_grid_fig


def _save(fig: plt.Figure, folder: Path, name: str, dpi: int) -> None:
    fig.savefig(folder / f'{name}.png', dpi=dpi, bbox_inches='tight', pad_inches=.25)
    plt.close(fig)


def _quantiles(dists: list[FiniteDist], title: str, note: str, limit: int, cmap: str,
               folder: Path, dpi: int, finite_count: int = 0) -> None:
    """单 UP 与双 UP 只有首份有硬上界，分开标记曲线终点。"""
    fig, ax, _, _, gap, rows = set_square_grid_fig(max_pull=limit, y2x_base=1.7)
    ax.set_title(title, weight='bold', size=17, pad=14)
    ax.set(xlabel='获取概率', ylabel='投入抽数')
    colors = plt.get_cmap(cmap)(np.linspace(.53, .95, len(dists)-1))
    for k, (d, color) in enumerate(zip(dists[1:], colors), 1):
        add_quantile_line(
            ax, d.cdf[:limit+1], item_num=k, color=color, linewidth=2.3,
            quantile_pos=[.1, .25, .5, .75, .9, .99], is_finite=k <= finite_count,
            add_end_mark=k > finite_count or len(d)-1 <= limit,
            mark_offset=-.36, mark_func=lambda n: f'{n}份',
        )
    ax.text(0, gap*rows, f'{note}\n首份平均 {dists[1].exp:.2f} 抽\n@一棵平衡树', va='top',
            size=11, color='#495966', linespacing=1.5)
    _save(fig, folder, title, dpi)


def _dual_collection(folder: Path, dpi: int) -> None:
    """同一抽数预算内比较不同的双人份数目标。"""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set(xlim=(0, 600), ylim=(0, 1.02), xlabel='本期累计抽数', ylabel='达成概率')
    ax.set_xticks(np.arange(0, 601, 75))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y', color='#dde3e8', linewidth=.7)
    ax.spines[['top', 'right']].set_visible(False)
    for x in (150, 300):
        ax.axvline(x, color='#677888', linestyle='--', linewidth=1, zorder=0)
    draws = np.arange(601)
    for a, b, color in [(1, 1, '#006f6a'), (2, 1, '#c26513'), (2, 2, '#616b8c')]:
        cdf = AK.new_dual_up_both_6star(a, b, max_pulls=600).cdf
        ax.step(draws, cdf, where='post', lw=2.4, color=color,
                label=f'A {a} 份、B {b} 份   {cdf[300]:.2%}')
        ax.scatter(300, cdf[300], s=32, color=color, zorder=5)
    ax.legend(title='300 抽时的达成概率', loc='lower right', frameon=False)
    ax.set_title('明日方舟常驻双 UP 同时获取两人', loc='left', weight='bold', size=17, pad=31)
    ax.text(0, 1.03, '零进度起算。满 150、300 抽后分别在下一个六星兑现选调，结果互不重复。',
            transform=ax.transAxes, color='#495966', size=11)
    _save(fig, folder, '明日方舟常驻双 UP 同时获取两人', dpi)


def _limited(folder: Path, dpi: int) -> None:
    """赠送与兑换的跳变直接画阶梯 CDF，曲线中已含全部奖励。"""
    data = AK.limited_up_6star_with_rewards(6, multi_dist=True)
    draw = np.arange(601)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    fig.subplots_adjust(left=.07, right=.975, top=.78, bottom=.14, wspace=.10)
    fig.suptitle('明日方舟  /  常规限定池', weight='bold', fontsize=19, x=.07, ha='left', y=.98)
    fig.text(.07, .875, '从零开始，指定当期限定。满 300 抽赠送一次，每 300 张契约兑换同一目标。',
             color='#495966', fontsize=12)
    fig.text(.975, .875, '@一棵平衡树', ha='right', color='#495966', fontsize=10)
    for ax in (left, right):
        ax.set(xlim=(0, 605), ylim=(0, 1.02), xticks=np.arange(0, 601, 100), xlabel='累计抽数')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', color='#dde3e8', linewidth=.7)
        ax.spines[['top', 'right']].set_visible(False)
        ax.axvline(300, color='#677888', linestyle='--', linewidth=1, zorder=0)
    left.set_ylabel('达成概率')
    left.set_title('至少获得指定份数', loc='left', weight='bold', pad=10)
    right.set_title('获得六份满潜，三种规则对比', loc='left', weight='bold', pad=10)
    for k, (d, color) in enumerate(zip(data[1:], plt.cm.viridis(np.linspace(.08, .84, 6))), 1):
        left.step(draw, d.cdf[np.minimum(draw, len(d)-1)], where='post', lw=2, color=color, label=f'{k} 份')
    left.legend(loc='lower right', ncol=3, frameon=False, fontsize=10)
    for d, text, color in [
        (data[6], '赠送和兑换', '#006f6a'),
        (AK.limited_up_6star_with_rewards(6, gift=False), '仅兑换', '#c26513'),
        (AK.limited_up_6star(6), '仅自然抽取', '#616b8c'),
    ]:
        right.step(draw, d.cdf[draw], where='post', lw=2.4, color=color,
                   label=f'{text}    {d.cdf[300]:.2%}')
        right.scatter([300], [d.cdf[300]], s=32, color=color, zorder=5)
    right.legend(title='300 抽时的满潜概率', loc='upper left', frameon=False, fontsize=11)
    _save(fig, folder, '明日方舟当期限定赠送和兑换', dpi)


def draw_figures(save_path: str | Path = 'figure', dpi: int = 300) -> None:
    """在 save_path 下保存六星寻访分位图和固定预算对比图。"""
    folder = Path(save_path)
    folder.mkdir(parents=True, exist_ok=True)
    _quantiles(AK.common_6star(10, True), '明日方舟六星干员抽取概率',
               '任意六星，最多 99 抽一份', 600, 'Blues', folder, dpi, finite_count=10)
    _quantiles(AK.single_up_6star(6, True), '明日方舟限时标准单 UP',
               '连续 150 抽未中后，下个六星为目标\n每期一次，首份最多 249 抽',
               1000, 'GnBu', folder, dpi, finite_count=1)
    _quantiles(AK.new_dual_up_specific_6star(6, True), '明日方舟常驻双 UP 指定干员',
               '标准和中坚选调，累计 150 和 300 抽\n两档各一次，首份最多 399 抽',
               2200, 'PuRd', folder, dpi, finite_count=1)
    _quantiles(AK.limited_up_6star(6, True), '明日方舟当期限定自然抽取',
               '当期限定占六星的 35%\n不计赠送和契约兑换',
               1400, 'YlOrBr', folder, dpi)
    _dual_collection(folder, dpi)
    _limited(folder, dpi)


if __name__ == '__main__':
    draw_figures()
