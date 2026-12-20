"""抽卡分位图、花费分布与累计概率图。单图入口返回 Figure，批量导出见 plot_tools。"""
from collections.abc import Sequence

import matplotlib.cm as cm
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np

from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.plot_tools import (
    _finish_figure, add_quantile_line, add_stroke_dot, add_vertical_quantile_pmf,
    default_item_num_mark, get_default_description, plot_axes, plot_pair, plot_style,
    plot_cdf as _draw_cdf, plot_pmf as _draw_pmf, probability_grid, quantile_marks,
    save_figure, set_square_grid_fig, stroke_white, style_axis,
)

__all__ = [
    'QuantileFunction', 'DrawDistribution', 'plot_quantiles', 'plot_pmf',
    'plot_cdf', 'plot_distribution', 'plot_cost_distribution', 'save_figure',
]

_LEVELS = (.1, .25, .5, .75, .9, .99)


def _complete(dist: FiniteDist) -> bool:
    return not dist.tail_mass and abs(dist.cdf[-1] - 1) <= 1e-12


def _exchange_curve(data: list[FiniteDist], count: int, price: int) -> tuple[np.ndarray, bool]:
    """每满 price 抽兑换一次。第 t 抽只需自然获得 count - t // price 份。"""
    parts = []
    for exchanged in range(count):
        dist = data[count - exchanged]
        start = exchanged * price
        stop = start + price
        if len(dist) <= start and _complete(dist):
            break
        parts.append(dist.cdf[start:stop])
        if len(dist) < stop or (len(dist) == stop and _complete(dist)):
            # 已知自然上限时可提前结束。缺少尾部时保留已知前缀。
            return np.concatenate(parts), _complete(dist)
    return np.concatenate([*parts, [1.]]), True


class QuantileFunction:
    """多目标分位图。dist_data[i] 为获得 i 份的花费分布，从第 0 份开始。

    max_pull 包含最后一抽。is_finite 表示有无硬上限。若只有前几份有硬上限，
    用 finite_count 指定份数。plot_direct_exchange 适用于兑换不改变后续抽取状态的卡池。
    """
    def __init__(
        self, dist_data: Sequence[FiniteDist | np.ndarray],
        title='获取物品对抽数的分位函数', item_name='道具', save_path='figure',
        y_base_gap=50, y2x_base=4/3, y_force_gap=None, is_finite=True,
        direct_exchange=None, plot_direct_exchange=False, max_pull=None, line_colors=None,
        mark_func=default_item_num_mark, mark_offset=-.3, text_head=None, text_tail=None,
        mark_exp=True, mark_max_pull=True, description_func=get_default_description,
        cost_name='抽', *, finite_count: int | None = None, quantile_pos=_LEVELS,
    ) -> None:
        if line_colors is not None and len(dist_data) != len(line_colors):
            raise ValueError("颜色数须与分布数一致")

        self.title = title
        self.item_name = item_name
        self.save_path = save_path
        self.data = [d if isinstance(d, FiniteDist) else FiniteDist(d) for d in dist_data]
        self.data_num = len(self.data)
        self.cdf_data = [d.cdf for d in self.data]
        self.direct_exchange = direct_exchange
        self.plot_direct_exchange = plot_direct_exchange and direct_exchange is not None
        self.is_finite = is_finite if finite_count is None else finite_count > 0
        self.exp = self.data[1].exp if self.data_num > 1 else None
        if finite_count is None:
            finite_count = self.data_num - 1 if is_finite else 0
        self._bounded = [i <= finite_count and _complete(d) for i, d in enumerate(self.data)]
        if self.plot_direct_exchange and self.data_num > 1:
            for i in range(1, self.data_num):
                self.cdf_data[i], self._bounded[i] = _exchange_curve(self.data, i, direct_exchange)
            self.is_finite = True
            self.exp = np.sum(1 - self.cdf_data[1][:-1]) if self._bounded[1] else None
        self.max_pull = len(self.cdf_data[-1]) - 1 if max_pull is None else max_pull
        self.line_colors = cm.Blues(np.linspace(.5, .9, self.data_num)) if line_colors is None else line_colors
        self.y_base_gap = y_base_gap
        self.y2x_base = y2x_base
        self.y_force_gap = y_force_gap
        self.x_grids = 10
        self.mark_func = mark_func
        self.mark_offset = mark_offset
        self.mark_exp = mark_exp
        self.mark_max_pull = mark_max_pull
        self.mark_pos = .5
        self.text_head = text_head
        self.text_tail = text_tail
        self.description_func = description_func
        self.cost_name = cost_name
        self.xlabel = '获取概率'
        self.ylabel = f'投入{cost_name}数'
        self.quantile_pos = quantile_pos

    @plot_style
    def plot(self, ax: Axes | None = None, *, dpi: int = 100) -> Figure:
        """绘制各目标的分位曲线，返回新建的图或 ax 所属的图。"""
        fig, axis, _, _, gap, rows = set_square_grid_fig(
            self.max_pull, self.x_grids, self.y_base_gap, self.y2x_base, self.y_force_gap, ax=ax)
        if ax is None:
            fig.set_dpi(dpi)
        axis.set_title(self.title, weight='bold', size=min(16, 360 / max(1, len(self.title))), pad=9)
        axis.set_xlabel(self.xlabel, size=12)
        axis.set_ylabel(self.ylabel, size=12)
        for i, cdf in enumerate(self.cdf_data[1:], 1):
            add_quantile_line(
                axis, cdf[:self.max_pull + 1], color=self.line_colors[i], item_num=i,
                quantile_pos=self.quantile_pos, add_vertical_line=i == self.data_num - 1,
                is_finite=self._bounded[i] and len(cdf) <= self.max_pull + 1,
                add_end_mark=True, mark_func=self.mark_func, mark_offset=self.mark_offset,
                mark_pos=self.mark_pos, y_gap=gap,
            )
        if self.data_num == 1:
            return fig
        cap = len(self.cdf_data[1]) - 1
        note = self.description_func(
            item_name=self.item_name, cost_name=self.cost_name, text_head=self.text_head,
            mark_exp=self.exp if self.mark_exp else None,
            direct_exchange=self.direct_exchange if self.plot_direct_exchange else None,
            show_max_pull=cap if self.mark_max_pull and self._bounded[1] else None,
            is_finite=self.is_finite if self.mark_max_pull else None, text_tail=self.text_tail)
        axis.text(0, gap*rows, note, size=10, color='#495966', va='top', linespacing=1.4,
                  path_effects=stroke_white)
        return fig

    def show_figure(self, dpi=300, savefig=False) -> Figure:
        """显示分位图，或按标题保存。"""
        return _finish_figure(self.plot(dpi=dpi), savefig, self.save_path, self.title, dpi)


class DrawDistribution:
    """单目标花费分布。max_pull 包含最后一抽，无固定上限时传 is_finite=False。"""
    def __init__(
        self, dist_data: FiniteDist | np.ndarray, max_pull=None,
        title='获取物品所需抽数分布及累计概率', item_name='道具', cost_name='抽',
        save_path='figure', show_description=True, quantile_pos=_LEVELS, description_pos=0,
        show_exp=True, show_peak=True, is_finite=True, text_head=None, text_tail=None,
        description_func=get_default_description,
    ) -> None:
        if not isinstance(dist_data, FiniteDist):
            dist_data = FiniteDist(dist_data)
        self.dist_data = dist_data
        self.max_pull = len(dist_data) - 1 if max_pull is None else max_pull
        self.show_description = show_description
        self.title = title
        self.item_name = item_name
        self.cost_name = cost_name
        self._unit = '次' if cost_name == '十连' else cost_name
        self.text_head = text_head
        self.text_tail = text_tail
        self.description_pos = description_pos
        self.save_path = save_path
        self.description_func = description_func
        self.show_exp = show_exp
        self.show_peak = show_peak

        self.quantile_pos = () if quantile_pos is None else quantile_pos
        self.is_finite = is_finite

        # 绘图时横向两侧留空
        self.x_free_space = 1/40
        margin = max(.5, self.max_pull * self.x_free_space)
        self.x_left_lim = -margin
        self.x_right_lim = self.max_pull + margin
        self.max_pos = dist_data.dist.argmax()
        self.max_mass = dist_data.dist[self.max_pos]

        self.switch_len = 200

    @plot_style
    def plot_pmf(self, ax: Axes | None = None, *, figsize=(9, 5), dpi=100, title=None, color='C0') -> Figure:
        """绘制花费概率，返回 ax 所属的图或新图。"""
        fig, ax = plot_axes(ax, figsize, dpi)
        ax.set_title(title or self.title, weight='bold', size=15)
        self.add_dist(ax, self.quantile_pos, main_color=color)
        return fig

    @plot_style
    def plot_cdf(self, ax: Axes | None = None, *, figsize=(9, 5), dpi=100, title=None, color='C0') -> Figure:
        """绘制累计概率，返回 ax 所属的图或新图。"""
        fig, ax = plot_axes(ax, figsize, dpi)
        self.add_cdf(ax, title=title or self.title, main_color=color)
        return fig

    @plot_style
    def plot_distribution(self, axes: Sequence[Axes] | None = None, *, figsize=(9, 8),
                          dpi=100, color='C0') -> Figure:
        """依次绘制花费概率和累计概率。传入同一张图的两个坐标轴可组合排版。"""
        fig, (top, bottom) = plot_pair(axes, figsize, dpi)
        top.set_title(self.title, weight='bold', size=15)
        self.add_dist(top, self.quantile_pos, show_xlabel=False, main_color=color)
        self.add_cdf(bottom, title='累计概率', main_color=color)
        return fig

    def show_dist(self, figsize=(9, 5), dpi=300, savefig=False, title=None) -> Figure:
        """显示花费分布，或按标题保存。"""
        fig = self.plot_pmf(figsize=figsize, dpi=dpi, title=title)
        return _finish_figure(fig, savefig, self.save_path, title or self.title, dpi)

    def show_cdf(self, figsize=(9, 5), dpi=300, savefig=False, title=None) -> Figure:
        """显示累计概率，或按标题保存。"""
        fig = self.plot_cdf(figsize=figsize, dpi=dpi, title=title)
        return _finish_figure(fig, savefig, self.save_path, title or self.title, dpi)

    def show_two_graph(self, savefig=False, figsize=(9, 8), dpi=300, color='C0') -> Figure:
        """显示双图，或按标题保存。"""
        fig = self.plot_distribution(figsize=figsize, dpi=dpi, color=color)
        return _finish_figure(fig, savefig, self.save_path, self.title, dpi)

    def _setup(self, ax, ylabel, show_xlabel, show_grid, minor_ticks, show_description):
        style_axis(ax)
        ax.set_xlim(self.x_left_lim, self.x_right_lim)
        if show_xlabel:
            label = '十连次数' if self.cost_name == '十连' else f'{self.cost_name}数'
            ax.set_xlabel(label, weight='bold', size=12)
        ax.set_ylabel(ylabel, weight='bold', size=12)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if show_grid:
            probability_grid(ax, minor_ticks, 2)
        complete = self.is_finite and _complete(self.dist_data)
        cap = len(self.dist_data) - 1
        if self.show_description and show_description:
            note = self.description_func(
                item_name=self.item_name, cost_name=self.cost_name, text_head=self.text_head,
                mark_exp=self.dist_data.exp if self.show_exp else None,
                show_max_pull=cap if complete else None, is_finite=self.is_finite, text_tail=self.text_tail)
            ax.text(self.description_pos, .72, note, transform=ax.get_xaxis_transform(),
                    size=10, color='#495966', path_effects=stroke_white, va='top', zorder=11)
        return complete and cap <= self.max_pull

    @plot_style
    def add_dist(self, ax, quantile_pos=None, show_xlabel=True, show_grid=True, show_description=True,
                 fill_alpha=.5, minor_ticks=10, main_color='C0'):
        """在指定坐标轴上添加概率质量函数。"""
        values = self.dist_data.dist[:self.max_pull + 1]
        end = self._setup(ax, '花费概率', show_xlabel, show_grid, minor_ticks, show_description)
        peak = np.max(values) or 1.
        ax.set_ylim(0, peak * (1.46 if quantile_pos is not None and len(quantile_pos) else 1.2))
        _draw_pmf(ax, values, main_color, end, len(values) <= self.switch_len, fill_alpha)
        if quantile_pos is not None:
            add_vertical_quantile_pmf(ax, values, quantile_pos, mark_name=self._unit)
        mean = self.dist_data.exp
        marks = []
        if self.show_exp and 0 <= mean <= len(values) - 1:
            marks.append((mean, f'期望 {mean:.1f} {self._unit}'))
        if self.show_peak and self.max_pos < len(values) and self.max_mass > 0 and (not marks or self.max_pos != mean):
            marks.append((self.max_pos, f'峰值 {self.max_pos} {self._unit}'))
        for x, label in marks:
            y = np.interp(x, np.arange(len(values)), values)
            ax.annotate(label, (x, y), xytext=(0, 4), textcoords='offset points',
                        ha='center', color='#495966', size=10, zorder=11, path_effects=stroke_white)
            add_stroke_dot(ax, x, y, color=main_color, s=10)

    @plot_style
    def add_cdf(self, ax, title='累计概率', main_color='C0', minor_ticks=10, show_title=True,
                show_grid=True, show_xlabel=True, show_description=False):
        """在指定坐标轴上添加累计概率和预算内能达到的分位点。"""
        cdf = self.dist_data.cdf[:self.max_pull + 1]
        end = self._setup(ax, '累计概率', show_xlabel, show_grid, minor_ticks, show_description)
        if show_title:
            ax.set_title(title, weight='bold', size=15, pad=9)
        ax.set_ylim(0, 1.18)
        ax.set_yticks(np.linspace(0, 1, 11))
        _draw_cdf(ax, cdf, main_color, end, len(cdf) <= self.switch_len)
        for pos, level in quantile_marks(cdf, self.quantile_pos):
            ax.vlines(pos, 0, cdf[pos], colors='lightgray', lw=2, linestyles='--')
            add_stroke_dot(ax, pos, cdf[pos], color=main_color, s=10)
            ax.annotate(f'{pos}{self._unit}\n{level:.0%}', (pos, cdf[pos]), xytext=(-3, 3),
                        textcoords='offset points', ha='right', weight='bold', size=10,
                        color='#495966', path_effects=stroke_white, zorder=11)


def plot_quantiles(curves: Sequence[FiniteDist | np.ndarray], ax: Axes | None = None,
                   *, dpi: int = 100, **kwargs) -> Figure:
    """绘制多目标分位图。curves 从零份开始，其余选项传给 QuantileFunction。"""
    return QuantileFunction(curves, **kwargs).plot(ax, dpi=dpi)


def plot_pmf(dist: FiniteDist | np.ndarray, ax: Axes | None = None, *,
             dpi: int = 100, figsize=(9, 5), color='C0', **kwargs) -> Figure:
    """绘制单目标花费概率。其余选项传给 DrawDistribution，返回图对象。"""
    return DrawDistribution(dist, **kwargs).plot_pmf(ax, dpi=dpi, figsize=figsize, color=color)


def plot_cdf(dist: FiniteDist | np.ndarray, ax: Axes | None = None, *,
             dpi: int = 100, figsize=(9, 5), color='C0', **kwargs) -> Figure:
    """绘制单目标累计概率。其余选项传给 DrawDistribution，返回图对象。"""
    return DrawDistribution(dist, **kwargs).plot_cdf(ax, dpi=dpi, figsize=figsize, color=color)


def plot_distribution(dist: FiniteDist | np.ndarray, axes: Sequence[Axes] | None = None, *,
                      dpi: int = 100, figsize=(9, 8), color='C0', **kwargs) -> Figure:
    """绘制花费与累计概率双图。其余选项传给 DrawDistribution，返回图对象。"""
    return DrawDistribution(dist, **kwargs).plot_distribution(axes, dpi=dpi, figsize=figsize, color=color)


@plot_style
def plot_cost_distribution(costs: np.ndarray, probabilities: np.ndarray,
                           axes: Sequence[Axes] | None = None, *, title: str,
                           cost_name: str, description: str = '', pulls=None,
                           digits: int = 2, dpi: int = 100) -> Figure:
    """绘制离散花费档位的命中概率和累计概率，返回双图。

    costs 为递增的累计花费，可从免费档开始。probabilities 为各档首次命中的概率，
    pulls 为对应抽次，默认从第 1 抽起。digits 为单档概率的百分数小数位数。
    """
    costs = np.asarray(costs)
    probabilities = np.asarray(probabilities)
    cumulative = np.cumsum(probabilities)
    if pulls is None:
        pulls = np.arange(1, len(costs) + 1)
    fig, (top, bottom) = plot_pair(axes, (9, 6.5), dpi, gridspec_kw={'height_ratios': [5, 4]})
    padding = max(1, costs[-1] * .055)
    width = min(np.diff(costs)) * .65 if len(costs) > 1 else padding
    left, right = -padding, costs[-1] + padding
    for ax in (top, bottom):
        ax.set_xlim(left, right)
        ax.set_xticks(costs, [str(x) for x in costs], rotation=35, ha='right')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(color='#dce4ed', lw=.7)
        ax.set_axisbelow(True)
    top.set_title(title, weight='bold', size=15, pad=10)
    top.set_ylabel('本档概率')
    top.set_ylim(0, probabilities.max() * 1.3)
    top.bar(costs, probabilities, width=width, color='#23679a')
    top.text(.03, .92, description, transform=top.transAxes, va='top', size=10,
             linespacing=1.45, color='#354a60', path_effects=stroke_white)
    bottom.set(xlabel=f'累计花费（{cost_name}）', ylabel='累计概率', ylim=(0, 1.12))
    bottom.step(np.r_[left, costs, right], np.r_[0, cumulative, cumulative[-1]],
                where='post', color='#23679a', lw=1.8)
    bottom.scatter(costs, cumulative, s=25, color='#23679a', edgecolors='white', zorder=3)
    for i, (pull, x, p, cdf) in enumerate(zip(pulls, costs, probabilities, cumulative)):
        # 相邻档位靠得很近时，将文字上下错开。
        stagger = i % 2 and x - costs[i-1] < .105 * (right - left)
        top.annotate(f'第{pull}抽\n{p:.{digits}%}', (x, p),
                     xytext=(0, 33 if stagger else 6), textcoords='offset points',
                     ha='center', size=9, color='#354a60', path_effects=stroke_white)
        high = cdf > .8
        dy = 42 if stagger else 12
        bottom.annotate(f'{x}{cost_name}\n{cdf:.2%}', (x, cdf),
                        xytext=(-8 if high else 0, -dy if high else dy), textcoords='offset points',
                        ha='right' if high else 'center', va='top' if high else 'bottom', size=9, color='#354a60',
                        path_effects=stroke_white, arrowprops={'arrowstyle': '-', 'color': 'gray', 'lw': .6})
    return fig
