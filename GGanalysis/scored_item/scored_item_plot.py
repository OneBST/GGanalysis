import numpy as np
from itertools import cycle
from matplotlib import rcParams
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.patheffects as pe

from GGanalysis.scored_item.scored_item import ScoredItem
from GGanalysis.plot_tools import (
    _finish_figure, add_stroke_dot, add_vertical_quantile_pmf, plot_pmf, stroke_white,
    plot_axes, plot_pair, plot_style, probability_grid, style_axis,
)
import matplotlib.ticker as mtick

'''
    为词条评分类道具开发的画图工具
'''

__all__ = [
    'ScoredItemDistribution',
]

# 默认显示文字函数
def get_default_score_description(
        item_name='道具',
        score_name='词条数',
        score_per_tick=None,
        text_head=None,
        mark_exp=None,
        text_tail=None
    ):
    description_text = ''
    # 开头附加文字
    if text_head is not None:
        description_text += text_head
    # 对词条数定义说明
    if score_per_tick is not None:
        if description_text != '':
            description_text += '\n'
        description_text += f'以{score_per_tick:.1f}次最小档位变化为1{score_name}'
    # 对道具得分最高值期望值的描述
    if mark_exp is not None:
        if description_text != '':
            description_text += '\n'
        description_text += '获取'+item_name+score_name+'最高值的期望为'+format(mark_exp, '.2f')
    # 末尾附加文字
    if text_tail is not None:
        if description_text != '':
            description_text += '\n'
        description_text += text_tail
    description_text =  description_text.rstrip()
    return description_text

class ScoredItemDistribution():
    def __init__(
            self,
            item: ScoredItem,
            title='道具词条数分布',
            item_name='道具',
            score_name='词条',
            save_path='figure',
            stats_name: dict={},  # 词条名称
            stats_colors: dict={},  # 词条显示颜色
            score_per_tick=10,  # 以多少内部计算分值为一显示单位
            component_use_weight=True,  # 绘制比例时按照权重绘制比例还是按照数值绘制比例
            quantile_pos=[0.01, 0.1, 0.5, 0.9, 0.99],
            show_exp=True,
            show_peak=True,
            text_head=None,
            text_tail=None,
            description_pos=0,  # 起始位置为多少评分值
            description_func=get_default_score_description,
            x_minor_ticks=10,  # 小刻度密度
        ) -> None:
        # 初始化参数
        self.title = title
        self.item = item
        self.max_score = len(self.item.score_dist)
        self.item_name = item_name
        self.score_name = score_name
        self.save_path = save_path
        self.stats_name = stats_name
        self.stats_score = item.stats_score
        self.stats_colors = stats_colors
        self.component_use_weight = component_use_weight
        self.score_per_tick = score_per_tick
        self.quantile_pos = quantile_pos
        self.text_head = text_head
        self.text_tail = text_tail
        self.description_pos = description_pos * score_per_tick
        self.description_func = description_func
        self.show_exp = show_exp
        self.show_peak = show_peak
        self.x_minor_ticks = x_minor_ticks

        # 分布最值
        self.max_pos = self.item.score_dist[:].argmax()
        self.max_mass = self.item.score_dist[self.max_pos]

        # 切换分布画图方式阈值，低于为阶梯状分布，高于为近似连续分布
        self.switch_len = 200

        # 分数会拆分到相邻档位，按实际分配的词条贡献重新计算占比。
        parts = {key: values * (self.stats_score[key] if component_use_weight else 1)
                 for key, values in item.sub_stats_exp.items() if self.stats_score.get(key, 0) > 0}
        total = sum(parts.values(), np.zeros(len(item.score_dist)))
        self.fig_stat_ratio = {
            key: np.divide(values, total, out=np.zeros_like(total), where=total != 0)
            for key, values in parts.items()
        }
        self.plot_path_effect = stroke_white

    @plot_style
    def plot_pmf(self, ax: Axes | None = None, *, figsize=(12, 5), dpi=100, title=None) -> Figure:
        """绘制评分分布，返回新图或 ax 所属的图。"""
        fig, ax = plot_axes(ax, figsize, dpi)
        ax.set_title(title or self.title, weight='bold', size=15)
        self.add_score_dist(ax, quantile_pos=self.quantile_pos)
        return fig

    @plot_style
    def plot_components(self, axes: tuple[Axes, Axes] | None = None, *, figsize=(12, 8), dpi=100) -> Figure:
        """在上下两个坐标轴绘制评分分布和副词条占比，返回图对象。"""
        fig, (top, bottom) = plot_pair(axes, figsize, dpi, gridspec_kw={'height_ratios': [2, 1]})
        top.set_title(self.title, weight='bold', size=15)
        self.add_score_dist(top, quantile_pos=self.quantile_pos, show_xlabel=False)
        self.add_stats_component(bottom)
        return fig

    def show_dist(self, figsize=(12, 5), dpi=300, savefig=False, title=None) -> Figure:
        """显示评分分布，或按标题保存。"""
        fig = self.plot_pmf(figsize=figsize, dpi=dpi, title=title)
        return _finish_figure(fig, savefig, self.save_path, title or self.title, dpi)

    def show_dist_component(self, savefig=False, figsize=(12, 8), dpi=300) -> Figure:
        """显示评分分布和词条占比，或按标题保存。"""
        fig = self.plot_components(figsize=figsize, dpi=dpi)
        return _finish_figure(fig, savefig, self.save_path, self.title, dpi)

    def set_xticks(self, ax):
        '''设置x刻度及xlim'''
        self.xlim_L = min(-self.score_per_tick * 0.25, -self.max_score * 0.02)
        self.xlim_R = max(self.score_per_tick * (len(self.item)/self.score_per_tick+0.25), self.max_score * 1.02)
        ax.set_xlim(self.xlim_L, self.xlim_R)
        ax.set_xticks([self.score_per_tick*i for i in range(0, int(len(self.item)/self.score_per_tick)+1)], \
                      [i for i in range(0, int(len(self.item)/self.score_per_tick)+1)])

    @plot_style
    def add_score_dist(
                self,
                ax,
                quantile_pos=None,
                show_xlabel=True,
                show_grid=True,
                show_description=True,
                fill_alpha=0.5,
                main_color='C0',
            ):
        '''给图增加道具分数分布列的绘制，当分布较为稀疏时采用柱状图绘制，较为密集时近似为连续函数绘制（或者叫 pmf 概率质量函数）'''
        dist = self.item.score_dist

        # 设置x/y范围并设置x轴分数
        style_axis(ax)
        self.set_xticks(ax)
        ax.set_ylim(0, (self.max_mass or 1.)*1.32)
        # 设置标签
        if show_xlabel:
            ax.set_xlabel(f'{self.score_name}', weight='bold', size=12, color='black')
        ax.set_ylabel('分数分布', weight='bold', size=12, color='black')
        # 设置百分位y轴
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

        # 开启主次网格和显示
        if show_grid:
            probability_grid(ax, self.x_minor_ticks)

        # 根据疏密程度切换绘图方式
        plot_pmf(ax, dist.dist, main_color, is_step=len(dist) <= self.switch_len, fill_alpha=fill_alpha)
        if quantile_pos is not None:
            add_vertical_quantile_pmf(ax, dist[:], mark_name=self.score_name, pos_func=lambda x:x/self.score_per_tick, quantile_pos=quantile_pos, pos_rate=1.05, show_mark_name=False)

        if self.show_exp and 0 <= dist.exp <= len(dist) - 1:
            exp_y = np.interp(dist.exp, np.arange(len(dist)), dist.dist)
            # 绘制期望
            ax.text(
                dist.exp+len(dist)/200, exp_y+self.max_mass*0.01, f'期望{dist.exp/self.score_per_tick:.2f}'+self.score_name,
                color='gray',
                weight='bold',
                size=10,
                horizontalalignment='center',
                verticalalignment='bottom',
                zorder=11,
                path_effects=self.plot_path_effect
            )
            # 曲线上期望处打点
            add_stroke_dot(ax, dist.exp, exp_y, color=main_color, s=10, path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])
        if self.show_peak:
            # 绘制峰值
            ax.text(
                self.max_pos, self.max_mass*1.01, f'峰值{self.max_pos/self.score_per_tick:.2f}'+self.score_name,
                color='gray',
                weight='bold',
                size=10,
                horizontalalignment='center',
                verticalalignment='bottom',
                zorder=11,
                path_effects=self.plot_path_effect
            )
            # 峰值处打点
            add_stroke_dot(ax, self.max_pos, self.max_mass, color=main_color, s=10, path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])
        # 设置说明文字
        description_text = self.description_func(
            item_name=self.item_name,
            score_per_tick=self.score_per_tick,
            score_name=self.score_name,
            text_head=self.text_head,
            mark_exp=dist.exp/self.score_per_tick if self.show_exp and np.isfinite(dist.exp) else None,
            text_tail=self.text_tail
            )
        if show_description:
            ax.text(
                self.description_pos, self.max_mass*0.99,
                description_text,
                weight='bold',
                size=12,
                color='#B0B0B0',
                path_effects=self.plot_path_effect,
                horizontalalignment='left',
                verticalalignment='top',
                zorder=11)

    @plot_style
    def add_stats_component(
            self,
            ax,
            alpha=0.7,
            show_grid=True,
            show_xlabel=True,
        ):
        # 设置x/y范围并设置x轴分数
        style_axis(ax)
        self.set_xticks(ax)
        ax.set_ylim(0, 1)
        # 设置百分位y轴
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        if self.component_use_weight:
            ax.set_ylabel(f'{self.score_name}构成占比', weight='bold', size=12, color='black')
        else:
            ax.set_ylabel('未加权构成占比', weight='bold', size=12, color='black')
        # 开启主次网格和显示
        if show_grid:
            probability_grid(ax, self.x_minor_ticks)
        # 是否绘制x轴标签
        if show_xlabel:
            ax.set_xlabel(f'{self.score_name}', weight='bold', size=12, color='black')
        # 获得 matplotlib 默认颜色循环，并使其循环
        if not self.fig_stat_ratio:
            return
        color_cycler = cycle(rcParams['axes.prop_cycle'].by_key()['color'])
        sorted_keys = sorted(self.fig_stat_ratio.keys())
        ax.stackplot(
            range(len(self.item.score_dist)), [self.fig_stat_ratio[key] for key in sorted_keys],
            labels=[self.stats_name.get(key, str(key))+' 权重:'+str(self.stats_score[key]) for key in sorted_keys],
            alpha=alpha,
            where=self.item.score_dist.dist>0,
            colors=[self.stats_colors.get(key, next(color_cycler)) for key in sorted_keys],
            zorder=10
        )
        # 设置图例
        ax.legend(
            bbox_to_anchor=(0., -0.182*2, 1., .102),
            loc='lower left',
            fancybox=False,
            frameon=False,
            # shadow=True,
            ncols=len(self.fig_stat_ratio.keys()),
            mode="expand",
            borderaxespad=0.,
            prop={'weight': 'normal', 'size': 10}
        )
