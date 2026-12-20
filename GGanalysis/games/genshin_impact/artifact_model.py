from typing import Callable
import warnings

import numpy as np

from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.games.genshin_impact.artifact_data import (
    ARTIFACT_TYPES, DEFAULT_MAIN_STAT, DEFAULT_STAT_COLOR, DEFAULT_STAT_SCORE,
    P_DROP_STATE, STAT_NAME, W_MAIN_STAT, W_SUB_STAT,
)
from GGanalysis.scored_item.scored_item_tools import (
    get_mix_dist, remove_worst_combination, select_best_combination,
)
from GGanalysis.scored_item.genshin_like_scored_item import (
    _score_tables, _standard_rolls, dict_weight_sum, get_combinations_p,
)
from GGanalysis.scored_item.scored_item import ScoredItem, ScoredItemSet

"""
    原神圣遗物类
    部分代码修改自 https://github.com/ideless/reliq
"""
__all__ = [
    "GenshinArtifact",
    "GenshinDefinedArtifact",
    "GenshinArtifactSet",
    "ARTIFACT_TYPES",
    "STAT_NAME",
    "W_MAIN_STAT",
    "W_SUB_STAT",
    "DEFAULT_MAIN_STAT",
    "DEFAULT_STAT_SCORE",
    "DEFAULT_STAT_COLOR",
]

# 副词条档位
SUB_STATS_RANKS = [7, 8, 9, 10]
# 权重倍数乘数，必须为整数，越大计算越慢精度越高
RANK_MULTI = 1


def set_using_weight(new_weight: dict) -> None:
    """更新本模块直接调用的初始与强化评分函数。"""
    global STATS_WEIGHTS, get_init_state, get_state_level_up
    STATS_WEIGHTS = dict(new_weight)
    get_init_state, get_state_level_up = _score_tables(
        tuple(sorted(STATS_WEIGHTS.items())), tuple(SUB_STATS_RANKS), RANK_MULTI)


set_using_weight({})


class GenshinArtifact(ScoredItem):
    """原神圣遗物类"""
    def __init__(
        self,
        type: str = "flower",  # 道具类型
        type_p = 1/5,  # 每次获得道具是是类型道具概率
        main_stat: str = None,  # 主词条属性
        sub_stats_select_weight: dict = W_SUB_STAT,  # 副词条抽取权重
        stats_score: dict = DEFAULT_STAT_SCORE,  # 词条评分权重
        p_4sub: float = P_DROP_STATE["domains_drop"],  # 根据圣遗物掉落来源确定4件套掉落率
        sub_stats_filter: Callable[..., bool] = None, # 设定副词条过滤器，若函数判断False直接丢掉被过滤的情况
        forced_combinations = None, # 直接设定初始词条组合
    ) -> None:
        self.type = type
        self.main_stat = DEFAULT_MAIN_STAT[type] if main_stat is None else main_stat
        weights = W_MAIN_STAT[type]
        drop_p = type_p * weights[self.main_stat] / dict_weight_sum(weights)
        self.sub_stats_weight = dict(sub_stats_select_weight)
        self.sub_stats_weight.pop(self.main_stat, None)
        self.p_4sub = p_4sub
        self.sub_stats_combinations = (get_combinations_p(self.sub_stats_weight)
                                       if forced_combinations is None else forced_combinations)
        set_using_weight(stats_score)
        item = _standard_rolls(self.sub_stats_combinations, p_4sub, get_init_state,
                               get_state_level_up, sub_stats_filter)
        super().__init__(item.score_dist, item.sub_stats_exp, drop_p, stats_score=stats_score)


def defined_enhancement_dist(time=5, pity=2, p=0.5):
    '''
        计算自定义圣遗物强化满级后命中自定义副词条次数分布
        p表示命中选定属性概率, time表示强化次数, pity表示选定属性至少命中多少次
        强化规则是，强化到剩余强化次数=max(至少命中次数-选中属性命中次数,0) 时，接下来都命中选定属性
    '''
    # M中记录当前强化命中次数分布（任意选定属性）
    M = np.zeros((2, time+1), dtype=float)
    M[0, 0] = 1
    # 递推进行计算
    for i in range(0, time):
        for j in range(0, time):
            if time-i+j <= pity:
                # 当命中次数+剩余次数小于等于指定值，触发保底
                M[(i+1)%2, j+1] += M[i%2, j]
            else:
                M[(i+1)%2, j+1] += p * M[i%2, j]
                M[(i+1)%2, j] += (1-p) * M[i%2, j]
        # 清除滚动数组当前状态
        M[i%2, :] = 0
    return FiniteDist(M[time%2, :])

class GenshinDefinedArtifact(ScoredItem):
    """
        原神「祝圣之霜」自定义圣遗物类
        使用「祝圣之霜」(Sanctifying Elixir)定义道具主词条及两种副词条后，有特别的副词条强化规则。强化时至少强化两次选定的副词条。
        推测具体逻辑为：如果当前剩余强化次数与已命中选定追加属性次数之和未达到保底的命中次数，则接下来的强化必定命中选定词条。
        推测定义得到初始4词条概率为34%，等同周本/合成台/深渊盒子
    """
    def __init__(
        self,
        type: str = "flower",  # 定义道具类型
        main_stat: str = None,  # 定义主词条属性
        select_sub_stats: list[str] = None,  # 定义副词条属性
        sub_stats_select_weight: dict = W_SUB_STAT,  # 副词条抽取权重
        stats_score: dict = DEFAULT_STAT_SCORE,  # 词条评分权重
        p_4sub: float = P_DROP_STATE['converted_by_alchemy_table'],  # 根据圣遗物掉落来源确定4件套掉落率
    ) -> None:
        # 设定主词条
        self.type = type
        if main_stat is not None:
            self.main_stat = main_stat
            # 检查主词条冲突
            if self.main_stat not in W_MAIN_STAT[type].keys():
                warnings.warn(f"The main_stat is set incorrectly, {type} can't have {main_stat} as main_stat.", UserWarning)
        else:
            self.main_stat = DEFAULT_MAIN_STAT[self.type]
        if select_sub_stats is None or len(set(select_sub_stats)) != 2 or len(select_sub_stats) != 2:
            raise ValueError("须选两条不同的副词条")
        if self.main_stat in select_sub_stats:
            raise ValueError("副词条不能与主词条重复")
        self.select_sub_stats = select_sub_stats
        self.sub_stats_weight = dict(sub_stats_select_weight)
        self.sub_stats_weight.pop(self.main_stat, None)
        for stat in select_sub_stats:
            del self.sub_stats_weight[stat]
        self.p_4sub = p_4sub
        self.sub_stats_combinations = get_combinations_p(self.sub_stats_weight, select_num=2)
        set_using_weight(stats_score)

        def upgrades(group: tuple[str, ...]) -> list[ScoredItem]:
            items = [get_init_state(group)]
            step = get_state_level_up(group)
            for _ in range(5):
                items.append(items[-1] * step)
            return items

        # 自选两条与随机两条分开强化，四次和五次强化共用中间结果。
        selected = upgrades(tuple(select_sub_stats))
        cases = [(n, p, defined_enhancement_dist(time=n)) for n, p in ((4, 1 - p_4sub), (5, p_4sub))]
        result = ScoredItem()
        for group, probability in self.sub_stats_combinations.items():
            other = upgrades(group)
            for n, weight, count in cases:
                for hits in range(2, n + 1):
                    result += (selected[hits] * other[n - hits]) * (probability * weight * count[hits])
        super().__init__(result.score_dist, result.sub_stats_exp, 1, stats_score=stats_score)


class GenshinArtifactSet(ScoredItemSet):
    def __init__(
        self,
        main_stat: dict = DEFAULT_MAIN_STAT,
        stats_score: dict = DEFAULT_STAT_SCORE,
        p_4sub: float = P_DROP_STATE["domains_drop"],  # 根据圣遗物掉落来源确定4件套掉落率
        type_p = 1/10,  # 掉落对应套装部位的概率
        sub_stats_filter: Callable[..., bool] = None, # 设定副词条过滤器，若函数判断False直接丢掉被过滤的情况
    ) -> None:
        # 初始化道具
        self.main_stat = main_stat
        self.stats_score = stats_score
        self.p_4sub = p_4sub
        item_set = {}
        for type in ARTIFACT_TYPES:
            item_set[type] = GenshinArtifact(
                type=type,
                type_p=type_p,
                main_stat=main_stat[type],
                stats_score=stats_score,
                p_4sub=self.p_4sub,
                sub_stats_filter=sub_stats_filter,
            )
        super().__init__(item_set)

    def select_best_2piece(self, n=1) -> ScoredItem:
        """选择刷取n次后的最优2件套"""
        item_set = self.repeat(n)
        ans = select_best_combination(item_set, 2)
        return ans

    def select_best_4piece(self, n=1) -> ScoredItem:
        """选择刷取n次后的最优4件套"""
        item_set = self.repeat(n)
        ans = remove_worst_combination(item_set)
        return ans

    def get_4piece_under_condition(self, n, base_n=1500, base_p=1) -> ScoredItem:
        """
        计算在一定基础概率分布下，刷4件套+基础分布散件的分数分布
        n 表示当前刷特定本的件数
        base_n 表示其他散件可用总件数
        base_p 是散件概率调整值
        """
        base_drop_p = {}
        for type in ARTIFACT_TYPES:
            base_drop_p[type] = (
                base_p
                * (1 / 5)
                * W_MAIN_STAT[type][self.main_stat[type]]
                / dict_weight_sum(W_MAIN_STAT[type])
            )
        # 因为是按照字母序返回的列表，所以是对齐的，直接调用函数即可
        return get_mix_dist(
            self.repeat(n), self.repeat(base_n, p=base_drop_p)
        )
