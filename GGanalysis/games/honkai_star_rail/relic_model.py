from typing import Callable

from GGanalysis.games.honkai_star_rail.relic_data import (
    CAVERN_RELICS, DEFAULT_MAIN_STAT, DEFAULT_MAIN_STAT_SCORE, DEFAULT_STAT_COLOR,
    DEFAULT_STAT_SCORE, P_INIT4_DROP, PLANAR_ORNAMENTS, RELIC_TYPES,
    STAT_NAME, W_MAIN_STAT, W_SUB_STAT,
)
from GGanalysis.scored_item.genshin_like_scored_item import (
    _score_tables, _standard_rolls, dict_weight_sum, get_combinations_p,
)
from GGanalysis.scored_item.scored_item import ScoredItem, ScoredItemSet

"""
    崩坏：星穹铁道遗器类
"""
__all__ = [
    "StarRailRelic",
    "StarRailRelicSet",
    "StarRailCavernRelics",
    "StarRailPlanarOrnaments",
    "RELIC_TYPES",
    "CAVERN_RELICS",
    "PLANAR_ORNAMENTS",
    "STAT_NAME",
    "W_MAIN_STAT",
    "W_SUB_STAT",
    "DEFAULT_MAIN_STAT",
    "DEFAULT_STAT_SCORE",
    "DEFAULT_STAT_COLOR",
]

# 副词条档位
SUB_STATS_RANKS = [8, 9, 10]
# 权重倍数乘数，必须为整数，越大计算越慢精度越高
RANK_MULTI = 1


def set_using_weight(new_weight: dict) -> None:
    """更新本模块直接调用的初始与强化评分函数。"""
    global STATS_WEIGHTS, get_init_state, get_state_level_up
    STATS_WEIGHTS = dict(new_weight)
    get_init_state, get_state_level_up = _score_tables(
        tuple(sorted(STATS_WEIGHTS.items())), tuple(SUB_STATS_RANKS), RANK_MULTI)


set_using_weight({})


class StarRailRelic(ScoredItem):
    """崩铁遗器类"""
    def __init__(
        self,
        type: str = "hands",  # 道具类型
        type_p = 1/4,  # 每次获得道具是是类型道具概率
        main_stat: str = None,  # 主词条属性
        sub_stats_select_weight: dict = W_SUB_STAT,  # 副词条抽取权重
        main_stat_score: dict = DEFAULT_MAIN_STAT_SCORE,  # 主词条默认计算属性
        stats_score: dict = DEFAULT_STAT_SCORE,  # 词条评分权重
        p_4sub: float = P_INIT4_DROP,  # 初始4词条掉落率
        sub_stats_filter: Callable[..., bool] = None, # 设定副词条过滤器，若函数判断False直接丢掉被过滤的情况
        forced_combinations = None, # 直接设定初始词条组合
    ) -> None:
        self.type = type
        self.main_stat = DEFAULT_MAIN_STAT[type] if main_stat is None else main_stat
        self.main_stat_score = main_stat_score
        weights = W_MAIN_STAT[type]
        drop_p = type_p * weights[self.main_stat] / dict_weight_sum(weights)
        self.sub_stats_weight = dict(sub_stats_select_weight)
        self.sub_stats_weight.pop(self.main_stat, None)
        self.p_4sub = p_4sub
        self.sub_stats_combinations = (get_combinations_p(self.sub_stats_weight)
                                       if forced_combinations is None else forced_combinations)
        set_using_weight(stats_score)
        item = _standard_rolls(self.sub_stats_combinations, p_4sub, get_init_state,
                               get_state_level_up, sub_stats_filter, main_stat_score[self.main_stat])
        super().__init__(item.score_dist, item.sub_stats_exp, drop_p, stats_score=stats_score)


class StarRailRelicSet(ScoredItemSet):
    def __init__(
        self,
        main_stat: dict = DEFAULT_MAIN_STAT,
        main_stat_score: dict = DEFAULT_MAIN_STAT_SCORE,
        stats_score: dict = DEFAULT_STAT_SCORE,
        set_types: list = CAVERN_RELICS,
        p_4sub: float = P_INIT4_DROP,  # 根据圣遗物掉落来源确定4件套掉落率
        type_p = 1/8,  # 掉落对应套装部位的概率
        sub_stats_filter: Callable[..., bool] = None, # 设定副词条过滤器，若函数判断False直接丢掉被过滤的情况
    ) -> None:
        # 初始化道具
        self.main_stat = main_stat
        self.main_stat_score = main_stat_score
        self.stats_score = stats_score
        self.p_4sub = p_4sub
        self.set_types = set_types
        item_set = {}
        for type in set_types:
            item_set[type] = StarRailRelic(
                type=type,
                type_p=type_p,
                main_stat=main_stat[type],
                main_stat_score=main_stat_score,
                stats_score=stats_score,
                p_4sub=self.p_4sub,
                sub_stats_filter=sub_stats_filter,
            )
        super().__init__(item_set)

class StarRailCavernRelics(StarRailRelicSet):
    """侵蚀隧洞掉落的四件套，使用默认洞穴遗器部位和掉率。"""


class StarRailPlanarOrnaments(StarRailRelicSet):
    # 崩铁遗器两件套
    def __init__(
        self,
        main_stat: dict = DEFAULT_MAIN_STAT,
        main_stat_score: dict = DEFAULT_MAIN_STAT_SCORE,
        stats_score: dict = DEFAULT_STAT_SCORE,
        set_types: list = PLANAR_ORNAMENTS,
        p_4sub: float = P_INIT4_DROP,  # 根据圣遗物掉落来源确定4件套掉落率
        type_p = 1/4,  # 掉落对应套装部位的概率
        sub_stats_filter: Callable[..., bool] = None, # 设定副词条过滤器，若函数判断False直接丢掉被过滤的情况
    ) -> None:
        super().__init__(
            main_stat = main_stat,
            main_stat_score = main_stat_score,
            stats_score = stats_score,
            set_types = set_types,
            p_4sub = p_4sub,
            type_p = type_p,
            sub_stats_filter = sub_stats_filter,
        )
