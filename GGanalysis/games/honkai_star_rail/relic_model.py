from typing import Callable

from GGanalysis.games.honkai_star_rail.relic_data import (
    CAVERN_RELICS, DEFAULT_MAIN_STAT, DEFAULT_MAIN_STAT_SCORE, DEFAULT_STAT_COLOR,
    DEFAULT_STAT_SCORE, P_INIT4_DROP, PLANAR_ORNAMENTS, RELIC_TYPES,
    STAT_NAME, W_MAIN_STAT, W_SUB_STAT,
)
from GGanalysis.scored_item.genshin_like_scored_item import (
    _StandardEquipment, get_combinations_p,
)
from GGanalysis.scored_item.scored_item import ScoredItemSet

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


class StarRailRelic(_StandardEquipment):
    """崩铁遗器类"""
    def __init__(
        self,
        type: str = "hands",  # 道具类型
        type_p = 1/4,  # 获得该部位的概率
        main_stat: str = None,  # 主词条属性
        sub_stats_select_weight: dict = W_SUB_STAT,  # 副词条抽取权重
        main_stat_score: dict = DEFAULT_MAIN_STAT_SCORE,  # 主词条默认计算属性
        stats_score: dict = DEFAULT_STAT_SCORE,  # 词条评分权重
        p_4sub: float = P_INIT4_DROP,  # 初始4词条掉落率
        sub_stats_filter: Callable[..., bool] = None, # 设定副词条过滤器，若函数判断False直接丢掉被过滤的情况
        forced_combinations = None, # 直接设定初始词条组合
    ) -> None:
        self.type = type
        main_stat = DEFAULT_MAIN_STAT[type] if main_stat is None else main_stat
        self.main_stat_score = main_stat_score
        super().__init__(
            main_stat, type_p, main_weights=W_MAIN_STAT[type], sub_weights=sub_stats_select_weight,
            stats_score=stats_score, ranks=SUB_STATS_RANKS, multiplier=RANK_MULTI, p_4sub=p_4sub,
            sub_stats_filter=sub_stats_filter, forced_combinations=forced_combinations,
            init_score=main_stat_score[main_stat],
        )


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
