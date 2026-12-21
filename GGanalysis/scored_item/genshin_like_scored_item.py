"""原神圣遗物、星穹铁道遗器共用的加权选词条、初始评分和强化分布。"""

from functools import lru_cache
import itertools
from typing import Callable

import numpy as np

from GGanalysis.scored_item.scored_item import ScoredItem


def dict_weight_sum(weights: dict) -> float:
    """词条总抽取权重。"""
    return sum(weights.values())


def get_combinations_p(stats_p: dict[str, float], select_num: int = 4) -> dict[tuple[str, ...], float]:
    """按权重无放回抽取，返回无序词条组合的概率。各步只保留已选集合。"""
    if select_num > len(stats_p):
        return {}
    total = dict_weight_sum(stats_p)
    keys = sorted(stats_p)
    probs = {(): 1.}
    for size in range(1, select_num + 1):
        # 按最后抽到哪条来合并。上一层同一个集合只计算一次剩余权重。
        previous = {s: p / (total - sum(stats_p[k] for k in s)) for s, p in probs.items() if p}
        probs = {
            group: sum(stats_p[k] * previous.get(group[:i] + group[i + 1:], 0.)
                       for i, k in enumerate(group))
            for group in itertools.combinations(keys, size)
        }
    return probs


@lru_cache(maxsize=4)
def _score_tables(weights: tuple[tuple[str, float], ...], ranks: tuple[int, ...],
                  multiplier: int) -> tuple[Callable, Callable]:
    """按评分权重和强化档位缓存计算函数，外部字典的后续改动不会影响历史结果。"""
    snapshot = dict(weights)
    return (create_get_init_state(snapshot, ranks, multiplier),
            create_get_state_level_up(snapshot, ranks, multiplier))


class _StandardEquipment(ScoredItem):
    """普通圣遗物与遗器。游戏提供主副词条权重、强化档位和初始四词条概率。"""

    def __init__(
        self, main_stat: str, type_p: float, *, main_weights: dict, sub_weights: dict,
        stats_score: dict, ranks: list[int], multiplier: int, p_4sub: float,
        sub_stats_filter: Callable | None, forced_combinations: dict | None,
        init_score: float = 0.,
    ) -> None:
        self.main_stat = main_stat
        self.p_4sub = p_4sub
        drop_p = type_p * main_weights[main_stat] / dict_weight_sum(main_weights)
        self.sub_stats_weight = dict(sub_weights)
        self.sub_stats_weight.pop(main_stat, None)
        if forced_combinations is None:
            forced_combinations = get_combinations_p(self.sub_stats_weight)
        self.sub_stats_combinations = forced_combinations

        initial, upgrade = _score_tables(tuple(sorted(stats_score.items())), tuple(ranks), multiplier)
        result = ScoredItem()
        for group, probability in self.sub_stats_combinations.items():
            if sub_stats_filter is not None and not sub_stats_filter(group):
                continue
            # 三词条胚子补一条后强化四次，四词条胚子强化五次。
            step = upgrade(group)
            four = initial(group, init_score=init_score)
            for _ in range(4):
                four = four * step
            result += ((1 - p_4sub) * four + p_4sub * (four * step)) * probability
        super().__init__(result.score_dist, result.sub_stats_exp, drop_p, stats_score=stats_score)


@lru_cache(maxsize=16)
def _rolls(ranks: tuple[int, ...], count: int, initial: bool) -> np.ndarray:
    """每行是一个等概率结果，每列是对应词条的档位。强化时只有一列非零。"""
    if initial:
        return np.array(list(itertools.product(ranks, repeat=count)), dtype=float)
    return (np.eye(count)[:, None, :] * np.asarray(ranks)[None, :, None]).reshape(-1, count)


def _score_rolls(group: tuple[str, ...], rolls: np.ndarray, weights: dict[str, float],
                 default_weight: float, multiplier: int, init_score: float = 0.) -> ScoredItem:
    """非整数分数按距离分到相邻两档，概率和各词条的加权贡献共用同一组下标。"""
    score = np.full(len(rolls), init_score * multiplier, dtype=float)
    for stat, rank in zip(group, rolls.T):
        score += rank * weights.get(stat, default_weight) * multiplier
    left = score.astype(np.int64)
    index = np.column_stack((left, left + 1)).ravel()
    share = np.column_stack((left + 1 - score, score - left)).ravel()
    mass = np.bincount(index, weights=share)
    means = {}
    for stat, rank in zip(group, rolls.T):
        total = np.bincount(index, weights=share * np.repeat(rank, 2))
        means[stat] = np.divide(total, mass, out=np.zeros_like(total), where=mass > 0)
    return ScoredItem(mass / len(rolls), means)


def create_get_init_state(stats_weights: dict | None = None, sub_stats_ranks=(7, 8, 9, 10),
                          rank_multi: int = 1) -> Callable:
    """生成给定副词条组合的初始分数和条件词条期望计算函数。"""
    weights = dict(stats_weights or {})
    ranks = tuple(sub_stats_ranks)

    @lru_cache(maxsize=65536)
    def get_init_state(stat_comb: tuple[str, ...], default_weight: float = 0,
                       init_score: float = 0) -> ScoredItem:
        if not np.isfinite(init_score) or init_score < 0:
            raise ValueError("init_score must be a finite non-negative number.")
        rolls = _rolls(ranks, len(stat_comb), initial=True)
        return _score_rolls(stat_comb, rolls, weights, default_weight, rank_multi, init_score)

    return get_init_state


def create_get_state_level_up(stats_weights: dict | None = None, sub_stats_ranks=(7, 8, 9, 10),
                              rank_multi: int = 1) -> Callable:
    """生成单次强化的分数和条件词条期望计算函数。"""
    weights = dict(stats_weights or {})
    ranks = tuple(sub_stats_ranks)

    @lru_cache(maxsize=65536)
    def get_state_level_up(stat_comb: tuple[str, ...], default_weight: float = 0) -> ScoredItem:
        rolls = _rolls(ranks, len(stat_comb), initial=False)
        return _score_rolls(stat_comb, rolls, weights, default_weight, rank_multi)

    return get_state_level_up
