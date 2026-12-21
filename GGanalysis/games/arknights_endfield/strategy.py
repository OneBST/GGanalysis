"""首发特许寻访，在每期获得一个 UP 的前提下最小化通用抽消耗。"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

from .gacha_model import (
    CHARACTER_UP_GUARANTEE, PITY_6STAR, up_6star_character_reward, up_6star_first_character,
)

__all__ = [
    "EndfieldPlan", "optimal_endfield_strategy", "current_pull_limit",
    "CollectionResult", "collection_action", "evaluate_collection_strategy",
]

_P = PITY_6STAR[1:]
_UP = up_6star_first_character.up_p
_CAP = CHARACTER_UP_GUARANTEE
_REPORT_AT = 60
_TICKETS = 10
_COLLECTION_FREE = 10
_COLLECTION_PITY = 22
_URGENT_AT = up_6star_character_reward.get_extra_pull_pos[0]
_MISS_URGENT = float(up_6star_character_reward.num_p[0])


@dataclass(frozen=True)
class EndfieldPlan:
    """首发池下一步决策，花费单位为通用抽。

    action 取 urgent（使用加急十连）、ticket（使用限时券）、pull（继续单抽）或 stop。
    mean_current_paid 是本期还要花的平均通用抽数。有限期返回 mean_total_paid，
    长期返回 long_run_paid（平均每期）。top_up_difference 是已获得 UP 后强制补到
    60 抽相对现在停手的净成本差，负值表示更省，无需比较时为 None。
    """

    action: Literal["urgent", "ticket", "pull", "stop"]
    mean_current_paid: float
    mean_total_paid: float | None
    long_run_paid: float | None
    top_up_difference: float | None


def _advance(after: np.ndarray, on_six: np.ndarray) -> np.ndarray:
    """未出六星则水位加一，出六星则按对应分支回到零水位。"""
    return (1 - _P) * np.roll(after, -1, axis=-1) + _P * on_six


def _period(
    future: np.ndarray, free: int, start: int = 0, urgent_used: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 第一维是下期是否有情报书。每个状态同时记跨期成本和本期自付，按前者选操作。
    end = np.stack((future, np.zeros_like(future)), axis=1)
    have = need = end[1]
    for n in range(_CAP - 1, start - 1, -1):
        fee = float(n >= free)
        if n == _CAP - 1:
            # 第 120 抽必出本期 UP，下一期带着情报书从零水位开始。
            waiting = np.broadcast_to(fee + end[1, :, :1], have.shape)
        else:
            on_six = _UP * have[:, :1] + (1 - _UP) * need[:, :1]
            waiting = fee + _advance(need, on_six)
        stop = end[int(n >= _REPORT_AT)]
        draw = fee + _advance(have, have[:, :1])
        take = (n < free) | (draw[0] < stop[0] - 1e-11)
        have = np.where(take, draw, stop)
        # 加急出货不改变常规水位。只有未获得 UP 的分支还需要继续追。
        if n == _URGENT_AT and not (n == start and urgent_used):
            waiting = _MISS_URGENT * waiting + (1 - _MISS_URGENT) * have
        need = waiting
    return need, have, take


@lru_cache(maxsize=32)
def _continuation(periods: int | None, free: int) -> tuple[np.ndarray, float | None]:
    """两行分别为上期未返券和已返券。长期情况使用相对价值迭代。"""
    value = np.zeros((2, len(_P)))
    for _ in range(200 if periods is None else periods - 1):
        updated = np.stack([_period(value, free + extra)[0][0] for extra in (0, _TICKETS)])
        if periods is None:
            change = updated - value
            if np.ptp(change) < 1e-11:
                return value, float(change[0, 0])
            updated -= updated[0, 0]
        value = updated
    if periods is None:
        raise RuntimeError("跨期价值迭代未收敛")
    return value, None


def optimal_endfield_strategy(
    pulls: int = 0, item_pity: int = 0, *, owned: bool = False,
    periods: int | None = None, free_pulls: int = 10, has_report: bool = False,
    urgent_used: bool = False,
) -> EndfieldPlan:
    """每期都要获得首发 UP 时，比较停手和继续单抽的成本。先用完限时券。

    Parameters
    ----------
    pulls, item_pity : int
        本期已累计的常规抽数（含已用券）和当前六星保底进度。加急十连不计入。
    owned : bool
        是否已获得本期 UP，含加急获得。
    periods : int or None
        包含本期的剩余期数。2 表示只追到下期，None 表示长期每期都追。
    free_pulls, has_report : int, bool
        每期额外限时券总数和本期开局是否有上期情报书。情报书另加 10 抽。
    urgent_used : bool
        在第 30 抽后查询时，加急十连如果已经用过就填 True。超过 30 抽视为已用。

    Returns
    -------
    EndfieldPlan
        假设通用抽足以完成目标，不计重复干员和装备收益。仅适用于首发特许池。
    """
    if not 0 <= pulls <= _CAP or not 0 <= item_pity < len(_P):
        raise ValueError("请检查本期累计抽数和六星保底进度")
    if not 0 <= free_pulls <= _CAP - _TICKETS or (periods is not None and periods < 1):
        raise ValueError("请检查每期限时券数和剩余期数")
    future, average = _continuation(periods, free_pulls)
    free = free_pulls + _TICKETS * has_report
    if pulls == _CAP and not owned:
        raise ValueError("常规寻访达到首份保底时本期 UP 必已获得")
    if pulls == _CAP:
        total = None if average is not None else float(future[1, item_pity])
        return EndfieldPlan("stop", 0., total, average, None)

    need, have, take = _period(future, free, pulls, urgent_used)
    value = (have if owned else need)[:, item_pity]
    if pulls == _URGENT_AT and not urgent_used:
        action = "urgent"
    elif owned and not take[item_pity]:
        action = "stop"
    else:
        action = "ticket" if pulls < free else "pull"

    delta = None
    if owned and pulls < _REPORT_AT and free <= _REPORT_AT:
        after = future[1]
        for _ in range(_REPORT_AT - pulls):
            after = _advance(after, after[0])
        delta = float(_REPORT_AT - max(free, pulls) + after[item_pity] - future[0, item_pity])
    total = float(value[0]) if average is None else None
    return EndfieldPlan(action, float(value[1]), total, average, delta)


def current_pull_limit(budget: int, *, free_pulls: int = 10, has_report: bool = False,
                       next_income: int = 0) -> int | None:
    """必须保证下期 UP 时，本期开局最多可花的通用抽数。

    budget 为当前通用抽余额，next_income 为下期新增通用抽。限时券参数同
    optimal_endfield_strategy。需要返券的方案必须实际抽到 60 抽。
    返回 None 表示即使本期不花通用抽也无法保证下期。
    """
    if min(budget, free_pulls, next_income) < 0 or free_pulls > _CAP - _TICKETS:
        raise ValueError("请检查预算和限时券数")
    free = free_pulls + _TICKETS * has_report
    feasible = []
    for paid in range(min(budget, _CAP - free) + 1):
        refund = _TICKETS if free + paid >= _REPORT_AT else 0
        if budget - paid + next_income + free_pulls + refund >= _CAP:
            feasible.append(paid)
    return max(feasible, default=None)


def collection_action(item_pity: int, *, previous_owned: bool, older_owned: bool,
                      owned: bool = False) -> Literal["pull", "stop"]:
    """约每期 31 通用抽的图鉴策略。每期 10 张限时券，另计返券，用完券后只判断一次。

    previous_owned、older_owned 表示上期和上上期的 UP 是否已拥有。
    返回 pull 时追到本期 UP，途中获得旧限定不改决定。该规则为近似策略。
    """
    if owned or (older_owned and (previous_owned or item_pity > _COLLECTION_PITY)):
        return "stop"
    return "pull"


@dataclass(frozen=True)
class CollectionResult:
    """长期每期平均通用抽、首发获得率和三期内收集率。"""

    mean_paid: float
    debut_rate: float
    collection_rate: float


@lru_cache(maxsize=1)
def _top_up_start() -> int:
    """从长期每期获得 UP 的解中取出补抽门槛。"""
    future, _ = _continuation(None, _COLLECTION_FREE)
    after = future[1]
    start = _REPORT_AT
    for n in range(_REPORT_AT - 1, _URGENT_AT, -1):
        after = 1 + _advance(after, after[0])
        if after[0] >= future[0, 0]:
            break
        start = n
    return start


def _collection_step(state: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    # 低两位依次记录上期、上上期是否已拥有，第三位记录本期 UP。
    mask = np.arange(8)
    rollover = (mask >> 2) + 2 * (mask & 1)
    owned = (mask & 4) != 0
    # 非 UP 的六星为五名常驻和两名往期限定，各自等概率。
    six = np.eye(8) * (1 - _UP) * 5 / 7
    for bit in (1, 2):
        six[mask | bit, mask] += (1 - _UP) / 7
    six[mask | 4, mask] += _UP
    forced = np.eye(8)[:, mask | 4]
    urgent = np.linalg.matrix_power((1 - _P[0]) * np.eye(8) + _P[0] * six,
                                    up_6star_character_reward.get_extra_pull)
    # 当期结束后，刚过三期的那一名干员是否已经获得，直接给出三期收集率。
    out = np.zeros_like(state)
    stats = np.zeros(3)
    for report, initial in enumerate(state):
        free = _COLLECTION_FREE + report * _TICKETS
        live = np.zeros((8, len(_P)))
        live[:4] = initial
        for n in range(_CAP + 1):
            if n == _URGENT_AT:
                live = urgent @ live
            if n < free:
                draw = live
            else:
                take = ~owned[:, None] | (_top_up_start() <= n < _REPORT_AT)
                if n == free:
                    if mode == "免":
                        take = np.zeros_like(take)
                    elif mode == "图鉴":
                        take = _collection_mask()
                if n == _CAP:
                    take = np.zeros_like(take)
                draw = np.where(take, live, 0.)
                stop = live - draw
                stats += (draw.sum(), stop[owned].sum(), stop[(mask & 2) != 0].sum())
                np.add.at(out[int(n >= _REPORT_AT)], rollover, stop)
            if n == _CAP or (mode == "免" and n == free):
                break
            live = np.zeros_like(draw)
            if n == _CAP - 1:
                live[:, 0] = forced @ draw.sum(axis=1)
            else:
                live[:, 0] = six @ (draw @ _P)
                live[:, 1:] = draw[:, :-1] * (1 - _P[:-1])
    return out, stats


@lru_cache(maxsize=1)
def _collection_mask() -> np.ndarray:
    return np.array([[collection_action(h, previous_owned=bool(s & 1), older_owned=bool(s & 2),
                                        owned=bool(s & 4)) == "pull" for h in range(len(_P))]
                     for s in range(8)])


@lru_cache(maxsize=32)
def evaluate_collection_strategy(schedule: str = "图鉴") -> CollectionResult:
    """评估首发特许寻访的固定循环或图鉴规则，按每期另有 10 张限时券计算。

    Parameters
    ----------
    schedule : str
        用“免”和“追”组成循环，如“免免追追”。免只用限时券，追按长期补抽策略执行。
        “图鉴”使用 collection_action 的判断。假定非 UP 六星在五名常驻与前两期限定
        中等概率产生，重复不计入收集率。

    Returns
    -------
    CollectionResult
        从零进度出发迭代到周期平稳状态后，每期的平均结果。
    """
    if schedule != "图鉴" and (not schedule or set(schedule) - {"免", "追"}):
        raise ValueError("请输入图鉴或由免、追组成的循环")
    modes = ("图鉴",) if schedule == "图鉴" else tuple(schedule)
    state = np.zeros((2, 4, len(_P)))
    state[0, 0, 0] = 1.
    for _ in range(1000):
        end = state
        total = np.zeros(3)
        for mode in modes:
            end, stats = _collection_step(end, mode)
            total += stats
        if np.sum(np.abs(end - state)) < 1e-11:
            return CollectionResult(*map(float, total / len(modes)))
        state = .8 * end + .2 * state
    raise RuntimeError("图鉴策略的周期分布未收敛")
