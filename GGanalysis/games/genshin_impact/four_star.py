"""原神固定卡池的四星联合等待时间。"""
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix

from GGanalysis.distribution_1d import FiniteDist
from GGanalysis.markov import ProbabilityMatrixBuilder, StateSpace
from GGanalysis.markov.transition import prepare_event_matrices, validate_steps

__all__ = ["joint_4star"]

# 小保底命中率、当期等权 UP 件数。常驻没有 UP 判定。
FOUR_STAR_UP = {"character": (0.5, 3), "weapon": (0.75, 5)}
_CATEGORY = {"character", "weapon", "off_character", "off_weapon"}


def _clip(c, w, cap: int):
    # 任一类别达到 10000 后优先占满。双双封顶也要保留谁更久没出。
    return (np.minimum(c, cap - (w > c)),
            np.minimum(w, cap - (c > w)))


def _character_probability(c: np.ndarray, w: np.ndarray, base: int) -> np.ndarray:
    """给定本抽进入普通四星分支，按抽前间隔求角色概率。"""
    start = 4400 // base + 1
    char = base * (1 + 10 * np.maximum(c + 2 - start, 0))
    weapon = base * (1 + 10 * np.maximum(w + 2 - start, 0))
    total = np.minimum(10000, char + weapon)
    return np.where(char >= weapon, np.minimum(char, total), np.maximum(total - weapon, 0)) / total


@lru_cache(maxsize=6)
def _transitions(pool: str, target: str) -> tuple[StateSpace, csr_matrix, csr_matrix]:
    from .gacha_model import PITY_4STAR, PITY_5STAR, PITY_W4STAR, PITY_W5STAR

    gold, purple = ((PITY_W5STAR, PITY_W4STAR) if pool == "weapon"
                    else (PITY_5STAR, PITY_4STAR))
    up_rate, up_count = FOUR_STAR_UP.get(pool, (0., 1))
    by_type = target in _CATEGORY
    track_up = pool != "standard" and target != "any"
    # 子类型基础权重为该池四星合计的一半。cap 是权重封顶时的抽前进度。
    base = round(purple[1] * 10000 / 2)
    cap = 4400 // base - 1 + (10000 - base + 10 * base - 1) // (10 * base)
    limit = len(purple) - 2
    # 只问任意四星或 UP 时，类别不影响未来命中。此时 c 存四星进度，w 恒为 0。
    shape = (len(gold)-1, cap+1 if by_type else limit+1,
             cap+1 if by_type else 1, 2 if track_up else 1)
    space = StateSpace.from_shape(shape)
    ids = np.arange(space.N)
    g, c, w, up = space.ids_to_states(ids).T
    pity = np.minimum(c, w) if by_type else c
    p5 = gold[g+1]
    p4 = np.minimum(purple[np.minimum(pity, limit)+1], 1-p5)
    ng = np.minimum(g+1, len(gold)-2)
    nc, nw = _clip(c+1, w+1, cap) if by_type else (np.minimum(c+1, limit), w)
    zero = np.zeros_like(g)
    miss = ProbabilityMatrixBuilder(space, space)
    hit = ProbabilityMatrixBuilder(space, space)

    def add(builder: ProbabilityMatrixBuilder, prob: np.ndarray, *cols: np.ndarray) -> None:
        keep = prob > 0
        if keep.any():
            dest = space.states_to_ids(np.column_stack([v[keep] for v in cols]))
            builder.add_many(ids[keep], dest, prob[keep])

    add(miss, p5, zero, nc, nw, up)
    add(miss, (1-p5)-p4, ng, nc, nw, up)
    if target == "any":
        add(hit, p4, ng, zero, zero, zero)
    else:
        featured = p4 * np.where(up, 1., up_rate)
        ordinary = p4 - featured
        next_up = np.ones_like(up) if track_up else zero
        if not by_type:
            matched = featured / up_count if target == "specific_up" else featured
            add(hit, matched, ng, zero, zero, zero)
            add(miss, featured - matched, ng, zero, zero, zero)
            add(miss, ordinary, ng, zero, zero, next_up)
        else:
            char = _character_probability(c, w, base)
            for kind, prob, dc, dw in (
                ("character", ordinary * char, zero, np.minimum(w+1, cap)),
                ("weapon", ordinary * (1-char), np.minimum(c+1, cap), zero),
            ):
                # 当期 UP 直接指定类别，但同样重置该类别进度。
                if pool == kind:
                    add(hit if target == kind else miss, featured, ng, dc, dw, zero)
                counts = target in (kind, "off_" + kind)
                add(hit if counts else miss, prob, ng, dc, dw, next_up)
    m, h = prepare_event_matrices((miss.build(), hit.build()))
    return space, m, h


def joint_4star(
    item_num: int = 1, multi_dist: bool = False, item_pity: int = 0, up_pity: int = 0, *,
    pool: Literal["standard", "character", "weapon"] = "character",
    target: Literal["any", "up", "specific_up", "character", "weapon",
                    "off_character", "off_weapon"] = "any",
    five_star_pity: int = 0, character_pity: int | None = None,
    weapon_pity: int | None = None, tail_tol: float = 1e-12, max_steps: int = 10000,
) -> FiniteDist | list[FiniteDist]:
    """计算固定卡池抽到第 item_num 件目标四星所需的总抽数分布。

    pool 取 standard（常驻）、character（角色活动）或 weapon（武器活动）。
    target 取 any（任意）、character / weapon（类别，含 UP）、up（任一 UP）、
    specific_up（指定一件 UP）或 off_character / off_weapon（非 UP 类别）。
    常驻只支持任意或类别。活动池假设角色三件、武器五件 UP，各自等权。

    item_pity、five_star_pity 为抽前连续未出四星、五星的抽数，up_pity 为
    四星大保底标记 0 或 1。character_pity、weapon_pity 是未出对应四星类别的
    总抽数，较小值须等于 item_pity。省略时各取 item_pity，表示同步起算。
    multi_dist=True 返回下标 0 至 item_num 的分布列表，否则只返回最后一项。

    总抽数达到 max_steps 或尚未完成的概率不超过 tail_tol 时停止。
    每个 FiniteDist 的 tail_mass 是未收录的概率，不补齐或归一化。
    """
    for x in (item_num, item_pity, up_pity, five_star_pity, max_steps):
        validate_steps(x)
    if pool not in ("standard", "character", "weapon"):
        raise ValueError("未知卡池")
    if target not in _CATEGORY | {"any", "up", "specific_up"}:
        raise ValueError("未知四星目标")
    if up_pity > 1 or (pool == "standard" and (up_pity or target not in ("any", "character", "weapon"))):
        raise ValueError("四星大保底只能取 0 或 1，常驻不支持 UP 条件")
    if not 0 <= tail_tol < 1:
        raise ValueError("tail_tol 应在 [0, 1) 内")
    c = item_pity if character_pity is None else character_pity
    w = item_pity if weapon_pity is None else weapon_pity
    validate_steps(c)
    validate_steps(w)
    if min(c, w) != item_pity:
        raise ValueError("两类四星进度的较小值须等于 item_pity")
    space, miss, hit = _transitions(pool, target)
    gold_n, c_n, _, up_n = space.shape
    if five_star_pity >= gold_n:
        raise ValueError("五星进度超过保底范围")
    if item_num == 0:
        zero = FiniteDist.delta(0)
        return [zero] if multi_dist else zero
    if target in _CATEGORY:
        c, w = _clip(int(c), int(w), c_n-1)
    else:
        c, w = min(item_pity, c_n-1), 0
    start = space.states_to_ids(np.array([[five_star_pity, c, w, min(up_pity, up_n-1)]]))[0]

    # live[s, k] 是当前处于状态 s 且恰好获得 k 件的概率，达到目标件数后吸收。
    live = np.zeros((space.N, item_num))
    live[start, 0] = 1
    arrivals = [np.zeros(item_num)]
    for _ in range(max_steps):
        earned = hit @ live
        arrivals.append(earned.sum(axis=0))
        live = miss @ live
        live[:, 1:] += earned[:, :-1]
        if live.sum() <= tail_tol:
            break
    pmf = np.asarray(arrivals)
    tail = live.sum(axis=0).cumsum()

    def result(k: int) -> FiniteDist:
        return FiniteDist(pmf[:, k], tail_mass=min(1., float(tail[k])))

    if multi_dist:
        return [FiniteDist.delta(0)] + [result(k) for k in range(item_num)]
    return result(item_num-1)
