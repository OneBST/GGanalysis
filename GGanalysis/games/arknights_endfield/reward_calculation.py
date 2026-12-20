"""累抽奖励作用于累计达标概率，所有位置均按常规抽数计算。"""

from collections.abc import Callable, Sequence

import numpy as np

RewardRule = Callable[[int], int] | Sequence[int]


def reward_positions(reward_rule: RewardRule, k: int, *, start: int = 0) -> list[int]:
    """返回从已有 start 抽起，到接下来 k 档奖励还需的抽数。"""
    if k == 0:
        return []
    if not callable(reward_rule):
        positions = [p - start for p in reward_rule if p > start][:k]
        if len(positions) < k:
            raise ValueError("奖励列表中剩余档位不足")
        if any(a >= b for a, b in zip(positions, positions[1:])):
            raise ValueError("奖励位置须严格递增")
        return positions

    positions = []
    previous = 0
    j = 1
    while len(positions) < k:
        pos = reward_rule(j)
        if pos <= previous:
            raise ValueError("奖励位置须为严格递增的正整数")
        if pos > start:
            positions.append(pos - start)
        previous = pos
        j += 1
    return positions


def apply_interval_reward(
    raw_cdf_list: Sequence[np.ndarray], reward_rule: RewardRule, *, start: int = 0,
) -> list[np.ndarray]:
    """第 t 抽累计获赠 j 件后，第 i 件达标概率等于自然抽到至少 i-j 件的概率。"""
    positions = reward_positions(reward_rule, len(raw_cdf_list) - 1, start=start)
    result = [np.array(raw_cdf_list[0], dtype=float)]
    for i, raw in enumerate(raw_cdf_list[1:], 1):
        cdf = np.array(raw[:positions[i - 1] + 1], dtype=float)
        for j, left in enumerate(positions[:i], 1):
            if left >= len(cdf):
                break
            right = min(positions[j], len(cdf)) if j < i else len(cdf)
            cdf[left:right] = np.take(raw_cdf_list[i - j], np.arange(left, right), mode="clip")
        result.append(cdf)
    return result


def add_with_last_value_padding(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """两个一维序列相加，较短的用末项补齐。"""
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("输入必须是一维数组")
    t = np.arange(max(len(a), len(b)))
    return a.take(t, mode="clip") + b.take(t, mode="clip")


def apply_item_reward_with_distribution(
    raw_cdf_list: Sequence[np.ndarray], reward_dist: np.ndarray, reward_pos: int,
) -> list[np.ndarray]:
    """在 reward_pos 抽后加入独立的随机赠送，reward_dist[r] 是赠送 r 件的概率。"""
    result = [np.array(raw_cdf_list[0], dtype=float)]
    for i, raw in enumerate(raw_cdf_list[1:], 1):
        cdf = np.array(raw, dtype=float)
        if reward_pos < len(cdf):
            t = np.arange(reward_pos, len(cdf))
            cdf[reward_pos:] = np.sum(reward_dist[i:])
            for r, probability in enumerate(reward_dist[:i]):
                cdf[reward_pos:] += probability * np.take(raw_cdf_list[i - r], t, mode="clip")
        result.append(cdf)
    return result
