"""终末地累抽奖励的档位与已有进度。"""

from collections.abc import Callable, Sequence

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
