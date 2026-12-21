"""明日方舟：终末地的干员寻访与武库申领。"""
from collections.abc import Iterable, Sequence

import numpy as np
from scipy.stats import binom

from GGanalysis.basic_models import (
    GachaModel, PityBernoulliModel, PityModel, _guaranteed_by, _independent_draws,
)
from GGanalysis.distribution_1d import (
    FiniteDist, _cost_prefix, _geometric_prefixes, apply_fixed_rewards, apply_random_rewards,
    linear_p_increase, p2dist,
)
from GGanalysis.joint_pity import JointPityModel
from GGanalysis.markov import PriorityPityChain
from .reward_calculation import RewardRule, reward_positions

__all__ = [
    'PITY_6STAR', 'PITY_5STAR', 'CHARACTER_UP_GUARANTEE', 'character_reward_position',
    'PITY_W6STAR', 'PITY_W5STAR', 'WEAPON_UP_GUARANTEE', 'weapon_reward_position',
    'common_6star', 'common_5star', 'up_6star_character_reward', 'up_6star_character_reward_rerun',
    'weapon_6star', 'weapon_5star', 'up_6star_weapon_reward',
]


class AKESinglePityModel(GachaModel):
    """首个 UP 享有一次性保底，之后每个 UP 都按普通六星和 UP 比例计算。"""

    def __init__(self, pity_p: np.ndarray, up_p: float, up_pity_pull: int) -> None:
        self.pity_p = pity_p
        self.up_p = up_p
        self.up_pity_pull = up_pity_pull
        self.common_up_model = PityBernoulliModel(pity_p, up_p)

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 single_up_pity: int = 0, *, max_pull: int | None = None) -> FiniteDist | list[FiniteDist]:
        """single_up_pity 为首份保障进度，-1 表示已用。max_pull 仅限制自然出货的表长。"""
        if item_num == 0:
            return FiniteDist.delta(0)
        if single_up_pity == -1:
            return self.common_up_model(item_num, multi_dist, item_pity, calc_pull=max_pull)

        # 仅首份有额外保障。保底前未命中的质量全部在保底当抽结算。
        cap = self.up_pity_pull - single_up_pity
        raw = self.common_up_model(item_pity=item_pity, calc_pull=cap - 1)
        first = _guaranteed_by(raw, cap)
        if max_pull is not None and max_pull < cap:
            first = _cost_prefix(first, max_pull + 1)
        if item_num == 1:
            return [FiniteDist.delta(0), first] if multi_dist else first
        if max_pull is None:
            return _independent_draws(item_num, multi_dist, first, self.common_up_model())

        full = p2dist(self.pity_p)
        rest = _geometric_prefixes(full, full, [self.up_p] * (item_num - 1), max_pull,
                                   multi_dist, initial=first)
        return [FiniteDist.delta(0), *rest] if multi_dist else rest


class AKERewardModel(GachaModel):
    """在自然出货上叠加累抽赠送，抽数按新增的常规寻访或申领件数计算。"""

    def __init__(self, base_model: AKESinglePityModel, reward_rule: RewardRule) -> None:
        self.base_model = base_model
        self.reward_rule = reward_rule

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 single_up_pity: int = 0, reward_counter: int = 0) -> FiniteDist | list[FiniteDist]:
        """reward_counter 为本池已累计抽数，已经领过的奖励不再计入。"""
        return self._calculate(item_num, multi_dist, item_pity, single_up_pity, reward_counter)

    def _calculate(self, item_num: int, multi_dist: bool, item_pity: int,
                   single_up_pity: int, reward_counter: int,
                   bonus: Iterable[tuple[int, FiniteDist]] = ()) -> FiniteDist | list[FiniteDist]:
        if item_num == 0:
            return FiniteDist.delta(0)
        # 第 n 档赠送时一定已拿够 n 件，之后的自然出货无需展开。
        positions = reward_positions(self.reward_rule, item_num, start=reward_counter)
        raw = self.base_model(item_num, True, item_pity, single_up_pity, max_pull=positions[-1])
        # 仅尚未用过的首份保障提供自然上限，后续靠累抽赠送兜底。
        dists = apply_fixed_rewards(raw, positions, finite_count=int(single_up_pity != -1))
        dists = apply_random_rewards(dists, bonus)
        return dists if multi_dist else dists[-1]


class AKECharacterRewardModel(AKERewardModel):
    """加急十连独立出货，不推进常规水位，也不消耗首个 UP 保障。"""

    def __init__(self, base_model: AKESinglePityModel, reward_rule: RewardRule,
                 get_extra_pull_pos: int | Sequence[int] = (30,), get_extra_pull: int = 10,
                 base_p: float = 0.004) -> None:
        super().__init__(base_model, reward_rule)
        if isinstance(get_extra_pull_pos, (int, np.integer)):
            get_extra_pull_pos = (get_extra_pull_pos,)
        self.get_extra_pull_pos = sorted(get_extra_pull_pos)
        self.get_extra_pull = get_extra_pull
        self.num_p = binom.pmf(np.arange(get_extra_pull + 1), get_extra_pull, base_p)

    def __call__(self, item_num: int = 1, multi_dist: bool = False, item_pity: int = 0,
                 single_up_pity: int = 0, reward_counter: int = 0,
                 pull_reward_counter: int = 0) -> FiniteDist | list[FiniteDist]:
        """pull_reward_counter 为加急十连的累抽进度，-1 表示不再发放。"""
        count = FiniteDist(self.num_p)
        bonus = ((pos - pull_reward_counter, count) for pos in self.get_extra_pull_pos
                 if pull_reward_counter != -1 and pos > pull_reward_counter)
        return self._calculate(item_num, multi_dist, item_pity, single_up_pity, reward_counter, bonus)


# 常规保底与仅生效一次的 UP 保障。
PITY_6STAR = linear_p_increase(0.008, 66, 0.05, hard_pity=80)
PITY_5STAR = linear_p_increase(0.08, step=0, hard_pity=10)
PITY_W6STAR = linear_p_increase(0.04, step=0, hard_pity=40)
PITY_W5STAR = linear_p_increase(0.15, step=0, hard_pity=10)
CHARACTER_UP_GUARANTEE = 120
WEAPON_UP_GUARANTEE = 80


def character_reward_position(j: int) -> int:
    """第 j 次累抽赠送当期 UP 信物的抽数。"""
    return 240 * j


def weapon_reward_position(j: int) -> int:
    """只计算赠送的 UP 武器，跳过交替发放的非 UP 自选。"""
    return 160 * j + 20


common_6star = PityModel(PITY_6STAR)
up_6star_first_character = AKESinglePityModel(PITY_6STAR, 0.5, CHARACTER_UP_GUARANTEE)
up_6star_character_after_first = up_6star_first_character.common_up_model
up_6star_character_reward = AKECharacterRewardModel(up_6star_first_character, character_reward_position)
up_6star_character_reward_rerun = AKECharacterRewardModel(
    up_6star_first_character, character_reward_position, (30, 60, 90),
)

weapon_6star = PityModel(PITY_W6STAR)
up_6star_first_weapon = AKESinglePityModel(PITY_W6STAR, 0.25, WEAPON_UP_GUARANTEE)
up_6star_weapon_after_first = up_6star_first_weapon.common_up_model
up_6star_weapon_reward = AKERewardModel(up_6star_first_weapon, weapon_reward_position)

# 普通抽的五星等待，不含加急十连及首份 UP 的一次性兜底。
common_5star = JointPityModel(PriorityPityChain([PITY_6STAR, PITY_5STAR], extra_state=0, remove_pity=True))
weapon_5star = JointPityModel(PriorityPityChain([PITY_W6STAR, PITY_W5STAR], extra_state=0, remove_pity=True))
up_5star_character = JointPityModel(common_5star.chain, target_share=0.5)


if __name__ == '__main__':
    for title, model in (("首发", up_6star_character_reward), ("复刻", up_6star_character_reward_rerun),
                         ("武器", up_6star_weapon_reward)):
        for i, d in enumerate(model(6, multi_dist=True)[1:], 1):
            print(f"{title}第 {i} 个 UP 平均需要 {d.exp:.2f} 抽")
