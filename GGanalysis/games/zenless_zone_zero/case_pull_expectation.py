"""自选复刻每期先十连，未出 S 时改用单抽追到首个 S 的长期平均。"""

import numpy as np

from GGanalysis.games.zenless_zone_zero import (
    ExclusiveRescreeningModel, pick_up_5star_character, pick_up_5star_weapon,
)
from GGanalysis.markov import MarkovTransition, StateSpace, stationary_solve


def calc_pickup_pool_cycle_exp(
    gacha_model: ExclusiveRescreeningModel, base_p: float | None = None, eps: float = 1e-14,
) -> tuple[float, float]:
    """返回每期平均实抽数和 UP 数。首十连打折时，平均消耗的母带再减 2。

    默认读取对应频段的 S 级概率表和常规 UP 率。
    base_p 可覆盖首十连内的 S 级出率，eps 为稳态求解精度。
    """
    first = gacha_model.first_model
    p = first.layers[0].pity_p[1:] if base_p is None else np.full(20, base_p)
    up = gacha_model.afterwards_model.layers[1].pity_p[1]
    # 跨期只需记住首十连最后一个 S 后的垫抽数和常规大保底。
    space = StateSpace.from_shape((10, 2))
    transition = np.zeros((space.N, space.N))
    pulls = np.full(space.N, 10.)
    items = np.ones(space.N)
    for source, (pity, guaranteed) in enumerate(space.ids_to_states(np.arange(space.N))):
        waiting = 1.
        got = np.zeros(space.shape)
        for t in range(10):
            # 已用首个 S 的自选机会，后续 S 按常规大小保底分配。
            small, big = p[:t] @ got[:t]
            got[1:t+1] = got[:t] * (1 - p[:t, None])
            got[0] = [small * up + big, small * (1 - up)]
            items[source] += small * up + big
            # 首个 S 不消耗原有大保底。
            got[0, guaranteed] += waiting * p[pity + t]
            waiting *= 1 - p[pity + t]
        # 十连未出 S，带着原来的垫抽单抽到首个 S 再停。
        pulls[source] += waiting * first.moments(item_pity=pity + 10)[0]
        got[0, guaranteed] += waiting
        transition[:, source] = got.ravel()
    steady = stationary_solve(MarkovTransition(space, transition), tol=eps)
    return float(pulls @ steady), float(items @ steady)


if __name__ == "__main__":
    print("独家重映", calc_pickup_pool_cycle_exp(pick_up_5star_character))
    print("音擎回响", calc_pickup_pool_cycle_exp(pick_up_5star_weapon))
