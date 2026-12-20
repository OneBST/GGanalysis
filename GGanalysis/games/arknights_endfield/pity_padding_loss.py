"""本期获得 UP 后补抽，计入继承水位对下期首个 UP 的影响。"""

import numpy as np

from GGanalysis.games.arknights_endfield.gacha_model import (
    PITY_6STAR, up_6star_character_reward, up_6star_first_character,
)
from GGanalysis.markov import PriorityPityChain


def padding_loss(max_pulls: int = 60, *, include_urgent: bool = True) -> np.ndarray:
    """下标为本期补抽数，返回两期合计比直接停手多花的抽数，不扣下期返券。

    起点为本期常规寻访刚获得 UP，六星水位为零。
    include_urgent 控制下期首份是否计入 30 抽的加急十连。
    """
    model = up_6star_character_reward if include_urgent else up_6star_first_character
    chain = PriorityPityChain([PITY_6STAR], extra_state=0)
    cost = np.array([model(item_pity=h).exp for h in range(chain.space.N)])
    state = chain.space.delta([0])
    loss = np.zeros(max_pulls + 1)
    for t in range(1, max_pulls + 1):
        state = chain.transition.P @ state
        loss[t] = t + cost @ state - cost[0]
    return loss


if __name__ == "__main__":
    from matplotlib import pyplot as plt

    loss = padding_loss()
    plt.plot(loss)
    plt.hlines(10, xmin=0, xmax=len(loss) - 1)
    plt.show()
