"""崩坏3 第二部角色补给。"""

from GGanalysis.basic_models import PityModel
from GGanalysis.distribution_1d import linear_p_increase

__all__ = ["PITY_S", "s_character"]

PITY_S = linear_p_increase(0.0072, step=0, hard_pity=90)
s_character = PityModel(PITY_S)


if __name__ == "__main__":
    mean, _ = s_character.moments()
    print("S 级角色平均抽数与综合概率", mean, 1 / mean)
