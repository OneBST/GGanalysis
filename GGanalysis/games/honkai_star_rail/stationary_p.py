import numpy as np
from GGanalysis.games.honkai_star_rail import common_4star, common_4star_weapon


if __name__ == "__main__":
    for pool, model in [('常驻及角色池', common_4star), ('光锥池', common_4star_weapon)]:
        rates = model.chain.stationary_rates()
        print(pool, '各星级综合概率', np.append(rates, 1 - rates.sum()))
