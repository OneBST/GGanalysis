import numpy as np
from GGanalysis.games.genshin_impact import common_4star, common_4star_weapon


if __name__ == "__main__":
    for pool, model in [('常驻及角色池', common_4star), ('武器池', common_4star_weapon)]:
        rates = model.chain.stationary_rates()
        print(pool, '各星级综合概率', np.append(rates, 1 - rates.sum()))
