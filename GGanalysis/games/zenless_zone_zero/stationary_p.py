import numpy as np
from GGanalysis.games.zenless_zone_zero import common_4star, common_4star_weapon


if __name__ == "__main__":
    for pool, model in [('常驻及角色池', common_4star), ('音擎及邦布池', common_4star_weapon)]:
        rates = model.chain.stationary_rates()
        print(pool, '各星级综合概率', np.append(rates, 1 - rates.sum()))
        dist = model.chain.interarrival_dist(item_type=1, max_steps=500)
        print('相邻两次获得 A 级的间隔前20抽', dist.dist[1:21], '超过500抽概率', dist.tail_mass)
