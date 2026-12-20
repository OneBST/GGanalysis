from GGanalysis.games.arknights import common_5star

gacha_system = common_5star.chain
print('六星及五星平稳概率', gacha_system.stationary_rates())
