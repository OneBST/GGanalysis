# 原神

[各池保底与抽数](GACHA_MECHANICS.md) | [武器池定轨策略](OPTIMAL_STRATEGY.md) | [祈愿模型与参数](../../../docs/source/games/genshin_impact/gacha_models.rst) | [圣遗物模型](../../../docs/source/games/genshin_impact/artifact_models.rst)

- `up_5star_character` 算捞限定五星本体或补命座要多少抽，含捕获明光。两个明光计数器对应 `cr_counter` 与 `cr_counter_b`。
- `up_5star_ep_weapon` 算定轨武器抽到指定精炼等级要多少抽。
- `standard_5star_character` 和 `standard_5star_weapon` 分别算常驻池出一个五星角色或一把五星武器要多少抽。
- `joint_4star` 算指定四星要多少抽，包含出金时四星保底顺延和角色、武器的类别保底。
- [绘制概率图](figure_plot.py) | [常驻五星类别概率](predict_next_type.py) | [花费估算](get_cost.py)
