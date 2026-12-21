# 原神

[各卡池规则与抽数](GACHA_MECHANICS.md) | [武器池定轨策略](OPTIMAL_STRATEGY.md) | [祈愿模型与参数](../../../docs/source/games/genshin_impact/gacha_models.rst) | [圣遗物模型](../../../docs/source/games/genshin_impact/artifact_models.rst)

- `up_5star_character` 计算含捕获明光的限定五星角色抽数，可指定目标命座对应的抽取次数。`cr_counter` 为明光计数，默认 3，达到 9 后下次小保底必触发明光。
- `up_5star_ep_weapon` 计算定轨五星武器抽数。`optimal_weapon_strategy` 比较保留和重设定轨，返回抽齐两种武器的抽数分布。
- `standard_5star_character` 和 `standard_5star_weapon` 分别计算常驻池获得任意五星角色和任意五星武器的抽数。
- `joint_4star` 计算包含五星优先和四星类别保底的四星抽数。
- [绘制概率图](figure_plot.py) | [常驻五星类别概率](predict_next_type.py) | [花费估算](get_cost.py)
