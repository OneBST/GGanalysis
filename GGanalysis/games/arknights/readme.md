# 明日方舟

[国服卡池与保底](GACHA_MECHANICS.md) | [调用示例及参数](../../../docs/source/games/arknights/index.rst)

- `new_dual_up_specific_6star` 计算 2025 年起标准和中坚双 UP 池单捞一人的抽数，可带入当前水位和累抽进度算补潜。
- `new_dual_up_both_6star` 计算双收或两人分别补到指定潜能要多少抽。
- `limited_up_6star_with_rewards` 计算单捞限定或陪跑六星的抽数，`limited_both_up_6star_with_rewards` 计算双收要多少抽。默认算上 300 抽赠送和井票兑换。
- `limited_up_6star`、`limited_both_up_6star` 只算纯抽。

从仓库根目录运行 `python -m GGanalysis.games.arknights.figure_plot` 生成概率图。
