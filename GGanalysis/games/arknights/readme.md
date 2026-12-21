# 明日方舟

[国服寻访规则与抽数](GACHA_MECHANICS.md) | [调用示例及参数](../../../docs/source/games/arknights/index.rst)

- `new_dual_up_specific_6star` 计算 2025 年起常驻标准和中坚双 UP 的指定目标，支持补潜和带入已有保底进度。
- `new_dual_up_both_6star` 计算两名干员分别达到指定潜能需要多少抽。
- `limited_up_6star_with_rewards` 用 `apply_fixed_rewards` 计算指定干员的多份分布。当期限定计入一次赠送和契约兑换，另一名 UP 只计兑换。
- `limited_both_up_6star_with_rewards` 逐抽记录两名 UP 的持有状态，计算集齐两个角色的抽数分布。
- `limited_up_6star`、`limited_both_up_6star` 只计自然抽取。后者使用 `PityCouponCollectorModel`，`initial_types=1` 表示已有其中一名 UP。

从仓库根目录运行 `python -m GGanalysis.games.arknights.figure_plot` 生成概率图。
