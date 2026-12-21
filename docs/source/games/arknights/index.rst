.. _arknights_gacha_model:

明日方舟抽卡模型
========================

**统计模型**

从 ``GGanalysis.games.arknights`` 导入模型。``item_num`` 表示还需要的份数，
``item_pity`` 是当前连续未出六星的抽数。返回分布的下标是从现在起的新增抽数。
正份数时设 ``multi_dist=True`` 可同时取得第 0 至第 n 份的分布。

.. code-block:: python

   import GGanalysis.games.arknights as AK

   # 从本期起点、零垫抽开始，300 抽内至少获得两份指定双 UP 六星
   print(AK.new_dual_up_specific_6star(2).cdf[300])  # 约 71.52%
   # 当期限定从零持有到满潜，计入赠送和兑换
   print(AK.limited_up_6star_with_rewards(6).cdf[300])  # 约 33.02%

六星水位与单 UP
------------------------

六星初始出率为 2%，连续 50 抽未出后每抽增加 2 个百分点，第 99 抽必出。
标准寻访之间、中坚寻访之间各自继承六星水位，限定池按期独立。
获得任意六星后水位归零。

`2023 年 4 月调整 <https://www.bilibili.com/opus/776202621860970517>`_ 后，
符合条件的限时标准单 UP 池连续 150 抽未出目标，下一名六星必为目标，每期一次。
``type_pity`` 填本期连续未中目标的抽数，待兑现时封顶 150。已使用选调时用
``single_up_6star_old``。零垫抽时首份平均约 66.16 抽，最多 249 抽。

正好第 150 抽出 UP 时仍保留选调机会，第 151 抽起出六星才会消耗选调。
多份计算用两个状态记录机会是否还在，提前出 UP 后重新累计，触发后按普通单 UP 池计算。

.. automethod:: GGanalysis.games.arknights.gacha_model.common_6star

.. automethod:: GGanalysis.games.arknights.gacha_model.single_up_6star

.. automethod:: GGanalysis.games.arknights.gacha_model.single_up_6star_old

常驻标准和中坚双 UP
------------------------

`2025 年 3 月选调规则 <https://ak.hypergryph.com/news/3064.html>`_ 按本期累计抽数计。
满 150 抽后的首名六星为两名 UP 之一，满 300 抽后的首名六星为另一名 UP。
普通六星按两名 UP 各占 25% 计算，第一档选调各占 50%。自然出货不重置累计数。
首份指定目标平均约 119.67 抽，最多 399 抽。旧名称
``new_first_dual_up_specific_6star`` 也调用现行模型。

``type_pity`` 填本期累计抽数，不封顶。若连续抽本池，累计抽数减去六星水位即上一次六星的抽数。
若它大于 150 且不超过 300，第一档已兑现、第二档尚未兑现。
**此时省略 first_pick 表示此前未获得过目标，故首档给了另一人。**
若之前已经抽过目标，请填首档实际结果，或给出首档获得 A 的条件概率。

.. code-block:: python

   import GGanalysis.games.arknights as AK

   # 已抽 301 次，最近一名六星在第 300 抽。首档给 B，下一名六星必为 A。
   a = AK.new_dual_up_specific_6star(type_pity=301, item_pity=1, first_pick='B')
   assert abs(a.exp - AK.common_6star(item_pity=1).exp) < 1e-10
   # 若首档给 A 的条件概率为 30%，则下一名六星有 70% 概率是 A。
   mixed = AK.new_dual_up_specific_6star(type_pity=301, item_pity=1, first_pick=0.3)
   assert abs(mixed[1] - .02*.7) < 1e-12
   # 本池的首档还没兑现，在其他标准池出了六星，显式给出已兑档数。
   pending = AK.new_dual_up_specific_6star(type_pity=160, item_pity=0, selections_used=0)
   assert abs(pending[1] - .02*.5) < 1e-12

中途抽过其他共享水位的池时，传入本期已兑现档数 ``selections_used``。
模型按未兑现、首档给目标、首档给另一人、两档已兑四种状态递推，过线后的每个六星至多兑现一档。
每份分布记录首次达到该份数的概率，``tail_mass`` 为截止后仍未达标的概率。

.. autofunction:: GGanalysis.games.arknights.gacha_model.new_dual_up_specific_6star

同时追两名 UP 时，分别填写两人还缺的份数。两人共享六星水位和选调，
首档结果决定第二档给谁。此入口在首档已兑时默认两种结果等可能。
零进度各抽一份平均约 173.17 抽，最迟 399 抽。

.. code-block:: python

   import GGanalysis.games.arknights as AK

   pair = AK.new_dual_up_both_6star(item_num_a=2, item_num_b=1)
   print(pair.cdf[300])  # 约 65.28%
   # 已得首档 A，距离第二档选调还有 20 抽，接下来只缺一份 B。
   remaining = AK.new_dual_up_both_6star(0, 1, item_pity=12, type_pity=280, first_pick='A')
   assert len(remaining) - 1 == 119

.. autofunction:: GGanalysis.games.arknights.gacha_model.new_dual_up_both_6star

以下保留两种历史模型。``dual_up_specific_6star_old`` 无选调，
``dual_up_specific_6star`` 按 `旧统计假说 <https://www.bilibili.com/video/BV1ib411f7YF/>`_
从第 202、402 抽起等待六星，只适合复现旧计算。

.. automethod:: GGanalysis.games.arknights.gacha_model.dual_up_specific_6star_old

.. automethod:: GGanalysis.games.arknights.gacha_model.dual_up_specific_6star

常规限定双 UP
------------------------

春节、庆典、夏季系列两名当期 UP 各占六星的 35%。按 `官方公告 <https://ak.hypergryph.com/news/4916.html>`_，
本期满 300 抽赠送一份当期限定，仅一次。每抽另得一张契约，当前模型按每满 300 张
即可再换一份当期 UP 计算。赠送和兑换均不重置六星水位。同一抽可自然抽中、
领取赠送并兑换，最多同时增加三份。已有契约和待领奖励可在第零抽结算。

.. code-block:: python

   import GGanalysis.games.arknights as AK

   # 只看前 300 抽，按份数查询自然抽取概率。
   natural = AK.limited_up_6star(6, multi_dist=True, calc_pull=300)
   # 满潜需六份。300 抽时计一赠一换，自然抽中至少四份即可。
   result = AK.limited_up_6star_with_rewards(6, multi_dist=True)
   assert abs(result[6].cdf[300] - natural[4].cdf[300]) < 1e-12
   assert [len(d) - 1 for d in result[1:]] == [300, 300, 600, 900, 1200, 1500]
   # 只计兑换，复现旧版本的 300 抽满潜概率
   print(AK.limited_up_6star_with_rewards(6, gift=False).cdf[300])  # 约 14.88%
   # 待第 300 抽赠送，已消耗 75 契约，现有 224 张
   d = AK.limited_up_6star_with_rewards(2, pulls=299, contracts=224, item_pity=10)
   # 已满 300 抽，赠送未领取且契约未花，零抽即可获得两份
   saved = AK.limited_up_6star_with_rewards(2, pulls=300, contracts=300, gift_claimed=False)
   assert saved[0] == 1
   # 已有另一名，只缺限定，下一抽就能领取赠送
   both = AK.limited_both_up_6star_with_rewards(pulls=299, owned_other=True)
   assert abs(both[1] - 1) < 1e-12

**指定干员补潜**　先按当前六星水位计算逐份自然出货分布，再用
``apply_fixed_rewards`` 计入赠送与兑换，见 :ref:`draw_rewards`。
从零进度获得六份当期限定的奖励位置为 ``[300, 300, 600, 900, 1200, 1500]``。
指定另一名当期 UP 时设 ``target="other"``，只计契约兑换。

``max_pulls`` 是新增抽数预算。指定预算后，各正份数分布都保留到该抽，
``tail_mass`` 为预算内尚未达标的概率。关闭兑换且省略预算时，先估算所需表长，
检查实际尾概率并覆盖待领赠送。结果保留到最后一个目标的未达成概率首次不超过 ``tail_tol`` 的抽次。

**集齐两个角色**　只计算自然抽取时，首名六星 UP 占六星的 70%，已有一名后，另一名占 35%。
计入赠送和兑换时，逐抽递推六星水位和两名干员的持有状态。赠送只补当期限定，
已持有限定时不增加种类。契约保留到足够补齐缺口时兑换。
从零进度开始，平均约 142.07 抽，最多 300 抽。

.. autofunction:: GGanalysis.games.arknights.gacha_model.limited_up_6star_with_rewards

.. autofunction:: GGanalysis.games.arknights.gacha_model.limited_both_up_6star_with_rewards

以下入口只计自然抽取，适合对比。绘图时若已经在模型内计入兑换，直接使用返回分布，
无需再设置 ``direct_exchange``。

.. automethod:: GGanalysis.games.arknights.gacha_model.limited_up_6star

.. automethod:: GGanalysis.games.arknights.gacha_model.limited_both_up_6star

五星模型
------------------------

`玩家数据分析 <https://www.bilibili.com/opus/735904330930978841>`_ 中的五星概率递增会受六星重置影响。
六星优先且重置五星进度。常规五星默认按长期目标间隔卷积，``calc_pull`` 可限制输出抽数。
``common_5star.joint(3, high_pity=50, item_pity=12)`` 从六星水位 50、五星水位 12
起算三名五星，见 :ref:`joint_pity_model`。
首十次特惠、联动五星选调及指定人选保障另计。

.. list-table:: 五星干员
   :header-rows: 1

   * - 目标
     - 占全部五星的比例
     - 入口
   * - 任意五星
     - 100%
     - ``common_5star``
   * - 单 UP
     - 50%
     - ``single_up_specific_5star``
   * - 双 UP 指定一人
     - 25%
     - ``dual_up_specific_5star``
   * - 三 UP 指定一人
     - 20%
     - ``triple_up_specific_5star``

自定义抽卡模型例子
------------------------

``AKDirectionalModel``、``AKHardPityModel`` 和 ``AKLimitModel`` 分别用于单次定向、
旧类型保底和等概率集齐。以下示例均只计算自然抽取。

**假设六星仅有三人且等概率，求集齐三人的抽数**

.. code:: python

    import GGanalysis.games.arknights as AK
    from GGanalysis.games.arknights.gacha_model import AKLimitModel, AKHardPityModel
    triple_up_specific_6star = AKLimitModel(AK.PITY_6STAR, 1, total_item_types=3, collect_item=3)
    dist = triple_up_specific_6star(item_pity=5) # （默认）期望集齐一轮，此前垫了5抽
    print('期望抽数为：{}'.format(dist.exp)) # 期望抽数为：188.63258247595024
    print('方差为：{}'.format(dist.var)) # 方差为：10416.175324956945
    print('100抽以内达成目标的概率为：{}%'.format(sum(dist[:100+1]) * 100)) # 100抽以内达成目标的概率为：16.390307170816875%

**定向寻访池获取特定六星干员**

.. code:: python

    import GGanalysis as gg
    import GGanalysis.games.arknights as AK
    from GGanalysis.games.arknights.gacha_model import AKLimitModel, AKHardPityModel
    # 六星100%概率，UP三个，故抽到目标UP六星的概率为1/3
    triple_up_specific_6star = gg.PityBernoulliModel(AK.PITY_6STAR, 1 / 3) # 尚未证实定向寻访是否存在类型硬保底机制，仅使用保底伯努利模型
    dist = triple_up_specific_6star(2) # 在定向寻访池期望抽到目标六星干员两次，此前没有垫抽
    print('期望抽数为：{}'.format(dist.exp)) # 期望抽数为：207.56732961125866

**双UP限定池获取特定权值提升的非UP六星干员**

    非UP六星干员在六星中占比采用下式计算
    
    .. math:: p = 0.3\frac{5}{5 * \text{secondary up number} + \text{others number}}
    
    其中 ``secondary up number`` 为权值提升的非UP六星干员数量， ``others number`` 为除了主要UP干员和权值提升的非UP六星干员，其他准许获取的六星干员的数量。

.. code:: python

    import GGanalysis as gg
    import GGanalysis.games.arknights as AK
    others = 71 # 假设除了主要UP干员和权值提升的非UP六星干员外，其他准许获取的六星干员的数量为71
    triple_second_up_specific_6star = gg.PityBernoulliModel(AK.PITY_6STAR, 0.3 / (5 * 3 + others) * 5) # 在当前卡池内，权值提升的非UP六星干员数量一般为3
    success_count = 3 # 期望抽到某个权值提升的非UP六星干员三次
    dist = triple_second_up_specific_6star(success_count, True) # `multi_dist` 为True表示以列表形式返回分布
    for i in range(1, success_count + 1):
        print(f"抽到第{i}个目标干员~期望抽数：{round(dist[i].exp, 2)}，方差：{round(dist[i].var, 2)}") # 结果保留两位小数

    # 抽到第1个目标干员~期望抽数：1983.42，方差：3890458.19
    # 抽到第2个目标干员~期望抽数：3966.84，方差：7780916.38
    # 抽到第3个目标干员~期望抽数：5950.26，方差：11671374.57

    # 不太建议计算非主要UP的干员的数据，分布会很长

**标准寻访-单UP池中集齐两种UP五星干员**

.. code:: python

    import GGanalysis.games.arknights as AK
    from GGanalysis.games.arknights.gacha_model import AKLimitModel, AKHardPityModel
    both_up_5star = AKLimitModel(AK.PITY_5STAR, 0.5, total_item_types=2, collect_item=2)
    dist = both_up_5star()  # 期望在轮换单UP池中抽到两个UP的五星干员，此前没有垫抽
    print('期望抽数为：{}'.format(dist.exp))  # 期望抽数为：63.03402819816313

**自定义带有类型硬保底的模型**

.. code:: python

    # 添加定向选调前已知存在类型硬保底的卡池为标准寻访中的单UP和双UP池，其它卡池暂无证据表明存在此机制，此处仅为演示如何定义此类模型，不能当做机制参考
    import GGanalysis as gg
    import GGanalysis.games.arknights as AK
    from GGanalysis.games.arknights.gacha_model import AKLimitModel, AKHardPityModel
    # 假设定向寻访池存在类型硬保底机制

    # 六星100%概率，UP三个，故抽到目标UP六星的概率为1/3
    triple_up_specific_6star_without_hard_pity = gg.PityBernoulliModel(AK.PITY_6STAR, 1 / 3) # 没有硬保底
    triple_up_specific_6star_has_hard_pity = AKHardPityModel(triple_up_specific_6star_without_hard_pity(1), gg.p2dist(AK.PITY_6STAR), type_pity_gap=200, item_types=3, up_rate=1, type_pull_shift=1) # 载入硬保底
    dist = triple_up_specific_6star_has_hard_pity(2) # 在定向寻访池期望抽到目标六星干员两次，此前没有垫抽
    print('期望抽数为：{}'.format(dist.exp)) # 期望抽数为：207.0218117279958
