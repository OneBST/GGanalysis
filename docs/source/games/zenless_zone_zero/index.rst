绝区零抽卡模型
========================

**统计模型**

S 级会重置 A 级保底。代理人、音擎和邦布的 A 级模型默认卷积长期目标间隔。
``.joint()`` 逐抽保留 S、A 两项进度，见 :ref:`joint_pity_model`。

常驻池连续两个 S 级或四个 A 级都是同一类别时，下一个同级信号更偏向另一类别。

参数意义
------------------------

    - ``item_num`` 为目标件数，默认 1

    - ``multi_dist=True`` 返回从零件到目标件数的分布列表

    - ``item_pity`` 道具保底状态，通俗的叫法为水位、垫抽

    - ``up_pity`` UP道具保底状态，设为 1 即为玩家所说的大保底

基本模型
------------------------

**角色池及常驻池获得S级道具的模型**

.. automethod:: GGanalysis.games.zenless_zone_zero.gacha_model.common_5star

.. list-table:: A 级目标
   :header-rows: 1
   :widths: 24 30 46

   * - 卡池
     - 目标
     - 入口
   * - 独家频段与常驻
     - 任意 A 级
     - ``common_4star``
   * - 独家频段
     - 任意 UP A 级代理人
     - ``up_4star_character``
   * - 独家频段
     - 指定 UP A 级代理人
     - ``up_4star_specific_character``
   * - 音擎频段
     - 任意 A 级
     - ``common_4star_weapon``
   * - 音擎频段
     - 任意 UP A 级音擎
     - ``up_4star_weapon``
   * - 音擎频段
     - 指定 UP A 级音擎
     - ``up_4star_specific_weapon``
   * - 邦布频段
     - 任意 A 级邦布
     - ``bangboo_4star``

角色池模型
------------------------

**角色池获得UPS级角色的模型**

.. automethod:: GGanalysis.games.zenless_zone_zero.gacha_model.up_5star_character

.. code:: python

    import GGanalysis.games.zenless_zone_zero as SR
    # 绝区零角色池的计算
    print('角色池在垫了20抽，有大保底的情况下抽3个UPS级抽数的分布')
    dist_c = SR.up_5star_character(item_num=3, item_pity=20, up_pity=1)
    print('期望为', dist_c.exp, '方差为', dist_c.var, '分布为', dist_c.dist)

武器池模型
------------------------

**武器池获得S级武器的模型**

.. automethod:: GGanalysis.games.zenless_zone_zero.gacha_model.common_5star_weapon

**武器池获得UPS级武器的模型**

.. automethod:: GGanalysis.games.zenless_zone_zero.gacha_model.up_5star_weapon

自选复刻
------------------------

``pick_up_5star_character`` 和 ``pick_up_5star_weapon`` 的首个 S 必出自选目标，
第二个 S 才使用原有的大保底。``first_ten_discount=True`` 按首十连花 8 盘、
后续单抽计费。一次十连内获得多个目标只支付一次首十连费用。

.. code-block:: python

   from GGanalysis.games.zenless_zone_zero import common_4star, pick_up_5star_weapon
   from GGanalysis.games.zenless_zone_zero.case_pull_expectation import calc_pickup_pool_cycle_exp

   print(common_4star.chain.item_num_dist(1, 10)[0])  # 长期十连没有 A 级的概率约 3.95%
   pulls, items = calc_pickup_pool_cycle_exp(pick_up_5star_weapon)

每期先十连、未出 S 就单抽到出 S，保留下期垫抽和大保底。
长期每期角色池平均实抽 62.40 次，音擎池 50.11 次，折扣后的母带消耗再减 2。

邦布频段
------------------------

邦布与音擎使用相同的星级概率表，分别累计保底。S 级基础率 1%，
第 65 抽起每抽增加 6 个百分点，最多 80 抽获得所选邦布。A 级基础率 15%。

.. automethod:: GGanalysis.games.zenless_zone_zero.gacha_model.bangboo_5star
