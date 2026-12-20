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

邦布频段
------------------------

邦布与音擎使用相同的星级概率表，分别累计保底。S 级基础率 1%，
第 65 抽起每抽增加 6 个百分点，最多 80 抽获得所选邦布。A 级基础率 15%。

.. automethod:: GGanalysis.games.zenless_zone_zero.gacha_model.bangboo_5star
