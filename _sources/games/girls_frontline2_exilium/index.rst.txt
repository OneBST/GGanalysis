少女前线2：追放
========================

**理论模型**

常规采购和定向采购
------------------------

精英基础率 0.6%，从第 59 抽起每抽增加 4.7 个百分点，第 80 抽必出。
定向采购的精英人形有 50% 为 UP，未中后下一名精英必为 UP。

.. automethod:: GGanalysis.games.girls_frontline2_exilium.gacha_model.common_elite

.. automethod:: GGanalysis.games.girls_frontline2_exilium.gacha_model.up_elite

军备提升
------------------------

精英武器公示上限为 70 抽。模型前 50 抽每抽 0.7%，第 51 抽起每抽增加
5.3 个百分点，第 69 抽达到 100%。传入 ``item_pity=69`` 时下一抽也必出精英。
零进度平均 45.84 抽获得一把精英武器。
其中 75% 为 UP，歪后下把精英必为 UP。首把 UP 平均 57.31 抽，模型最多 138 抽。

.. automethod:: GGanalysis.games.girls_frontline2_exilium.gacha_model.weapon_elite

.. automethod:: GGanalysis.games.girls_frontline2_exilium.gacha_model.up_elite_weapon

标准物品
------------------------

人形池和军备池标准物品基础率分别为 6%、7%。精英不重置标准保底，
两者同抽到期时标准保底顺延。标准人形和武器均无 UP 组保底。
默认卷积长期目标间隔，``.joint()`` 从给定进度精算，见 :ref:`joint_pity_model`。

.. code-block:: python

   from GGanalysis.games.girls_frontline2_exilium import up_common_specific_weapon as weapon

   print(weapon().exp)                        # 长期相邻两把平均间隔 29.53 抽
   print(weapon.joint().exp)                  # 零进度首把平均 29.51 抽
   print(weapon.joint(3, high_pity=60, item_pity=8).cdf[100])
