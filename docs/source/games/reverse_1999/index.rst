重返未来：1999
========================

**理论模型**

五星及以下
------------------------

六星和五星优先，四星保底遇高星顺延。``common_5star`` 至 ``common_2star``
和 ``specific_up_5star`` 默认卷积长期目标间隔。首十抽的五星特惠另计。

``common_4star.joint(3, high_pity=50, item_pity=8)`` 从六星进度 50、四星进度 8
开始，精算三名四星的抽数分布，见 :ref:`joint_pity_model`。
``both_up_5star`` 计算两名不同 UP 五星的集齐时间，采用固定综合率。

六星与常驻图鉴
------------------------

``specific_standard_6star`` 计算指定常驻六星，``dual_up_specific_6star`` 计算自选双 UP
中的指定角色。按 11 名常驻六星等概率计算图鉴时，可以一次取得所有集齐进度的分布。

.. code-block:: python

   from GGanalysis.games import reverse_1999 as RV

   curves = RV.standard_character_collection(multi_dist=True, calc_pull=3800)
   print(curves[6].cdf[500])    # 500 抽内至少获得 6 个不同角色
   print(curves[11].tail_mass)  # 3800 抽后仍未集齐的概率
