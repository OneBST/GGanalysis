崩坏3 第二部
========================

**理论模型**

角色补给
------------------------

``s_character`` 计算 7.3 起角色补给中获得当期 S 级角色的抽数。
采用基础出率 0.72%、第 90 抽必出的简化保底表 ``PITY_S``。
每次出 S 后重新累计，``item_pity`` 只影响第一张。

.. code-block:: python

   from GGanalysis.games.honkai_impact_3rd_v2 import s_character

   assert s_character(item_pity=89)[1] == 1
   mean, variance = s_character.moments(2, item_pity=40)

装备补给、协同补给和碎片兑换另计。
