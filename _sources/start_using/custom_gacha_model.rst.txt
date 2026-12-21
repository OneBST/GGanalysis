自定义抽卡模型
========================

假设前 3 抽每抽有 10% 概率获得道具，第 4 抽升至 60%，第 5 抽必出。
每次出货后保底重置，并从 5 种道具里独立等概率选一种。求获得指定道具需要多少抽。

使用现成模型
-----------------------------

用 :class:`~GGanalysis.PityBernoulliModel` 将保底表与指定道具的命中率组合。
``item_pity=2`` 表示已连续两抽未出道具。

.. code-block:: python

   import GGanalysis as gg

   pity = [0, 0.1, 0.1, 0.1, 0.6, 1]
   model = gg.PityBernoulliModel(pity, 1/5)
   dist = model(item_pity=2)
   print(dist.exp, dist.cdf[20])  # 平均还需多少抽，20 抽内获得的概率

组合抽卡层
-----------------------------

同一规则也可以用 :class:`~GGanalysis.CommonGachaModel` 实现。
按从底到顶的顺序添加层，``_build_parameter_list`` 为每层返回一个关键字参数字典。
垫抽只传给保底层，伯努利层使用空字典。

.. code-block:: python

   import GGanalysis as gg

   class MyModel(gg.CommonGachaModel):
       def __init__(self, pity, p):
           super().__init__()
           self.layers = [gg.PityLayer(pity), gg.BernoulliLayer(p)]

       def _build_parameter_list(self, item_pity: int = 0) -> list[dict]:
           return [{'item_pity': item_pity}, {}]

   model = MyModel([0, 0.1, 0.1, 0.1, 0.6, 1], 1/5)
   dist = model(item_num=2, item_pity=2)

模型先计算首件条件分布，再与后续独立重置周期卷积。
如果命中后仍继承计数器或位置，见 :doc:`stateful_models`。
更多模型见 :doc:`../reference_manual/basic_models` 和 :doc:`../reference_manual/gacha_layers`。
