崩坏：星穹铁道遗器模型
========================

``StarRailRelic`` 计算一件五星遗器强化至满级的分数分布。
主词条评分通过 ``main_stat_score`` 指定，副词条评分通过 ``stats_score`` 指定。
每条副词条的初始值和单次强化均使用 8、9、10 三档。

.. code-block:: python

   from GGanalysis.games.honkai_star_rail import StarRailRelic

   hands = StarRailRelic(type="hands", stats_score={"cr": 1, "cd": 1})
   print(hands.score_dist.exp)
   best = hands.repeat(100, p=1)

``StarRailCavernRelics`` 和 ``StarRailPlanarOrnaments`` 分别计算四件套和位面饰品。
与 :doc:`../genshin_impact/artifact_models` 共用副词条无放回抽取和强化算法，
各自使用本游戏的主副词条权重、档位和初始四词条概率。
