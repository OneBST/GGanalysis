原神圣遗物模型
========================

``GenshinArtifact`` 计算单件圣遗物满级后的分数分布。
主词条从可选副词条里移除，剩余词条按权重无放回抽取。
初始三词条的圣遗物先补齐第四条，之后随机强化四次。初始四词条则强化五次。

.. code-block:: python

   from GGanalysis.games.genshin_impact import GenshinArtifact, GenshinDefinedArtifact

   flower = GenshinArtifact(type="flower", stats_score={"cr": 1, "cd": 1})
   print(flower.score_dist.exp)                # 双暴平均分
   best = flower.repeat(100, p=1)              # 已知全是生之花，取其中最高分
   defined = GenshinDefinedArtifact("flower", "hp", ["cr", "cd"])

``GenshinDefinedArtifact`` 固定两条副词条，另外两条按剩余权重抽取。
强化时选中两条合计至少命中两次。``GenshinArtifactSet`` 用于整套评分和散件搭配。

与 :doc:`../honkai_star_rail/relic_models` 共用组合与强化算法。
评分缓存按权重值、词条档位和倍率区分。传入筛选器时，过滤掉的概率不会分配给其余组合。
