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
