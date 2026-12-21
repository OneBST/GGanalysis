白夜极光
========================

**理论模型**

常驻标准召集与限时召集
------------------------

六星基础率 2%，第 51 抽起每抽增加 2.5 个百分点，第 90 抽必出。
限时单 UP 召集中，六星有 50% 为 UP，连续两次未中后下个六星必为 UP。
五星及以下没有单独的循环保底，按星级从高到低分配剩余概率。
``common_5star``、``common_4star`` 和 ``common_3star`` 默认卷积长期目标间隔。
``.joint()`` 逐抽保留六星进度，见 :ref:`joint_pity_model`。

.. automethod:: GGanalysis.games.alchemy_stars.gacha_model.common_6star

.. automethod:: GGanalysis.games.alchemy_stars.gacha_model.up_6star
