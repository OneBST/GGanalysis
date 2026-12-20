.. GGanalysis documentation master file, created by
   sphinx-quickstart on Tue Mar 28 21:50:04 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

欢迎使用 GGanalysis 工具包!
======================================

GGanalysis 是一个概率计算工具包，主要用于解决各类游戏抽卡概率计算问题。

对于计算获取抽卡游戏中的某物品概率，工具包提供快速而便捷的抽卡游戏概率计算模块，既可以调用预设好的抽卡概率计算模型，也可以方便的为新游戏自定义模型。
同时，工具包也提供和抽卡概率计算模型配套的画图程序。

GGanalysis 也提供计算极端情况发生的平均回归时、计算广义 CouponCollection 问题概率、计算多种道具耦合、类似原神圣遗物这样的道具的线性加权打分分布计算。

.. admonition:: **工具包的名字是怎么起的？**
   :class: note
   
   GGanalysis 名称中的 GG 可以理解为 Gacha Game，也可以理解为 Good Game，也可以认为代表了构建这个包的初衷是为了分析 Genshin Gacha。
   至于 analysis ，就只是单纯的分析啦！

.. toctree::
   :maxdepth: 2
   :caption: 上手文档

   start_using/index
   reference_manual/index

.. toctree::
   :maxdepth: 2
   :caption: 具体游戏支持

   games/index

.. toctree::
   :maxdepth: 2
   :caption: 抽卡导论

   introduction_to_gacha/index

.. toctree::
   :maxdepth: 2
   :caption: 参与开发

   development
   model_and_plot_plan

.. Indices and tables
.. ==================

.. * :ref:`genindex`
.. * :ref:`modindex`
.. * :ref:`search`
