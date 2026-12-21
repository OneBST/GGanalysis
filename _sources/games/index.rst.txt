支持的游戏
========================

抽卡模型按游戏分类。统计模型使用抽卡记录确定部分参数，理论模型按规则和给定参数计算。

* **统计模型**　原神、崩坏：星穹铁道、绝区零、鸣潮、无限暖暖、明日方舟、明日方舟：终末地。
* **理论模型**　白夜极光、碧蓝航线、蓝色星原：旅谣、蔚蓝档案、少女前线2：追放、崩坏3 第二部、异环、星布谷地、重返未来：1999、幻塔。

.. toctree::
   :maxdepth: 2
   :caption: 目录

   genshin_impact/index
   honkai_star_rail/index
   honkai_impact_3rd_v2/index
   arknights/index
   arknights_endfield/index
   zenless_zone_zero/index
   azur_lane/index
   wuthering_waves/index
   blue_archive/index
   tower_of_fantasy/index
   reverse_1999/index
   alchemy_stars/index
   girls_frontline2_exilium/index
   neverness_to_everness/index
   petit_planet/index
   azur_promilia/index
   infinity_nikki/index


生成概率图
------------------------

原神、明日方舟、少女前线2、鸣潮、白夜极光、重返未来：1999、蔚蓝档案、幻塔、崩坏：星穹铁道和异环
均可从游戏目录的 ``figure_plot`` 模块调用 ``draw_figures``。导入模块不生成文件。

.. code-block:: python

   from GGanalysis.games.wuthering_waves.figure_plot import draw_figures

   draw_figures(save_path="figure", dpi=200)
