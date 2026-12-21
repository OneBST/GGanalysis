蓝色星原：旅谣
========================

**理论模型**

规则与模型口径
------------------------

角色和灵子的五星基础率分别为 0.8% 和 1.2%，从第 71 和 61 抽起升率。
前十次升率每抽增加 2 个百分点，之后每抽增加 8 个百分点，第 90 和 80 抽必出。
限定五星不歪。出五星同时重置四星和五星进度。

四星基础率 6%，第 10 抽保四星或以上，实际四星率为 ``min(p4, 1-p5)``。
角色池两名 UP、灵子池三件 UP 均分四星的 50%。指定单件分别占四星的 1/4、1/6，歪后不保 UP。

参考：`官方前瞻 <https://www.taptap.cn/moment/872553435289881404>`_；
`测试期四星描述 <https://www.taptap.cn/moment/851603327249550341>`_。
后者为测试版本证据，不当作公测最终规则。

长期十连多金
------------------------

复用 ``GGanalysis.markov.stationary_item_count_distribution``，起点按长期
稳态混合，返回一个固定十连组中恰好k个五星的概率。非重叠十连组中该事件
的平均抽数间隔为 ``10 / probability[k]``，包含零概率时的无穷大结果。

.. code-block:: python

   from GGanalysis.games.azur_promilia import five_star_count_report

   result = five_star_count_report('character')
   print(result['probability'][2])
   print(result['mean_pull_interval'][2])

命令行：``python -m GGanalysis.games.azur_promilia.multi_item_in10_pulls``。

四星综合概率与长期期望
------------------------

``four_star_statistics`` 使用 ``PriorityPityChain`` 处理五星对四星的挤占及重置。
指定UP的长期综合概率等于四星综合概率乘该目标占全部四星的比例，长期每个
目标的平均抽数是此概率的倒数。这里不需要先求完整分布，也不要求相邻间隔IID。
若要从零开始的首获期望，应使用下方的等待分布接口。

.. code-block:: python

   from GGanalysis.games.azur_promilia import four_star_statistics

   # 例：UP合计50%，两个UP均分。具体池必须核对这两个参数。
   stats = four_star_statistics('character', up_share=0.5, up_item_count=2)
   print(stats['four_star_rate'])
   print(stats['specific_up_four_star_mean_interval'])

命令行：``python -m GGanalysis.games.azur_promilia.stationary_p``。

首次、重访与五星前获得概率
--------------------------------

.. code-block:: python

   from GGanalysis.games.azur_promilia import (
       four_star_waiting_distribution, four_star_before_five_star_probability,
   )

   first = four_star_waiting_distribution('character', target_share=0.25)
   recurrent = four_star_waiting_distribution(
       'character', target_share=0.25, start='after_target', max_steps=1000,
   )
   print(first.exp, recurrent.exp, recurrent.tail_mass)
   print(four_star_before_five_star_probability('character', target_share=0.25))

等待PMF按指定max_steps截断，tail_mass保留尾部，exp与var由吸收链方程
计算完整矩。``after_target`` 按目标命中加权的稳态起点计算相邻获得间隔；
``zero`` 使用给定五星/四星进度，二者不能混同。非目标四星照常重置四星计数。
五星前获得概率按竞争吸收计算，不能将两个边缘分布当成独立过程相乘。

多份四星
------------------------

``common_4star``、``up_4star_specific_character`` 分别计算角色池任意四星和指定 UP。
灵子池对应 ``common_4star_weapon``、``up_4star_specific_weapon``。
默认卷积长期目标间隔，``.joint()`` 保留每次出货后的五星进度，见 :ref:`joint_pity_model`。

API
------------------------

.. automodule:: GGanalysis.games.azur_promilia.analysis_tools
   :members:
