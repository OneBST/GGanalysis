蓝色星原：旅谣
========================

规则与模型口径
------------------------

五星模型采用2026-11-20公测前瞻整理：角色基础0.8%，第71抽起前十抽
每抽增加2个百分点，之后每抽增加8个百分点，第90抽保底；灵子基础1.2%，
第61抽起同样两段递增，第80抽保底。限定五星不歪，出五星重置本池计数。

四星统计默认采用用户指定的工作模型：基础6%，连续9抽未获四星或以上时，
下抽在五星判定后的剩余概率中获得四星。五星优先于四星。获得五星会重置四星保底计数，此规则已由作者于2026-11-29确认。
四星基础概率按无条件概率解释，实际概率为 ``min(p4, 1-p5)``。
本期公测限定角色池按2名UP四星、限定灵子池按3件UP四星计算。两池UP组合计占四星出货的50%，假设组内均分时，指定目标分别占全部四星的1/4与1/6。其他期次应核对当期名单。本工具的目标
分类假设是独立抽签、没有额外UP保底，不能据此宣称全部公测细则已确认。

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

兼容性
------------------------

原 ``common_4star``、``up_4star_specific_character`` 等PityBernoulli入口仍保留，
这些是忽略五星影响的旧近似。新统计和文案应调用本页接口。
``stationary_p.exact_four_star_rate`` 的旧默认 ``reset_by_five_star=False``
为三测反推脚本保留；新接口均默认True。

API
------------------------

.. automodule:: GGanalysis.games.azur_promilia.analysis_tools
   :members:
