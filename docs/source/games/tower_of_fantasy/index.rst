幻塔
========================

**理论模型**

本模块计算国服正式服武器和意志的订购抽数。依据
`6.6 正式服公告 <https://ht.wanmei.com/news/gamebroad/20261215/265575.html>`__
及 `当期限定订购说明 <https://www.taptap.cn/moment/877522963966984337>`__，
限定池抽到 SSR 后有 50% 概率命中当期 UP。每抽额外获一枚对应兑换币。

.. list-table::
   :header-rows: 1

   * - 目标
     - 非保底 SSR 概率
     - 周期
     - 兑换单价
     - 任意 SSR / 限定 UP
   * - 武器
     - 0.75%
     - 80 抽
     - 120 铸金
     - ``common_ssr_weapon`` / ``up_ssr_weapon``
   * - 意志
     - 1.7%
     - 40 抽
     - 80 晶片
     - ``common_ssr_matrix`` / ``up_ssr_matrix``

自然抽取
--------

以上四个入口仅计自然出货。``item_pity`` 是本周期已经抽过的次数，提前出 SSR
仍按原周期前进。常驻与限定分开计数。限定的进度可顺延到下一期，
活动结束后兑换币按规则转成常驻货币。模型按每次 SSR 独立判定是否 UP 计算。

.. code-block:: python

   import GGanalysis.games.tower_of_fantasy as tof

   print(tof.common_ssr_weapon(item_pity=79)[1])   # 下一抽必出 SSR
   print(tof.up_ssr_weapon().cdf[80])             # 约 62.84%
   print(tof.up_ssr_matrix.item_num_dist(40)[0]) # 首周期未中 UP 意志的概率
   mean, var = tof.up_ssr_weapon.moments(7, item_pity=12)
   d = tof.up_ssr_weapon(7, item_pity=12, max_pulls=400)
   assert abs(d.exp - mean) < 1e-8
   d.validate()  # tail_mass 含 400 抽后仍未抽到七份的质量

``HitProcess`` 记录每次命中后的周期位置。任意起点经过整周期都只遇到一次保底，
若整周期未命中目标，位置会回到原点。因此可用 ``StateKernel`` 组合条件于周期内命中的
花费和结束位置，再用负二项分布补回各次命中前跳过的空周期数。

SR 武器
----------

``common_sr_weapon`` 计算任意 SR 武器，默认卷积长期相邻间隔。SSR 重置 SR 进度，
提前出 SSR 仍按原周期前进。``common_sr_weapon.joint(3, high_pity=72, item_pity=6)``
从 SSR 周期已过 72 抽、SR 已垫 6 抽开始精算三把 SR，见 :ref:`joint_pity_model`。

兑换与套装
----------

``balance`` 只填本期能买到目标的余额。6.6 的十二个自选 UP 共用百炼铸金、
熵增晶片，六个自选复刻使用回火铸金、超频晶片。两组分开记账。
常驻指定武器须已解锁，调用时通过 ``target_share`` 给出目标占 SSR 的概率。

.. code-block:: python

   import GGanalysis.games.tower_of_fantasy as tof

   first = tof.weapon_with_exchange(balance=60+60)  # 同组通用铸金
   assert first[0] == 1
   weapons = tof.weapon_with_exchange(7, multi_dist=True, sr_maxed=True)
   print(weapons[1].exp, weapons[7].exp)
   print(tof.matrix_with_exchange(4).exp)  # 任意四件，允许重复部位
   suit = tof.matrix_set(0, owned=(1, 0, 0, 0), balance=12, ban=True)
   print(suit.exp, suit.metadata["overflow"][0])  # 还需抽数的均值及无溢出概率

武器按自然抽取和兑换合计达标，同一抽可获得两份。默认只计每抽一币。
套装按四个部位分别补缺，先抽取，够换齐时一次兑换。
`意志封禁 <https://ht.wanmei.com/news/gamebroad/20230110/241693.html>`__
开放时可设 ``ban=True``，每抽前封禁持有最多的一个部位。
``weapon_box=True`` 假定已用 50 武器铸金备好一个可自选部位的箱子，
只计后续意志抽数。是否提供箱子、封禁和足够兑换次数以活动商店为准。

与 2023 年专栏对照
------------------

与 `《幻塔抽卡系统解析》 <https://www.bilibili.com/opus/749098848462307347>`__
同取零进度、零持有，意志计晶片兑换，不使用武器铸金箱。下表按列出的目标顺序给出平均抽数。

.. list-table::
   :header-rows: 1

   * - 目标
     - 旧表
     - 本模型
     - 最大绝对差
   * - 限定武器 1～7 份
     - 79.23、125.34、179.10、231.63、283.51、335.26、387.15
     - 79.258、125.368、179.124、231.633、283.508、335.262、387.154
     - 约 0.028 抽
   * - 全 0～3 星意志，无封禁
     - 153.3、274.0、392.7、510.9
     - 153.438、274.037、392.678、510.906
     - 约 0.138 抽
   * - 全 0～3 星意志，动态封禁
     - 141.2、257.3、375.7、495.1
     - 141.329、257.339、375.658、495.113
     - 约 0.129 抽

武器对照采用 SR 全满、SSR 同时重置 SR、歪出 SSR 无额外返还。
旧文未完整列出代码参数，以上为重建假设。SR 返还、意志部位等概率和封禁策略
都可影响结果。逐抽计数、独立维护铸金与背包以及带部位编号的递推均与模型核对。

API
---

.. autoclass:: GGanalysis.games.tower_of_fantasy.FixedPityModel
   :members:
   :special-members: __call__

.. autofunction:: GGanalysis.games.tower_of_fantasy.weapon_with_exchange

.. autofunction:: GGanalysis.games.tower_of_fantasy.matrix_with_exchange

.. autofunction:: GGanalysis.games.tower_of_fantasy.matrix_set
