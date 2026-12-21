快速可视化
========================

花费分布与累计概率
---------------------------------------------

``plot_distribution`` 返回一张双图。上图表示恰好在第几抽达成目标，下图表示给定抽数内达成的概率。
只需要其中一张时，用 ``plot_pmf`` 或 ``plot_cdf``。

.. code-block:: python

    from matplotlib import pyplot as plt
    import GGanalysis.games.genshin_impact as GI
    from GGanalysis.gacha_plot import plot_distribution, save_figure

    # 两个卡池分别从零进度开始，花费独立。
    dist = GI.up_5star_character(1) * GI.up_5star_ep_weapon(1)
    fig = plot_distribution(dist, title="原神获取指定 UP 角色与定轨武器", item_name="角色与武器")
    save_figure(fig, "figure", "角色与武器.png", dpi=200)
    plt.close(fig)

多目标分位图
---------------------------------------------

``plot_quantiles`` 接收从第 0 份开始的一组分布。横轴为达成概率，纵轴为所需抽数。
用 ``mark_func`` 将份数换成命座、精炼等游戏内名称。

.. code-block:: python

    from GGanalysis.gacha_plot import plot_cdf, plot_quantiles

    curves = GI.up_5star_character(3, multi_dist=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    plot_cdf(curves[1], ax=left, title="首次获得 UP 角色")
    plot_quantiles(curves, ax=right, title="不同命座所需抽数",
                   item_name="UP 角色", mark_func=lambda n: f"{n-1}命")
    plt.show()

支持 :ref:`model_pull_budget` 的模型可直接传入 ``calc_pull``，绘图时默认显示到计算末项。
联合模型用 ``joint(max_steps=600, tail_tol=0)`` 精算前 600 抽，保留完整期望。
绘图参数 ``max_pull`` 只限制显示范围，包含指定的最后一抽。无固定上限时传 ``is_finite=False``。
仅首份有硬保底的多目标图传 ``finite_count=1``。圆点表示已到上限，三角表示曲线仍有后续。

保存与批量出图
---------------------------------------------

单图函数返回 ``Figure``，可以继续添加标注。传 ``ax`` 复用一个坐标轴，双图传 ``axes`` 复用两个。
``save_figure`` 按文件名保存 PNG、SVG 或 PDF，并返回路径。批量绘图见 :doc:`../games/index`。

.. automodule:: GGanalysis.gacha_plot
   :members: plot_pmf, plot_cdf, plot_distribution, plot_quantiles, plot_cost_distribution

.. autofunction:: GGanalysis.plot_tools.save_figure

.. autofunction:: GGanalysis.plot_tools.export_figure
