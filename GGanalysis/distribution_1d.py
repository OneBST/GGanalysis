from __future__ import annotations

from typing import Iterable, Iterator, Sequence, Union
from itertools import groupby
from typing import Callable as _Callable
import numpy as np
from collections import OrderedDict
from importlib import import_module as _import_module


# 仅公开本模块提供的分布工具；仅导入分布类时不加载 SciPy。
__all__ = [
    'linear_p_increase', 'calc_expectation', 'calc_variance', 'dist_squeeze',
    'dist2cdf', 'cdf2dist', 'p2dist', 'dist2p', 'p2exp', 'p2var', 'pad_zero',
    'prob_a_greater_than_b', 'cut_dist', 'calc_item_num_dist',
    'apply_fixed_rewards', 'apply_random_rewards',
    'independent_item_num_dist', 'calc_bernoulli_obtain', 'accurate_conv', 'FiniteDist',
]
_SCIPY_EXPORTS = {
    'convolve': 'scipy.signal', 'lfilter': 'scipy.signal',
    'irfft': 'scipy.fft', 'next_fast_len': 'scipy.fft', 'rfft': 'scipy.fft',
}


def _load_scipy(name: str) -> _Callable:
    '''首次使用时取得原始 SciPy 函数并缓存，不改变算法选择或函数身份。'''
    if name not in globals():
        globals()[name] = getattr(_import_module(_SCIPY_EXPORTS[name]), name)
    return globals()[name]


def __getattr__(name: str) -> object:
    if name in _SCIPY_EXPORTS:
        return _load_scipy(name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def _convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """短实数序列直接卷积，较大问题交给 SciPy 自动选择算法。"""
    if a.size * b.size <= 512 * 512:
        return np.convolve(a, b)
    values = _load_scipy('convolve')(a, b)
    if a.min() >= 0 and b.min() >= 0:
        if values.min() < 0:
            _clip_fft_roundoff(values)
        # 只清除由输入两端的零确定不可能出现的项，保留区间内的微小正概率。
        if a[0] == 0 or b[0] == 0:
            values[:np.argmax(a > 0) + np.argmax(b > 0)] = 0
        if a[-1] == 0 or b[-1] == 0:
            zeros = np.argmax(a[::-1] > 0) + np.argmax(b[::-1] > 0)
            values[len(values) - zeros:] = 0
    return values


def _clip_fft_roundoff(values: np.ndarray, atol: float = 1e-14, rtol: float = 1e-12) -> None:
    """原地消除非负序列的负舍入误差，不改变正系数或重新归一化。"""
    minimum = float(values.min())
    tolerance = atol + rtol * max(1., float(np.max(np.abs(values))))
    if minimum < -tolerance:
        raise FloatingPointError(
            f'FFT produced a negative probability {minimum:.3e} (tolerance {tolerance:.3e}).'
        )
    np.maximum(values, 0., out=values)


def _irfft_probability(
    spectrum: np.ndarray,
    size: int,
    *,
    atol: float = 1e-14,
    rtol: float = 1e-12,
) -> np.ndarray:
    '''将 ``rfft`` 频域值安全地变回实数概率系数。

    ``irfft`` 直接返回实数。这里只额外检查 DC/Nyquist 边界、有限值和
    非负性；容差内的微小负值视为舍入误差并裁剪为 0，明显负值则报错。
    '''
    spectrum = np.asarray(spectrum)
    if size <= 0 or spectrum.ndim != 1:
        raise ValueError('size must be positive and spectrum must be one-dimensional.')
    expected_spectrum_size = size // 2 + 1
    if len(spectrum) != expected_spectrum_size:
        raise ValueError(
            f'spectrum length must be {expected_spectrum_size} for real output size {size}.'
        )
    if not np.all(np.isfinite(spectrum)):
        raise FloatingPointError('FFT spectrum contains NaN or infinity.')

    spectrum_scale = max(1.0, float(np.max(np.abs(spectrum))))
    spectrum_tolerance = float(atol + rtol * spectrum_scale)
    boundary_imag = [abs(float(spectrum[0].imag))]
    if size % 2 == 0:
        boundary_imag.append(abs(float(spectrum[-1].imag)))
    max_boundary_imag = max(boundary_imag)
    if max_boundary_imag > spectrum_tolerance:
        raise FloatingPointError(
            f'rFFT boundary has imaginary residual {max_boundary_imag:.3e} '
            f'(tolerance {spectrum_tolerance:.3e}).'
        )

    values = np.asarray(_load_scipy('irfft')(spectrum, n=size), dtype=float)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError('inverse rFFT contains NaN or infinity.')
    _clip_fft_roundoff(values, atol, rtol)
    return values


def _fft_probability_converged(
    values: np.ndarray,
    previous: np.ndarray | None,
    expected_exp: float,
    expected_mass: float,
    tolerance: float,
) -> tuple[bool, tuple[float, float, float]]:
    '''同时检查期望、质量和相邻 FFT 长度公共前缀是否收敛。'''
    expectation = float(np.dot(np.arange(len(values)), values))
    expectation_error = abs(expectation - expected_exp) / max(1.0, abs(expected_exp))
    mass_error = abs(float(np.sum(values)) - expected_mass) / max(1.0, abs(expected_mass))
    prefix_error = float('inf')
    if previous is not None:
        prefix_error = float(np.sum(np.abs(previous - values[:len(previous)])))
    errors = expectation_error, mass_error, prefix_error
    return previous is not None and max(errors) <= tolerance, errors

def linear_p_increase(base_p: float = 0.01, pity_begin: int = 100, step: float = 1,
                      hard_pity: int | None = None, *, max_pull: int | None = None) -> np.ndarray:
    """生成线性升率表，第 0 项占位。表长和硬保底可分别设置。

    从第 ``pity_begin`` 抽起，在 ``base_p`` 上每抽增加 ``step``，最高 100%。
    ``max_pull`` 只指定最后列出的抽次，省略时取硬保底位置或 100。
    仅显式设置 ``hard_pity`` 时，从该抽起强制命中。返回长度为
    ``max_pull + 1`` 的条件概率表。
    """
    if max_pull is None:
        max_pull = 100 if hard_pity is None else hard_pity
    if hard_pity is not None and hard_pity < 1:
        raise ValueError("硬保底从第 1 抽起算")
    p = np.zeros(max_pull + 1)
    steps = np.maximum(np.arange(1, max_pull + 1) - pity_begin + 1, 0)
    p[1:] = np.minimum(base_p + steps * step, 1)
    if hard_pity is not None:
        p[hard_pity:] = 1
    return p

def calc_expectation(dist: Union['FiniteDist', list, np.ndarray]) -> float:
    '''
    计算离散分布列的期望
    '''
    if isinstance(dist, FiniteDist):
        dist = dist.dist
    else:
        dist = np.asarray(dist)
    x = np.arange(len(dist))
    return float(np.dot(x, dist))

def calc_variance(dist: Union['FiniteDist', list, np.ndarray]) -> float:
    '''
    计算归一化离散分布的方差，使用中心化公式避免大均值下的相消误差。
    '''
    if isinstance(dist, FiniteDist):
        dist = dist.dist
    else:
        dist = np.asarray(dist)
    x = np.arange(dist.size, dtype=np.float64)
    ex = float(np.dot(x, dist))
    return float(np.dot((x - ex) ** 2, dist))

def dist_squeeze(dist: Union['FiniteDist', np.ndarray], squeeze_factor) -> 'FiniteDist':
    '''
    按照 squeeze_factor 对分布进行倍数压缩，将压缩部分和存在一起
    '''
    if squeeze_factor <= 0:
        raise ValueError("k must be >= 1")

    # 取底层 1D 数组视图（不修改它）
    arr = dist.dist if isinstance(dist, FiniteDist) else np.asarray(dist)
    arr = np.asarray(arr, dtype=np.float64).ravel()  # 可能拷贝，但不会改原对象

    if arr.size == 0:
        return FiniteDist([1.0])

    tail = arr[1:]
    n = tail.size
    m_full = n // squeeze_factor
    rem = n - m_full * squeeze_factor

    out_len = 1 + m_full + (1 if rem else 0)
    out = np.empty(out_len, dtype=np.float64)
    out[0] = float(arr[0])

    # 完整块部分 reshape + sum
    if m_full:
        out[1:1 + m_full] = tail[:m_full * squeeze_factor].reshape(m_full, squeeze_factor).sum(axis=1)
    # 不足块部分单独求和
    if rem:
        out[-1] = float(tail[m_full * squeeze_factor:].sum())
    tail_mass = dist.tail_mass if isinstance(dist, FiniteDist) else None
    return FiniteDist(out, tail_mass=tail_mass, trim_tail_zeros=not tail_mass)

def dist2cdf(dist: Union[np.ndarray, 'FiniteDist']) -> np.ndarray:
    '''
    将分布转为cdf
    '''
    if isinstance(dist, FiniteDist):
        return np.cumsum(dist.dist)
    return np.cumsum(dist)

def cdf2dist(cdf: np.ndarray) -> 'FiniteDist':
    '''
    将cdf转化为分布
    '''
    return FiniteDist.from_cdf(cdf)

def p2dist(pity_p: Union[list, np.ndarray]) -> 'FiniteDist':
    '''
    将保底概率参数转化为分布列
    '''
    return FiniteDist.from_pity_p(pity_p)

def dist2p(dist: Union[np.ndarray, 'FiniteDist']) -> np.ndarray:
    '''
    将分布转换为条件概率表。已知的截断尾质量也计入尚未成功的概率。
    '''
    tail = (dist.tail_mass or 0.0) if isinstance(dist, FiniteDist) else 0.0
    if isinstance(dist, FiniteDist):
        dist = dist.dist
    dist = np.asarray(dist, dtype=float)
    left_p = np.cumsum(dist[::-1])[::-1] + tail
    return np.divide(dist, left_p, where=left_p!=0, out=np.zeros_like(dist))

def p2exp(pity_p: Union[list, np.ndarray]) -> float:
    '''
    对于列表，认为是概率提升表，返回对应分布期望
    '''
    return calc_expectation(p2dist(pity_p))

def p2var(pity_p: Union[list, np.ndarray]) -> float:
    '''
    对于列表，认为是概率提升表，返回对应分布方差
    '''
    return calc_variance(p2dist(pity_p))

def pad_zero(dist:np.ndarray, target_len) -> np.ndarray:
    '''
    给 numpy 数组末尾补零至指定长度
    '''
    if target_len <= len(dist):
        return dist
    return np.pad(dist, (0, target_len-len(dist)), 'constant', constant_values=0)

def prob_a_greater_than_b(a: Union['FiniteDist', np.ndarray], b: Union['FiniteDist', np.ndarray]) -> float:
    '''计算分布采样时a>b的概率'''
    max_len = max(len(a), len(b))
    b = pad_zero(b[:], max_len)
    a = pad_zero(a[:], max_len)
    prob = np.sum(a[1:] * np.cumsum(b)[:-1])
    return prob

def cut_dist(dist: Union[np.ndarray, 'FiniteDist'], cut_pos) -> np.ndarray:
    '''
    给定前 cut_pos 次未命中，返回此后等待时间的数组。
    FiniteDist 已知的表外质量参与条件化，不分摊到表内。
    '''
    if cut_pos == 0:
        return dist
    return _conditional_wait(dist, cut_pos).dist.copy()


def _conditional_wait(dist: Union[np.ndarray, 'FiniteDist'], cut_pos: int) -> 'FiniteDist':
    """以剩余质量作分母，避免深保底时 1-CDF 的消减误差。"""
    if cut_pos == 0 and isinstance(dist, FiniteDist):
        return FiniteDist(dist, exp=dist.exp, var=dist.var, tail_mass=dist.tail_mass,
                          metadata=dist.metadata, trim_tail_zeros=False)
    if not 0 <= cut_pos < len(dist):
        raise ValueError('垫抽数超过了等待分布的范围')
    values = np.array(dist[cut_pos:], dtype=float, copy=True)
    values[0] = 0
    tail = dist.tail_mass if isinstance(dist, FiniteDist) else None
    remaining = values.sum() + (tail or 0.0)
    if remaining == 0:
        raise ValueError('该垫抽状态不可达')
    return FiniteDist(values / remaining, tail_mass=None if tail is None else tail / remaining,
                      trim_tail_zeros=False)


def _cost_prefix(dist: 'FiniteDist', length: int) -> 'FiniteDist':
    """保留给定长度的等待概率表和完整矩，丢弃的系数累加到已知尾质量。"""
    p = dist.dist
    tail = float(p[length:].sum()) + (dist.tail_mass or 0.)
    return FiniteDist(pad_zero(p[:length], length), trim_tail_zeros=False, tail_mass=tail,
                      exp=dist.exp, var=dist.var)


def apply_fixed_rewards(
    dists: list[FiniteDist], positions: Iterable[int], *, finite_count: int | None = None,
) -> list[FiniteDist]:
    """在指定抽次各赠送一份目标，返回计入赠送后的逐份花费分布。

    Parameters
    ----------
    dists
        从第 0 份开始的自然获取分布，通常由模型的 multi_dist=True 得到。
        第 0 份为 FiniteDist.delta(0)。各份等待时间可以相关。
    positions
        从当前进度起的新增抽数，按非递减顺序排列。0 表示立即领取，
        相同位置重复出现表示同抽赠送多份。允许只赠送一次或不赠送。
    finite_count
        前几份具有已知自然上限。默认根据各分布的概率质量和 tail_mass 判断。
        无自然上限且没有记录尾质量时传 0。

    Returns
    -------
    list[FiniteDist]
        第 k 项为累计得到至少 k 份时的花费分布。奖励在发放当抽计入，
        不改变后续抽取。遇到截断时只返回连续可计算的部分，保留尾质量。
    """
    one = FiniteDist.delta(1)
    return apply_random_rewards(dists, ((t, one) for t in positions), finite_count=finite_count)


def apply_random_rewards(
    dists: list[FiniteDist], rewards: Iterable[tuple[int, FiniteDist]], *,
    finite_count: int | None = None,
) -> list[FiniteDist]:
    """叠加在固定抽次发放、数量随机的独立奖励。

    Parameters
    ----------
    dists, finite_count
        与 apply_fixed_rewards 相同。输入也可以是已计入固定赠送的逐份分布。
    rewards
        按抽数非递减排列的 (发放抽数, 赠送数量分布)。第 r 项概率表示送 r 份，
        各档数量分布须完整、相互独立且独立于原抽取过程。允许同抽发放多档。
        赠送不推进保底，也不改变后续抽取规则。

    Returns
    -------
    list[FiniteDist]
        下标为目标份数，索引 0 对应零花费。奖励从发放当抽起生效。
        部分分布截断时，以各非零概率分支共同覆盖的范围为准。
    """
    n = len(dists) - 1
    if n <= 0:
        return list(dists)
    stages = list(_reward_stages(rewards, n))
    if not stages:
        return list(dists)

    if finite_count is None:
        finite_count = n
    complete = [i <= finite_count and not d.tail_mass and abs(d.p_sum - 1) <= 1e-12
                for i, d in enumerate(dists)]
    # remaining[i][t] 为自然获得 i 份至少需要 t 抽的概率。反向累加保留微小尾概率。
    remaining = []
    for d, full in zip(dists, complete):
        tail = d.tail_mass if d.tail_mass is not None else (0. if full else max(0., 1. - d.p_sum))
        remaining.append(np.r_[np.cumsum(d.dist[::-1])[::-1] + tail, tail])

    def crossed(old: int, new: int, t: int) -> float:
        """第 t 抽前自然获得的份数在 [new, old) 内，凭这次赠送达标。"""
        if t >= len(dists[new]) and complete[new]:
            return remaining[old][min(t, len(dists[old]))]
        if t >= len(dists[old]) and complete[old]:
            return 0.
        if dists[old].cdf[t-1] < .5:
            return dists[new].cdf[t-1] - dists[old].cdf[t-1]
        return remaining[old][t] - remaining[new][t]

    result = [FiniteDist.delta(0)]
    for k in range(1, n + 1):
        parts = []
        for start, stop, counts, moves in stages:
            # 获赠 j 份的分支只需自然获得 k-j 份。所有分支都须有可用的概率表。
            branches = [(max(0, k-j), p) for j, p in counts.items()]
            cuts = [len(dists[i]) for i, _ in branches if not complete[i]]
            limit = min(cuts) if cuts else max(start + 1, max(len(dists[i]) for i, _ in branches))
            end = limit if stop is None else min(limit, stop)
            if end <= start:
                break

            # 同档内直接混合概率列。换档当抽补上仅靠此次赠送跨过目标的概率。
            mass = np.zeros(end - start)
            tail = 0.
            for i, p in branches:
                segment = dists[i].dist[start:end]
                mass[:len(segment)] += p * segment
                tail += p * remaining[i][min(end, len(dists[i]))]
            if start:
                for old, new, p in moves:
                    if old < k:
                        mass[0] += p * crossed(k-old, max(0, k-new), start)
            parts.append(mass)
            reached = not cuts and end == limit
            if reached or end != stop:
                break

        values = np.concatenate(parts)
        if reached:
            values = np.trim_zeros(values, 'b')
        cdf = np.cumsum(values)
        if reached and abs(cdf[-1] - 1.) <= 1e-12:
            cdf[-1] = 1.
        result.append(FiniteDist(values, tail_mass=0. if reached else (tail or None),
                                 cdf=cdf, trim_tail_zeros=False))
    return result


def _reward_stages(
    rewards: Iterable[tuple[int, FiniteDist]], n: int,
) -> Iterator[tuple[int, int | None, dict[int, float], list[tuple[int, int, float]]]]:
    """按发放时点分段，记录各档累计赠送数量分布及换档时的份数变化。"""
    start = 0
    counts = {0: 1.}
    moves = []
    for pull, group in groupby(rewards, key=lambda event: event[0]):
        if pull < start:
            raise ValueError('发放抽数须非负且按非递减顺序排列')
        # 同抽一次结算，避免依赖本次发放过程中间份数的概率表。
        grant = np.array([1.])
        for _, reward in group:
            if reward.tail_mass or abs(reward.p_sum - 1) > 1e-12:
                raise ValueError('赠送数量分布须完整')
            grant = np.convolve(grant, reward.dist) if len(grant) > 1 else reward.dist
            if len(grant) > n + 1:
                grant = np.r_[grant[:n], grant[n:].sum()]
        if len(grant) == 1:
            continue
        if pull > start:
            yield start, pull, counts, moves
            moves = []
        start = pull
        updated = {}
        # 累计获赠达到 n 份后无需区分更多份数。
        outcomes = [(r, p) for r, p in enumerate(grant) if p]
        for old, weight in counts.items():
            for r, p in outcomes:
                new = min(n, old + r)
                updated[new] = updated.get(new, 0.) + weight * p
                if new > old:
                    moves.append((old, new, weight * p))
        counts = updated
        if len(counts) == 1 and n in counts:
            break
    if start or moves:
        yield start, None, counts, moves


def calc_item_num_dist(dist_list: list['FiniteDist'], pull) -> 'FiniteDist':
    '''
    根据的获得 0-k 个道具所需抽数分布列表计算使用 pull 抽时获得道具数量分布（第k个位置表达的是≥k的概率）
    超过 k 个的数量合并到 k 位置。输入必须覆盖截至 pull 的概率系数；
    数组外的质量视为尚未获得，不能恢复已被截掉的 pull 以内概率。
    '''
    if not isinstance(pull, (int, np.integer)) or pull < 0:
        raise ValueError('pull must be a non-negative integer.')
    if not dist_list:
        raise ValueError('dist_list must not be empty.')
    item_num = len(dist_list) - 1
    ans = np.zeros(item_num+1)
    for i in range(0, item_num+1):
        cdf = dist_list[i].cdf
        ans[i] = cdf[min(pull, len(cdf) - 1)]
    ans[0:-1] -= ans[1:].copy()
    return FiniteDist(ans)

def independent_item_num_dist(f_dist: 'FiniteDist', pull: int, c_dist: 'FiniteDist'=None, multi_dist=False) -> Union[list, 'FiniteDist']:
    '''
    **获得道具数量快速计算**

    输入抽取道具所需抽数分布，返回当投入 pull 抽时获得道具数量的分布
    注意，本函数要求输入道具满足每次获取时消耗抽数独立同分布，同时每抽最多获得一个道具

    - ``f_dist`` : 获取道具所需抽数的完整分布
    - ``pull`` : 投入抽数
    - ``c_dist`` : 获取第一个道具所需抽数的条件分布（可选）
    - ``multi_dist`` : 是否以列表形式返回从投入0抽到pull抽的所有分布

    首次和后续花费均须为正整数。输入应包含截至 pull 的全部概率系数，
    数组外的质量视为等待尚未结束；不会强制归一化截断分布。
    '''
    if not isinstance(pull, (int, np.integer)) or pull < 0:
        raise ValueError('pull must be a non-negative integer.')
    if c_dist is None:
        c_dist = f_dist
    if f_dist[0] != 0 or c_dist[0] != 0:
        raise ValueError('waiting times must be positive; probability at zero must be zero.')
    conv_dist = f_dist.dist[:pull+1]
    check_dist = c_dist.dist[:pull+1]
    if multi_dist:
        ans = np.zeros((pull+1, pull+1))  # [获得道具数量, 投入抽数]
        ans[0, :] = 1
    else:
        ans = np.zeros(pull+1)
        ans[0] = 1
    for item_num in range(1, pull+1):
        if not np.any(check_dist):
            break
        if multi_dist:
            cdf = np.cumsum(check_dist)
            ans[item_num, :len(cdf)] = cdf
            ans[item_num, len(cdf):] = cdf[-1]
        else:
            ans[item_num] = np.sum(check_dist)
        if item_num < pull:
            check_dist = _convolve(check_dist, conv_dist)[:pull+1]
            # 正整数花费下，获得 k 个目标至少需要 k 抽；清除 FFT 支撑外噪声。
            check_dist[:item_num+1] = 0.0
    ans[:-1] -= ans[1:].copy()
    if multi_dist:
        return [FiniteDist(ans[:i+1, i], trim_tail_zeros=False) for i in range(pull+1)]
    return FiniteDist(ans, trim_tail_zeros=False)

def calc_bernoulli_obtain(dist: 'FiniteDist', p: float, e_error = 1e-8, max_dist_len=1e5) -> 'FiniteDist':
    '''
    输入基本道具所需抽数分布，计算在每次获得基本道具时以固定概率p成功获得另一种道具的情况下，获得另一种道具所需抽数的概率分布
    和 gacha_layers 中定义的 BernoulliLayer 功能类似

    - ``dist`` : 输入道具分布
    - ``p`` : 获取另一种道具概率
    - ``e_error`` : 容许期望误差比例
    - ``max_dist_len`` : 自动选长的倍增停止阈值，超出时保留尾质量
    '''
    return _geometric_sum(dist, dist, [p], e_error, max_dist_len)


def _geometric_prefixes(
    full: FiniteDist, first: FiniteDist, probabilities: Sequence[float], max_pull: int,
    multi_dist: bool = False, *, initial: FiniteDist | None = None,
) -> FiniteDist | list[FiniteDist]:
    """定长递推到 max_pull（含）。第 0 项是独立起始花费，默认零抽。

    仅首个阶段的首次等待使用 first，失败重试和后续阶段均从 full 重置。
    底层已截断时，只计算共同覆盖的前缀。
    """
    if max_pull < 0:
        raise ValueError('calc_pull 不能为负')
    if initial is None:
        initial = FiniteDist.delta(0)
    if len(probabilities) == 0:
        return [initial] if multi_dist else initial

    length = min([max_pull + 1] + [len(d) for d in (full, first, initial) if d.tail_mass])

    def outside(d: FiniteDist) -> float:
        return float(d.dist[length:].sum()) + (d.tail_mass or 0.)

    mass = pad_zero(initial.dist[:length], length)
    mean, var, tail = initial.exp, initial.var, outside(initial)
    retry = full.dist[:length]
    retry_tail = outside(full)
    lfilter = _load_scipy('lfilter')
    result = [initial]
    for i, p in enumerate(probabilities):
        # 生成函数 p F / (1 - (1-p) G)。每个阶段只递推一次。
        start = first if i == 0 else full
        b = p * start.dist[:length]
        a = -(1 - p) * retry
        # 免费命中概率接近 1 时，避免 1 - (1-p) 相减损失有效数字。
        a[0] = p + (1 - p) * (1 - retry[0])
        order = max(len(a), len(b)) - 1
        previous = mass
        if order:
            mass, state = lfilter(b, a, previous, zi=np.zeros(order))
            # lfilter 将 a[0] 归一到 1。终态给出已进入本阶段但尚未结算的质量。
            tail += state.sum() * a[0] / p
        else:
            mass = previous * (b[0] / a[0])

        # 加回底层表外的等待。仅尾部较大时用补集，避免丢失极小尾概率。
        repeats = (1 - p) / p
        missing = outside(first) if i == 0 else retry_tail
        if missing:
            tail += missing * previous.sum()
        if retry_tail:
            tail += repeats * retry_tail * mass.sum()
        if tail > .5:
            tail = 1. - float(mass.sum())

        mean += start.exp
        var += start.var
        if repeats:
            mean += repeats * full.exp
            var += repeats * (full.var + full.exp**2 / p)
        if multi_dist or i == len(probabilities) - 1:
            result.append(FiniteDist(mass, trim_tail_zeros=False, exp=mean, var=var,
                                     tail_mass=tail, metadata={'method': 'recurrence'}))
    return result if multi_dist else result[-1]


def _geometric_recurrence(
    full: FiniteDist, first: FiniteDist, probabilities: Sequence[float],
    mean: float, variance: float, tail_tol: float, *, multi_dist: bool = False,
    min_pull: int = 0, max_len: int | float = np.inf,
) -> FiniteDist | list[FiniteDist]:
    """用指数尾估计初始长度，仅在实际尾质量超标时扩大重算。输入等待表须完整。"""
    estimate = mean - np.sqrt(variance) * np.log(max(tail_tol, np.finfo(float).tiny))
    length = max(len(first), len(full), min_pull + 1, int(min(np.ceil(estimate), max_len + 1)))
    while True:
        result = _geometric_prefixes(full, first, probabilities, length - 1, multi_dist)
        last = result[-1] if multi_dist else result
        if last.tail_mass <= tail_tol or length > max_len:
            return result
        length *= 2


def _geometric_sum(full: FiniteDist, first: FiniteDist, probabilities: list[float],
                   tolerance: float, max_len: int, *, multi_dist: bool = False) -> FiniteDist | list[FiniteDist]:
    """单阶段或需要中间结果时逐阶段递推，多阶段只求最终分布时计算生成函数乘积。"""
    if not probabilities:
        zero = FiniteDist.delta(0)
        return [zero] if multi_dist else zero
    if probabilities == [1]:
        return [FiniteDist.delta(0), first] if multi_dist else first

    limits = [len(d) for d in (full, first) if d.tail_mass]
    if limits:
        return _geometric_prefixes(full, first, probabilities, min(limits) - 1, multi_dist)
    repeats = sum(1/p for p in probabilities) - 1
    mean = first.exp + repeats * full.exp
    variance = (first.var + repeats * full.var
                + sum((1-p)/p**2 for p in probabilities) * full.exp**2)
    if not np.isfinite(mean + variance):
        raise ValueError('需要完整的等待分布或已知的截断尾质量')
    if multi_dist or len(probabilities) == 1:
        # 柯西不等式给出表外期望上界 sqrt(E[T²] * tail)。
        tail_tol = min(np.finfo(float).eps, (tolerance * max(1., mean))**2 / max(1., mean**2 + variance))
        return _geometric_recurrence(full, first, probabilities, mean, variance, tail_tol,
                                     multi_dist=multi_dist, max_len=max_len)

    # C F^(阶段数-1) ∏ p/(1-(1-p)F)，即使 F 恰为零也无需做除法消去 F。
    def product(f, c):
        result = c * f**(len(probabilities)-1)
        for p in probabilities:
            if p != 1:
                result *= p / (1 - (1-p)*f)
        return result

    length = max(int(mean + 10*np.sqrt(variance)), len(full), len(first), 2)
    next_fast_len = _load_scipy('next_fast_len')
    rfft = _load_scipy('rfft')
    previous = None
    zero = product(full[0], first[0])
    while True:
        length = next_fast_len(length, real=True)
        spectrum = product(rfft(full.dist, n=length), rfft(first.dist, n=length))
        values = _irfft_probability(spectrum, length)
        # 只移除不可能位置的混叠噪声，免费命中有真实的零花费质量。
        if not zero:
            minimum = int(np.argmax(first.dist != 0))
            minimum += (len(probabilities)-1) * int(np.argmax(full.dist != 0))
            values[:minimum] = 0.
        values[0] = zero
        converged, errors = _fft_probability_converged(
            values, previous, mean, 1.0, tolerance)
        if converged:
            return FiniteDist(values, exp=mean, var=variance,
                              metadata={'method': 'fft', 'errors': errors})
        if length > max_len:
            break
        previous = values
        length *= 2
    return _geometric_prefixes(full, first, probabilities, length - 1)


def accurate_conv(dist_a: 'FiniteDist', dist_b: 'FiniteDist') -> 'FiniteDist':
    '''有更高数值精确性的卷积，适用于计算分布概率低于1e-18的情况'''
    ans = dist_a._convolution(dist_b, method='direct')
    ans.exp = dist_a.exp + dist_b.exp
    ans.var = dist_a.var + dist_b.var
    return ans

class FiniteDist:
    r"""非负整数上的一维离散分布，``dist[t]`` 为花费恰好为 t 的概率。

    两个分布相乘表示独立花费的卷积，相加表示系数逐项相加。
    与标量相乘或相除作用于概率系数。整数幂表示 IID 花费的自卷积；
    若次数也服从独立分布 B，则 ``A ** B`` 表示 :math:`\sum_i B[i] A^{*i}`。

    Parameters
    ----------
    dist : list, ndarray or FiniteDist, optional
        初始系数，默认为零花费分布 ``[1]``。
    trim_tail_zeros : bool
        是否删除数组末尾的零，默认删除。
    exp, var : float, optional
        已知的期望和方差。省略时按需从系数计算。
    cdf : array_like, optional
        已知的累计概率。
    tail_mass : float, optional
        已知但未存入数组的概率质量，未知时为 None。
    metadata : dict, optional
        计算方法、截断位置等附加信息。
    """
    _cache_size: int = 128  # 默认缓存临时分布数量上限
    def __init__(
        self,
        dist: Union[list, np.ndarray, 'FiniteDist', None] = None,
        trim_tail_zeros: bool = True,
        *,
        exp: float | None = None,
        var: float | None = None,
        cdf: Union[list, np.ndarray, None] = None,
        tail_mass: float | None = None,
        metadata: dict | None = None,
    ) -> None:
        self._pow_cache = OrderedDict()
        self.set_dist(
            [1.0] if dist is None else dist,
            trim_tail_zeros=trim_tail_zeros,
            exp=exp,
            var=var,
            cdf=cdf,
            tail_mass=tail_mass,
            metadata=metadata,
        )

    @classmethod
    def delta(cls, value: int) -> 'FiniteDist':
        '''构造概率全部集中在指定非负整数位置的分布。

        例如 ``FiniteDist.delta(0)`` 是卷积运算的单位元，
        ``FiniteDist.delta(10)`` 表示随机变量必定取值 10。
        '''
        if not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError('value must be a non-negative integer.')
        dist = np.zeros(int(value) + 1, dtype=float)
        dist[int(value)] = 1.0
        return cls(dist)

    @classmethod
    def from_cdf(cls, cdf: Union[list, np.ndarray]) -> 'FiniteDist':
        '''根据累积分布函数构造有限分布。

        输入第 ``i`` 项表示随机变量不大于 ``i`` 的概率。此方法保留原
        ``cdf2dist`` 的行为：长度为 1 时返回概率集中在 0 位置的必然分布。
        '''
        cdf = np.asarray(cdf, dtype=float)
        if cdf.ndim != 1:
            raise ValueError('cdf must be a 1D array.')
        if len(cdf) == 0:
            raise ValueError('cdf must not be empty.')
        if len(cdf) == 1:
            return cls([1])
        dist = cdf.copy()
        dist[1:] -= dist[:-1].copy()
        last_cdf = float(cdf[-1])
        tail_mass = max(0.0, 1.0 - last_cdf) if -1e-12 <= last_cdf <= 1.0 + 1e-12 else None
        return cls(dist, cdf=cdf, tail_mass=tail_mass)

    @classmethod
    def from_pity_p(cls, pity_p: Union[list, np.ndarray]) -> 'FiniteDist':
        '''根据逐次条件成功概率表构造首次成功位置分布。

        ``pity_p[i]`` 表示此前均未成功时，在第 ``i`` 次成功的条件概率。
        按 GGanalysis 的保底表约定，位置 0 通常应为 0，计算从位置 1 开始。
        '''
        pity_p = np.asarray(pity_p, dtype=float)
        if pity_p.ndim != 1:
            raise ValueError('pity_p must be a 1D array.')
        if len(pity_p) == 0:
            raise ValueError('pity_p must not be empty.')
        survival = np.empty(len(pity_p), dtype=float)
        survival[0] = 1.0
        np.cumprod(1.0 - pity_p[1:], out=survival[1:])
        dist = np.zeros(len(pity_p), dtype=float)
        dist[1:] = survival[:-1] * pity_p[1:]
        tail = max(0.0, float(survival[-1]))
        return cls(dist, tail_mass=tail, trim_tail_zeros=not tail)

    @classmethod
    def mixture(
        cls,
        dists: Iterable['FiniteDist'],
        weights: Iterable[float],
    ) -> 'FiniteDist':
        '''返回多个有限分布的加权线性组合。

        本方法不强制权重非负或权重和为 1，与 ``FiniteDist`` 的加法和数乘
        语义一致。若权重非负且和为 1，结果就是通常意义下的概率混合分布。
        '''
        dist_list = list(dists)
        weight_list = list(weights)
        if len(dist_list) != len(weight_list):
            raise ValueError('dists and weights must have equal lengths.')
        if not dist_list:
            raise ValueError('mixture requires at least one distribution.')
        if not all(isinstance(dist, FiniteDist) for dist in dist_list):
            raise TypeError('all elements in dists must be FiniteDist.')

        target_len = max(len(dist) for dist in dist_list)
        ans = np.zeros(target_len, dtype=float)
        for dist, weight in zip(dist_list, weight_list):
            ans[:len(dist)] += float(weight) * dist.dist
        return cls(ans)

    @staticmethod
    def _coerce_dist(
        dist: Union[list, np.ndarray, 'FiniteDist'],
        trim_tail_zeros: bool,
    ) -> np.ndarray:
        '''复制并检查一维系数数组，保证不与调用者共享可写内存。'''
        source = dist.__dist if isinstance(dist, FiniteDist) else dist
        array = np.array(source, dtype=float, copy=True)
        if array.ndim != 1:
            raise ValueError('dist must be a 1D array.')
        if trim_tail_zeros:
            array = np.trim_zeros(array, 'b')
        if len(array) == 0:
            array = np.zeros(1, dtype=float)
        return array

    @staticmethod
    def _coerce_cdf(cdf: Union[list, np.ndarray, None]) -> np.ndarray | None:
        if cdf is None:
            return None
        array = np.array(cdf, dtype=float, copy=True)
        if array.ndim != 1 or len(array) == 0:
            raise ValueError('cdf must be a non-empty 1D array.')
        return array

    @staticmethod
    def _coerce_tail_mass(tail_mass: float | None) -> float | None:
        if tail_mass is None:
            return None
        value = float(tail_mass)
        if not np.isfinite(value) or value < 0.0 or value > 1.0 + 1e-12:
            raise ValueError('tail_mass must be a finite probability in [0, 1].')
        return value

    def _touch(self) -> None:
        '''分布系数变化后立即清除所有依赖旧系数的缓存和元数据。'''
        self._pow_cache.clear()
        self._exp = None
        self._var = None
        self._p_sum = None
        self._cdf = None
        self._entropy_rate = None
        self._randomness_rate = None
        self._tail_mass = None
        self._metadata = None

    def set_dist(
        self,
        dist: Union[list, np.ndarray, 'FiniteDist'],
        *,
        trim_tail_zeros: bool = True,
        exp: float | None = None,
        var: float | None = None,
        cdf: Union[list, np.ndarray, None] = None,
        tail_mass: float | None = None,
        metadata: dict | None = None,
    ) -> 'FiniteDist':
        '''整体替换系数，并原子设置与新系数匹配的可选信息。

        新数组会先完成复制和形状检查；检查失败时对象保持原状。替换成功
        后，旧的卷积幂、统计量、CDF、尾质量和 metadata 全部失效，再写入
        本次显式提供的新信息。
        '''
        array = self._coerce_dist(dist, trim_tail_zeros)
        prepared_cdf = self._coerce_cdf(cdf)
        prepared_tail_mass = self._coerce_tail_mass(tail_mass)
        prepared_metadata = None if metadata is None else dict(metadata)
        prepared_exp = None if exp is None else float(exp)
        prepared_var = None if var is None else float(var)

        self.__dist = array
        self._touch()
        self._exp = prepared_exp
        self._var = prepared_var
        self._cdf = prepared_cdf
        self._tail_mass = prepared_tail_mass
        self._metadata = prepared_metadata
        return self

    @property
    def dist(self):
        # 防止变量被意外修改导致缓存策略出错
        view = self.__dist.view()
        view.flags.writeable = False
        return view

    @property
    def exp(self) -> float:
        '''分布的期望；第一次访问时计算并缓存。'''
        if self._exp is None:
            self.calc_dist_attribution()
        return self._exp

    @exp.setter
    def exp(self, value: float | None) -> None:
        self._exp = None if value is None else float(value)
        self._entropy_rate = None
        self._randomness_rate = None

    @property
    def var(self) -> float:
        '''分布的方差；第一次访问时计算并缓存。'''
        if self._var is None:
            self.calc_dist_attribution()
        return self._var

    @var.setter
    def var(self, value: float | None) -> None:
        self._var = None if value is None else float(value)

    @property
    def p_sum(self) -> float:
        '''分布的总概率质量；第一次访问时计算并缓存。'''
        if self._p_sum is None:
            self._p_sum = float(np.sum(self.__dist))
        return self._p_sum

    @property
    def cdf(self) -> np.ndarray:
        '''累积分布函数的不可写视图；第一次访问时计算并缓存。'''
        if self._cdf is None:
            self.calc_cdf()
        view = self._cdf.view()
        view.flags.writeable = False
        return view

    @cdf.setter
    def cdf(self, value: Union[list, np.ndarray, None]) -> None:
        self._cdf = self._coerce_cdf(value)

    @property
    def tail_mass(self) -> float | None:
        '''已知但没有存入 ``dist`` 数组的概率质量；未知时为 ``None``。'''
        return self._tail_mass

    @tail_mass.setter
    def tail_mass(self, value: float | None) -> None:
        self._tail_mass = self._coerce_tail_mass(value)

    @property
    def metadata(self) -> dict | None:
        '''返回近似算法和来源等附加信息的浅拷贝。'''
        return None if self._metadata is None else dict(self._metadata)

    @metadata.setter
    def metadata(self, value: dict | None) -> None:
        self._metadata = None if value is None else dict(value)

    @property
    def entropy_rate(self) -> float:
        '''分布的熵率；第一次访问时计算并缓存。'''
        if self._entropy_rate is None:
            self.calc_entropy_attribution()
        return self._entropy_rate

    @property
    def randomness_rate(self) -> float:
        '''分布相对于同期望伯努利信源的随机度；第一次访问时计算并缓存。'''
        if self._randomness_rate is None:
            self.calc_entropy_attribution()
        return self._randomness_rate
    
    def __iter__(self): 
        return iter(self.__dist)

    def __setitem__(self, sliced, value: Union[int, float, np.ndarray]) -> None:
        '''原地修改一个位置或切片，并立即清除所有依赖旧系数的信息。'''
        self.__dist[sliced] = value
        self._touch()

    def __getitem__(self, sliced):
        '''将numpy切片的方法应用于 ``dist`` 直接取得numpy数组切片'''
        return self.__dist[sliced].copy()

    def trim_tail_zeros(self):
        '''去除分布末尾的0'''
        return FiniteDist(self.dist)

    def validate(self, atol: float = 1e-12, *, require_normalized: bool = True) -> None:
        '''验证有限值、非负性、概率质量及已缓存 CDF 的一致性。

        若 ``tail_mass`` 已知，归一化检查使用 ``p_sum + tail_mass``；否则只
        检查数组内的质量。对于有意表示一般线性序列的对象，可设置
        ``require_normalized=False``，但有限值和非负性仍会检查。
        '''
        if atol < 0:
            raise ValueError('atol must be non-negative.')
        if not np.all(np.isfinite(self.__dist)):
            raise ValueError('distribution contains non-finite coefficients.')
        minimum = float(np.min(self.__dist))
        if minimum < -atol:
            raise ValueError(f'distribution contains a negative coefficient {minimum}.')

        represented_mass = self.p_sum
        accounted_mass = represented_mass + (self._tail_mass or 0.0)
        if require_normalized and not np.isclose(accounted_mass, 1.0, rtol=0.0, atol=atol):
            raise ValueError(
                f'probability mass is {represented_mass} with tail_mass '
                f'{self._tail_mass}; accounted total is {accounted_mass}, not 1.'
            )

        if self._cdf is not None:
            if not np.all(np.isfinite(self._cdf)):
                raise ValueError('cdf contains non-finite values.')
            if np.any(np.diff(self._cdf) < -atol):
                raise ValueError('cdf must be non-decreasing.')
            if float(np.min(self._cdf)) < -atol or float(np.max(self._cdf)) > 1.0 + atol:
                raise ValueError('cdf values must lie in [0, 1].')
            if len(self._cdf) < len(self.__dist):
                raise ValueError('cached cdf is shorter than the distribution.')
            expected = np.cumsum(self.__dist)
            if not np.allclose(self._cdf[:len(expected)], expected, rtol=0.0, atol=atol):
                raise ValueError('cached cdf is inconsistent with distribution coefficients.')
            if len(self._cdf) > len(expected) and not np.allclose(
                self._cdf[len(expected):], expected[-1], rtol=0.0, atol=atol
            ):
                raise ValueError('cached cdf tail is inconsistent with the distribution.')

    def calc_cdf(self):
        '''将自身分布转为cdf返回'''
        self._cdf = dist2cdf(self.dist)
        self._cdf.flags.writeable = False

    def calc_dist_attribution(self, p_error=1e-6) -> None:
        '''
        计算分布的基本属性 ``exp`` ``var`` ``p_sum``
        
        - ``p_error`` ： 容许 ``p_sum`` 和 1 之间的差距，默认为 1e-6
        '''
        if not np.isfinite(self.p_sum) or abs(self.p_sum-1) > p_error:
            if self._exp is None:
                self._exp = float('nan')
            if self._var is None:
                self._var = float('nan')
            return
        if self._exp is not None and self._var is not None:
            return
        use_pulls = np.arange(len(self), dtype=float)
        stored_exp = float(np.dot(use_pulls, self.__dist))
        if self._exp is None:
            self._exp = stored_exp
        if self._var is None:
            self._var = float(np.dot((use_pulls-stored_exp) ** 2, self.__dist))

    def calc_entropy_attribution(self, p_error=1e-6) -> None:
        '''计算分布熵相关属性 ``entropy_rate`` ``randomness_rate``

        - ``p_error`` ： 容许 ``p_sum`` 和 1 之间的差距，默认为 1e-6

        零概率项对熵贡献为零。期望非正或分布无效时熵率为 nan；
        随机度仅在期望大于 1、参考伯努利熵为正时有定义，否则为 nan。
        '''
        if (not np.isfinite(self.p_sum) or abs(self.p_sum-1) > p_error
                or np.any(self.__dist < 0) or not np.isfinite(self.exp) or self.exp <= 0):
            self._entropy_rate = float('nan')
            self._randomness_rate = float('nan')
            return
        positive = self.__dist[self.__dist > 0]
        self._entropy_rate = float(-np.dot(positive, np.log2(positive)) / self.exp)
        self._randomness_rate = float('nan')
        if self.exp > 1:
            p = 1.0 / self.exp
            reference_entropy = -p * np.log2(p) - (1-p) * np.log1p(-p) / np.log(2.0)
            self._randomness_rate = float(self._entropy_rate / reference_entropy)

    def quantile_point(self, quantile_p):
        '''返回分位点位置'''
        return np.searchsorted(self.cdf, quantile_p, side='left')

    def map_cost(self, costs: Sequence[int] | np.ndarray) -> 'FiniteDist':
        """按累计花费表换算分布，返回以新花费为下标的 FiniteDist。

        costs[t] 是原花费为 t 时实际支付的非负整数，须覆盖从 0 到分布末项。
        多个位置对应同一花费时合并概率。只换算已计算的部分，未计算的质量
        仍记入 tail_mass。适用于给定 t 即可确定花费的情况。
        """
        mass = np.bincount(costs[:len(self)], weights=self.__dist)
        return FiniteDist(mass, tail_mass=self.tail_mass, trim_tail_zeros=not self.tail_mass)

    def normalized(self) -> 'FiniteDist':
        '''返回分布进行归一化后的结果'''
        mass = self.p_sum
        if mass == 0.0:
            raise ZeroDivisionError('cannot normalize a zero-mass FiniteDist.')
        return FiniteDist(self.__dist / mass, tail_mass=0.0)

    def accurate_pow(self, n: int) -> 'FiniteDist':
        '''使用直接卷积计算非负整数次幂；0 次返回零花费必然分布。

        避免 FFT 的绝对误差底噪，适用于低于 1e-18 的尾概率；仍受浮点下溢限制。
        '''
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError('n must be a non-negative integer.')
        if n == 0:
            return FiniteDist([1], exp=0.0, var=0.0)
        ans = self.dist
        if n > 1:
            convolve = _load_scipy('convolve')
        for i in range(n-1):
            ans = convolve(ans, self.dist, method='direct')
        return FiniteDist(ans, exp=self.exp * n, var=self.var * n, tail_mass=self._power_tail(n))

    def _power_tail(self, n: int) -> float | None:
        """至少有一次花费落在表外的质量，保留很小的尾概率。"""
        if self.tail_mass in (None, 0., 1.):
            return self.tail_mass
        return float(-np.expm1(n * np.log1p(-min(1., self.tail_mass))))

    def _convolution(self, other: 'FiniteDist', method: str = 'auto') -> 'FiniteDist':
        a_dist, b_dist = self.__dist, other.__dist
        values = (_convolve(a_dist, b_dist) if method == 'auto'
                  else _load_scipy('convolve')(a_dist, b_dist, method=method))
        # 一般线性序列没有概率解释，仅在尾部已知时传播截断信息。
        a, b = self.tail_mass, other.tail_mass
        if (a or b) and (a is not None or abs(self.p_sum-1) < 1e-12) and (
                b is not None or abs(other.p_sum-1) < 1e-12):
            tail = (a or 0.) + (1-(a or 0.)) * (b or 0.)
            return FiniteDist(values, tail_mass=tail, exp=self.exp + other.exp, var=self.var + other.var)
        return FiniteDist(values)

    def __add__(self, other: 'FiniteDist') -> 'FiniteDist':
        """按花费对齐并逐项相加。"""
        target_len = max(len(self), len(other))
        ans = np.zeros(target_len, dtype=float)
        ans[:len(self)] = self.__dist
        ans[:len(other)] += other.__dist
        return FiniteDist(ans)

    def __mul__(self, other: Union['FiniteDist', float, int, np.float64, np.int32]) -> 'FiniteDist':
        """两个分布做卷积，标量乘法按比例缩放系数。"""
        if isinstance(other, FiniteDist):
            return self._convolution(other)
        else:
            return FiniteDist(self.dist * other)
    def __rmul__(self, other: Union['FiniteDist', float, int, np.float64, np.int32]) -> 'FiniteDist':
        return self * other

    def __truediv__(self, other: Union[float, int]) -> 'FiniteDist':
        """将每个系数除以同一标量。"""
        return FiniteDist(self.dist / other)
    
    def _compute_pow(self, pow_times: int) -> np.ndarray:
        """
        使用快速幂思想计算分布的自卷积
        """
        # 记忆化返回结果
        if pow_times in self._pow_cache:
            # 将使用过的条目移动到末尾，表示最近使用
            self._pow_cache.move_to_end(pow_times)
            return self._pow_cache[pow_times]
        if pow_times == 0:
            return np.ones(1)
        if pow_times == 1:
            return self.__dist.copy()
        # 连续查询优先复用相邻幂；其余按二进制拆分，首个非零位直接取值。
        if pow_times-1 in self._pow_cache:
            ans = _convolve(self.__dist, self._pow_cache[pow_times-1])
        else:
            ans = None
            power = self.__dist
            bit = 1
            while bit <= pow_times:
                if pow_times & bit:
                    ans = power if ans is None else _convolve(ans, power)
                bit <<= 1
                if bit <= pow_times:
                    if bit not in self._pow_cache:
                        self._pow_cache[bit] = _convolve(power, power)
                    power = self._pow_cache[bit]
                    self._pow_cache.move_to_end(bit)

        # 将计算结果加入缓存
        self._pow_cache[pow_times] = ans
        # 如果缓存超过大小限制，移除最久未使用的条目
        while len(self._pow_cache) > self._cache_size:
            self._pow_cache.popitem(last=False)  # 移除最旧的条目
        return ans

    def __pow__(self, pow_times: Union['FiniteDist', int]) -> 'FiniteDist':
        """整数次自卷积，或按独立次数分布混合各次卷积结果。"""
        # 整数乘方
        if isinstance(pow_times, (int, np.integer)):
            pow_times = int(pow_times)
            if pow_times < 0:
                raise ValueError("pow_times must be non-negative")
            values = self._compute_pow(pow_times)
            if pow_times and self.tail_mass:
                return FiniteDist(values, tail_mass=self._power_tail(pow_times),
                                  exp=self.exp*pow_times, var=self.var*pow_times)
            return FiniteDist(values)
        # FiniteDist 乘方
        elif isinstance(pow_times, FiniteDist):
            indices = np.flatnonzero(pow_times.__dist)
            if len(indices) == 0:
                return FiniteDist([0])
            ans = np.zeros(int(indices[-1]) * (len(self) - 1) + 1, dtype=float)
            for i in indices:
                power = self._compute_pow(int(i))
                ans[:len(power)] += pow_times.__dist[i] * power
            return FiniteDist(ans)
        raise TypeError("pow_times must be an integer or FiniteDist")

    def __str__(self) -> str:
        '''字符化为 finite 1D dist 接内容数组'''
        return f"finite 1D dist {self.dist}"

    def __len__(self) -> int:
        return len(self.__dist)

if __name__ == "__main__":
    pass
