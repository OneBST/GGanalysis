"""平稳分布求解与收敛信息。"""
from dataclasses import dataclass
from typing import Literal, Optional, Tuple
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .transition import MarkovTransition, validate_probability_vector

__all__ = ["StationaryInfo", "stationary_power", "stationary_eigs", "stationary_solve"]


@dataclass(frozen=True)
class StationaryInfo:
    '''平稳分布算法的收敛和误差信息。'''
    method: str
    converged: bool
    iterations: Optional[int]
    residual: float


def _finalize_stationary(
    tm: MarkovTransition,
    vector: np.ndarray,
    method: str,
    tol: float,
    iterations: Optional[int] = None,
    solver_converged: bool = True,
) -> Tuple[np.ndarray, StationaryInfo]:
    '''规范化候选向量并检查 ``P @ pi == pi``。'''
    vector = np.real_if_close(vector).real.astype(np.float64, copy=False)
    if vector.sum() < 0:
        vector = -vector
    negative_tol = max(tol * 10, 1e-14)
    if np.min(vector) < -negative_tol:
        raise RuntimeError(f"{method} returned a vector with significant negative entries.")
    vector = np.maximum(vector, 0.0)
    mass = float(vector.sum())
    if not np.isfinite(mass) or mass <= 0:
        raise RuntimeError(f"{method} returned a zero or non-finite vector.")
    vector /= mass
    residual = float(np.linalg.norm(tm.P @ vector - vector, ord=1))
    converged = solver_converged and np.isfinite(residual) and residual <= max(tol * 10, 1e-10)
    if not converged:
        warnings.warn(
            f"{method} stationary residual is {residual:.3e}; result may be unreliable.",
            RuntimeWarning,
        )
    return vector, StationaryInfo(method, converged, iterations, residual)


def stationary_power(
    tm: MarkovTransition,
    tol: float = 1e-12,
    max_iter: int = 200_000,
    lazy: float = 0.0,
    x0: Optional[np.ndarray] = None,
    return_info: bool = False,
) -> np.ndarray | Tuple[np.ndarray, StationaryInfo]:
    """从 x0 开始对列随机矩阵迭代，默认从均匀分布开始。

    lazy 为每步停留概率，周期链可取 0.5。相邻两次分布的 L1 距离小于 tol
    或达到 max_iter 时结束。返回平稳概率向量，return_info=True 时附带 StationaryInfo。
    """
    tm.validate()
    if tol <= 0 or max_iter <= 0:
        raise ValueError("tol and max_iter must be positive.")
    if x0 is None:
        p = np.ones(tm.N, dtype=np.float64) / tm.N
    else:
        p = validate_probability_vector(x0, tm.N, "x0", flatten=True)
        mass = float(p.sum())
        if mass == 0:
            raise ValueError("x0 must have positive total mass.")
        p /= mass

    if lazy != 0.0 and not (0.0 < lazy < 1.0):
        raise ValueError("lazy must be in (0,1)")

    converged = False
    iterations = 0
    P = tm.P
    for iterations in range(1, max_iter + 1):
        p_next = P @ p
        if lazy:
            p_next = (1.0 - lazy) * p_next + lazy * p
        s = p_next.sum()
        if s:
            p_next /= s
        difference = np.linalg.norm(p_next - p, ord=1)
        p = p_next
        if difference < tol:
            converged = True
            break

    if not converged:
        warnings.warn(f"stationary_power did not converge in {max_iter} iterations.", RuntimeWarning)
    p, info = _finalize_stationary(
        tm, p, "power", tol, iterations=iterations, solver_converged=converged
    )
    return (p, info) if return_info else p


def stationary_eigs(
    tm: MarkovTransition,
    tol: float = 1e-12,
    return_info: bool = False,
) -> np.ndarray | Tuple[np.ndarray, StationaryInfo]:
    """用特征值 1 对应的右特征向量求平稳分布。

    tol 控制稀疏求解精度和残差检查。返回概率向量，return_info=True 时附带 StationaryInfo。
    """
    tm.validate()
    if tol <= 0:
        raise ValueError("tol must be positive.")
    if tm.backend == "dense" or tm.N <= 2:
        matrix = tm.P if tm.backend == "dense" else tm.P.toarray()
        w, v = np.linalg.eig(matrix)
        k = int(np.argmin(np.abs(w - 1.0)))
        vec = np.real(v[:, k])
    else:
        # 随机矩阵的特征值 1 具有最大实部；LM 在周期链上可能选到其他单位根。
        w, v = spla.eigs(tm.P, k=1, which="LR", tol=tol)
        vec = np.real(v[:, 0])

    vec, info = _finalize_stationary(tm, vec, "eigs", tol)
    return (vec, info) if return_info else vec


def stationary_solve(
    tm: MarkovTransition,
    method: Literal["auto", "direct", "iterative"] = "auto",
    tol: float = 1e-12,
    max_iter: Optional[int] = None,
    direct_size_limit: int = 2_000,
    return_info: bool = False,
) -> np.ndarray | Tuple[np.ndarray, StationaryInfo]:
    """联立平稳方程和总概率为 1 的约束，求唯一平稳分布。

    method 为 auto 时，稠密矩阵和不超过 direct_size_limit 个状态的稀疏矩阵用直接法，
    其余用迭代最小二乘法。tol 为求解容差，max_iter 限制迭代次数。
    返回概率向量，return_info=True 时附带 StationaryInfo。
    多个闭合类且已知初态时，可用 ChainAnalysis.long_run_state。
    """
    tm.validate()
    if method not in ("auto", "direct", "iterative"):
        raise ValueError("method must be auto, direct or iterative.")
    if tol <= 0 or direct_size_limit <= 0:
        raise ValueError("tol and direct_size_limit must be positive.")
    if method == "auto":
        method = "direct" if tm.backend == "dense" or tm.N <= direct_size_limit else "iterative"

    iterations = None
    solver_converged = True
    if method == "direct" and tm.backend == "dense":
        A = np.eye(tm.N) - tm.P
        b = np.zeros(tm.N)
        A[-1, :] = 1.0
        b[-1] = 1.0
        pi = np.linalg.solve(A, b)
    elif method == "direct":
        I = sp.eye(tm.N, format="csc")
        A = (I - tm.P).tolil()
        A[-1, :] = 1.0
        A = A.tocsc()
        b = np.zeros(tm.N)
        b[-1] = 1.0
        pi = spla.spsolve(A, b)
    else:
        # 增广最小二乘系统不做 LU 分解，避免大型稀疏矩阵的 fill-in 内存爆炸。
        sparse_P = sp.csr_matrix(tm.P) if tm.backend == "dense" else tm.P
        A = sp.vstack(
            [sp.eye(tm.N, format="csr") - sparse_P,
             sp.csr_matrix(np.ones((1, tm.N)))],
            format="csr",
        )
        b = np.zeros(tm.N + 1)
        b[-1] = 1.0
        if max_iter is None:
            max_iter = max(1_000, tm.N * 2)
        result = spla.lsmr(A, b, atol=tol, btol=tol, maxiter=max_iter)
        pi = result[0]
        iterations = int(result[2])
        solver_converged = result[1] in (1, 2)

    pi, info = _finalize_stationary(
        tm, pi, f"solve-{method}", tol,
        iterations=iterations, solver_converged=solver_converged,
    )
    return (pi, info) if return_info else pi
