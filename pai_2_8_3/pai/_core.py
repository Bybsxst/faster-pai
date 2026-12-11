# -*- coding: utf-8 -*-
"""
pai._core —— π 的计算内核

算法：Chudnovsky 级数 + 二进制分裂（binary splitting）

    π = 426880 · sqrt(10005) · Q / T

其中 Q、T 由递归树合并得到。二进制分裂把级数求和转成一棵
「大数乘法树」，配合 FFT 乘法可把复杂度压到 O(n log n)；
相比逐项累加的 O(n²)，这是百万位能跑到秒级的根本原因。

两种后端：
    - 'gmp'    ：经 ctypes 调用 libgmp 的 mpz，走汇编级 FFT（快 ~40x）
    - 'python' ：纯 CPython 内置大整数（Karatsuba），零依赖回退

混合策略：递归树的**叶子**用 Python int 算（小数字上 CPython 更快），
只有上层大规模乘法才切到 GMP，避免 GMP 函数调用开销淹没收益。
"""

from __future__ import annotations

import contextlib
import math
import sys

from ._gmp import MPZ, gmp_available

__all__ = [
    "pi_digits_str",
    "pi_scaled_int",
    "backend_name",
    "set_leaf_size",
    "get_leaf_size",
    "DIGITS_PER_TERM",
]

# --------------------------------------------------------------------------
# Chudnovsky 常数
# --------------------------------------------------------------------------
C = 640320
C3_OVER_24 = C ** 3 // 24          # 10939058860032000
A_CONST = 13591409
B_CONST = 545140134

#: 每收敛一项贡献的十进制位数（约 14.18）
DIGITS_PER_TERM = math.log10(C3_OVER_24 / 6 / 2 / 6)

#: 叶子区间大小：小于它就用纯 Python int 计算
_LEAF = 64


def set_leaf_size(n: int) -> None:
    """设置叶子区间大小（仅影响 GMP 后端性能，不影响结果）"""
    global _LEAF
    if n < 1:
        raise ValueError("leaf size 必须 >= 1")
    _LEAF = int(n)


def get_leaf_size() -> int:
    return _LEAF


def backend_name(prefer: str = "auto") -> str:
    """返回实际会用到的后端名：'flint' / 'gmp' / 'python'"""
    if prefer not in ("auto", "flint", "gmp", "python"):
        raise ValueError(
            f"未知后端 {prefer!r}，可选：'auto' / 'flint' / 'gmp' / 'python'"
        )
    if prefer == "python":
        return "python"
    if prefer == "gmp":
        if not gmp_available:
            raise RuntimeError("请求 GMP 后端，但未找到 libgmp")
        return "gmp"
    if prefer == "flint":
        from . import _flint
        if not _flint.available():
            raise RuntimeError(
                "请求 FLINT 后端，但未找到 pai_bin（可设 PAI_BIN 指定路径）"
            )
        return "flint"
    # auto：最快可用者优先
    from . import _flint
    if _flint.available():
        return "flint"
    return "gmp" if gmp_available else "python"


# --------------------------------------------------------------------------
# 二进制分裂（纯 Python int）
# --------------------------------------------------------------------------
def _bs_py(a: int, b: int):
    """返回 [a, b) 区间的 (P, Q, T)，均为 Python int"""
    if b - a == 1:
        if a == 0:
            return 1, 1, A_CONST
        p = (6 * a - 5) * (2 * a - 1) * (6 * a - 1)
        q = a * a * a * C3_OVER_24
        t = p * (A_CONST + B_CONST * a)
        if a & 1:
            t = -t
        return p, q, t

    m = (a + b) // 2
    p_am, q_am, t_am = _bs_py(a, m)
    p_mb, q_mb, t_mb = _bs_py(m, b)
    # T = Q_mb·T_am + P_am·T_mb
    return (
        p_am * p_mb,
        q_am * q_mb,
        q_mb * t_am + p_am * t_mb,
    )


# --------------------------------------------------------------------------
# 二进制分裂（GMP 后端，叶子走 Python int）
# --------------------------------------------------------------------------
def _bs_gmp(a: int, b: int, leaf: int):
    """返回 [a, b) 区间的 (P, Q, T)，均为 MPZ"""
    if b - a <= leaf:
        p, q, t = _bs_py(a, b)
        return MPZ(p), MPZ(q), MPZ(t)

    m = (a + b) // 2
    p_am, q_am, t_am = _bs_gmp(a, m, leaf)
    p_mb, q_mb, t_mb = _bs_gmp(m, b, leaf)
    p = p_am.mul(p_mb)
    q = q_am.mul(q_mb)
    t = q_mb.mul(t_am).add(p_am.mul(t_mb))
    return p, q, t


def _term_count(digits: int) -> int:
    """给定目标位数，需要的级数项数"""
    return int(digits / DIGITS_PER_TERM + 2)


def ensure_int_str_limit(n: int) -> int:
    """**显式**提升 CPython 的 int→str 位数上限并返回当前值。

    3.10.7+ / 3.11+ 默认限制 4300 位（防超长十进制串 DoS）。
    这个限制是**整个解释器共享**的，因此本库不会在 import 时、
    也不会在计算过程中自动调用它 —— 那会在用户不知情的情况下
    关掉宿主程序的一道安全缓解。

    只有当你拿到 ``raw()`` 返回的 int、想自己 ``str(v)`` 时需要主动调：

        >>> v = pai.raw(100_000)
        >>> pai.ensure_int_str_limit(100_001)
        >>> s = str(v)

    库内部所有需要的地方改用 :func:`_temporarily_allow_big_int_str`，
    用完立即恢复原值。
    """
    setter = getattr(sys, "set_int_max_str_digits", None)
    getter = getattr(sys, "get_int_max_str_digits", None)
    if setter is None:
        return 0  # 老版本 Python，无此限制
    cur = getter() if getter else 4300
    if cur < n:
        setter(max(int(n), 640))  # 下限 640
        cur = getter() if getter else n
    return cur


@contextlib.contextmanager
def _temporarily_allow_big_int_str(n: int):
    """库内部：临时放开 int↔str 限制，退出时恢复调用者原本的值。

    纯 Python 后端的 ``str(val)`` 与 ``int(s)`` 会撞上 4300 位闸门；
    GMP 路径不走这两个内置函数，包一层也无害。
    """
    setter = getattr(sys, "set_int_max_str_digits", None)
    getter = getattr(sys, "get_int_max_str_digits", None)
    if setter is None or getter is None:
        yield
        return
    old = getter()
    if old >= n:
        yield
        return
    setter(max(int(n), 640))
    try:
        yield
    finally:
        setter(old)


# --------------------------------------------------------------------------
# 对外内核
# --------------------------------------------------------------------------
def pi_scaled_int(digits: int, backend: str = "auto") -> int:
    """
    返回 floor(π · 10^digits)，Python int。

    这是所有上层 API 的基础。注意 CPython 3.11+ 对该 int 转字符串
    有 4300 位限制，需要 str() 时请改用 pi_digits_str()。
    """
    if not isinstance(digits, int):
        raise TypeError("digits 必须是整数")
    if digits < 0:
        raise ValueError("digits 不能为负")

    backend = backend_name(backend)
    n_terms = _term_count(digits)

    if backend == "flint":
        from . import _flint
        if _flint.available() and digits >= _flint.FLINT_MIN_DIGITS:
            from ._gmp import fast_int
            try:
                # _flint.compute() 保证返回纯数字串；长度已是 digits+1，
                # 无需再 .replace(".", "") 做一次 O(n) 全串扫描（实测 39ms/1亿位）。
                flat = _flint.compute(digits)
                return fast_int(flat if len(flat) == digits + 1 else flat.replace(".", ""))
            except RuntimeError:
                pass
        backend = "gmp" if gmp_available else "python"

    if backend == "gmp":
        # π·10^d = (Q · 426880 · isqrt(10005 · 10^(2d))) // T
        p, q, t = _bs_gmp(0, n_terms, _LEAF)
        ten = MPZ(10)
        sqrt_c = ten.pow_ui(2 * digits).mul_si(10005).sqrt()
        num = q.mul_si(426880).mul(sqrt_c)
        return num.floordiv(t).to_int()

    # 纯 Python 后端
    p, q, t = _bs_py(0, n_terms)
    one = 10 ** digits
    sqrt_c = math.isqrt(10005 * one * one)
    return (q * 426880 * sqrt_c) // t


def pi_digits_str(digits: int, backend: str = "auto") -> str:
    """
    返回 π 的十进制字符串（含前导 "3"，不含小数点），共 digits + 1 位。

    GMP 后端直接走 mpz_get_str，绕开 CPython 的 int→str 位数限制，
    也避免了一次 O(n) 的 int 导出。
    """
    if not isinstance(digits, int):
        raise TypeError("digits 必须是整数")
    if digits < 0:
        raise ValueError("digits 不能为负")

    backend = backend_name(backend)
    n_terms = _term_count(digits)

    if backend == "flint":
        from . import _flint
        if _flint.available() and digits >= _flint.FLINT_MIN_DIGITS:
            try:
                # C++ 侧返回纯数字串（2.8.2 起由 compute() 明确保证），
                # 长度已是 digits + 1；仅当异常地带点时才做一次 replace。
                flat = _flint.compute(digits)
                return flat if len(flat) == digits + 1 else flat.replace(".", "")
            except RuntimeError:
                # 执行失败（架构不匹配 / 缺动态库 / 禁止执行）→ 自动降级
                pass
        # 位数太小或二进制不可用 -> 退回常规路径
        backend = "gmp" if gmp_available else "python"

    if backend == "gmp":
        p, q, t = _bs_gmp(0, n_terms, _LEAF)
        ten = MPZ(10)
        sqrt_c = ten.pow_ui(2 * digits).mul_si(10005).sqrt()
        num = q.mul_si(426880).mul(sqrt_c)
        return num.floordiv(t).to_str()

    p, q, t = _bs_py(0, n_terms)
    one = 10 ** digits
    sqrt_c = math.isqrt(10005 * one * one)
    val = (q * 426880 * sqrt_c) // t
    with _temporarily_allow_big_int_str(digits + 1):
        return str(val)
