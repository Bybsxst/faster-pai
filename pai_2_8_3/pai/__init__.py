# -*- coding: utf-8 -*-
"""
pai —— 高精度 π 计算库

用法
----
    >>> import pai
    >>> pai.p(50)
    '3.14159265358979323846264338327950288419716939937511'
    >>> pai.digits(10)
    '1415926535'
    >>> pai.p(10, raw=True)
    31415926535

特性
----
- Chudnovsky 级数 + 二进制分裂，复杂度 O(n log n)
- 自动探测并使用系统 libgmp（汇编级 FFT），无 GMP 时回退纯 Python
- 结果缓存（内存 + 磁盘），并支持**前缀复用**：算过百万位后取十万位瞬间返回
- 不修改解释器的全局 ``int→str`` 限制；需要时请显式调用
  :func:`ensure_int_str_limit`（详见 2.7.2 说明）
"""

from __future__ import annotations

import os
import sys
import threading
from collections import OrderedDict

from . import _cache, _core, _flint, _integrity
from ._core import (
    DIGITS_PER_TERM,
    backend_name,
    ensure_int_str_limit,
    get_leaf_size,
    pi_digits_str,
    pi_scaled_int,
    set_leaf_size,
)
from ._flint import FLINT_MIN_DIGITS
from ._gmp import MPZ, fast_int, gmp_available, gmp_version

def flint_available() -> bool:
    """C++ / FLINT 高性能后端是否可用（即是否找得到 pai_bin）。"""
    return _flint.available()


def flint_binary() -> str | None:
    """可用时返回 pai_bin 的路径，否则 None。便于诊断。"""
    return _flint.binary_path()


# --------------------------------------------------------------------------
# 结果层缓存
#
# _cache 缓存的是"纯数字串"，但 p()/digits() 还要做字符串拼接，
# raw() 还要做一次十进制解析（即使走 GMP 也要 ~26 ms）。这些都是纯函数，
# 完全可以复用最终返回值。这里做一层带字节上限的 LRU。
#
# 上限默认 64 MB：1 亿位的结果（100 MB 字符串）不会进这层，
# 但 _cache 里的纯数字串仍在，前缀复用不受影响。
# --------------------------------------------------------------------------
_RESULT_CACHE: "OrderedDict[tuple, object]" = OrderedDict()
# 结果层不是只读的：_result_put 里 _RESULT_BYTES 是「读-改-写」，
# _result_get 里 _BIG_KEY/_BIG_VAL 是两次独立读。多线程并发调用时
# 这两处都可能交叠（CPython 的 GIL 只保证单字节码原子，不保证跨语句）。
# 压力测试在默认 switchinterval 下未复现，但加锁是零成本的正确性防御。
_RESULT_LOCK = threading.RLock()
_RESULT_BYTES = 0
_RESULT_LIMIT = int(os.environ.get("PAI_RESULT_CACHE_MB", "64")) * 1024 * 1024

# 超过 LRU 上限的结果（例如 1 亿位的 100 MB 字符串）不进 LRU，
# 否则会把所有小结果挤光。但"重复请求同一大位数"极常见，
# 因此单独保留最近一个，避免每次重新拼接/切片 100 MB。
# 设 PAI_NO_BIG_RESULT_CACHE=1 可完全关闭（手机内存紧张时）。
_BIG_OK = os.environ.get("PAI_NO_BIG_RESULT_CACHE", "").strip().lower() not in ("1", "true", "yes", "on")
_BIG_KEY = None
_BIG_VAL = None


def _result_get(key):
    with _RESULT_LOCK:
        if _BIG_OK and _BIG_KEY == key:
            return _BIG_VAL
        ent = _RESULT_CACHE.get(key)
        if ent is None:
            return None
        _RESULT_CACHE.move_to_end(key)
        return ent[0]      # ent = (value, byte_size)


def _result_put(key, val) -> None:
    global _RESULT_BYTES, _BIG_KEY, _BIG_VAL
    if val is None:
        return
    n = len(val) if isinstance(val, str) else (val.bit_length() // 8 + 64)
    with _RESULT_LOCK:
        if n > _RESULT_LIMIT:
            if _BIG_OK:
                _BIG_KEY, _BIG_VAL = key, val
            return
        if _BIG_KEY == key:
            _BIG_KEY, _BIG_VAL = None, None
        if key in _RESULT_CACHE:
            _RESULT_BYTES -= _RESULT_CACHE[key][1]
            del _RESULT_CACHE[key]
        _RESULT_CACHE[key] = (val, n)
        _RESULT_BYTES += n
        while _RESULT_BYTES > _RESULT_LIMIT and len(_RESULT_CACHE) > 1:
            _, (_, m) = _RESULT_CACHE.popitem(last=False)
            _RESULT_BYTES -= m


def _result_clear() -> None:
    global _RESULT_BYTES, _BIG_KEY, _BIG_VAL
    with _RESULT_LOCK:
        _RESULT_CACHE.clear()
        _RESULT_BYTES = 0
        _BIG_KEY, _BIG_VAL = None, None


__version__ = "2.8.3"

__all__ = [
    "p",
    "digits",
    "raw",
    "verify_result",
    "info",
    "benchmark",
    "clear_cache",
    "ensure_int_str_limit",
    "set_leaf_size",
    "get_leaf_size",
    "backend_name",
    "pi_digits_str",
    "pi_scaled_int",
    "DIGITS_PER_TERM",
    "gmp_available",
    "gmp_version",
    "MPZ",
    "__version__",
]

# 注意：这里**不再**在 import 时调用 ensure_int_str_limit()。
# 该限制是整个解释器共享的安全缓解（3.10.7+ 默认 4300 位，防超长
# 十进制串 DoS）；库不该在用户不知情时替宿主关掉它。
# 库内部改用 _core._temporarily_allow_big_int_str()，用完立即恢复。
# _DEFAULT_STR_LIMIT 仅保留作兼容常量，不再自动应用。
_DEFAULT_STR_LIMIT = 2_000_000

#: **import 时的初始判定**，不是实时值。2.2.0 起 FLINT 采用惰性验证，
#: 第一次真实请求失败后会加入 _failed，此后 backend_name("auto") 会
#: 如实返回 gmp/python。调用方要查当前后端请用 pai.backend_name() 或
#: pai.info()（2.7.3 起已改为动态取值），不要用这个常量。
BACKEND = backend_name()


# --------------------------------------------------------------------------
# 参数校验
# --------------------------------------------------------------------------
# 明显荒谬的位数在启动外部进程前就快速失败。
# 实测本机 1 亿位峰值约 2.4 GB，线性外推 10 亿位需 ~24 GB ——
# 超出任何普通单机；误传 10**12 之类会让进程一直挂到 OOM killer。
# 真有大内存机器的用户可设 PAI_MAX_DIGITS=0 解除，或调大该值。
_HARD_MAX_DIGITS = int(os.environ.get("PAI_MAX_DIGITS", "1000000000"))


def _validate(digits, backend) -> str:
    """统一校验入口：返回规范化后端名，供缓存 key 使用。

    此前 key 是 ("raw", digits) / ("p", digits, False)，不含 backend ——
    显式指定 backend='python' 做交叉验证时，会静默命中 flint 算的缓存，
    参数被吞掉却不报错。数值虽相同（三后端逐位一致），语义仍是错的。
    """
    if isinstance(digits, bool) or not isinstance(digits, int):
        raise TypeError(f"digits 必须是整数，收到 {type(digits).__name__}")
    if digits < 0:
        raise ValueError(f"digits 不能为负，收到 {digits}")
    if _HARD_MAX_DIGITS > 0 and digits >= _HARD_MAX_DIGITS:
        raise ValueError(
            f"digits={digits} 过大（约需 {digits * 24 / 2**30:.0f} GB 峰值内存），"
            "疑似误传。确有此需求请设环境变量 PAI_MAX_DIGITS=0 解除限制。"
        )
    return backend_name(backend)   # 未知后端在此抛 ValueError


# --------------------------------------------------------------------------
# 核心 API
# --------------------------------------------------------------------------
def _raw_int(digits: int, backend: str, be: str, use_cache: bool) -> int:
    """
    返回 floor(π·10^digits)。

    关键：**先拿十进制数字串，再用 GMP 分治解析**。
    绝不走 "pi_scaled_int() 得到 int -> str(val) 存缓存" 这条往返：
    CPython 3.10 的 int→str 是 O(n^2)，100 万位要 14 秒（3.12 也要 0.5 秒），
    比 π 计算本身（0.17 秒）还慢一个数量级。数字串本来就是缓存的真相源，
    再转回字符串纯属浪费。
    """
    key = ("raw", digits, be)
    if use_cache:
        hit = _result_get(key)
        if hit is not None:
            return hit

    s = _digits_str(digits, backend, use_cache)
    # fast_int 在无 GMP 时回退内置 int(s)，会撞上 4300 位闸门；
    # 临时放开并在返回前恢复宿主原本的值，不留全局副作用。
    from ._core import _temporarily_allow_big_int_str
    with _temporarily_allow_big_int_str(digits + 1):
        val = fast_int(s)
    if use_cache:
        _result_put(key, val)
    return val


def raw(digits: int, backend: str = "auto", use_cache: bool = True) -> int:
    """
    返回 floor(π · 10^digits)，Python int。

    >>> raw(5)
    314159

    注意：返回的是 Python int。若你想自己 ``str(v)`` 且位数 >4300，
    需先显式调用 ``pai.ensure_int_str_limit(位数+1)``；本库不会替你
    修改解释器的全局限制。也可直接用 ``p()`` / ``digits()`` 取字符串。
    """
    be = _validate(digits, backend)
    return _raw_int(digits, backend, be, use_cache)


def digits(digits: int, backend: str = "auto", use_cache: bool = True) -> str:
    """
    返回 π 小数点后的 digits 位（不含 "3."）。

    >>> digits(10)
    '1415926535'
    """
    be = _validate(digits, backend)
    key = ("digits", digits, be)
    if use_cache:
        hit = _result_get(key)
        if hit is not None:
            return hit
    s = _digits_str(digits, backend, use_cache)
    result = s[1:]  # 去掉前导 "3"
    if use_cache:
        _result_put(key, result)
    return result


def p(digits: int = 50, raw: bool = False, backend: str = "auto",
      use_cache: bool = True):
    """
    计算 π 到小数点后 digits 位 —— 本库的主入口。

    参数
    ----
    digits : int
        小数点后的位数，必须 >= 0
    raw : bool
        True  → 返回 int（floor(π·10^digits)），便于数值运算
        False → 返回带小数点的字符串（默认）
    backend : str
        'auto'（默认，优先 GMP）/ 'gmp' / 'python'
    use_cache : bool
        是否使用缓存（默认 True）。含前缀复用。

    示例
    ----
    >>> p(5)
    '3.14159'
    >>> p(5, raw=True)
    314159
    """
    be = _validate(digits, backend)
    if raw:
        # 与 raw() 共用同一份缓存（key = ("raw", digits, be)），避免重复转换
        return _raw_int(digits, backend, be, use_cache)

    key = ("p", digits, False, be)
    if use_cache:
        hit = _result_get(key)
        if hit is not None:
            return hit

    s = _digits_str(digits, backend, use_cache)
    if digits == 0:
        result = s
    else:
        # 前导恒为 '3'，省掉一次单字符切片与一次拼接
        result = "3." + s[1:]
    if use_cache:
        _result_put(key, result)
    return result


def _digits_str(digits: int, backend: str, use_cache: bool) -> str:
    """内部：返回含前导 3、长度为 digits+1 的数字串。

    显式指定 backend 时跳过磁盘前缀缓存的**查找**：否则交叉验证会拿到
    别的后端早已落盘的值，指定的后端根本没跑。写入仍允许（值恒定）。
    """
    if use_cache and backend == "auto":
        cached = _cache.lookup(digits)
        if cached is not None:
            return cached

    s = pi_digits_str(digits, backend)

    # 统一出口校验：无论 flint / gmp / python，都不允许把未校验的结果
    # 交给调用者或写进缓存。2.7.3 前只有「长度 + isdigit」这类形状检查，
    # 内容错了照样一路放行（缓存投毒实验证实会污染之后所有小请求）。
    #
    # scan_all=False：这一步的 O(n) 全串 isascii/isdigit 是重复的 ——
    #   flint 输出已由 _flint.compute() 全串校验并做标准规模摘要；
    #   磁盘缓存已由 _cache.disk_get() 全串校验并比对伴随摘要；
    #   gmp/python 的结果是 mpz_get_str / str(int) 产生的整数十进制串，
    #   结构上不可能夹带非数字字符。
    # 实测 2000 万位两遍扫描合计约 95 ms（+2.1%），去掉一遍后只剩
    # 前缀 153 位 + 13×24 位锚点的 O(1) 比对。全长摘要不在这里重算，
    # 那是外部来源的职责（1 亿位 blake2b 约 176 ms）。
    ok, reason = _integrity.verify_flat(
        s, check_known_digest=False, scan_all=False)
    if not ok:
        raise RuntimeError(
            f"pai 内部一致性校验失败（{reason}）：backend={backend}, digits={digits}。"
            "结果未被返回也未被缓存；请用 pai.verify_result() 复核或报告此问题。"
        )

    if use_cache:
        _cache.store(digits, s)
    return s


# --------------------------------------------------------------------------
# 辅助
# --------------------------------------------------------------------------
def verify_result(s: str) -> bool:
    """校验任意 π 十进制结果（纯数字串或带一个小数点的形式）。

    检查前 153 位公开常量、13 个深位锚点，以及 4 个标准规模
    （10万/100万/1000万/1亿位）的全长摘要。返回 bool。

    >>> verify_result("3.14159265358979323846")
    True

    这是完整性校验而非第二遍独立计算，能力边界见 ``pai._integrity``。
    """
    return _integrity.verify_result(s)


def _throttle_snapshot():
    """读取 cgroup CPU 节流计数；非 Linux / 无 cgroup 时返回 None。"""
    for path in ("/sys/fs/cgroup/cpu/cpu.stat", "/sys/fs/cgroup/cpu.stat"):
        try:
            d = {}
            with open(path) as f:
                for line in f:
                    k, v = line.split()
                    d[k] = int(v)
            if "nr_periods" in d and "nr_throttled" in d:
                return d
        except (OSError, ValueError):
            continue
    return None


def info() -> dict:
    """返回运行环境与后端信息"""
    return {
        "version": __version__,
        # 动态取值：惰性验证降级后必须如实反映，2.7.3 前这里写死 BACKEND，
        # 实测假二进制触发降级后 info() 仍报 "flint"，与 backend_name() 矛盾。
        "backend": backend_name(),
        "backend_initial": BACKEND,
        "platform": sys.platform,
        "flint_available": _flint.available(),
        "flint_binary": _flint.binary_path(),
        "flint_threshold": FLINT_MIN_DIGITS,
        "flint_verified": (_flint._probe_cache.get(_flint.find_binary())
                           if _flint.find_binary() else None),
        "gmp_available": gmp_available,
        "gmp_version": gmp_version,
        "leaf_size": get_leaf_size(),
        "digits_per_term": DIGITS_PER_TERM,
        "cache_dir": _cache.cache_dir(),
        "disk_cache_enabled": _cache.disk_enabled(),
        "disk_cache_max_digits": _cache.DISK_CACHE_MAX_DIGITS,
        "result_cache_entries": len(_RESULT_CACHE),
        "result_cache_mb": round(_RESULT_BYTES / 1048576, 2),
        "big_result_cached": _BIG_KEY is not None,
        "int_str_limit": getattr(sys, "get_int_max_str_digits", lambda: 0)(),
        "integrity_anchors": len(_integrity.ANCHORS),
        "integrity_known_digests": len(_integrity.KNOWN_DIGESTS),
        "max_digits": _HARD_MAX_DIGITS,
        "python": sys.version.split()[0],
    }


def clear_cache() -> int:
    """清空所有缓存（含结果层 LRU），返回删除的磁盘文件数"""
    _result_clear()
    return _cache.clear()


def benchmark(sizes=(10_000, 100_000, 1_000_000), backend="auto",
              verbose=True, repeats=1, throttle=False):
    """
    基准测试：各规模耗时。返回 ``[(位数, 秒), ...]``（兼容旧版）。

    参数
    ----
    repeats : int
        每个规模重复次数，取**最小**值。默认 1，行为与 2.7.2 完全一致。
    throttle : bool
        同时打印 cgroup CPU 节流率。容器里绝对秒数会随邻居负载漂移 40%+
        （见 ``pai_measurement_audit.html``），这个数字用来判断本次测量
        是否可信；**只有同窗口交替 A/B 的相对比可跨窗口比较**。

    >>> benchmark((1000, 10000), verbose=True)
    >>> benchmark((1000000,), repeats=3, throttle=True)
    """
    import time

    use_cache = False  # 基准测试必须绕过缓存
    results = []
    for n in sizes:
        best = float("inf")
        a = _throttle_snapshot() if throttle else None
        for _ in range(max(1, int(repeats))):
            t0 = time.perf_counter()
            s = pi_digits_str(n, backend)
            dt = time.perf_counter() - t0
            best = min(best, dt)
        results.append((n, best))
        if verbose:
            ok, _why = _integrity.verify_flat(s)
            extra = ""
            if throttle:
                b = _throttle_snapshot()
                if a is None or b is None:
                    extra = "  节流 n/a（非 cgroup 环境）"
                elif b["nr_periods"] > a["nr_periods"]:
                    dp = b["nr_periods"] - a["nr_periods"]
                    dt2 = b["nr_throttled"] - a["nr_throttled"]
                    extra = f"  节流 {100*dt2/dp:3.0f}%"
                else:
                    extra = "  节流 n/a（耗时不足 1 个 CFS 周期）"
            rep = f" (x{max(1, int(repeats))} 取最小)" if repeats > 1 else ""
            print(f"  {n:>9,} 位 : {best:8.3f} s   校验 "
                  f"{'OK' if ok else 'FAIL'}{rep}{extra}")
    return results
