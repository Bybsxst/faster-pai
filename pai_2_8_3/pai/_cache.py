# -*- coding: utf-8 -*-
"""
pai._cache —— 结果缓存

设计要点：
  1. 内存缓存优先，避免同进程内重复计算
  2. 磁盘缓存跨进程复用（百万位约 1 MB，值得落盘）
  3. **前缀复用**：已算出 1,000,000 位时，请求 500,000 位不需要重算，
     直接截取前 500,001 位即可（级数收敛保证前缀绝对正确）

可用环境变量：
  PAI_CACHE_DIR  自定义缓存目录
  PAI_NO_CACHE=1 禁用磁盘缓存
"""

from __future__ import annotations

import os
import tempfile
import threading

from . import _integrity

__all__ = [
    "cache_dir",
    "mem_get", "mem_put",
    "disk_get", "disk_put",
    "lookup", "store",
    "clear", "disk_enabled",
]

_MEM: dict[int, str] = {}
# _MEM 被 lookup() 的「列出全部 size → 逐个取」组合访问，不是只读；
# 多线程下需要一把锁保证组合操作之间不被插入 mem_put。
_LOCK = threading.RLock()

_NO_CACHE = os.environ.get("PAI_NO_CACHE", "").strip().lower() in ("1", "true", "yes", "on")

# 超过此位数的结果只留内存、不落盘。
# 理由：1 亿位 = 100 MB，手机上磁盘紧张且写盘要 ~0.1 s；
# 内存里那份仍可用于前缀复用。设成 0 可完全禁用磁盘缓存。
DISK_CACHE_MAX_DIGITS = int(os.environ.get("PAI_DISK_CACHE_MAX", "10000000"))


def disk_enabled() -> bool:
    """磁盘缓存是否启用（受 PAI_NO_CACHE 控制）"""
    return not _NO_CACHE


def cache_dir() -> str:
    """缓存目录：优先 PAI_CACHE_DIR，否则按平台取用户缓存目录"""
    env = os.environ.get("PAI_CACHE_DIR")
    if env:
        return os.path.expanduser(env)
    if os.name == "nt":  # Windows
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
        return os.path.join(base, "pai", "cache")
    if os.name == "posix":
        if "darwin" in os.sys.platform:  # macOS
            return os.path.expanduser("~/Library/Caches/pai")
        return os.path.expanduser("~/.cache/pai")
    return os.path.expanduser("~/.cache/pai")


def _path(digits: int) -> str:
    return os.path.join(cache_dir(), f"pi_{digits}.txt")


def _digest_path(digits: int) -> str:
    """伴随摘要文件。2.7.2 及更早写入的缓存没有它，读取时按「无摘要」兼容。"""
    return _path(digits) + ".blake2b"


# --------------------------------------------------------------------------
# 内存
# --------------------------------------------------------------------------
def mem_get(digits: int):
    """精确命中，未命中返回 None"""
    with _LOCK:
        return _MEM.get(digits)


def mem_put(digits: int, s: str) -> None:
    with _LOCK:
        _MEM[digits] = s


# --------------------------------------------------------------------------
# 磁盘
# --------------------------------------------------------------------------
def disk_get(digits: int):
    """读取磁盘缓存（精确位数），**校验内容**，失败返回 None。

    2.7.3 前这里只查长度 + isdigit，投毒文件会被静默接受并经由前缀复用
    污染之后所有小请求。现在四道关：
      1) 长度          2) ASCII 数字 / π 前 153 位 / 13 个深位锚点
      3) 标准规模全长摘要    4) 伴随摘要文件（我们自己写入的缓存）
    伴摘要文件缺失时不拒绝（兼容旧缓存），但前 3 道仍然生效。
    """
    if not disk_enabled():
        return None
    p = _path(digits)
    try:
        with open(p, "r", encoding="ascii") as f:
            s = f.read().strip()
        if len(s) != digits + 1:
            return None
        # 先看有没有伴随摘要：有就由它承担全长校验，跳过内置的
        # KNOWN_DIGESTS 检查（两者都是对同一个串做 blake2b，不必算两遍）；
        # 没有（2.7.2 及更早的缓存）则由 verify_flat 的已知摘要兜底。
        want = None
        try:
            with open(_digest_path(digits), "r", encoding="ascii") as f:
                want = f.read().strip()
        except OSError:
            pass
        ok, _reason = _integrity.verify_flat(s, check_known_digest=(want is None))
        if not ok:
            return None
        if want and want != _integrity.digest(s):
            return None
        return s
    except (OSError, UnicodeError):
        return None


def disk_put(digits: int, s: str) -> None:
    """写入磁盘缓存（失败静默，缓存不是关键路径）"""
    if not disk_enabled() or digits > DISK_CACHE_MAX_DIGITS:
        return
    d = cache_dir()
    try:
        os.makedirs(d, exist_ok=True)
        # 临时名必须唯一：原先固定为 pi_<n>.txt.tmp，多进程/多线程
        # 同时写同一位数时会互相 truncate，后 replace 的一方因 tmp
        # 已不存在而抛 FileNotFoundError —— 被下面的 except 静默吞掉。
        fd, tmp = tempfile.mkstemp(prefix=f"pi_{digits}_", suffix=".tmp", dir=d)
        os.close(fd)
        try:
            with open(tmp, "w", encoding="ascii") as f:
                f.write(s)
            os.replace(tmp, _path(digits))  # 原子写，避免读到半截文件
            # 摘要后写：即使摘要没落盘，数据本身仍可用（读取端兼容无摘要）
            # 同样必须用唯一临时名，否则多进程并发写同一位数会互相 truncate
            dfd, dtmp = tempfile.mkstemp(prefix=f"pi_{digits}_", suffix=".dtmp", dir=d)
            os.close(dfd)
            try:
                with open(dtmp, "w", encoding="ascii") as f:
                    f.write(_integrity.digest(s))
                os.replace(dtmp, _digest_path(digits))
            except OSError:
                try:
                    os.unlink(dtmp)
                except OSError:
                    pass
        except OSError:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    except OSError:
        pass


# --------------------------------------------------------------------------
# 前缀复用查找
# --------------------------------------------------------------------------
def _cached_sizes() -> list[int]:
    """列出所有可用（内存 + 磁盘）的已缓存位数，降序"""
    with _LOCK:
        sizes = set(_MEM.keys())
    if disk_enabled():
        try:
            with os.scandir(cache_dir()) as it:
                for e in it:
                    # 只认 .txt：伴随的 .txt.blake2b 不会混进位数列表
                    if e.is_file() and e.name.startswith("pi_") and e.name.endswith(".txt"):
                        try:
                            sizes.add(int(e.name[3:-4]))
                        except ValueError:
                            pass
        except OSError:
            pass
    return sorted(sizes, reverse=True)


def lookup(digits: int):
    """
    查找 digits 位的结果。

    先精确命中；否则从**最小的、不低于 digits** 的缓存里截取前缀。
    找不到返回 None。
    """
    hit = mem_get(digits)
    if hit is not None:
        return hit
    hit = disk_get(digits)
    if hit is not None:
        mem_put(digits, hit)
        return hit

    for size in _cached_sizes():
        if size >= digits:
            src = mem_get(size)
            if src is None:
                src = disk_get(size)
                if src is not None:
                    mem_put(size, src)
            if src is not None:
                return src[: digits + 1]
    return None


def store(digits: int, s: str) -> None:
    """同时写入内存与磁盘缓存"""
    mem_put(digits, s)
    disk_put(digits, s)


def clear() -> int:
    """清空内存缓存与磁盘缓存，返回删除的磁盘文件数"""
    removed = 0
    with _LOCK:
        _MEM.clear()
    if disk_enabled():
        try:
            with os.scandir(cache_dir()) as it:
                for e in it:
                    if e.is_file() and e.name.startswith("pi_") and (
                        e.name.endswith(".txt") or e.name.endswith(".txt.blake2b")
                    ):
                        try:
                            os.remove(e.path)
                            removed += 1
                        except OSError:
                            pass
        except OSError:
            pass
    return removed
