# -*- coding: utf-8 -*-
"""
FLINT / C++ 高性能后端

这是 pai 最快的路径：调用编译好的 C++ 程序（Chudnovsky 二进制分裂 +
FLINT fft_small 大数乘法 + FLINT radix 十进制转换 + FLINT sqrt/div +
5^N 构造 10^(2d)）。实测 π 1 亿位约 19 秒（低负载窗口），比纯 Python 后端快两个数量级。

二进制按 CPU 架构放在 ``_bin/<machine>/pai_bin``，例如：

    pai/_bin/x86_64/pai_bin      ← 桌面 / 服务器 Linux
    pai/_bin/aarch64/pai_bin     ← ARM64（含 Termux 手机）

查找顺序：

    1. 环境变量 PAI_BIN 指定的路径
    2. 本包内 ``_bin/<当前架构>/pai_bin``
    3. 本包内 ``_bin/pai_bin``（兼容旧布局，会先做架构校验）
    4. PATH 中的 pai_bin

**判定分两层**：
  1. 快速判定 —— 按架构分目录存放（``_bin/<machine>/``）+ 可执行位。
     ARM 手机上根本没有 x86_64 目录，这一步就能直接降级，无需执行。
  2. 惰性验证 —— 不再单独启动一个 1000 位探针进程（实测约 5.5 ms，
     对 10 万位请求占 1/4）。改为**把第一次真实请求当作探针**：
     成功即验证通过；执行失败则标记不可用并抛异常，由上层降级到 gmp。
     这样每个进程省掉一次完整的 fork/exec/动态链接/FLINT 初始化。

阈值说明
--------
进程启动 + 临时文件读写约几毫秒，对十万位以上的计算可以忽略；
但对几十位的小请求反而不划算，因此只有位数达到 FLINT_MIN_DIGITS
才走这条路径。
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tempfile

from . import _integrity

#: 低于此位数不值得启动外部进程
FLINT_MIN_DIGITS = 100_000

#: 探针规模：足够小以保证探测本身很快，又足够大以走完整代码路径
_PROBE_DIGITS = 1000

_ENV_QUIET = {"PAI_LIB_QUIET": "1"}

# 探测结果缓存：path -> bool
_probe_cache: dict[str, bool] = {}

# 已确认执行失败的路径（例如同架构但缺动态库、Android 禁止执行）
_failed: set[str] = set()

# find_binary() 的结果缓存。
# 关键：backend_name("auto") 在每次 API 调用里都会走 _validate ->
# available() -> find_binary()。若不缓存，每次调用都要做上千次
# os.stat / os.access 以及一遍 shutil.which(PATH)，实测约 0.9 ms/次，
# 比很多小位数计算本身还贵。二进制可用性在进程内不会变，故缓存一次。
_binary_cache: str | None = None
_binary_cache_set = False


def _machine() -> str:
    """当前 CPU 架构，如 x86_64 / aarch64 / armv7l"""
    try:
        return platform.machine().lower()
    except Exception:  # pragma: no cover
        return ""


def _package_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _candidate_paths() -> list[str]:
    here = _package_dir()
    m = _machine()
    paths = []

    env = os.environ.get("PAI_BIN")
    if env:
        paths.append(env)

    # 主 wheel 是 py3-none-any，但内含 Linux x86_64 ELF。macOS / Windows
    # 上 platform.machine() 同样可能是 x86_64，find_binary() 会乐观返回
    # 这个跑不起来的二进制，让 info() 短暂谎报 flint 可用（惰性验证兜底
    # 能降级，但白跑一次 fork/exec）。非 Linux 时只认用户显式 PAI_BIN：
    # 那是用户自己指定的路径，由用户负责其可用性。
    if sys.platform != "linux":
        return paths

    # 架构专属目录（首选）
    if m:
        paths.append(os.path.join(here, "_bin", m, "pai_bin"))
    # 常见别名：aarch64 与 arm64 指同一架构
    if m in ("aarch64", "arm64"):
        paths.append(os.path.join(here, "_bin", "arm64", "pai_bin"))
        paths.append(os.path.join(here, "_bin", "aarch64", "pai_bin"))
    if m in ("x86_64", "amd64"):
        paths.append(os.path.join(here, "_bin", "amd64", "pai_bin"))

    # 旧布局（会经过探针校验，架构不匹配时自动降级）
    paths.append(os.path.join(here, "_bin", "pai_bin"))
    paths.append(os.path.join(here, "pai_bin"))

    found = shutil.which("pai_bin")
    if found:
        paths.append(found)
    return paths


def _normalize_output(text: str, digits: int) -> str | None:
    """把 C++ 输出规范成「纯数字串」（含前导 3，长度 digits+1）。

    pai_bin 实际写的是**不带小数点**的纯数字串；历史上文档与部分调用点
    按带点格式写，所以两种都接受。但**只接受至多一个、且位置正确的小数点**：
    旧写法 ``text.replace(".", "")`` 会把任意多个多余小数点一并吞掉，
    畸形输出仍能凑出正确长度。返回 None 表示格式非法。
    """
    if not isinstance(text, str):
        return None
    if len(text) == digits + 1 and text.isascii() and text.isdigit():
        return text
    if (len(text) == digits + 2 and text[0] == "3" and text[1] == "."
            and text[2:].isascii() and text[2:].isdigit()):
        return "3" + text[2:]
    return None


def _probe(exe: str) -> bool:
    """跑一次小规模计算，确认二进制真的能在当前机器上执行。"""
    if exe in _probe_cache:
        return _probe_cache[exe]

    ok = False
    tmpdir = None
    try:
        tmpdir = tempfile.mkdtemp(prefix="pai_probe_")
        out = os.path.join(tmpdir, "p.txt")
        env = dict(os.environ)
        env.update(_ENV_QUIET)
        # 用与 compute() 完全相同的参数，确保探测的是真实代码路径
        proc = subprocess.run(
            [exe, str(_PROBE_DIGITS), "flint", "flintmin=256",
             "leaf=32", "trunc=64", "--quiet", f"--out={out}"],
            env=env, timeout=30,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if proc.returncode == 0 and os.path.isfile(out):
            with open(out, "r") as f:
                text = f.read().strip()
            # 格式 + 完整性（前缀 153 位 / 深位锚点 / 已知规模摘要）
            flat = _normalize_output(text, _PROBE_DIGITS)
            ok = flat is not None and flat.startswith("3") and _integrity.verify_flat(flat)[0]
    except Exception:  # noqa: BLE001 - 任何异常都视为不可用
        ok = False
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)

    _probe_cache[exe] = ok
    return ok


def verify(exe: str | None = None) -> bool:
    """显式跑一次 1000 位计算，确认二进制真的能执行（诊断用）。"""
    if exe is None:
        exe = find_binary()
    if not exe:
        return False
    return _probe(exe)


def find_binary() -> str | None:
    """返回可用的 C++ 二进制路径。

    这里只做**快速判定**（文件存在 + 可执行位 + 架构目录匹配），
    不启动进程。真正的执行验证交给第一次 compute()，失败会自动降级。
    """
    global _binary_cache, _binary_cache_set
    if _binary_cache_set:
        return _binary_cache

    found = None
    for p in _candidate_paths():
        if not p or not os.path.isfile(p) or not os.access(p, os.X_OK):
            continue
        found = p
        break
    _binary_cache = found
    _binary_cache_set = True
    return found


def reset_binary_cache() -> None:
    """清空探测缓存（改了 PAI_BIN 或换了环境时调用）。"""
    global _binary_cache, _binary_cache_set
    _binary_cache = None
    _binary_cache_set = False
    _probe_cache.clear()
    _failed.clear()


def available() -> bool:
    """FLINT/C++ 后端是否可用（乐观判定，执行过且成功后才最终确认）。"""
    exe = find_binary()
    return exe is not None and exe not in _failed


def binary_path() -> str | None:
    """可用二进制的路径（便于诊断）。"""
    return find_binary()


def compute(digits: int, timeout: float | None = None) -> str:
    """
    调用 C++ 二进制计算 π 的前 ``digits`` 位小数。

    返回**纯数字串**（含前导 3、不含小数点、不含换行），长度 ``digits+1``。
    失败时抛出 RuntimeError，由上层决定是否回退。
    （历史 docstring 误写成含小数点；C++ 侧一直输出纯数字串。）
    """
    exe = find_binary()
    if exe is None:
        raise RuntimeError("pai_bin not found")
    if exe in _failed:
        raise RuntimeError("pai_bin previously failed on this machine")

    tmpdir = tempfile.mkdtemp(prefix="pai_")
    out = os.path.join(tmpdir, "pi.txt")
    try:
        env = dict(os.environ)
        env.update(_ENV_QUIET)
        # 与 pai_main 的 OPTIMAL 配置保持一致：
        #   flint（启用 FLINT）、flintmin=256（2.8.0 起也是 C++ 默认值）、
        #   leaf=32、trunc=64（2.8.1 起也是 C++ 默认值）。
        #   两处曾长期只在这里显式传、C++ 默认不同步，导致「直调基准」用次优参数。
        #   2.8.2 起再加 --no-newline：结果文件就是 flat.encode("ascii")，
        #   Python 侧可 bytes 直读并直接做全文摘要（见 _integrity.verify_bytes）。
        #   C++ 默认（直调 / pai_compute FFI）仍写换行，行为不变。
        cmd = [
            exe, str(digits),
            "flint", "flintmin=256", "leaf=32", "trunc=64",
            "--quiet", "--no-newline", f"--out={out}",
        ]
        proc = subprocess.run(
            cmd, env=env, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if proc.returncode != 0:
            msg = proc.stderr.decode("utf-8", "replace").strip()
            # 126/127 = 无法执行 / 找不到解释器，属永久性错误；
            # 其他（例如临时目录不可写返回 2）不标记，留给下次重试。
            if proc.returncode in (126, 127) or "Exec format error" in msg:
                _failed.add(exe)
                _probe_cache[exe] = False
            raise RuntimeError(
                f"pai_bin failed (rc={proc.returncode}): {msg[:400]}"
            )
        # 2.8.2：以 bytes 读，避免文本模式的解码后再 .strip() 一次 100 MB
        # 拷贝，也让全文摘要可以直接对文件内容做（零 encode 拷贝）。
        with open(out, "rb") as f:
            raw = f.read()
        bad = None
        ok, reason = _integrity.verify_bytes(raw, digits)
        if ok:
            # 摘要逐字节一致 ⇒ 前缀/锚点/ASCII/isdigit 自动全部成立。
            try:
                text = raw.decode("ascii")
            except UnicodeDecodeError:
                bad = "integrity check failed: non-ascii bytes"
        elif reason == "no known digest":
            # 非标准规模没有全文摘要常量：回退到原来的四道关，但
            # scan_all=False —— 因为 _normalize_output 已做过全串
            # isascii()/isdigit() 检查，不必再扫一遍（2.7.3 加的参数）。
            try:
                text = raw.decode("ascii")
            except UnicodeDecodeError:
                text = None
                bad = "malformed output (non-ascii bytes)"
            if text is not None:
                flat = _normalize_output(text, digits)
                if flat is None or not flat.startswith("3"):
                    bad = "malformed output (length/format)"
                else:
                    ok2, reason2 = _integrity.verify_flat(flat, scan_all=False)
                    if not ok2:
                        bad = f"integrity check failed: {reason2}"
        else:
            bad = f"integrity check failed: {reason}"
        if bad:
            _failed.add(exe)
            _probe_cache[exe] = False
            raise RuntimeError(f"pai_bin {bad}")
        _probe_cache[exe] = True
        return text
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"pai_bin timed out after {timeout}s")
    except OSError as e:
        # 例如 Exec format error（架构不匹配但目录名碰巧相同）
        _failed.add(exe)
        _probe_cache[exe] = False
        raise RuntimeError(f"pai_bin cannot be executed: {e}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
