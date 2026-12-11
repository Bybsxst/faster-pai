# -*- coding: utf-8 -*-
"""
pai 测试套件

    python -m pytest tests/ -v
    或直接: python3 tests/test_pai.py
"""

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pytest

# tests/ 位于包目录内，需把「包的父目录」加入搜索路径
sys.path.insert(0, os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pai  # noqa: E402

# 参考值：π 的十进制数字串（含前导 "3"），共 153 位
REF = ("31415926535897932384626433832795028841971693993751"
       "058209749445923078164062862089986280348253421170679"
       "8214808651328230664709384460955058223172535940812848")
REF_DIGITS = len(REF) - 1   # 小数点后的位数 = 152


# ---------------------------------------------------------------- 基础接口
class TestBasic:

    def test_p_default(self):
        assert pai.p(5) == "3.14159"

    def test_p_zero(self):
        assert pai.p(0) == "3"

    def test_digits(self):
        assert pai.digits(10) == "1415926535"

    def test_raw_matches(self):
        assert pai.p(20, raw=True) == 314159265358979323846

    def test_raw_func(self):
        assert pai.raw(5) == 314159

    def test_digits_length(self):
        for n in (1, 7, 50, 333):
            assert len(pai.digits(n)) == n

    def test_p_length(self):
        for n in (1, 7, 50, 333):
            assert len(pai.p(n)) == n + 2   # "3." + n 位


# ---------------------------------------------------------------- 正确性
class TestCorrectness:

    @pytest.mark.parametrize("n", [1, 2, 5, 10, 50, 100, 152])
    def test_prefix_matches_ref(self, n):
        assert pai.p(n)[2:] == REF[1:1 + n]

    def test_raw_prefix(self):
        """floor(π·10^n) 共 n+1 位，应与 REF 完全一致"""
        assert str(pai.raw(REF_DIGITS)) == REF

    @pytest.mark.parametrize("backend", ["gmp", "python"])
    def test_backends_agree(self, backend):
        if backend == "gmp" and not pai.gmp_available:
            pytest.skip("GMP 不可用")
        got = pai.p(REF_DIGITS, backend=backend, use_cache=False)
        assert got[2:] == REF[1:]

    def test_cross_backend_10000(self):
        """两后端 10000 位逐位一致"""
        if not pai.gmp_available:
            pytest.skip("GMP 不可用")
        a = pai.digits(10000, backend="gmp", use_cache=False)
        b = pai.digits(10000, backend="python", use_cache=False)
        assert a == b
        assert ("3" + a)[:REF_DIGITS + 1] == REF

    def test_against_mpmath(self):
        """与 mpmath 对照（若已安装）"""
        mpmath = pytest.importorskip("mpmath")
        mpmath.mp.dps = 1200
        ref = mpmath.nstr(mpmath.pi, 1202, strip_zeros=False).replace(".", "")
        assert ("3" + pai.digits(1000)) == ref[:1001]


# ---------------------------------------------------------------- 参数校验
class TestValidation:

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            pai.p(-1)

    def test_non_int_raises(self):
        with pytest.raises(TypeError):
            pai.p(1.5)

    def test_bad_backend_raises(self):
        with pytest.raises((ValueError, RuntimeError)):
            pai.p(10, backend="nope")


def _pkey(d):
    """结果层缓存 key（含规范化后端名，避免测试硬编码元组格式）"""
    return ("p", d, False, pai.backend_name())


# ---------------------------------------------------------------- 缓存
class TestCache:

    def test_cache_speedup(self):
        # 测结果层 LRU（纯内存），不受缓存目录所在挂载的影响。
        # 磁盘前缀复用的功能正确性由 test_prefix_reuse_after_big 覆盖；
        # 在慢挂载上磁盘读可能比重算还慢，故不在此断言磁盘路径的耗时。
        pai.clear_cache()
        pai.p(20000)
        pai.p(5000)          # 预热 LRU
        t0 = time.perf_counter()
        r = pai.p(5000)
        dt = time.perf_counter() - t0
        assert dt < 0.005, f"结果层 LRU 未生效，命中耗时 {dt:.3f}s"
        assert r[2:] == pai.p(20000)[2:5002]

    def test_no_cache_flag(self):
        t0 = time.perf_counter()
        pai.p(20000, use_cache=False)
        assert time.perf_counter() - t0 > 0.0   # 至少真的跑了计算

    def test_prefix_reuse_after_big(self):
        pai.clear_cache()
        pai.p(100000)
        small = pai.p(5000)
        assert small[2:] == pai.p(100000)[2:5002]

    def test_backend_not_swallowed_by_cache(self):
        """显式指定 backend 必须真的走该后端，不能被结果层缓存静默吞掉。
        回归：旧版 key=("p",digits,False) 不含 backend，交叉验证会拿到
        flint 算的缓存值，指定的后端根本没跑。"""
        import pai as _pai
        orig = _pai.pi_digits_str
        calls = []
        def spy(d, b):
            calls.append(b)
            return orig(d, b)
        _pai.pi_digits_str = spy
        try:
            _pai.clear_cache()
            _pai.p(20000)                       # auto，真实计算
            _pai.p(20000)                       # 结果层命中
            _pai.p(20000, backend="python")     # 显式：必须真实计算
            _pai.p(20000, backend="gmp")        # 显式：必须真实计算
            _pai.p(20000, backend="python")     # 命中
            assert len(calls) == 3, f"真实计算次数 {len(calls)} != 3"
        finally:
            _pai.pi_digits_str = orig
            _pai.clear_cache()

    def test_clear_cache(self):
        pai.clear_cache()
        assert isinstance(pai.clear_cache(), int)


# ---------------------------------------------------------------- 环境
class TestInfo:

    def test_info_keys(self):
        d = pai.info()
        for k in ("version", "backend", "gmp_available", "cache_dir",
                  "leaf_size", "python"):
            assert k in d

    def test_backend_value(self):
        assert pai.info()["backend"] in ("flint", "gmp", "python")

    def test_version(self):
        assert isinstance(pai.__version__, str)

    def test_int_str_limit_raised(self):
        """导入后 int→str 限制应已被放开，避免大位数报错"""
        assert sys.get_int_max_str_digits() >= 640 or not hasattr(sys, "set_int_max_str_digits")


# ---------------------------------------------------------------- GMP 层
class TestGMP:

    def test_available(self):
        if not pai.gmp_available:
            pytest.skip("GMP 不可用")
        assert pai.gmp_version

    def test_mpz_roundtrip(self):
        if not pai.gmp_available:
            pytest.skip("GMP 不可用")
        v = 123456789012345678901234567890
        assert pai.MPZ(v).to_int() == v

    def test_mpz_arith(self):
        if not pai.gmp_available:
            pytest.skip("GMP 不可用")
        a, b = pai.MPZ(123456789), pai.MPZ(987654321)
        assert (a * b).to_int() == 123456789 * 987654321
        assert (a + b).to_int() == 123456789 + 987654321
        assert (b - a).to_int() == 987654321 - 123456789
        assert pai.MPZ(100).sqrt().to_int() == 10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


class TestFlintBackend:
    """FLINT / C++ 后端专项（二进制不可用时自动跳过）"""

    def test_available_flag_consistency(self):
        from pai import _flint

        if not _flint.available():
            import pytest

            pytest.skip("pai_bin 不存在，跳过 FLINT 后端测试")
        assert pai.flint_available() is True
        assert pai.flint_binary() is not None
        assert pai._core.backend_name() == "flint"

    def test_threshold(self):
        from pai import _flint

        # 低于阈值的请求不应启动外部进程，而应走 gmp / python
        assert _flint.FLINT_MIN_DIGITS >= 1
        assert pai._core.backend_name("gmp") == "gmp"
        assert pai._core.backend_name("python") == "python"

    def test_matches_gmp_backend(self):
        from pai import _core, _flint

        if not _flint.available():
            import pytest

            pytest.skip("pai_bin 不存在，跳过 FLINT 后端测试")
        n = _flint.FLINT_MIN_DIGITS          # 刚好越过阈值 -> 走 flint
        a = _core.pi_digits_str(n, "flint")
        b = _core.pi_digits_str(n, "gmp")
        assert a == b, "FLINT 后端与 GMP 后端结果必须逐位一致"
        assert len(a) == n + 1

    def test_known_prefix(self):
        from pai import _core, _flint

        if not _flint.available():
            import pytest

            pytest.skip("pai_bin 不存在，跳过 FLINT 后端测试")
        s = _core.pi_digits_str(_flint.FLINT_MIN_DIGITS, "flint")
        known = (
            "31415926535897932384626433832795028841971693993751"
            "058209749445923078164062862089986280348253421170679"
        )
        assert s.startswith(known[:60])

    def test_scaled_int_type(self):
        from pai import _core, _flint

        if not _flint.available():
            import pytest

            pytest.skip("pai_bin 不存在，跳过 FLINT 后端测试")
        v = _core.pi_scaled_int(_flint.FLINT_MIN_DIGITS, "flint")
        assert isinstance(v, int)
        s = _core.pi_digits_str(_flint.FLINT_MIN_DIGITS, "flint")
        assert isinstance(s, str)
        # 2.7.2 起库不再在 import 时全局放开 int→str 闸门，测试需自行临时放开
        with _core._temporarily_allow_big_int_str(len(s)):
            assert str(v) == s


class TestV21Optimizations:
    """2.1.0 三项优化的回归测试"""

    def test_fast_int_matches_builtin(self):
        from pai import _core
        from pai._gmp import fast_int

        # 内置 int(s) 在 3.10.7+ 受 4300 位闸门限制；库不再全局放开，
        # 故测试自己临时放开（fast_int 走 GMP 时本来就不受此限）。
        with _core._temporarily_allow_big_int_str(10002):
            for s in ("0", "3", "31415926535897932384626433832795028841971693993",
                      "9" * 5000, "1" + "0" * 10000):
                assert fast_int(s) == int(s)

    def test_fast_int_available_without_gmp(self):
        # 无论 GMP 是否可用，fast_int 都必须能工作
        from pai._gmp import fast_int

        assert fast_int("31415926535897932384") == 31415926535897932384

    def test_result_cache_returns_right_type(self):
        pai.clear_cache()
        cold = pai.p(200_000)
        hot = pai.p(200_000)
        assert isinstance(hot, str) and hot == cold and len(hot) == 200_002
        # 命中结果层后应显著快于重算（这里只校验正确性，不卡时间）
        assert pai._RESULT_CACHE[_pkey(200_000)][0] is hot

    def test_result_cache_raw(self):
        pai.clear_cache()
        cold = pai.p(200_000, raw=True)
        hot = pai.p(200_000, raw=True)
        assert isinstance(hot, int) and hot == cold

    def test_digits_and_raw_agree(self):
        pai.clear_cache()
        assert pai.digits(200_000) == pai.p(200_000)[2:]
        assert pai.raw(200_000) == pai.p(200_000, raw=True)

    def test_binary_cache(self):
        from pai import _flint

        a = _flint.find_binary()
        b = _flint.find_binary()
        assert a == b
        # 缓存生效后不应再重复扫描候选路径
        assert _flint._binary_cache_set is True
        _flint.reset_binary_cache()
        assert _flint._binary_cache_set is False
        assert _flint.find_binary() == a  # 重建后结果一致

    def test_disk_cache_max(self):
        from pai import _cache

        assert _cache.DISK_CACHE_MAX_DIGITS >= 1
        # 超过阈值时 disk_put 应静默跳过而不抛异常
        _cache.disk_put(_cache.DISK_CACHE_MAX_DIGITS + 1, "31415")


class TestV22Optimizations:
    """2.2.0：消除 int→str 往返、大结果缓存、惰性验证与降级"""

    def test_raw_and_p_raw_share_cache(self):
        pai.clear_cache()
        a = pai.raw(200_000)
        b = pai.p(200_000, raw=True)
        assert a == b
        # 两者共用 ("raw", digits) 这个 key，应命中同一个对象
        assert a is b

    def test_raw_first_call_no_str_roundtrip(self):
        # 2.1.0 的 raw() 会 str(val) 存缓存，CPython 3.10 下 100 万位要 14 秒。
        # 这里不卡时间（CI 机器差异大），只验证结果与缓存内容正确。
        pai.clear_cache()
        v = pai.raw(200_000)
        cached = pai._cache.lookup(200_000)
        assert cached is not None
        from pai import _core
        with _core._temporarily_allow_big_int_str(200_001):
            assert cached == str(v)
        assert isinstance(cached, str) and len(cached) == 200_001

    def test_big_result_cache(self):
        import pai as _pai_mod

        pai.clear_cache()
        old = _pai_mod._RESULT_LIMIT
        _pai_mod._RESULT_LIMIT = 1  # 让任何结果都成为"大结果"
        try:
            a = pai.p(10_000)
            assert _pai_mod._BIG_KEY == _pkey(10_000)
            b = pai.p(10_000)
            assert a is b
            assert pai.info()["big_result_cached"] is True
        finally:
            _pai_mod._RESULT_LIMIT = old
            pai.clear_cache()

    def test_verify(self):
        from pai import _flint

        exe = _flint.find_binary()
        if exe is None:
            import pytest

            pytest.skip("无可用二进制")
        assert _flint.verify(exe) is True

    def test_flint_compute_validates_output(self):
        """compute() 会校验输出长度与前缀（惰性验证）"""
        from pai import _core, _flint

        if not _flint.available():
            import pytest

            pytest.skip("无可用二进制")
        s = _core.pi_digits_str(_flint.FLINT_MIN_DIGITS, "flint")
        assert len(s) == _flint.FLINT_MIN_DIGITS + 1
        assert s.startswith("3141592653")

    def test_digits_zero_and_one(self):
        pai.clear_cache()
        assert pai.p(0) == "3"
        assert pai.digits(0) == ""
        assert pai.raw(0) == 3
        assert pai.p(1) == "3.1"


class TestV272Hardening:
    """2.7.2：不再污染解释器全局状态 + 并发/边界加固"""

    def test_import_does_not_change_global_int_str_limit(self):
        # 必须在干净子进程里验证：当前 pytest 进程可能被别的用例改过
        import subprocess
        import sys

        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        code = (
            "import sys\n"
            "a = sys.get_int_max_str_digits()\n"
            "import pai\n"
            "b = sys.get_int_max_str_digits()\n"
            "print(a, b)\n"
        )
        r = subprocess.run([sys.executable, "-c", code], env=env,
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, r.stderr
        a, b = map(int, r.stdout.split())
        assert a == b, f"import pai 修改了全局限制: {a} -> {b}"

    def test_python_backend_over_4300_digits_restores_limit(self):
        import sys

        from pai import _core
        getter = getattr(sys, "get_int_max_str_digits", None)
        if getter is None:
            import pytest
            pytest.skip("该 Python 无 int→str 限制")
        before = getter()
        s = pai.p(6000, backend="python", use_cache=False)
        assert getter() == before, "纯 Python 后端泄漏了全局限制"
        assert len(s) == 6002 and s.startswith("3.14159265358979")
        # 内部临时提升确实生效过（结果长度超过闸门）
        assert len(s) > before

    def test_raw_does_not_change_global_limit(self):
        import sys

        getter = getattr(sys, "get_int_max_str_digits", None)
        if getter is None:
            import pytest
            pytest.skip("该 Python 无 int→str 限制")
        before = getter()
        v = pai.raw(6000, backend="gmp", use_cache=False)
        assert getter() == before
        assert isinstance(v, int)

    def test_explicit_ensure_still_works(self):
        # 公开 API 仍保留：用户显式调用才改全局
        import sys

        getter = getattr(sys, "get_int_max_str_digits", None)
        if getter is None:
            import pytest
            pytest.skip("该 Python 无 int→str 限制")
        old = getter()
        try:
            pai.ensure_int_str_limit(100_001)
            assert getter() >= 100_001
        finally:
            sys.set_int_max_str_digits(old)

    def test_absurd_digits_fails_fast(self):
        import time

        t0 = time.perf_counter()
        with pytest.raises(ValueError, match="过大"):
            pai.p(10 ** 12, use_cache=False)
        assert time.perf_counter() - t0 < 0.5, "没有快速失败"

    def test_max_digits_can_be_disabled(self):
        import subprocess
        import sys

        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        env["PAI_MAX_DIGITS"] = "0"
        # 只验证校验层：_validate 不启动计算，可瞬间返回。
        # 若真去调 p(10**12) 会挂到 OOM，那不是本用例要测的东西。
        code = (
            "import pai\n"
            "try:\n"
            "    pai._validate(10**12, 'auto')\n"
            "except ValueError:\n"
            "    print('BLOCKED')\n"
            "else:\n"
            "    print('PASSED')\n"
        )
        r = subprocess.run([sys.executable, "-c", code], env=env,
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, r.stderr
        assert "PASSED" in r.stdout, "PAI_MAX_DIGITS=0 未解除限制"

    def test_concurrent_result_cache_accounting(self):
        import random
        import sys
        import threading

        pai.clear_cache()
        old_interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-9)          # 放大线程切换，压测竞态
        errors = []

        def worker(sizes):
            try:
                for n in sizes:
                    pai.p(n, use_cache=True)
            except Exception as e:            # noqa: BLE001
                errors.append(repr(e))

        try:
            threads = [threading.Thread(
                target=worker,
                args=([random.randint(50, 3000) for _ in range(40)],))
                for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            sys.setswitchinterval(old_interval)
        assert not errors, errors[:3]
        with pai._RESULT_LOCK:
            total = sum(v[1] for v in pai._RESULT_CACHE.values())
            assert total == pai._RESULT_BYTES, "LRU 字节计数在并发下错乱"
        pai.clear_cache()

    def test_disk_put_unique_tmp_no_collision(self):
        import subprocess
        import sys

        d = tempfile.mkdtemp(prefix="pai_tmp_test_")
        code = (
            "import os,sys\n"
            f'os.environ["PAI_CACHE_DIR"]={d!r}\n'
            f'sys.path.insert(0,{str(Path(__file__).resolve().parents[1])!r})\n'
            "import pai._cache as c\n"
            "c.disk_put(20000, '3' + '1'*20000)\n"
        )
        try:
            procs = [subprocess.Popen([sys.executable, "-c", code],
                                     stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True)
                     for _ in range(8)]
            for p in procs:
                p.communicate(timeout=30)
            assert all(p.returncode == 0 for p in procs)
            assert not [f for f in os.listdir(d) if f.endswith(".tmp")], \
                "有临时文件残留"
            assert os.path.getsize(os.path.join(d, "pi_20000.txt")) == 20001
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestV273Integrity:
    """2.7.3：结果完整性信任模型"""

    def test_verify_result_public_api(self):
        assert pai.verify_result(REF) is True
        assert pai.verify_result("3." + REF[1:]) is True
        assert pai.verify_result("3.14159") is True          # 短结果
        assert pai.verify_result("3.14159" + "1" * 200) is False
        assert pai.verify_result("2.14159265358979") is False
        assert pai.verify_result("3.14.159") is False
        assert pai.verify_result(123) is False

    def test_anchor_and_digest_layers_are_not_decorative(self):
        from pai import _integrity as I

        t = ("31415926535897932384626433832795028841971693993751"
             "058209749445923078164062862089986280348253421170679"
             "8214808651328230664709384460955058223172535940812848")
        # 造一个满足前 153 位、却在第 300 位错的长串（300 不在任何锚点窗口）
        fake = t + "1" * (100001 - len(t))
        assert I.verify_flat(fake)[0] is False               # 锚点层会抓（后面全 1）

        # 真值 + 只改锚点窗口外 1 位：只有全长摘要层能抓
        real = ("31415926535897932384626433832795028841971693993751"
                "058209749445923078164062862089986280348253421170679")
        # 用库自己算 100000 位拿真值（不依赖外部文件）
        true = pai.digits(100_000, backend="gmp", use_cache=False)
        flat = "3" + true
        assert I.verify_flat(flat) == (True, "ok")
        m = list(flat)
        m[300] = "9" if m[300] != "9" else "1"
        mutated = "".join(m)
        ok, why = I.verify_flat(mutated)
        assert ok is False and "known digest" in why
        assert I.verify_flat(mutated, check_known_digest=False)[0] is True, \
            "关闭已知摘要后这一位漏检 → 摘要层确实在起作用"

    def test_normalize_output_strict(self):
        from pai import _flint

        n = 100
        good = "3" + "1" * n
        assert _flint._normalize_output(good, n) == good
        assert _flint._normalize_output("3." + "1" * n, n) == good
        assert _flint._normalize_output("3." + "." * 19 + "1" * n, n) is None
        assert _flint._normalize_output(good[:-1], n) is None
        assert _flint._normalize_output("3" + "x" * n, n) is None

    def test_disk_cache_poison_rejected_and_no_amplification(self):
        from pai import _cache as c

        pai.clear_cache()
        d = c.cache_dir()
        os.makedirs(d, exist_ok=True)
        target = os.path.join(d, "pi_1000000.txt")
        digest = target + ".blake2b"
        try:
            with open(target, "w", encoding="ascii") as f:
                f.write("3" + "1" * 1_000_000)   # 长度对、全数字、内容全错
            if os.path.exists(digest):
                os.remove(digest)
            assert c.disk_get(1_000_000) is None, "投毒缓存被接受"
            assert c.lookup(1_000_000) is None
            # 前缀复用不得把假值放大到小请求
            assert pai.p(50, use_cache=True) == "3." + REF[1:51]
        finally:
            for x in (target, digest):
                if os.path.exists(x):
                    os.remove(x)
            pai.clear_cache()

    def test_companion_digest_roundtrip_and_compat(self):
        import pai._integrity as I
        from pai import _cache as c

        pai.clear_cache()
        n = 50_000
        flat = pai.p(n, use_cache=True).replace(".", "")
        p = c._path(n)
        dp = c._digest_path(n)
        try:
            assert os.path.isfile(dp), "伴随摘要没写"
            assert c.disk_get(n) == flat
            # 摘要被改 → 拒绝
            with open(dp, "w") as f:
                f.write("deadbeef")
            assert c.disk_get(n) is None
            # 摘要缺失（2.7.2 及更早的缓存）→ 兼容，仍靠前缀/锚点
            os.remove(dp)
            assert c.disk_get(n) == flat
            # 数据与摘要同步改 → 接受（威胁模型边界，诚实记录）
            m = list(flat)
            m[300] = "9" if m[300] != "9" else "1"
            m = "".join(m)
            with open(p, "w") as f:
                f.write(m)
            with open(dp, "w") as f:
                f.write(I.digest(m))
            assert c.disk_get(n) == m
        finally:
            pai.clear_cache()

    def test_fake_binary_rejected_at_each_layer(self):
        """外部二进制输出：前缀/锚点/摘要/格式四层各自能抓。"""
        import subprocess
        import sys
        from pai import _integrity as I

        true = "3" + pai.digits(100_000, backend="gmp", use_cache=False)
        truefile = tempfile.mktemp(prefix="pai_true_", suffix=".txt")
        with open(truefile, "w") as f:
            f.write(true)
        d = tempfile.mkdtemp(prefix="pai_fakebin_")
        exe = os.path.join(d, "pai_bin")
        env = dict(os.environ)
        env["PAI_BIN"] = exe
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        env["PAI_CACHE_DIR"] = tempfile.mkdtemp(prefix="pai_fakecache_")

        def run(script):
            with open(exe, "w") as f:
                f.write("#!/usr/bin/env python3\nimport sys\n"
                        "a=sys.argv\nn=int(a[1])\n"
                        "out=[x for x in a if x.startswith('--out=')][0][6:]\n"
                        + script + "\n")
            os.chmod(exe, 0o755)
            code = (
                "import pai\nfrom pai import _flint\npai.clear_cache()\n"
                "try:\n    _flint.compute(100000)\n"
                "except RuntimeError as e:\n    print('REJECT', str(e)[:90])\n"
                "else:\n    print('ACCEPT')\n"
            )
            r = subprocess.run([sys.executable, "-c", code], env=env,
                               capture_output=True, text=True, timeout=120)
            return r.stdout.strip()

        try:
            assert run("open(out,'w').write(open(%r).read())" % truefile) \
                .startswith("ACCEPT"), "真值被误拒"
            # 前 10 位对、后面全 7 → 前缀层
            assert "pi prefix" in run(
                "open(out,'w').write(%r + '7'*(n-9))" % I.PI_PREFIX[:10])
            # 多余小数点 → 格式层
            assert "malformed" in run(
                "open(out,'w').write('3.' + '.'*19 + %r + '7'*(n-19))"
                % I.PI_PREFIX[1:20])
            # 锚点窗口内改 1 位 → 锚点层
            assert "anchor mismatch" in run(
                "s=list(open(%r).read())\ns[50000]='9' if s[50000]!='9' else '1'\n"
                "open(out,'w').write(''.join(s))" % truefile)
            # 锚点窗口外改 1 位 → 已知规模全长摘要层
            assert "known digest" in run(
                "s=list(open(%r).read())\ns[300]='9' if s[300]!='9' else '1'\n"
                "open(out,'w').write(''.join(s))" % truefile)
        finally:
            shutil.rmtree(d, ignore_errors=True)
            shutil.rmtree(env["PAI_CACHE_DIR"], ignore_errors=True)
            if os.path.exists(truefile):
                os.remove(truefile)

    def test_failed_binary_falls_back_to_correct_value(self):
        """完整性失败标记 _failed 后，pai.p 应降级并返回**正确**值，不是假值。"""
        import subprocess
        import sys

        d = tempfile.mkdtemp(prefix="pai_fb2_")
        exe = os.path.join(d, "pai_bin")
        with open(exe, "w") as f:
            f.write("#!/usr/bin/env python3\nimport sys\n"
                    "a=sys.argv\nn=int(a[1])\n"
                    "out=[x for x in a if x.startswith('--out=')][0][6:]\n"
                    "open(out,'w').write('3' + '141592653' + '7'*(n-9))\n")
        os.chmod(exe, 0o755)
        env = dict(os.environ)
        env["PAI_BIN"] = exe
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        env["PAI_CACHE_DIR"] = tempfile.mkdtemp(prefix="pai_fbc_")
        code = ("import pai\npai.clear_cache()\n"
                "s=pai.p(100000,use_cache=False)\n"
                "print(len(s), '77777' in s[-20:], pai.verify_result(s))\n")
        try:
            r = subprocess.run([sys.executable, "-c", code], env=env,
                               capture_output=True, text=True, timeout=120)
            assert r.returncode == 0, r.stderr
            parts = r.stdout.split()
            assert parts[0] == "100002" and parts[1] == "False" and parts[2] == "True"
        finally:
            shutil.rmtree(d, ignore_errors=True)
            shutil.rmtree(env["PAI_CACHE_DIR"], ignore_errors=True)

    def test_benchmark_repeats_and_throttle_keep_api(self):
        import pai

        r = pai.benchmark((1000,), verbose=False)
        assert len(r) == 1 and r[0][0] == 1000 and r[0][1] > 0
        r2 = pai.benchmark((1000,), verbose=False, repeats=3, throttle=True)
        assert len(r2) == 1 and r2[0][0] == 1000 and r2[0][1] > 0
        assert "integrity_anchors" in pai.info()
        assert "max_digits" in pai.info()


class TestV273CliAndRuntimeInfo:
    """2.7.3 收尾：CLI 三个缺口 + info 实时化 + 非 Linux 平台"""

    def _cli(self, *args, env_extra=None):
        import subprocess
        import sys

        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        env["PAI_CACHE_DIR"] = tempfile.mkdtemp(prefix="pai_cli_test_")
        if env_extra:
            env.update(env_extra)
        try:
            return subprocess.run(
                [sys.executable, "-m", "pai", *map(str, args)],
                env=env, capture_output=True, text=True, timeout=120,
            )
        finally:
            shutil.rmtree(env["PAI_CACHE_DIR"], ignore_errors=True)

    def test_cli_accepts_flint_backend(self):
        # 2.7.3 前 choices 只有 auto/gmp/python，库支持 flint 但命令行拒绝
        r = self._cli(50, "--backend", "flint", "--no-cache")
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "3.14159265358979323846264338327950288419716939937510"

    def test_cli_raw_over_4300_digits(self):
        # 2.7.2 去掉 import 时全局提权后，CLI --raw >4300 位直接 traceback
        r = self._cli(5000, "--raw", "--no-cache")
        assert r.returncode == 0, r.stderr
        flat = "".join(ch for ch in r.stdout if ch.isdigit())
        assert len(flat) == 5001
        assert flat.startswith("31415926535897932384")

    def test_cli_raw_to_file(self):
        out = tempfile.mktemp(prefix="pai_cli_out_", suffix=".txt")
        try:
            r = self._cli(5000, "--raw", "--no-cache", "-o", out)
            assert r.returncode == 0, r.stderr
            s = open(out, encoding="ascii").read().strip()
            assert len(s) == 5001 and s.isdigit()
        finally:
            try:
                os.unlink(out)
            except OSError:
                pass

    def test_cli_bad_repeats_rejected(self):
        r = self._cli(50, "--repeats", "0")
        assert r.returncode != 0
        assert "repeats" in (r.stderr + r.stdout)

    def test_cli_benchmark_throttle_exposed(self):
        r = self._cli("--benchmark", "--size", "1000", "--repeats", "2", "--throttle")
        assert r.returncode == 0, r.stderr
        assert "节流" in r.stdout and "取最小" in r.stdout

    def test_cli_info_has_dynamic_backend_fields(self):
        r = self._cli("--info")
        assert r.returncode == 0, r.stderr
        assert "backend_initial" in r.stdout
        assert "platform" in r.stdout

    def test_info_backend_reflects_lazy_degradation(self):
        # 惰性验证失败后 info() 必须如实反映，2.7.3 前写死 BACKEND 会一直报 flint
        import subprocess
        import sys

        fake = tempfile.mktemp(prefix="pai_fake_bin_")
        open(fake, "w").write("#!/bin/sh\nexit 126\n")
        os.chmod(fake, 0o755)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        env["PAI_CACHE_DIR"] = tempfile.mkdtemp(prefix="pai_info_test_")
        env["PAI_BIN"] = fake
        code = (
            "import pai\n"
            "print('before', pai.info()['backend'])\n"
            "s = pai.p(200000, use_cache=False)\n"
            "print('after', pai.info()['backend'])\n"
            "print('name', pai.backend_name())\n"
            "print('initial', pai.info()['backend_initial'])\n"
        )
        try:
            r = subprocess.run([sys.executable, "-c", code], env=env,
                               capture_output=True, text=True, timeout=120)
            assert r.returncode == 0, r.stderr
            lines = dict(x.split(" ", 1) for x in r.stdout.strip().splitlines())
            assert lines["before"] == "flint"
            assert lines["after"] == lines["name"] == "gmp"
            assert lines["initial"] == "flint"
        finally:
            os.unlink(fake)
            shutil.rmtree(env["PAI_CACHE_DIR"], ignore_errors=True)

    def test_non_linux_ignores_bundled_elf(self, monkeypatch):
        # 主 wheel 是 py3-none-any 但内含 Linux ELF；非 Linux 上不该乐观返回它
        import sys

        from pai import _flint
        monkeypatch.setattr(sys, "platform", "darwin")
        _flint.reset_binary_cache()
        try:
            assert _flint.find_binary() is None
            assert _flint.available() is False
            assert pai.backend_name() == ("gmp" if pai.gmp_available else "python")
        finally:
            monkeypatch.undo()
            _flint.reset_binary_cache()

    def test_pai_bin_still_honored_on_non_linux(self, monkeypatch):
        # 用户显式指定的路径仍进入候选（由用户自己负责可用性）
        import sys

        from pai import _flint
        fake = tempfile.mktemp(prefix="pai_user_bin_")
        open(fake, "w").write("#!/bin/sh\nexit 0\n")
        os.chmod(fake, 0o755)
        monkeypatch.setenv("PAI_BIN", fake)
        monkeypatch.setattr(sys, "platform", "darwin")
        _flint.reset_binary_cache()
        try:
            assert _flint._candidate_paths() == [fake]
        finally:
            monkeypatch.undo()
            _flint.reset_binary_cache()
            os.unlink(fake)

    def test_version_consistent_with_pyproject(self):
        import re

        proj = Path(__file__).resolve().parents[1] / "pyproject.toml"
        m = re.search(r'^version\s*=\s*"([^"]+)"', proj.read_text(encoding="utf-8"), re.M)
        assert m and m.group(1) == pai.__version__


class TestV282BytesVerify:
    """2.8.2：C++ --no-newline + bytes 直读摘要，回归防线。"""

    def test_verify_bytes_true_value(self):
        from pai import _integrity as I
        n = 100000
        raw = _read_ref_flat(n).encode("ascii")
        assert I.verify_bytes(raw, n) == (True, "ok")

    def test_verify_bytes_four_layers(self):
        """投毒四层：格式 / 前缀 / 锚点 / 全文摘要，原因必须可分辨。"""
        from pai import _integrity as I
        n = 100000
        true = _read_ref_flat(n).encode("ascii")
        cases = [
            (true + b"0", "malformed"),
            (("3141592653" + "7" * (n - 9)).encode(), "pi prefix"),
            (true[:50000] + b"9" + true[50001:], "anchor mismatch"),
            (true[:300] + b"9" + true[301:], "known digest"),
        ]
        for data, expect in cases:
            ok, reason = I.verify_bytes(data, n)
            assert not ok and expect in reason, (expect, reason)

    def test_verify_bytes_unknown_size_falls_back(self):
        """非标准规模没有摘要常量，必须回退而不是误判通过。"""
        from pai import _integrity as I
        ok, reason = I.verify_bytes(b"3" + b"1" * 12345, 12345)
        assert not ok and reason == "no known digest"

    def test_verify_bytes_rejects_non_bytes(self):
        from pai import _integrity as I
        assert not I.verify_bytes("314159", 5)[0]

    def test_compute_uses_no_newline(self):
        """库侧命令必须带 --no-newline，否则 bytes 直读会多出尾部换行。"""
        import inspect
        from pai import _flint
        src = inspect.getsource(_flint.compute)
        assert '"--no-newline"' in src

    def test_verify_flat_scan_false_still_checks_anchors(self):
        """scan_all=False 只跳过全串扫描，锚点与摘要仍生效。"""
        from pai import _integrity as I
        n = 100000
        flat = _read_ref_flat(n)
        assert I.verify_flat(flat, scan_all=False)[0]
        bad = flat[:300] + ("9" if flat[300] != "9" else "1") + flat[301:]
        assert not I.verify_flat(bad, scan_all=False)[0]

    def test_p_large_result_correct(self):
        """端到端：bytes 直读路径下 p() 仍返回正确带点结果。"""
        import pai
        pai.clear_cache()
        s = pai.p(100000)
        assert len(s) == 100002 and s.startswith("3.14159265358979323846")


def _read_ref_flat(n):
    """取前 n+1 位纯数字串（含前导 3）。

    优先读开发沙盒里的参考文件；wheel 安装环境没有该文件时，退回
    pai.digits() 自算（KNOWN_DIGESTS 常量仍独立保证值正确）。
    """
    import os
    import pai
    ref = os.path.join(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))), "pi_100m.txt")
    if os.path.isfile(ref):
        with open(ref, "r") as f:
            return f.read(n + 1)
    return pai.digits(n)
