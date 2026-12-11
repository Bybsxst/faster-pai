# -*- coding: utf-8 -*-
"""
pai._integrity —— 结果完整性校验

背景（2.7.3 之前）
------------------
库此前对**任何来源**的结果只做两件事：长度对不对、是不是数字。

    _cache.disk_get : len(s)==digits+1 and s.isdigit()
    _flint.compute  : len(flat)==digits+1 and flat.startswith("3141592653")

实测后果：往缓存目录写一个 ``"3" + "1"*1000000`` 的文件，
``pai.p(1_000_000)`` 会返回 ``3.111111...``；更糟的是**前缀复用**
会把这份假数据喂给之后所有 ``pai.p(50)`` 之类的小请求。
同样，一个只把前 10 位写对、后面全填 7 的假 pai_bin 也能被接受。

本模块提供三层校验
------------------
1. **公开前缀**：π 前 153 位十进制常量（硬编码，与测试套件里的 REF 同源）
2. **深位锚点**：13 个固定位置的 24 位窗口
   - 前 9 个（pos ≤ 1,000,000）由 mpmath 独立实现**逐位核对**
   - 后 4 个来自本项目 1 亿位结果，该结果已通过 BBP 尾部抽验
     (d=83,000,000)、mpmath 100 万位前缀比对与全长卡方检验
3. **全长摘要**：blake2b-16
   - 磁盘缓存写入时落一个伴随文件，读取时比对 → 任意规模全长覆盖
   - 另内置 4 个标准规模（10万/100万/1000万/1亿位）的摘要，
     用于校验**外部二进制刚算出来、还没落盘**的结果

威胁模型（必须说清）
--------------------
这是**防意外损坏、防实现回归、防静默截断**的完整性校验，
**不是**密码学防篡改：常量与锚点都在源码里，蓄意攻击者可以构造
同时满足全部锚点并同步替换摘要文件的假数据。真正的防篡改需要
对结果做第二遍独立计算（y-cruncher 量级），不在本库范围。

能抓住：磁盘位翻转 / 半截写入 / 旧版本残留 / 错误二进制 /
        公式或常量回归 / 任何不刻意绕过校验的内容替换。
"""
from __future__ import annotations

# 用公开的 hashlib API。
# 曾试过直接用私有 ``_blake2`` 绕开 hashlib 模块顶层（单独 import 实测
# 约 115 ms，疑似 OpenSSL 算法表遍历），但同挂载严格交替 A/B 显示
# ``_blake2`` 137 ms vs ``hashlib`` 125 ms vs 2.7.2 基线 115 ms ——
# 差异在噪声内且方向相反。回退到公开 API，不为一个测不出来的收益
# 引入私有模块依赖。
import hashlib

__all__ = [
    "PI_PREFIX",
    "ANCHORS",
    "KNOWN_DIGESTS",
    "digest",
    "verify_flat",
    "verify_bytes",
    "verify_result",
]

#: π 的前 153 位十进制数字（含整数位 3），公开已知常量
PI_PREFIX = (
    "31415926535897932384626433832795028841971693993751"
    "058209749445923078164062862089986280348253421170679"
    "8214808651328230664709384460955058223172535940812848"
)
assert len(PI_PREFIX) == 153

#: (纯数字串中的 0-based 下标, 该处 24 位数字)
#: 下标 0 是整数位 '3'。前 9 项经 mpmath 独立核对；后 4 项来源见模块 docstring。
ANCHORS: tuple[tuple[int, str], ...] = (
    (200,        "644288109756659334461284"),
    (500,        "298336733624406566430860"),
    (1000,       "938095257201065485863278"),
    (5000,       "156951623965864573021631"),
    (10000,      "856672279661988578279484"),
    (50000,      "130093691889255865784668"),
    (100000,     "641260024379684543777339"),
    (500000,     "269739101756371975343004"),
    (1000000,    "130927562832084531584652"),
    (5000000,    "556837616884285589097240"),
    (10000000,   "725915133612648226912545"),
    (50000000,   "456452116833617131843989"),
    (99000000,   "171240742279334974737893"),
)
ANCHOR_WIDTH = 24
for _p, _v in ANCHORS:
    assert len(_v) == ANCHOR_WIDTH and _v.isascii() and _v.isdigit(), (_p, _v)

#: 标准规模的 blake2b-16 摘要，键为「小数点后位数」，值为 ``digits+1`` 位
#: 纯数字串（含前导 3）的摘要。来源同 ANCHORS 后 4 项。
KNOWN_DIGESTS: dict[int, str] = {
    100_000:    "079e47fe8a454d23ab1ded7bb7e83106",
    1_000_000:  "19224c21a8854da305b3b75830990757",
    10_000_000: "5006eee9307f4ad3f63f33246d577d49",
    100_000_000: "cb29880878d9bcfe88368e982fc4f895",
}


def digest(flat: str) -> str:
    """纯数字串的 BLAKE2b-16 十六进制摘要（100 MB 约 0.14 s）。

    标准 BLAKE2b-128（digest_size=16），与 ``hashlib.blake2b`` 一致。
    """
    return hashlib.blake2b(flat.encode("ascii"), digest_size=16).hexdigest()


#: 与 ANCHORS 相同的窗口，但预编码成 bytes（verify_bytes 失败路径用）
_ANCHORS_BYTES = [(pos, val.encode("ascii")) for pos, val in ANCHORS]


def verify_bytes(raw: bytes, n: int) -> tuple[bool, str]:
    """直接对 C++ 结果文件的原始 bytes 校验（2.8.2）。

    C++ 侧传 ``--no-newline`` 时，文件内容**恰好等于**
    ``flat.encode("ascii")`` —— 也就是 :func:`digest` 的输入。因此可以对
    bytes 直接做 BLAKE2b，省掉 ``flat.encode("ascii")`` 那次 100 MB 拷贝；
    而全文摘要逐字节一致，隐含了前缀 / 13 锚点 / ASCII / isdigit 四道关
    全部成立，也省掉 ``normalize`` 与 ``verify_flat`` 各自的全串扫描。

    ``n`` 是小数点后的位数（即 ``len(flat) - 1``）。
    ``reason == "no known digest"`` 表示该规模没有全文摘要常量，调用方
    必须回退到 str 路径（``_normalize_output`` + ``verify_flat``）。
    """
    if not isinstance(raw, (bytes, bytearray)):
        return False, "not bytes"
    known = KNOWN_DIGESTS.get(n)
    if known is None:
        return False, "no known digest"
    if len(raw) != n + 1:
        return False, "malformed output (length/format)"
    if hashlib.blake2b(raw, digest_size=16).hexdigest() != known:
        # 成功路径上面一次 blake2b 就结束（零额外拷贝）；只有失败时才
        # 复刻 verify_flat 的四层诊断，便于定位是假二进制还是传输损坏。
        # 摘要不匹配本身已足够拒绝，这些检查只影响错误消息措辞。
        pref = PI_PREFIX.encode("ascii")
        if raw[:len(pref)] != pref:
            return False, "pi prefix mismatch"
        for pos, val in _ANCHORS_BYTES:
            end = pos + ANCHOR_WIDTH
            if end <= len(raw) and raw[pos:end] != val:
                return False, f"anchor mismatch at pos {pos}"
        return False, "known digest mismatch"
    return True, "ok"


def verify_flat(flat: str, *, check_known_digest: bool = True,
                scan_all: bool = True) -> tuple[bool, str]:
    """
    校验**纯数字串**（含前导 3，长度 = digits+1）。

    返回 ``(ok, reason)``；``reason`` 为 ``"ok"`` 或简短失败原因，
    便于上层给出可读错误、便于测试断言具体抓到了哪一层。

    ``scan_all=False`` 跳过 O(n) 的 ``isascii()/isdigit()`` 全串扫描，
    只保留前缀常量与 13 个锚点窗口（合计 < 500 字符）的比对。
    **仅当调用方能保证该串来自「整数→十进制字符串」的可信转换，
    或已被全串校验过**时才可用；外部输入一律用默认的 True。
    """
    if not isinstance(flat, str) or not flat:
        return False, "empty or non-str"
    if scan_all:
        # isdigit() 会接受 '²' 等 Unicode 数字，必须同时限定 ASCII
        if not (flat.isascii() and flat.isdigit()):
            return False, "non-ascii-digit content"

    n = len(flat)
    if n >= len(PI_PREFIX):
        if not flat.startswith(PI_PREFIX):
            return False, "pi prefix mismatch"
    else:
        # 短结果（如 p(50)）也必须是正确前缀的前缀
        if not PI_PREFIX.startswith(flat):
            return False, "short result prefix mismatch"

    for pos, val in ANCHORS:
        end = pos + ANCHOR_WIDTH
        if n >= end:
            if flat[pos:end] != val:
                return False, f"anchor mismatch at pos {pos}"
        # 结果比锚点短 → 该锚点不适用，跳过

    if check_known_digest:
        d = n - 1
        known = KNOWN_DIGESTS.get(d)
        if known is not None and digest(flat) != known:
            return False, f"known digest mismatch at {d} digits"

    return True, "ok"


def verify_result(s: str, *, check_known_digest: bool = True) -> bool:
    """
    公开 API：校验任意一个 π 十进制结果是否正确。

    接受两种形式：``"31415926..."``（纯数字串）或
    ``"3.1415926..."``（带一个小数点）。返回 bool。

    注意校验的是**前缀、锚点与已知规模的全文**，不是逐位独立重算；
    能力边界见模块 docstring。
    """
    if not isinstance(s, str):
        return False
    flat = s
    if "." in s:
        parts = s.split(".")
        if len(parts) != 2 or parts[0] != "3":
            return False
        flat = "3" + parts[1]
    ok, _ = verify_flat(flat, check_known_digest=check_known_digest)
    return ok
