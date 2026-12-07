// pai / rust_ntt —— Rust 自写 AVX-512 IFMA52 NTT 大整数乘法内核
//
// 目标不是"再造一个 FLINT"，而是回答三个可证伪的问题：
//   1) stable Rust 能否真的发射 vpmadd52luq/huq，且结果正确？
//   2) 同一算法下，IFMA 8 路向量化相对 Rust 标量能拿多少？
//   3) 端到端大整数乘法相对 GMP / FLINT 差多少，差在哪个可量化项？
//
// 模数取 52 位 NTT 友好素数（IFMA 原生宽度，2^26 次单位根）：
//   p1 = 4503597144342529 = 67108827 * 2^26 + 1
//   p2 = 4503592312504321 = 67108755 * 2^26 + 1
// 均为素数，p-1 的最大 2 幂为 2^26 → 变换长度上限 2^26。
//
// 模乘用 Montgomery (R = 2^52)。IFMA 的 madd52lo/hi 恰好给出
// 52x52 乘积的低 52 位与高 52 位，REDC 全程可在 zmm 里完成，
// 不需要任何标量除法或 u128 % u64。
//
// 编译： rustc -O -C target-cpu=native -C lto=fat main.rs -o rust_ntt
// 运行： ./rust_ntt selftest | bench | bigint <logN> <basebits> <scalar|ifma> <single|dual>

#![allow(non_snake_case)]

use std::arch::x86_64::*;
use std::env;
use std::fs;
use std::time::Instant;

const K: u32 = 26;                 // p-1 = odd * 2^26
const R: u128 = 1u128 << 52;
const MASK52: u64 = (1u64 << 52) - 1;

#[derive(Clone, Copy)]
struct Fp {
    p: u64,
    neg_inv: u64,   // -p^{-1} mod 2^52
    r_mod_p: u64,   // 2^52 mod p  == rep(1)
    r2: u64,        // 2^104 mod p
    root: u64,      // 2^26 次主根（自然域）
    root_inv: u64,
}

impl Fp {
    fn new(p: u64, neg_inv: u64, r2: u64, root: u64) -> Self {
        Self {
            p, neg_inv,
            r_mod_p: (R % p as u128) as u64,
            r2,
            root,
            root_inv: pow_mod(root, p - 2, p),
        }
    }

    // ---- 标量 Montgomery REDC（与 IFMA 版逐位等价，用作正确性对照）----
    #[inline(always)]
    fn mul_scalar(&self, a: u64, b: u64) -> u64 {
        let t = (a as u128) * (b as u128);          // < p^2 < 2^104
        let lo = (t as u64) & MASK52;
        let hi = (t >> 52) as u64;
        let m = lo.wrapping_mul(self.neg_inv) & MASK52;
        let mp = (m as u128) * (self.p as u128);
        let mp_lo = (mp as u64) & MASK52;
        let mp_hi = (mp >> 52) as u64;
        let sum_lo = lo + mp_lo;                    // < 2^53
        let carry = sum_lo >> 52;
        let mut u = hi + mp_hi + carry;             // < 2p
        if u >= self.p { u -= self.p; }
        u
    }

    #[inline(always)]
    fn to_mont(&self, x: u64) -> u64 { self.mul_scalar(x % self.p, self.r2) }
    #[inline(always)]
    fn from_mont(&self, x: u64) -> u64 { self.mul_scalar(x, 1) }

    #[inline(always)]
    fn add(&self, a: u64, b: u64) -> u64 {
        let s = a + b;                  // a,b < p < 2^52 → 不溢出 u64
        if s >= self.p { s - self.p } else { s }
    }
    #[inline(always)]
    fn sub(&self, a: u64, b: u64) -> u64 {
        if a >= b { a - b } else { a + self.p - b }
    }

    /// 每级旋转因子表（Montgomery 域），预计算以避免 w 递推的串行依赖链。
    /// 返回 wt[k-1] 对应 len=2^k，长度 half=2^(k-1)，总内存 ≈ N*8 字节。
    fn wtabs(&self, logn: u32, inverse: bool) -> Vec<Vec<u64>> {
        let base = if inverse { self.root_inv } else { self.root };
        let mut tabs = Vec::with_capacity(logn as usize);
        for k in 1..=logn {
            let half = 1usize << (k - 1);
            let wlen_nat = pow_mod(base, 1u64 << (K - k), self.p);
            let wlen = self.to_mont(wlen_nat);
            let mut t = Vec::with_capacity(half);
            t.push(self.r_mod_p);           // rep(1)
            for j in 1..half {
                let v = self.mul_scalar(t[j - 1], wlen);
                t.push(v);
            }
            tabs.push(t);
        }
        tabs
    }
}

/// 向量化 w 表生成：原 wtabs 是 t[j]=mul(t[j-1],wlen) 的 O(N) 标量依赖链。
/// 改成每 8 个 lane 一次递推 t[j..j+8] = t[j-8..j] · wlen^8，
/// 依赖链长度降为 1/8，写也变成 64B/次的向量 store。
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn wtabs_fast(fp: &Fp, logn: u32, inverse: bool) -> Vec<Vec<u64>> {
    let base = if inverse { fp.root_inv } else { fp.root };
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    let mut tabs = Vec::with_capacity(logn as usize);
    for k in 1..=logn {
        let half = 1usize << (k - 1);
        let wlen_nat = pow_mod(base, 1u64 << (K - k), fp.p);
        let wlen = fp.to_mont(wlen_nat);
        let mut t = vec![0u64; half];
        t[0] = fp.r_mod_p;
        if half >= 8 {
            for j in 1..8 { t[j] = fp.mul_scalar(t[j - 1], wlen); }
            let w8 = fp.to_mont(pow_mod(wlen_nat, 8, fp.p));
            let w8v = _mm512_set1_epi64(w8 as i64);
            let mut j = 8;
            while j + 8 <= half {
                let v = _mm512_loadu_si512(t.as_ptr().add(j - 8) as *const __m512i);
                let r = mul8_fast(v, w8v, niv, pv);
                _mm512_storeu_si512(t.as_mut_ptr().add(j) as *mut __m512i, r);
                j += 8;
            }
            while j < half { t[j] = fp.mul_scalar(t[j - 1], wlen); j += 1; }
        } else {
            for j in 1..half { t[j] = fp.mul_scalar(t[j - 1], wlen); }
        }
        tabs.push(t);
    }
    tabs
}

fn wtabs_sel(fp: &Fp, logn: u32, inverse: bool) -> Vec<Vec<u64>> {
    if env::var("PAI_WT_FAST").is_ok() {
        unsafe { wtabs_fast(fp, logn, inverse) }
    } else {
        fp.wtabs(logn, inverse)
    }
}

fn pow_mod(mut a: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 != 0 { r = ((r as u128) * (a as u128) % (p as u128)) as u64; }
        a = ((a as u128) * (a as u128) % (p as u128)) as u64;
        e >>= 1;
    }
    r
}

fn bitrev(a: &mut [u64]) {
    let n = a.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 { j ^= bit; bit >>= 1; }
        j ^= bit;
        if i < j { a.swap(i, j); }
    }
}

// --------------------------------------------------------------------------
// 标量 NTT（与 IFMA 版同结构，唯一差别是蝶形是否 8 路向量化）
// --------------------------------------------------------------------------
fn ntt_scalar(a: &mut [u64], fp: &Fp, wtabs: &[Vec<u64>], inverse: bool) {
    let n = a.len();
    bitrev(a);
    for (ki, w) in wtabs.iter().enumerate() {
        let k = ki + 1;
        let len = 1usize << k;
        let half = len >> 1;
        let mut s = 0;
        while s < n {
            for j in 0..half {
                let u = a[s + j];
                let v = fp.mul_scalar(a[s + j + half], w[j]);
                a[s + j] = fp.add(u, v);
                a[s + j + half] = fp.sub(u, v);
            }
            s += len;
        }
    }
    if inverse {
        let inv_n = pow_mod(n as u64, fp.p - 2, fp.p);
        let inv_n_m = fp.to_mont(inv_n);
        for x in a.iter_mut() { *x = fp.mul_scalar(*x, inv_n_m); }
    }
}

// --------------------------------------------------------------------------
// AVX-512 IFMA 向量蝶形
// --------------------------------------------------------------------------
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn mul8(a: __m512i, b: __m512i, neg_inv: __m512i, pv: __m512i) -> __m512i {
    let z = _mm512_setzero_si512();
    let lo = _mm512_madd52lo_epu64(z, a, b);       // (a*b) mod 2^52, 高 12 位清零
    let hi = _mm512_madd52hi_epu64(z, a, b);       // (a*b) >> 52
    let m = _mm512_madd52lo_epu64(z, lo, neg_inv); // lo * (-p^-1) mod 2^52
    let mp_lo = _mm512_madd52lo_epu64(z, m, pv);
    let mp_hi = _mm512_madd52hi_epu64(z, m, pv);
    let sum_lo = _mm512_add_epi64(lo, mp_lo);
    let carry = _mm512_srli_epi64(sum_lo, 52);
    let u = _mm512_add_epi64(_mm512_add_epi64(hi, mp_hi), carry);
    let k = _mm512_cmpge_epu64_mask(u, pv);
    _mm512_mask_sub_epi64(u, k, u, pv)
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn add8(a: __m512i, b: __m512i, pv: __m512i) -> __m512i {
    let s = _mm512_add_epi64(a, b);
    let k = _mm512_cmpge_epu64_mask(s, pv);
    _mm512_mask_sub_epi64(s, k, s, pv)
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn sub8(a: __m512i, b: __m512i, pv: __m512i) -> __m512i {
    let k = _mm512_cmplt_epu64_mask(a, b);
    let d = _mm512_sub_epi64(a, b);
    _mm512_mask_add_epi64(d, k, d, pv)
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_ifma(a: &mut [u64], fp: &Fp, wtabs: &[Vec<u64>], inverse: bool) {
    let n = a.len();
    bitrev(a);
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    for (ki, w) in wtabs.iter().enumerate() {
        let k = ki + 1;
        let len = 1usize << k;
        let half = len >> 1;
        if half < 8 {
            // 小级走标量（half=1,2,4）
            let mut s = 0;
            while s < n {
                for j in 0..half {
                    let u = a[s + j];
                    let v = fp.mul_scalar(a[s + j + half], w[j]);
                    a[s + j] = fp.add(u, v);
                    a[s + j + half] = fp.sub(u, v);
                }
                s += len;
            }
            continue;
        }
        let mut s = 0;
        while s < n {
            let mut j = 0;
            while j + 8 <= half {
                let pa = a.as_ptr().add(s + j) as *const __m512i;
                let pb = a.as_ptr().add(s + j + half) as *const __m512i;
                let pw = w.as_ptr().add(j) as *const __m512i;
                let va = _mm512_loadu_si512(pa);
                let vb = _mm512_loadu_si512(pb);
                let vw = _mm512_loadu_si512(pw);
                let v = mul8(vb, vw, niv, pv);
                let hi = add8(va, v, pv);
                let lo = sub8(va, v, pv);
                _mm512_storeu_si512(a.as_mut_ptr().add(s + j) as *mut __m512i, hi);
                _mm512_storeu_si512(a.as_mut_ptr().add(s + j + half) as *mut __m512i, lo);
                j += 8;
            }
            // 尾部（half 为 8 的倍数，N=2^k 时恒成立，保留以防扩展）
            while j < half {
                let u = a[s + j];
                let v = fp.mul_scalar(a[s + j + half], w[j]);
                a[s + j] = fp.add(u, v);
                a[s + j + half] = fp.sub(u, v);
                j += 1;
            }
            s += len;
        }
    }
    if inverse {
        let inv_n = pow_mod(n as u64, fp.p - 2, fp.p);
        let inv_n_m = fp.to_mont(inv_n);
        for x in a.iter_mut() { *x = fp.mul_scalar(*x, inv_n_m); }
    }
}


// ==========================================================================
// V2：三个确定的优化点
//   A) 累加式 REDC：vpmadd52huq 支持 "c + (a*b)>>52"，把 hi + mp_hi
//      合并成一条指令（原 6 条 madd + 2 add → 4 条 madd + 1 add + 1 shift）
//   B) 点乘 / to_mont / from_mont / inv_n 缩放全部 8 路 IFMA（原来全是标量）
//   C) DIF 正变换 + DIT 逆变换配对：正变换输出位反序，逆变换输入位反序，
//      中间点乘逐元素与顺序无关 → 消掉 conv_one 里全部 3 次 bitrev
//      （双模 6 次全量随机置换，这是 v1 最大的隐性开销）
// ==========================================================================

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn mul8_fast(a: __m512i, b: __m512i, neg_inv: __m512i, pv: __m512i) -> __m512i {
    let z = _mm512_setzero_si512();
    let lo = _mm512_madd52lo_epu64(z, a, b);          // (a*b) mod 2^52
    let hi = _mm512_madd52hi_epu64(z, a, b);          // (a*b) >> 52
    let m = _mm512_madd52lo_epu64(z, lo, neg_inv);    // lo * (-p^-1) mod 2^52
    let u0 = _mm512_madd52hi_epu64(hi, m, pv);        // hi + (m*p)>>52，一条指令
    let mp_lo = _mm512_madd52lo_epu64(z, m, pv);
    let carry = _mm512_srli_epi64(_mm512_add_epi64(lo, mp_lo), 52);
    let u = _mm512_add_epi64(u0, carry);
    let k = _mm512_cmpge_epu64_mask(u, pv);
    _mm512_mask_sub_epi64(u, k, u, pv)
}

/// a[i] = Montgomery_mul(a[i], c)，用于 to_mont(c=R²) / from_mont(c=1) / inv_n 缩放
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn vec_mul_const(a: &mut [u64], c: u64, fp: &Fp) {
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    let cv = _mm512_set1_epi64(c as i64);
    let n = a.len();
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
        let r = mul8_fast(v, cv, niv, pv);
        _mm512_storeu_si512(a.as_mut_ptr().add(i) as *mut __m512i, r);
        i += 8;
    }
    while i < n { a[i] = fp.mul_scalar(a[i], c); i += 1; }
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn vec_pointwise(a: &mut [u64], b: &[u64], fp: &Fp) {
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    let n = a.len();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
        let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const __m512i);
        let r = mul8_fast(va, vb, niv, pv);
        _mm512_storeu_si512(a.as_mut_ptr().add(i) as *mut __m512i, r);
        i += 8;
    }
    while i < n { a[i] = fp.mul_scalar(a[i], b[i]); i += 1; }
}

/// DIF 正变换：输入自然序 → 输出位反序，不做 bitrev。
/// 蝶形 u=a[j], v=a[j+half] → a[j]=u+v, a[j+half]=(u-v)·w[j]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dif_ifma(a: &mut [u64], fp: &Fp, wt: &[Vec<u64>]) {
    let n = a.len();
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    for k in (1..=wt.len()).rev() {
        let len = 1usize << k;
        let half = len >> 1;
        let w = &wt[k - 1];
        if half < 8 {
            let mut st = 0;
            while st < n {
                for j in 0..half {
                    let u = a[st + j]; let v = a[st + j + half];
                    a[st + j] = fp.add(u, v);
                    a[st + j + half] = fp.mul_scalar(fp.sub(u, v), w[j]);
                }
                st += len;
            }
            continue;
        }
        let mut st = 0;
        while st < n {
            let mut j = 0;
            while j + 8 <= half {
                let u = _mm512_loadu_si512(a.as_ptr().add(st + j) as *const __m512i);
                let v = _mm512_loadu_si512(a.as_ptr().add(st + j + half) as *const __m512i);
                let wv = _mm512_loadu_si512(w.as_ptr().add(j) as *const __m512i);
                let s = add8(u, v, pv);
                let d = mul8_fast(sub8(u, v, pv), wv, niv, pv);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j) as *mut __m512i, s);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j + half) as *mut __m512i, d);
                j += 8;
            }
            while j < half {
                let u = a[st + j]; let v = a[st + j + half];
                a[st + j] = fp.add(u, v);
                a[st + j + half] = fp.mul_scalar(fp.sub(u, v), w[j]);
                j += 1;
            }
            st += len;
        }
    }
}

/// DIT 逆变换：输入位反序 → 输出自然序，不做 bitrev，末尾含 inv_n 缩放。
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dit_ifma(a: &mut [u64], fp: &Fp, wt_inv: &[Vec<u64>]) {
    let n = a.len();
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    for k in 1..=wt_inv.len() {
        let len = 1usize << k;
        let half = len >> 1;
        let w = &wt_inv[k - 1];
        if half < 8 {
            let mut st = 0;
            while st < n {
                for j in 0..half {
                    let u = a[st + j];
                    let t = fp.mul_scalar(a[st + j + half], w[j]);
                    a[st + j] = fp.add(u, t);
                    a[st + j + half] = fp.sub(u, t);
                }
                st += len;
            }
            continue;
        }
        let mut st = 0;
        while st < n {
            let mut j = 0;
            while j + 8 <= half {
                let u = _mm512_loadu_si512(a.as_ptr().add(st + j) as *const __m512i);
                let v = _mm512_loadu_si512(a.as_ptr().add(st + j + half) as *const __m512i);
                let wv = _mm512_loadu_si512(w.as_ptr().add(j) as *const __m512i);
                let t = mul8_fast(v, wv, niv, pv);
                let s = add8(u, t, pv);
                let d = sub8(u, t, pv);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j) as *mut __m512i, s);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j + half) as *mut __m512i, d);
                j += 8;
            }
            while j < half {
                let u = a[st + j];
                let t = fp.mul_scalar(a[st + j + half], w[j]);
                a[st + j] = fp.add(u, t);
                a[st + j + half] = fp.sub(u, t);
                j += 1;
            }
            st += len;
        }
    }
    let inv_n = fp.to_mont(pow_mod(n as u64, fp.p - 2, fp.p));
    vec_mul_const(a, inv_n, fp);
}

fn ntt_dif_scalar(a: &mut [u64], fp: &Fp, wt: &[Vec<u64>]) {
    let n = a.len();
    for k in (1..=wt.len()).rev() {
        let len = 1usize << k; let half = len >> 1; let w = &wt[k - 1];
        let mut st = 0;
        while st < n {
            for j in 0..half {
                let u = a[st + j]; let v = a[st + j + half];
                a[st + j] = fp.add(u, v);
                a[st + j + half] = fp.mul_scalar(fp.sub(u, v), w[j]);
            }
            st += len;
        }
    }
}

fn ntt_dit_scalar(a: &mut [u64], fp: &Fp, wt_inv: &[Vec<u64>]) {
    let n = a.len();
    for k in 1..=wt_inv.len() {
        let len = 1usize << k; let half = len >> 1; let w = &wt_inv[k - 1];
        let mut st = 0;
        while st < n {
            for j in 0..half {
                let u = a[st + j];
                let t = fp.mul_scalar(a[st + j + half], w[j]);
                a[st + j] = fp.add(u, t);
                a[st + j + half] = fp.sub(u, t);
            }
            st += len;
        }
    }
    let inv_n = fp.to_mont(pow_mod(n as u64, fp.p - 2, fp.p));
    for x in a.iter_mut() { *x = fp.mul_scalar(*x, inv_n); }
}


// ==========================================================================
// V3：三个 v2 没测过的点
//   ① 双模并行：p1/p2 两个卷积完全独立，std::thread 各跑一个（PAI_PAR=1）
//   ② 合并双数组 DIF：a、b 两个正变换并成一次遍历，w 表只读一次，
//      两组独立蝶形交错 → 提高 IFMA 流水占用（延迟隐藏）
//   ③ 收尾融合：填充时直接 to_mont（省 1 次全量遍历/数组）；
//      逆变换末尾把 inv_n 缩放与 from_mont 合成 1 次 Montgomery 乘
//      （mont 域 X=NcR，自然域 K=inv_n → mul(X,K)=NcR·K/R=Nc·inv_n=c）
// ==========================================================================

/// 一次遍历同时做两个数组的 DIF 正变换；w 表只加载一次供两组复用。
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dif2_ifma(a: &mut [u64], b: &mut [u64], fp: &Fp, wt: &[Vec<u64>]) {
    let n = a.len();
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    for k in (1..=wt.len()).rev() {
        let len = 1usize << k; let half = len >> 1; let w = &wt[k - 1];
        if half < 8 {
            let mut st = 0;
            while st < n {
                for j in 0..half {
                    for arr in [&mut *a, &mut *b] {
                        let u = arr[st + j]; let v = arr[st + j + half];
                        arr[st + j] = fp.add(u, v);
                        arr[st + j + half] = fp.mul_scalar(fp.sub(u, v), w[j]);
                    }
                }
                st += len;
            }
            continue;
        }
        let mut st = 0;
        while st < n {
            let mut j = 0;
            while j + 8 <= half {
                let wv = _mm512_loadu_si512(w.as_ptr().add(j) as *const __m512i);
                for arr in [&mut *a, &mut *b] {
                    let u = _mm512_loadu_si512(arr.as_ptr().add(st + j) as *const __m512i);
                    let v = _mm512_loadu_si512(arr.as_ptr().add(st + j + half) as *const __m512i);
                    let sm = add8(u, v, pv);
                    let df = mul8_fast(sub8(u, v, pv), wv, niv, pv);
                    _mm512_storeu_si512(arr.as_mut_ptr().add(st + j) as *mut __m512i, sm);
                    _mm512_storeu_si512(arr.as_mut_ptr().add(st + j + half) as *mut __m512i, df);
                }
                j += 8;
            }
            while j < half {
                for arr in [&mut *a, &mut *b] {
                    let u = arr[st + j]; let v = arr[st + j + half];
                    arr[st + j] = fp.add(u, v);
                    arr[st + j + half] = fp.mul_scalar(fp.sub(u, v), w[j]);
                }
                j += 1;
            }
            st += len;
        }
    }
}

/// 逆变换：末尾一次 Montgomery 乘同时完成 inv_n 缩放与 from_mont，输出自然域。
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dit_ifma_fused(a: &mut [u64], fp: &Fp, wt_inv: &[Vec<u64>]) {
    let n = a.len();
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    for k in 1..=wt_inv.len() {
        let len = 1usize << k; let half = len >> 1; let w = &wt_inv[k - 1];
        if half < 8 {
            let mut st = 0;
            while st < n {
                for j in 0..half {
                    let u = a[st + j];
                    let t = fp.mul_scalar(a[st + j + half], w[j]);
                    a[st + j] = fp.add(u, t);
                    a[st + j + half] = fp.sub(u, t);
                }
                st += len;
            }
            continue;
        }
        let mut st = 0;
        while st < n {
            let mut j = 0;
            while j + 8 <= half {
                let u = _mm512_loadu_si512(a.as_ptr().add(st + j) as *const __m512i);
                let v = _mm512_loadu_si512(a.as_ptr().add(st + j + half) as *const __m512i);
                let wv = _mm512_loadu_si512(w.as_ptr().add(j) as *const __m512i);
                let t = mul8_fast(v, wv, niv, pv);
                let sm = add8(u, t, pv); let df = sub8(u, t, pv);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j) as *mut __m512i, sm);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j + half) as *mut __m512i, df);
                j += 8;
            }
            while j < half {
                let u = a[st + j];
                let t = fp.mul_scalar(a[st + j + half], w[j]);
                a[st + j] = fp.add(u, t);
                a[st + j + half] = fp.sub(u, t);
                j += 1;
            }
            st += len;
        }
    }
    let inv_n = pow_mod(n as u64, fp.p - 2, fp.p);   // 自然域
    vec_mul_const(a, inv_n, fp);                      // 一次乘直接得自然域
}


// ==========================================================================
// V4：radix-4 融合蝶形（趟数减半）+ 收尾合成
//   C) 相邻两级 DIF / DIT 合并进一次循环：4 点读、4 点写完成 2 级
//      → 数组全量遍历趟数从 log2(N) 降到 log2(N)/2。
//      与 Bailey 4-step 的「大矩阵转置」是不同路径，不需要转置。
//   A) 填充即 to_mont：省掉 to_mont 的 2 次全量 vec_mul_const
//   B) 逆变换末尾一次 REDC(a·inv_n_nat) 同时完成除 n 与出 Montgomery 域
//   v4n = A + B（不含 C），用于把 radix-4 的贡献单独分离出来。
// ==========================================================================

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dif4_ifma(a: &mut [u64], fp: &Fp, wf: &[Vec<u64>]) {
    let n = a.len();
    let logn = wf.len();
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    let mut k = logn;
    while k >= 2 {
        let len = 1usize << k;
        let q = len >> 2;
        let w1 = &wf[k - 1];
        let w2 = &wf[k - 2];
        let mut st = 0;
        while st < n {
            let mut j = 0;
            while j + 8 <= q {
                let A = _mm512_loadu_si512(a.as_ptr().add(st + j) as *const __m512i);
                let B = _mm512_loadu_si512(a.as_ptr().add(st + j + q) as *const __m512i);
                let C = _mm512_loadu_si512(a.as_ptr().add(st + j + 2*q) as *const __m512i);
                let D = _mm512_loadu_si512(a.as_ptr().add(st + j + 3*q) as *const __m512i);
                let W1a = _mm512_loadu_si512(w1.as_ptr().add(j) as *const __m512i);
                let W1b = _mm512_loadu_si512(w1.as_ptr().add(j + q) as *const __m512i);
                let W2  = _mm512_loadu_si512(w2.as_ptr().add(j) as *const __m512i);
                let u0 = add8(A, C, pv);
                let d0 = mul8_fast(sub8(A, C, pv), W1a, niv, pv);
                let u1 = add8(B, D, pv);
                let d1 = mul8_fast(sub8(B, D, pv), W1b, niv, pv);
                let b0 = add8(u0, u1, pv);
                let b1 = mul8_fast(sub8(u0, u1, pv), W2, niv, pv);
                let b2 = add8(d0, d1, pv);
                let b3 = mul8_fast(sub8(d0, d1, pv), W2, niv, pv);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j) as *mut __m512i, b0);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j + q) as *mut __m512i, b1);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j + 2*q) as *mut __m512i, b2);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j + 3*q) as *mut __m512i, b3);
                j += 8;
            }
            while j < q {
                let A=a[st+j]; let B=a[st+j+q]; let C=a[st+j+2*q]; let D=a[st+j+3*q];
                let u0=fp.add(A,C); let d0=fp.mul_scalar(fp.sub(A,C), w1[j]);
                let u1=fp.add(B,D); let d1=fp.mul_scalar(fp.sub(B,D), w1[j+q]);
                let b0=fp.add(u0,u1); let b1=fp.mul_scalar(fp.sub(u0,u1), w2[j]);
                let b2=fp.add(d0,d1); let b3=fp.mul_scalar(fp.sub(d0,d1), w2[j]);
                a[st+j]=b0; a[st+j+q]=b1; a[st+j+2*q]=b2; a[st+j+3*q]=b3;
                j += 1;
            }
            st += len;
        }
        k -= 2;
    }
    if k == 1 {
        let w = &wf[0];
        let mut st = 0;
        while st < n {
            let u=a[st]; let v=a[st+1];
            a[st]=fp.add(u,v);
            a[st+1]=fp.mul_scalar(fp.sub(u,v), w[0]);
            st += 2;
        }
    }
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dit4_ifma(a: &mut [u64], fp: &Fp, wi: &[Vec<u64>]) {
    let n = a.len();
    let logn = wi.len();
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    let mut k = 1;
    while k + 1 <= logn {
        let q = 1usize << (k - 1);
        let len = q << 2;
        let w2 = &wi[k - 1];
        let w1 = &wi[k];
        let mut st = 0;
        while st < n {
            let mut j = 0;
            while j + 8 <= q {
                let A = _mm512_loadu_si512(a.as_ptr().add(st + j) as *const __m512i);
                let B = _mm512_loadu_si512(a.as_ptr().add(st + j + q) as *const __m512i);
                let C = _mm512_loadu_si512(a.as_ptr().add(st + j + 2*q) as *const __m512i);
                let D = _mm512_loadu_si512(a.as_ptr().add(st + j + 3*q) as *const __m512i);
                let W2  = _mm512_loadu_si512(w2.as_ptr().add(j) as *const __m512i);
                let W1a = _mm512_loadu_si512(w1.as_ptr().add(j) as *const __m512i);
                let W1b = _mm512_loadu_si512(w1.as_ptr().add(j + q) as *const __m512i);
                let t0 = mul8_fast(B, W2, niv, pv);
                let s0 = add8(A, t0, pv); let d0 = sub8(A, t0, pv);
                let t1 = mul8_fast(D, W2, niv, pv);
                let e1 = add8(C, t1, pv); let f1 = sub8(C, t1, pv);
                let v0 = mul8_fast(e1, W1a, niv, pv);
                let v1 = mul8_fast(f1, W1b, niv, pv);
                let b0 = add8(s0, v0, pv); let b2 = sub8(s0, v0, pv);
                let b1 = add8(d0, v1, pv); let b3 = sub8(d0, v1, pv);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j) as *mut __m512i, b0);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j + q) as *mut __m512i, b1);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j + 2*q) as *mut __m512i, b2);
                _mm512_storeu_si512(a.as_mut_ptr().add(st + j + 3*q) as *mut __m512i, b3);
                j += 8;
            }
            while j < q {
                let A=a[st+j]; let B=a[st+j+q]; let C=a[st+j+2*q]; let D=a[st+j+3*q];
                let t0=fp.mul_scalar(B,w2[j]);
                let s0=fp.add(A,t0); let d0=fp.sub(A,t0);
                let t1=fp.mul_scalar(D,w2[j]);
                let e1=fp.add(C,t1); let f1=fp.sub(C,t1);
                let v0=fp.mul_scalar(e1,w1[j]); let v1=fp.mul_scalar(f1,w1[j+q]);
                a[st+j]=fp.add(s0,v0); a[st+j+q]=fp.add(d0,v1);
                a[st+j+2*q]=fp.sub(s0,v0); a[st+j+3*q]=fp.sub(d0,v1);
                j += 1;
            }
            st += len;
        }
        k += 2;
    }
    if k <= logn {
        let len = 1usize << k; let half = len >> 1; let w = &wi[k-1];
        let mut st = 0;
        while st < n {
            for j in 0..half {
                let u=a[st+j];
                let t=fp.mul_scalar(a[st+j+half], w[j]);
                a[st+j]=fp.add(u,t);
                a[st+j+half]=fp.sub(u,t);
            }
            st += len;
        }
    }
}

fn ntt_dif4_scalar(a: &mut [u64], fp: &Fp, wf: &[Vec<u64>]) {
    let n=a.len(); let mut k=wf.len();
    while k>=2 {
        let len=1usize<<k; let q=len>>2;
        let w1=&wf[k-1]; let w2=&wf[k-2];
        let mut st=0;
        while st<n {
            for j in 0..q {
                let A=a[st+j]; let B=a[st+j+q]; let C=a[st+j+2*q]; let D=a[st+j+3*q];
                let u0=fp.add(A,C); let d0=fp.mul_scalar(fp.sub(A,C), w1[j]);
                let u1=fp.add(B,D); let d1=fp.mul_scalar(fp.sub(B,D), w1[j+q]);
                let b0=fp.add(u0,u1); let b1=fp.mul_scalar(fp.sub(u0,u1), w2[j]);
                let b2=fp.add(d0,d1); let b3=fp.mul_scalar(fp.sub(d0,d1), w2[j]);
                a[st+j]=b0; a[st+j+q]=b1; a[st+j+2*q]=b2; a[st+j+3*q]=b3;
            }
            st+=len;
        }
        k-=2;
    }
    if k==1 {
        let w=&wf[0]; let mut st=0;
        while st<n { let u=a[st]; let v=a[st+1]; a[st]=fp.add(u,v);
                     a[st+1]=fp.mul_scalar(fp.sub(u,v), w[0]); st+=2; }
    }
}

fn ntt_dit4_scalar(a: &mut [u64], fp: &Fp, wi: &[Vec<u64>]) {
    let n=a.len(); let logn=wi.len(); let mut k=1;
    while k+1<=logn {
        let q=1usize<<(k-1); let len=q<<2;
        let w2=&wi[k-1]; let w1=&wi[k];
        let mut st=0;
        while st<n {
            for j in 0..q {
                let A=a[st+j]; let B=a[st+j+q]; let C=a[st+j+2*q]; let D=a[st+j+3*q];
                let t0=fp.mul_scalar(B,w2[j]);
                let s0=fp.add(A,t0); let d0=fp.sub(A,t0);
                let t1=fp.mul_scalar(D,w2[j]);
                let e1=fp.add(C,t1); let f1=fp.sub(C,t1);
                let v0=fp.mul_scalar(e1,w1[j]); let v1=fp.mul_scalar(f1,w1[j+q]);
                a[st+j]=fp.add(s0,v0); a[st+j+q]=fp.add(d0,v1);
                a[st+j+2*q]=fp.sub(s0,v0); a[st+j+3*q]=fp.sub(d0,v1);
            }
            st+=len;
        }
        k+=2;
    }
    if k<=logn {
        let len=1usize<<k; let half=len>>1; let w=&wi[k-1];
        let mut st=0;
        while st<n {
            for j in 0..half {
                let u=a[st+j]; let t=fp.mul_scalar(a[st+j+half], w[j]);
                a[st+j]=fp.add(u,t); a[st+j+half]=fp.sub(u,t);
            }
            st+=len;
        }
    }
}


// ==========================================================================
// Bailey 4-step（N = N1·N2，N1=2^a, N2=2^b, a+b=L）
//   分解（k = k1 + k2·N1，i = i1·N2 + i2）：
//     X[k1+k2·N1] = Σ_{i2} [ Σ_{i1} x[i1·N2+i2] · W_{N1}^{i1·k1} ]
//                    · W_N^{i2·k1} · W_{N2}^{i2·k2}
//   正变换：T1(转置) → 行NTT(N1) → twiddle → T2(转置) → 行NTT(N2)
//   输出排在 [k1][k2] 域；点乘逐元素成立；逆变换按相反顺序做。
//   转置用 8×8 分块（实测 2.35~2.73x 于朴素），行 NTT 复用 ntt_ifma
//   （自带 bitrev，输入/输出均自然序，且自带 ÷行长的逆缩放）。
// ==========================================================================

/// dst[c*rows + r] = src[r*cols + c]，8×8 分块（rows/cols 均为 8 的倍数）
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn transpose_rect(dst: &mut [u64], src: &[u64], rows: usize, cols: usize) {
    let mut t = [0u64; 64];
    let mut r0 = 0;
    while r0 + 8 <= rows {
        let mut c0 = 0;
        while c0 + 8 <= cols {
            for r in 0..8 {
                let v = _mm512_loadu_si512(src.as_ptr().add((r0+r)*cols+c0) as *const __m512i);
                _mm512_storeu_si512(t.as_mut_ptr().add(r*8) as *mut __m512i, v);
            }
            for r in 0..8 {
                for c in 0..8 { dst[(c0+c)*rows + (r0+r)] = t[r*8+c]; }
            }
            c0 += 8;
        }
        r0 += 8;
    }
}

struct FsCtx {
    n1: usize, n2: usize,
    w1f: Vec<Vec<u64>>, w1i: Vec<Vec<u64>>,
    w2f: Vec<Vec<u64>>, w2i: Vec<Vec<u64>>,
    wk: Vec<u64>, wk_inv: Vec<u64>,
}

fn fs_ctx(fp: &Fp, logn: u32) -> FsCtx {
    let a = logn/2; let b = logn - a;
    let n1=1usize<<a; let n2=1usize<<b;
    let wN_nat = pow_mod(fp.root, 1u64<<(K-logn), fp.p);
    let wN_m = fp.to_mont(wN_nat);
    let wNi_m = fp.to_mont(pow_mod(wN_nat, fp.p-2, fp.p));
    let mut wk=vec![0u64;n1]; let mut wk_inv=vec![0u64;n1];
    wk[0]=fp.r_mod_p; wk_inv[0]=fp.r_mod_p;
    for k in 1..n1 {
        wk[k]=fp.mul_scalar(wk[k-1], wN_m);
        wk_inv[k]=fp.mul_scalar(wk_inv[k-1], wNi_m);
    }
    FsCtx{ n1,n2,
        w1f:fp.wtabs(a,false), w1i:fp.wtabs(a,true),
        w2f:fp.wtabs(b,false), w2i:fp.wtabs(b,true),
        wk, wk_inv }
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn fs_rows(a: &mut [u64], fp: &Fp, wt: &[Vec<u64>], inverse: bool, rows: usize, cols: usize) {
    for r in 0..rows { ntt_ifma(&mut a[r*cols..(r+1)*cols], fp, wt, inverse); }
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn fs_twiddle(a: &mut [u64], fp: &Fp, ctx: &FsCtx, inverse: bool) {
    // a 排布为 [i2][k1]，rows=n2, cols=n1。第 i2 行乘 (W_N^{∓k1})^{i2}
    let base = if inverse { &ctx.wk_inv } else { &ctx.wk };
    let mut cur = vec![fp.r_mod_p; ctx.n1];
    for i2 in 0..ctx.n2 {
        if i2 > 0 { vec_pointwise(&mut cur, base, fp); }
        let row = &mut a[i2*ctx.n1..(i2+1)*ctx.n1];
        vec_pointwise(row, &cur, fp);
    }
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn fourstep_fwd(x: &mut [u64], fp: &Fp, ctx: &FsCtx, tmp: &mut [u64]) {
    let (n1,n2)=(ctx.n1,ctx.n2);
    // T1: x [i1][i2] (n1×n2) → tmp [i2][i1] (n2×n1)
    transpose_rect(tmp, x, n1, n2);
    fs_rows(tmp, fp, &ctx.w1f, false, n2, n1);
    fs_twiddle(tmp, fp, ctx, false);
    // T2: tmp [i2][k1] (n2×n1) → x [k1][i2] (n1×n2)
    transpose_rect(x, tmp, n2, n1);
    fs_rows(x, fp, &ctx.w2f, false, n1, n2);
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn fourstep_inv(y: &mut [u64], fp: &Fp, ctx: &FsCtx, tmp: &mut [u64]) {
    let (n1,n2)=(ctx.n1,ctx.n2);
    // y [k1][k2] (n1×n2)
    fs_rows(y, fp, &ctx.w2i, true, n1, n2);       // ÷n2
    // T2': y [k1][i2] (n1×n2) → tmp [i2][k1] (n2×n1)
    transpose_rect(tmp, y, n1, n2);
    fs_twiddle(tmp, fp, ctx, true);
    fs_rows(tmp, fp, &ctx.w1i, true, n2, n1);     // ÷n1
    // T1': tmp [i2][i1] (n2×n1) → y [i1][i2] (n1×n2) 自然序
    transpose_rect(y, tmp, n2, n1);
}

/// 4-step 单模卷积：输入自然域 limbs，输出自然域系数
fn conv_4step(al: &[u64], bl: &[u64], n: usize, fp: &Fp) -> Vec<u64> {
    let logn = n.trailing_zeros();
    let ctx = fs_ctx(fp, logn);
    let mut a=vec![0u64;n]; let mut b=vec![0u64;n];
    let mut ta=vec![0u64;n]; let mut tb=vec![0u64;n];
    for (i,&v) in al.iter().enumerate() { a[i]=fp.to_mont(v%fp.p); }
    for (i,&v) in bl.iter().enumerate() { b[i]=fp.to_mont(v%fp.p); }
    unsafe {
        fourstep_fwd(&mut a, fp, &ctx, &mut ta);
        fourstep_fwd(&mut b, fp, &ctx, &mut tb);
        vec_pointwise(&mut a, &b, fp);
        fourstep_inv(&mut a, fp, &ctx, &mut ta);
        vec_mul_const(&mut a, 1, fp);   // 出 Montgomery 域
    }
    a
}

fn fs_selftest() {
    println!("=== Bailey 4-step 正确性自检 ===");
    let fp=p1();
    for logn in [6u32,8,10] {
        let n=1usize<<logn;
        let ctx=fs_ctx(&fp,logn);
        let mut x=vec![0u64;n]; let mut z:u64=77;
        for v in x.iter_mut(){z=z.wrapping_mul(1103515245).wrapping_add(12345);*v=fp.to_mont((z%997) as u64);}
        // 正变换 vs 朴素 DFT（注意 4step 输出在 [k1][k2] 域，需按 k=k1+k2*n1 映射）
        let mut y=x.clone(); let mut tmp=vec![0u64;n];
        unsafe { fourstep_fwd(&mut y,&fp,&ctx,&mut tmp); }
        // 朴素 DFT：X[k] = Σ x[i] W^{ik}，k = k1 + k2*n1
        let wN_nat=pow_mod(fp.root,1u64<<(K-logn),fp.p);
        let mut wkt=vec![0u64;n]; wkt[0]=fp.r_mod_p;
        let wN_m=fp.to_mont(wN_nat);
        for k in 1..n { wkt[k]=fp.mul_scalar(wkt[k-1],wN_m); }
        let mut ok=true;
        for k1 in 0..ctx.n1 {
            for k2 in 0..ctx.n2 {
                let k=k1+k2*ctx.n1;
                let mut acc=0u64;
                let mut wi=fp.r_mod_p;
                for i in 0..n {
                    acc=fp.add(acc,fp.mul_scalar(x[i],wi));
                    wi=fp.mul_scalar(wi,wkt[k]);
                }
                if y[k1*ctx.n2+k2]!=acc { ok=false; }
            }
        }
        println!("  正变换 N=2^{:<2} ({}×{}) vs 朴素 DFT: {}",logn,ctx.n1,ctx.n2,
                 if ok {"OK ✓"} else {"FAIL ✗"});
        // 往返
        let mut y2=x.clone();
        unsafe { fourstep_fwd(&mut y2,&fp,&ctx,&mut tmp); fourstep_inv(&mut y2,&fp,&ctx,&mut tmp); }
        // fourstep_inv 内两次 ntt_ifma(inverse=true) 各含 ÷行长，合计已 ÷n；
        // 输入/输出均在 Montgomery 域，不应再额外缩放。
        println!("  往返     N=2^{:<2}: {}",logn, if y2==x {"OK ✓"} else {"FAIL ✗"});
        // 卷积 vs conv_v2
        let mut aa=vec![0u64;n/2]; let mut bb=vec![0u64;n/2];
        let mut q:u64=313;
        for v in aa.iter_mut().chain(bb.iter_mut()){q=q.wrapping_mul(1103515245).wrapping_add(12345);*v=(q%997) as u64;}
        let wf=fp.wtabs(logn,false); let wi=fp.wtabs(logn,true);
        let r2=conv_v2(&aa,&bb,n,&fp,&wf,&wi,true);
        let r4=conv_4step(&aa,&bb,n,&fp);
        println!("  卷积     N=2^{:<2} vs conv_v2: {}",logn, if r2==r4 {"OK ✓"} else {"FAIL ✗"});
    }
}

fn fsbench() {
    println!("=== Bailey 4-step vs radix-2 / radix-4（单模卷积，3 轮交替取最小）===");
    println!("{:<5} {:>8} {:>12} {:>12} {:>12} {:>10} {:>9}",
             "logN","分块","radix-2","radix-4","4-step","r4/4step","正确性");
    let fp=p1();
    for logn in [16u32,18,20,22,24] {
        let n=1usize<<logn;
        let wf=fp.wtabs(logn,false); let wi=fp.wtabs(logn,true);
        let ctx=fs_ctx(&fp,logn);
        let mut aa=vec![0u64;n/2]; let mut bb=vec![0u64;n/2];
        let mut q:u64=4242;
        for v in aa.iter_mut().chain(bb.iter_mut()){q=q.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);*v=(q>>11)%fp.p;}
        let r2=conv_v2(&aa,&bb,n,&fp,&wf,&wi,true);
        let r4=conv_4step(&aa,&bb,n,&fp);
        let ok=r2==r4;
        let mut t2=0f64; let mut t4=0f64; let mut ts=0f64;
        for rnd in 0..3 {
            let order:[usize;3]=if rnd%2==0 {[0,1,2]} else {[2,1,0]};
            for which in order {
                let t=Instant::now();
                match which {
                    0=>{std::hint::black_box(conv_v2(&aa,&bb,n,&fp,&wf,&wi,true));},
                    1=>{std::hint::black_box(conv_v5(&aa,&bb,n,&fp,&wf,&wi,true,true));},
                    _=>{std::hint::black_box(conv_4step(&aa,&bb,n,&fp));},
                }
                let d=t.elapsed().as_secs_f64()*1e3;
                match which {0=>if t2==0.0||d<t2{t2=d;},1=>if t4==0.0||d<t4{t4=d;},_=>if ts==0.0||d<ts{ts=d;}}
            }
        }
        println!("{:<5} {:>8} {:>12.2} {:>12.2} {:>12.2} {:>9.3}x {:>9}",
                 logn, format!("{}×{}",ctx.n1,ctx.n2), t2,t4,ts,t4/ts,
                 if ok {"OK ✓"} else {"FAIL ✗"});
    }
}


// ==========================================================================
// V8：radix-8 融合蝶形（一次遍历完成 3 级 DIF / DIT）
//   stage4 硬测：每级耗时恒定 ~19ms、与步长无关 → 总时间 ∝ 全量遍历趟数。
//   radix-4 把趟数减半拿 1.293x；radix-8 再降到 1/3，是「蝶形内部进一步
//   IFMA 融合」最直接的延伸。8 个数据 zmm + 7 个 w zmm = 15，寄存器放得下。
// ==========================================================================

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dif8_ifma(a: &mut [u64], fp: &Fp, wf: &[Vec<u64>]) {
    let n=a.len(); let logn=wf.len();
    let pv=_mm512_set1_epi64(fp.p as i64); let niv=_mm512_set1_epi64(fp.neg_inv as i64);
    let mut k=logn;
    while k>=3 {
        let len=1usize<<k; let q=len>>3;
        let w1=&wf[k-1]; let w2=&wf[k-2]; let w3=&wf[k-3];
        let mut st=0;
        while st<n {
            let mut j=0;
            while j+8<=q {
                let A0=_mm512_loadu_si512(a.as_ptr().add(st+j) as *const __m512i);
                let A1=_mm512_loadu_si512(a.as_ptr().add(st+j+q) as *const __m512i);
                let A2=_mm512_loadu_si512(a.as_ptr().add(st+j+2*q) as *const __m512i);
                let A3=_mm512_loadu_si512(a.as_ptr().add(st+j+3*q) as *const __m512i);
                let A4=_mm512_loadu_si512(a.as_ptr().add(st+j+4*q) as *const __m512i);
                let A5=_mm512_loadu_si512(a.as_ptr().add(st+j+5*q) as *const __m512i);
                let A6=_mm512_loadu_si512(a.as_ptr().add(st+j+6*q) as *const __m512i);
                let A7=_mm512_loadu_si512(a.as_ptr().add(st+j+7*q) as *const __m512i);
                let W1_0=_mm512_loadu_si512(w1.as_ptr().add(j) as *const __m512i);
                let W1_1=_mm512_loadu_si512(w1.as_ptr().add(j+q) as *const __m512i);
                let W1_2=_mm512_loadu_si512(w1.as_ptr().add(j+2*q) as *const __m512i);
                let W1_3=_mm512_loadu_si512(w1.as_ptr().add(j+3*q) as *const __m512i);
                let W2_0=_mm512_loadu_si512(w2.as_ptr().add(j) as *const __m512i);
                let W2_1=_mm512_loadu_si512(w2.as_ptr().add(j+q) as *const __m512i);
                let W3  =_mm512_loadu_si512(w3.as_ptr().add(j) as *const __m512i);
                // 级 k
                let U0=add8(A0,A4,pv); let D0=mul8_fast(sub8(A0,A4,pv),W1_0,niv,pv);
                let U1=add8(A1,A5,pv); let D1=mul8_fast(sub8(A1,A5,pv),W1_1,niv,pv);
                let U2=add8(A2,A6,pv); let D2=mul8_fast(sub8(A2,A6,pv),W1_2,niv,pv);
                let U3=add8(A3,A7,pv); let D3=mul8_fast(sub8(A3,A7,pv),W1_3,niv,pv);
                // 级 k-1
                let V0=add8(U0,U2,pv); let X0=mul8_fast(sub8(U0,U2,pv),W2_0,niv,pv);
                let V1=add8(U1,U3,pv); let X1=mul8_fast(sub8(U1,U3,pv),W2_1,niv,pv);
                let V2=add8(D0,D2,pv); let X2=mul8_fast(sub8(D0,D2,pv),W2_0,niv,pv);
                let V3=add8(D1,D3,pv); let X3=mul8_fast(sub8(D1,D3,pv),W2_1,niv,pv);
                // 级 k-2
                let B0=add8(V0,V1,pv); let B1=mul8_fast(sub8(V0,V1,pv),W3,niv,pv);
                let B2=add8(X0,X1,pv); let B3=mul8_fast(sub8(X0,X1,pv),W3,niv,pv);
                let B4=add8(V2,V3,pv); let B5=mul8_fast(sub8(V2,V3,pv),W3,niv,pv);
                let B6=add8(X2,X3,pv); let B7=mul8_fast(sub8(X2,X3,pv),W3,niv,pv);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j) as *mut __m512i, B0);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+q) as *mut __m512i, B1);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+2*q) as *mut __m512i, B2);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+3*q) as *mut __m512i, B3);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+4*q) as *mut __m512i, B4);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+5*q) as *mut __m512i, B5);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+6*q) as *mut __m512i, B6);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+7*q) as *mut __m512i, B7);
                j+=8;
            }
            // 剩余 q<8：标量（只影响最小规模）
            while j<q {
                let mut p=[0u64;8];
                for t in 0..8 { p[t]=a[st+j+t*q]; }
                let mut u=[0u64;4]; let mut d=[0u64;4];
                for t in 0..4 { u[t]=fp.add(p[t],p[t+4]); d[t]=fp.mul_scalar(fp.sub(p[t],p[t+4]), w1[j+t*q]); }
                let mut v=[0u64;4]; let mut x=[0u64;4];
                v[0]=fp.add(u[0],u[2]); x[0]=fp.mul_scalar(fp.sub(u[0],u[2]),w2[j]);
                v[1]=fp.add(u[1],u[3]); x[1]=fp.mul_scalar(fp.sub(u[1],u[3]),w2[j+q]);
                v[2]=fp.add(d[0],d[2]); x[2]=fp.mul_scalar(fp.sub(d[0],d[2]),w2[j]);
                v[3]=fp.add(d[1],d[3]); x[3]=fp.mul_scalar(fp.sub(d[1],d[3]),w2[j+q]);
                let b=[fp.add(v[0],v[1]),fp.mul_scalar(fp.sub(v[0],v[1]),w3[j]),
                       fp.add(x[0],x[1]),fp.mul_scalar(fp.sub(x[0],x[1]),w3[j]),
                       fp.add(v[2],v[3]),fp.mul_scalar(fp.sub(v[2],v[3]),w3[j]),
                       fp.add(x[2],x[3]),fp.mul_scalar(fp.sub(x[2],x[3]),w3[j])];
                for t in 0..8 { a[st+j+t*q]=b[t]; }
                j+=1;
            }
            st+=len;
        }
        k-=3;
    }
    // 剩余 1 或 2 级：标量单级 DIF（stage4 证明标量级与向量级同速）
    while k>=1 {
        let len=1usize<<k; let half=len>>1; let w=&wf[k-1];
        let mut st=0;
        while st<n {
            for j in 0..half {
                let u=a[st+j]; let v=a[st+j+half];
                a[st+j]=fp.add(u,v);
                a[st+j+half]=fp.mul_scalar(fp.sub(u,v),w[j]);
            }
            st+=len;
        }
        k-=1;
    }
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dit8_ifma(a: &mut [u64], fp: &Fp, wi: &[Vec<u64>]) {
    let n=a.len(); let logn=wi.len();
    let pv=_mm512_set1_epi64(fp.p as i64); let niv=_mm512_set1_epi64(fp.neg_inv as i64);
    let mut k=1;
    // 先处理剩余 1/2 级（标量 DIT）
    let rem=logn%3;
    while k<=rem {
        let len=1usize<<k; let half=len>>1; let w=&wi[k-1];
        let mut st=0;
        while st<n {
            for j in 0..half {
                let u=a[st+j]; let t=fp.mul_scalar(a[st+j+half],w[j]);
                a[st+j]=fp.add(u,t); a[st+j+half]=fp.sub(u,t);
            }
            st+=len;
        }
        k+=1;
    }
    while k+2<=logn {
        let w3=&wi[k-1]; let w2=&wi[k]; let w1=&wi[k+1];
        let len=1usize<<(k+2); let q=len>>3;
        let mut st=0;
        while st<n {
            let mut j=0;
            while j+8<=q {
                let A0=_mm512_loadu_si512(a.as_ptr().add(st+j) as *const __m512i);
                let A1=_mm512_loadu_si512(a.as_ptr().add(st+j+q) as *const __m512i);
                let A2=_mm512_loadu_si512(a.as_ptr().add(st+j+2*q) as *const __m512i);
                let A3=_mm512_loadu_si512(a.as_ptr().add(st+j+3*q) as *const __m512i);
                let A4=_mm512_loadu_si512(a.as_ptr().add(st+j+4*q) as *const __m512i);
                let A5=_mm512_loadu_si512(a.as_ptr().add(st+j+5*q) as *const __m512i);
                let A6=_mm512_loadu_si512(a.as_ptr().add(st+j+6*q) as *const __m512i);
                let A7=_mm512_loadu_si512(a.as_ptr().add(st+j+7*q) as *const __m512i);
                let W3  =_mm512_loadu_si512(w3.as_ptr().add(j) as *const __m512i);
                let W2_0=_mm512_loadu_si512(w2.as_ptr().add(j) as *const __m512i);
                let W2_1=_mm512_loadu_si512(w2.as_ptr().add(j+q) as *const __m512i);
                let W1_0=_mm512_loadu_si512(w1.as_ptr().add(j) as *const __m512i);
                let W1_1=_mm512_loadu_si512(w1.as_ptr().add(j+q) as *const __m512i);
                let W1_2=_mm512_loadu_si512(w1.as_ptr().add(j+2*q) as *const __m512i);
                let W1_3=_mm512_loadu_si512(w1.as_ptr().add(j+3*q) as *const __m512i);
                // 级 k（最短）
                let T0=mul8_fast(A1,W3,niv,pv); let U0=add8(A0,T0,pv); let V0=sub8(A0,T0,pv);
                let T1=mul8_fast(A3,W3,niv,pv); let U1=add8(A2,T1,pv); let V1=sub8(A2,T1,pv);
                let T2=mul8_fast(A5,W3,niv,pv); let U2=add8(A4,T2,pv); let V2=sub8(A4,T2,pv);
                let T3=mul8_fast(A7,W3,niv,pv); let U3=add8(A6,T3,pv); let V3=sub8(A6,T3,pv);
                // 级 k+1
                // 级 k+1 的蝶形：j∈[0,q) 用 w2[j]，j∈[q,2q) 用 w2[j+q]。
                // (U0,U1)/(U2,U3) 属前半 → W2_0；(V0,V1)/(V2,V3) 属后半 → W2_1。
                let P0=mul8_fast(U1,W2_0,niv,pv); let O0=add8(U0,P0,pv); let O2=sub8(U0,P0,pv);
                let P1=mul8_fast(V1,W2_1,niv,pv); let O1=add8(V0,P1,pv); let O3=sub8(V0,P1,pv);
                let P2=mul8_fast(U3,W2_0,niv,pv); let O4=add8(U2,P2,pv); let O6=sub8(U2,P2,pv);
                let P3=mul8_fast(V3,W2_1,niv,pv); let O5=add8(V2,P3,pv); let O7=sub8(V2,P3,pv);
                // 级 k+2（最长）
                let Q0=mul8_fast(O4,W1_0,niv,pv); let F0=add8(O0,Q0,pv); let F4=sub8(O0,Q0,pv);
                let Q1=mul8_fast(O5,W1_1,niv,pv); let F1=add8(O1,Q1,pv); let F5=sub8(O1,Q1,pv);
                let Q2=mul8_fast(O6,W1_2,niv,pv); let F2=add8(O2,Q2,pv); let F6=sub8(O2,Q2,pv);
                let Q3=mul8_fast(O7,W1_3,niv,pv); let F3=add8(O3,Q3,pv); let F7=sub8(O3,Q3,pv);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j) as *mut __m512i, F0);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+q) as *mut __m512i, F1);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+2*q) as *mut __m512i, F2);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+3*q) as *mut __m512i, F3);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+4*q) as *mut __m512i, F4);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+5*q) as *mut __m512i, F5);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+6*q) as *mut __m512i, F6);
                _mm512_storeu_si512(a.as_mut_ptr().add(st+j+7*q) as *mut __m512i, F7);
                j+=8;
            }
            while j<q {
                let mut p=[0u64;8]; for t in 0..8 { p[t]=a[st+j+t*q]; }
                let t0=fp.mul_scalar(p[1],w3[j]); let u0=fp.add(p[0],t0); let v0=fp.sub(p[0],t0);
                let t1=fp.mul_scalar(p[3],w3[j]); let u1=fp.add(p[2],t1); let v1=fp.sub(p[2],t1);
                let t2=fp.mul_scalar(p[5],w3[j]); let u2=fp.add(p[4],t2); let v2=fp.sub(p[4],t2);
                let t3=fp.mul_scalar(p[7],w3[j]); let u3=fp.add(p[6],t3); let v3=fp.sub(p[6],t3);
                let q0=fp.mul_scalar(u1,w2[j]); let o0=fp.add(u0,q0); let o2=fp.sub(u0,q0);
                let q1=fp.mul_scalar(v1,w2[j+q]); let o1=fp.add(v0,q1); let o3=fp.sub(v0,q1);
                let q2=fp.mul_scalar(u3,w2[j]); let o4=fp.add(u2,q2); let o6=fp.sub(u2,q2);
                let q3=fp.mul_scalar(v3,w2[j+q]); let o5=fp.add(v2,q3); let o7=fp.sub(v2,q3);
                let r0=fp.mul_scalar(o4,w1[j]); let r1=fp.mul_scalar(o5,w1[j+q]);
                let r2=fp.mul_scalar(o6,w1[j+2*q]); let r3=fp.mul_scalar(o7,w1[j+3*q]);
                let b=[fp.add(o0,r0),fp.add(o1,r1),fp.add(o2,r2),fp.add(o3,r3),
                       fp.sub(o0,r0),fp.sub(o1,r1),fp.sub(o2,r2),fp.sub(o3,r3)];
                for t in 0..8 { a[st+j+t*q]=b[t]; }
                j+=1;
            }
            st+=len;
        }
        k+=3;
    }
    vec_mul_const(a, pow_mod(n as u64, fp.p-2, fp.p), fp);
}

fn conv_v8(al: &[u64], bl: &[u64], n: usize, fp: &Fp,
           wf: &[Vec<u64>], wi: &[Vec<u64>]) -> Vec<u64> {
    let mut a=vec![0u64;n]; let mut b=vec![0u64;n];
    for (i,&v) in al.iter().enumerate() { a[i]=v%fp.p; }
    for (i,&v) in bl.iter().enumerate() { b[i]=v%fp.p; }
    unsafe {
        vec_mul_const(&mut a, fp.r2, fp);
        vec_mul_const(&mut b, fp.r2, fp);
        ntt_dif8_ifma(&mut a, fp, wf);
        ntt_dif8_ifma(&mut b, fp, wf);
        vec_pointwise(&mut a, &b, fp);
        ntt_dit8_ifma(&mut a, fp, wi);
        // ntt_dit8_ifma 末尾用自然域 inv_n 做 REDC，已同时完成 ÷n 与出 Montgomery 域
    }
    a
}

/// 4-step 一次正变换的耗时分解
fn fsbreak() {
    let fp=p1(); let logn=22u32; let n=1usize<<logn;
    let ctx=fs_ctx(&fp,logn);
    let mut x=vec![0u64;n]; let mut z:u64=13;
    for v in x.iter_mut(){z=z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);*v=fp.to_mont((z>>11)%fp.p);}
    let mut tmp=vec![0u64;n];
    println!("=== 4-step 正变换分项 (N=2^22, {}×{}, 3 次取最小, ms) ===",ctx.n1,ctx.n2);
    println!("{:<16} {:>12} {:>9}","阶段","耗时","占比");
    let stages=["T1 转置","行NTT(N1)","twiddle","T2 转置","行NTT(N2)","朴素DIF正变换"];
    let mut best=vec![0f64;6];
    let wf=fp.wtabs(logn,false);
    // 6 个测量项放进同一交替循环，轮流换顺序，消除窗口漂移
    for rnd in 0..4 {
        let mut order:Vec<usize>=(0..6).collect();
        if rnd%2==1 { order.reverse(); }
        for idx in order {
            let mut y=x.clone();
            let t=Instant::now();
            unsafe {
                match idx {
                    0=>transpose_rect(&mut tmp,&y,ctx.n1,ctx.n2),
                    1=>fs_rows(&mut tmp,&fp,&ctx.w1f,false,ctx.n2,ctx.n1),
                    2=>fs_twiddle(&mut tmp,&fp,&ctx,false),
                    3=>transpose_rect(&mut y,&tmp,ctx.n2,ctx.n1),
                    4=>fs_rows(&mut y,&fp,&ctx.w2f,false,ctx.n1,ctx.n2),
                    _=>ntt_dif_ifma(&mut y,&fp,&wf),
                }
            }
            let d=t.elapsed().as_secs_f64()*1e3;
            if best[idx]==0.0||d<best[idx]{best[idx]=d;}
        }
    }
    let vals=&best[..5]; let sum:f64=vals.iter().sum(); let naive=best[5];
    for (name,&v) in stages[..5].iter().zip(vals.iter()) {
        println!("{:<16} {:>12.2} {:>8.1}%",name,v,100.0*v/sum);
    }
    let tr:f64=vals[0]+vals[3]; let rows:f64=vals[1]+vals[4];
    println!("  ── 转置合计 {:.2} ms ({:.1}%) | 行NTT合计 {:.2} ms | twiddle {:.2} ms",
             tr,100.0*tr/sum,rows,vals[2]);
    println!("  朴素 DIF 正变换（同窗口）: {:.2} ms  →  4step/朴素 = {:.3}x",naive,sum/naive);
    println!("  即使把 2 次转置完全消掉，4step 仍需 {:.2} ms = 朴素的 {:.3}x",
             sum-tr,(sum-tr)/naive);
    println!("  注：行NTT 用 ntt_ifma（含 bitrev，多 2 趟）；若改 DIF/DIT 乱序配对消掉 bitrev，");
    println!("      行NTT 约降至 {:.2} ms，则「消转置+消bitrev」上界 ≈ {:.2} ms = 朴素的 {:.3}x（最好打平）",
             rows*20.0/22.0, rows*20.0/22.0+vals[2],
             (rows*20.0/22.0+vals[2])/naive);
}



// ==========================================================================
// NT-store 实验：radix-4 把全量遍历趟数减半后，带宽是否还是瓶颈？
//   _mm512_stream_si512 绕过缓存、消除 RFO（read-for-ownership），
//   理论可省约 1/3 写流量。若实测无效 → 瓶颈已转移到算术/寄存器，
//   而非访存；这与 PAI_PAR 双模并行能拿 1.2x 是同一个诊断的两面。
//   为保证公平，同时提供「同对齐缓冲 + 普通 store」对照组。
// ==========================================================================

/// 返回 (raw, off)，使 &raw[off..off+n] 起始地址 64 字节对齐（NT store 要求）
fn aligned_buf(n: usize) -> (Vec<u64>, usize) {
    let raw = vec![0u64; n + 7];
    let off = ((64 - (raw.as_ptr() as usize & 63)) >> 3) & 7;
    (raw, off)
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dif4_nt(a: &mut [u64], fp: &Fp, wf: &[Vec<u64>]) {
    let n = a.len();
    let logn = wf.len();
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    let mut k = logn;
    while k >= 2 {
        let len = 1usize << k;
        let q = len >> 2;
        let w1 = &wf[k - 1];
        let w2 = &wf[k - 2];
        let mut st = 0;
        while st < n {
            let mut j = 0;
            while j + 8 <= q {
                let A = _mm512_loadu_si512(a.as_ptr().add(st + j) as *const __m512i);
                let B = _mm512_loadu_si512(a.as_ptr().add(st + j + q) as *const __m512i);
                let C = _mm512_loadu_si512(a.as_ptr().add(st + j + 2*q) as *const __m512i);
                let D = _mm512_loadu_si512(a.as_ptr().add(st + j + 3*q) as *const __m512i);
                let W1a = _mm512_loadu_si512(w1.as_ptr().add(j) as *const __m512i);
                let W1b = _mm512_loadu_si512(w1.as_ptr().add(j + q) as *const __m512i);
                let W2  = _mm512_loadu_si512(w2.as_ptr().add(j) as *const __m512i);
                let u0 = add8(A, C, pv);
                let d0 = mul8_fast(sub8(A, C, pv), W1a, niv, pv);
                let u1 = add8(B, D, pv);
                let d1 = mul8_fast(sub8(B, D, pv), W1b, niv, pv);
                let b0 = add8(u0, u1, pv);
                let b1 = mul8_fast(sub8(u0, u1, pv), W2, niv, pv);
                let b2 = add8(d0, d1, pv);
                let b3 = mul8_fast(sub8(d0, d1, pv), W2, niv, pv);
                _mm512_stream_si512(a.as_mut_ptr().add(st + j) as *mut __m512i, b0);
                _mm512_stream_si512(a.as_mut_ptr().add(st + j + q) as *mut __m512i, b1);
                _mm512_stream_si512(a.as_mut_ptr().add(st + j + 2*q) as *mut __m512i, b2);
                _mm512_stream_si512(a.as_mut_ptr().add(st + j + 3*q) as *mut __m512i, b3);
                j += 8;
            }
            while j < q {
                let A=a[st+j]; let B=a[st+j+q]; let C=a[st+j+2*q]; let D=a[st+j+3*q];
                let u0=fp.add(A,C); let d0=fp.mul_scalar(fp.sub(A,C), w1[j]);
                let u1=fp.add(B,D); let d1=fp.mul_scalar(fp.sub(B,D), w1[j+q]);
                let b0=fp.add(u0,u1); let b1=fp.mul_scalar(fp.sub(u0,u1), w2[j]);
                let b2=fp.add(d0,d1); let b3=fp.mul_scalar(fp.sub(d0,d1), w2[j]);
                a[st+j]=b0; a[st+j+q]=b1; a[st+j+2*q]=b2; a[st+j+3*q]=b3;
                j += 1;
            }
            st += len;
        }
        k -= 2;
    }
    if k == 1 {
        let w = &wf[0];
        let mut st = 0;
        while st < n {
            let u=a[st]; let v=a[st+1];
            a[st]=fp.add(u,v);
            a[st+1]=fp.mul_scalar(fp.sub(u,v), w[0]);
            st += 2;
        }
    }
    _mm_sfence();
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dit4_nt(a: &mut [u64], fp: &Fp, wi: &[Vec<u64>]) {
    let n = a.len();
    let logn = wi.len();
    let pv = _mm512_set1_epi64(fp.p as i64);
    let niv = _mm512_set1_epi64(fp.neg_inv as i64);
    let mut k = 1;
    while k + 1 <= logn {
        let q = 1usize << (k - 1);
        let len = q << 2;
        let w2 = &wi[k - 1];
        let w1 = &wi[k];
        let mut st = 0;
        while st < n {
            let mut j = 0;
            while j + 8 <= q {
                let A = _mm512_loadu_si512(a.as_ptr().add(st + j) as *const __m512i);
                let B = _mm512_loadu_si512(a.as_ptr().add(st + j + q) as *const __m512i);
                let C = _mm512_loadu_si512(a.as_ptr().add(st + j + 2*q) as *const __m512i);
                let D = _mm512_loadu_si512(a.as_ptr().add(st + j + 3*q) as *const __m512i);
                let W2  = _mm512_loadu_si512(w2.as_ptr().add(j) as *const __m512i);
                let W1a = _mm512_loadu_si512(w1.as_ptr().add(j) as *const __m512i);
                let W1b = _mm512_loadu_si512(w1.as_ptr().add(j + q) as *const __m512i);
                let t0 = mul8_fast(B, W2, niv, pv);
                let s0 = add8(A, t0, pv); let d0 = sub8(A, t0, pv);
                let t1 = mul8_fast(D, W2, niv, pv);
                let e1 = add8(C, t1, pv); let f1 = sub8(C, t1, pv);
                let v0 = mul8_fast(e1, W1a, niv, pv);
                let v1 = mul8_fast(f1, W1b, niv, pv);
                let b0 = add8(s0, v0, pv); let b2 = sub8(s0, v0, pv);
                let b1 = add8(d0, v1, pv); let b3 = sub8(d0, v1, pv);
                _mm512_stream_si512(a.as_mut_ptr().add(st + j) as *mut __m512i, b0);
                _mm512_stream_si512(a.as_mut_ptr().add(st + j + q) as *mut __m512i, b1);
                _mm512_stream_si512(a.as_mut_ptr().add(st + j + 2*q) as *mut __m512i, b2);
                _mm512_stream_si512(a.as_mut_ptr().add(st + j + 3*q) as *mut __m512i, b3);
                j += 8;
            }
            while j < q {
                let A=a[st+j]; let B=a[st+j+q]; let C=a[st+j+2*q]; let D=a[st+j+3*q];
                let t0=fp.mul_scalar(B,w2[j]);
                let s0=fp.add(A,t0); let d0=fp.sub(A,t0);
                let t1=fp.mul_scalar(D,w2[j]);
                let e1=fp.add(C,t1); let f1=fp.sub(C,t1);
                let v0=fp.mul_scalar(e1,w1[j]); let v1=fp.mul_scalar(f1,w1[j+q]);
                a[st+j]=fp.add(s0,v0); a[st+j+q]=fp.add(d0,v1);
                a[st+j+2*q]=fp.sub(s0,v0); a[st+j+3*q]=fp.sub(d0,v1);
                j += 1;
            }
            st += len;
        }
        k += 2;
    }
    if k <= logn {
        let len = 1usize << k; let half = len >> 1; let w = &wi[k-1];
        let mut st = 0;
        while st < n {
            for j in 0..half {
                let u=a[st+j];
                let t=fp.mul_scalar(a[st+j+half], w[j]);
                a[st+j]=fp.add(u,t);
                a[st+j+half]=fp.sub(u,t);
            }
            st += len;
        }
    }
    _mm_sfence();
}

/// 对齐缓冲 + 普通 store（对照组，隔离「对齐」本身的影响）
fn conv_aligned(al: &[u64], bl: &[u64], n: usize, fp: &Fp,
                wf: &[Vec<u64>], wi: &[Vec<u64>]) -> Vec<u64> {
    let (mut ra,oa)=aligned_buf(n); let (mut rb,ob)=aligned_buf(n);
    let a=&mut ra[oa..oa+n]; let b=&mut rb[ob..ob+n];
    let la=al.len();
    for (i,&v) in al.iter().enumerate() { a[i]=v%fp.p; }
    for (i,&v) in bl.iter().enumerate() { b[i]=v%fp.p; }
    unsafe {
        vec_mul_const(&mut a[..la], fp.r2, fp);
        vec_mul_const(&mut b[..la], fp.r2, fp);
        ntt_dif4_ifma(a, fp, wf);
        ntt_dif4_ifma(b, fp, wf);
        vec_pointwise(a, b, fp);
        ntt_dit4_ifma(a, fp, wi);
        vec_mul_const(a, pow_mod(n as u64, fp.p-2, fp.p), fp);
    }
    a.to_vec()
}

/// 对齐缓冲 + non-temporal store
fn conv_nt(al: &[u64], bl: &[u64], n: usize, fp: &Fp,
           wf: &[Vec<u64>], wi: &[Vec<u64>]) -> Vec<u64> {
    let (mut ra,oa)=aligned_buf(n); let (mut rb,ob)=aligned_buf(n);
    let a=&mut ra[oa..oa+n]; let b=&mut rb[ob..ob+n];
    let la=al.len();
    for (i,&v) in al.iter().enumerate() { a[i]=v%fp.p; }
    for (i,&v) in bl.iter().enumerate() { b[i]=v%fp.p; }
    unsafe {
        vec_mul_const(&mut a[..la], fp.r2, fp);
        vec_mul_const(&mut b[..la], fp.r2, fp);
        ntt_dif4_nt(a, fp, wf);
        ntt_dif4_nt(b, fp, wf);
        vec_pointwise(a, b, fp);
        ntt_dit4_nt(a, fp, wi);
        vec_mul_const(a, pow_mod(n as u64, fp.p-2, fp.p), fp);
    }
    a.to_vec()
}

fn ntbench() {
    println!("=== NT-store / 对齐 / 基线 严格交替 4 轮（单模，取最小）===");
    println!("{:<5} {:>10} {:>10} {:>10} {:>9} {:>9} {:>8}",
             "logN","基线 v5r","对齐普通","NT-store","基线/NT","对齐/NT","正确性");
    let fp=p1();
    for logn in [16u32,18,20,22,24] {
        let n=1usize<<logn;
        let wf=fp.wtabs(logn,false); let wi=fp.wtabs(logn,true);
        let mut aa=vec![0u64;n/2]; let mut bb=vec![0u64;n/2];
        let mut q:u64=9393;
        for v in aa.iter_mut().chain(bb.iter_mut()){
            q=q.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);*v=(q>>11)%fp.p;}
        let base=conv_v5(&aa,&bb,n,&fp,&wf,&wi,true,true);
        let al=conv_aligned(&aa,&bb,n,&fp,&wf,&wi);
        let nt=conv_nt(&aa,&bb,n,&fp,&wf,&wi);
        let ok=base==al && al==nt;
        let mut t=[0f64;3];
        for rnd in 0..4 {
            let order:[usize;3]=if rnd%2==0 {[0,1,2]} else {[2,1,0]};
            for w in order {
                let s=Instant::now();
                match w {
                    // 公平：三者都含一次 n*8 结果拷贝（conv_aligned/nt 内部 a.to_vec()）
                    0=>{let r=conv_v5(&aa,&bb,n,&fp,&wf,&wi,true,true);
                        std::hint::black_box(r.to_vec());},
                    1=>{std::hint::black_box(conv_aligned(&aa,&bb,n,&fp,&wf,&wi));},
                    _=>{std::hint::black_box(conv_nt(&aa,&bb,n,&fp,&wf,&wi));},
                }
                let d=s.elapsed().as_secs_f64()*1e3;
                if t[w]==0.0||d<t[w]{t[w]=d;}
            }
        }
        println!("{:<5} {:>10.2} {:>10.2} {:>10.2} {:>8.3}x {:>8.3}x {:>8}",
                 logn,t[0],t[1],t[2],t[0]/t[2],t[1]/t[2],
                 if ok {"OK ✓"} else {"FAIL ✗"});
    }
    println!("  注：stream store 需 64B 对齐；每组 4 轮换序取最小");
}

/// V5：A' + B（+可选 radix-4）
///   A' 修正 v4 的负优化：填充仍用自然值，但 to_mont 用 vec_mul_const 只扫
///      前 al.len()=n/2 个元素（向量化、半长），而不是 v2 的全量 n 次遍历，
///      也不是 v4 的 n/2 次标量 REDC。
///   B  逆变换末尾一次 REDC 完成除 n + 出 Montgomery 域。
///   v5  = A' + B            （无 radix-4）
///   v5r = A' + B + radix-4
fn conv_v5(al: &[u64], bl: &[u64], n: usize, fp: &Fp,
           wf: &[Vec<u64>], wi: &[Vec<u64>], use_ifma: bool,
           radix4: bool) -> Vec<u64> {
    let la = al.len();
    if !use_ifma {
        return if radix4 { conv_v4(al, bl, n, fp, wf, wi, false) }
               else { conv_v2(al, bl, n, fp, wf, wi, false) };
    }
    let mut a=vec![0u64;n]; let mut b=vec![0u64;n];
    for (i,&v) in al.iter().enumerate() { a[i]=v%fp.p; }
    for (i,&v) in bl.iter().enumerate() { b[i]=v%fp.p; }
    unsafe {
        vec_mul_const(&mut a[..la], fp.r2, fp);
        vec_mul_const(&mut b[..la], fp.r2, fp);
        if radix4 {
            ntt_dif4_ifma(&mut a, fp, wf);
            ntt_dif4_ifma(&mut b, fp, wf);
        } else {
            ntt_dif_ifma(&mut a, fp, wf);
            ntt_dif_ifma(&mut b, fp, wf);
        }
        vec_pointwise(&mut a, &b, fp);
        if radix4 {
            ntt_dit4_ifma(&mut a, fp, wi);
            vec_mul_const(&mut a, pow_mod(n as u64, fp.p-2, fp.p), fp);
        } else {
            ntt_dit_ifma_fused(&mut a, fp, wi);
        }
    }
    a
}

/// V4 = A(填充即 to_mont) + C(radix-4) + B(inv_n 合成)
fn conv_v4(al: &[u64], bl: &[u64], n: usize, fp: &Fp,
           wf: &[Vec<u64>], wi: &[Vec<u64>], use_ifma: bool) -> Vec<u64> {
    let mut a=vec![0u64;n]; let mut b=vec![0u64;n];
    for (i,&v) in al.iter().enumerate() { a[i]=fp.to_mont(v%fp.p); }
    for (i,&v) in bl.iter().enumerate() { b[i]=fp.to_mont(v%fp.p); }
    if use_ifma {
        unsafe {
            ntt_dif4_ifma(&mut a, fp, wf);
            ntt_dif4_ifma(&mut b, fp, wf);
            vec_pointwise(&mut a, &b, fp);
            ntt_dit4_ifma(&mut a, fp, wi);
            vec_mul_const(&mut a, pow_mod(n as u64, fp.p-2, fp.p), fp);
        }
    } else {
        ntt_dif4_scalar(&mut a, fp, wf);
        ntt_dif4_scalar(&mut b, fp, wf);
        for i in 0..n { a[i]=fp.mul_scalar(a[i],b[i]); }
        ntt_dit4_scalar(&mut a, fp, wi);
        let inv=pow_mod(n as u64, fp.p-2, fp.p);
        for x in a.iter_mut() { *x=fp.mul_scalar(*x, inv); }
    }
    a
}

/// V4n = A + B，不含 radix-4。用于分离 C 的净贡献。
fn conv_v4n(al: &[u64], bl: &[u64], n: usize, fp: &Fp,
            wf: &[Vec<u64>], wi: &[Vec<u64>], use_ifma: bool) -> Vec<u64> {
    if !use_ifma { return conv_v2(al, bl, n, fp, wf, wi, false); }
    let mut a=vec![0u64;n]; let mut b=vec![0u64;n];
    for (i,&v) in al.iter().enumerate() { a[i]=fp.to_mont(v%fp.p); }
    for (i,&v) in bl.iter().enumerate() { b[i]=fp.to_mont(v%fp.p); }
    unsafe {
        ntt_dif_ifma(&mut a, fp, wf);
        ntt_dif_ifma(&mut b, fp, wf);
        vec_pointwise(&mut a, &b, fp);
        ntt_dit_ifma_fused(&mut a, fp, wi);   // 自带 B
    }
    a
}

fn conv_v3(al: &[u64], bl: &[u64], n: usize, fp: &Fp,
           wf: &[Vec<u64>], wi: &[Vec<u64>], use_ifma: bool) -> Vec<u64> {
    let mut a = vec![0u64; n];
    let mut b = vec![0u64; n];
    if use_ifma {
        // 填充即 to_mont：省掉 vec_mul_const 的全量遍历（后半段保持 0）
        for (i, &v) in al.iter().enumerate() { a[i] = fp.to_mont(v % fp.p); }
        for (i, &v) in bl.iter().enumerate() { b[i] = fp.to_mont(v % fp.p); }
        unsafe {
            if env::var("PAI_DIF2_OFF").is_ok() {
                // 对照：保留填充即 to_mont + 单次收尾，但用两个独立 DIF
                ntt_dif_ifma(&mut a, fp, wf);
                ntt_dif_ifma(&mut b, fp, wf);
            } else {
                ntt_dif2_ifma(&mut a, &mut b, fp, wf);
            }
            vec_pointwise(&mut a, &b, fp);
            ntt_dit_ifma_fused(&mut a, fp, wi);
        }
    } else {
        for (i, &v) in al.iter().enumerate() { a[i] = fp.to_mont(v % fp.p); }
        for (i, &v) in bl.iter().enumerate() { b[i] = fp.to_mont(v % fp.p); }
        ntt_dif_scalar(&mut a, fp, wf);
        ntt_dif_scalar(&mut b, fp, wf);
        for i in 0..n { a[i] = fp.mul_scalar(a[i], b[i]); }
        ntt_dit_scalar(&mut a, fp, wi);
        for x in a.iter_mut() { *x = fp.from_mont(*x); }
    }
    a
}

/// 按 version 选择单模卷积实现
fn conv_sel(al: &[u64], bl: &[u64], n: usize, fp: &Fp,
            wf: &[Vec<u64>], wi: &[Vec<u64>], use_ifma: bool, version: &str) -> Vec<u64> {
    match version {
        "v1"  => conv_one(al, bl, n, fp, wf, wi, use_ifma),
        "v3"  => conv_v3(al, bl, n, fp, wf, wi, use_ifma),
        "v4"  => conv_v4(al, bl, n, fp, wf, wi, use_ifma),
        "v4n" => conv_v4n(al, bl, n, fp, wf, wi, use_ifma),
        "v5"  => conv_v5(al, bl, n, fp, wf, wi, use_ifma, false),
        "v5r" => conv_v5(al, bl, n, fp, wf, wi, use_ifma, true),
        "v8"  => if use_ifma { conv_v8(al, bl, n, fp, wf, wi) } else { conv_v2(al,bl,n,fp,wf,wi,false) },
        // 条件分派：radix-4 只在数组明显超出 LLC 时净赢（bench4 硬测：
        // N<=2^20 为 0.94~0.96x，N=2^22 为 1.293x）。小尺寸保持已验证的 v2。
        "vauto" => if n.trailing_zeros() >= 22 {
                       conv_v5(al, bl, n, fp, wf, wi, use_ifma, true)
                   } else {
                       conv_v2(al, bl, n, fp, wf, wi, use_ifma)
                   },
        // 曾尝试 vbest 规模分派（小尺寸 v2 / 中 vauto / N>=2^24 v8）。
        // 组合矩阵里 v8 并行在 N=2^24 看似反超 1.064x，但 4 轮严格交替
        // 复测只有 1.007x（3/4 胜）、vbest→v8 1.008x（2/4），判为噪声，
        // 不采用。默认仍是 vauto；双模并行由 PAI_PAR=1 显式开启。
        _     => conv_v2(al, bl, n, fp, wf, wi, use_ifma),
    }
}


// ==========================================================================
// 双模 ILP 交错（单核）：在同一 st/j 循环里对 p1/p2 各做一次完整 radix-4
// 蝶形。两条指令链完全独立（无级间依赖），用于填充 radix-4 之后 OoO 的
// 执行气泡。与 PAI_PAR（两线程）是同一资源的两种用法：
//   若交错 ≈ 并行，则收益来自 ILP 而非核数；若交错明显更差，则是真并行。
// ==========================================================================

macro_rules! dif4_vec {
    ($a:expr, $fp:expr, $wf:expr, $k:expr, $st:expr, $j:expr, $q:expr,
     $pv:expr, $niv:expr) => {{
        let w1 = &$wf[$k - 1]; let w2 = &$wf[$k - 2];
        let A = _mm512_loadu_si512($a.as_ptr().add($st + $j) as *const __m512i);
        let B = _mm512_loadu_si512($a.as_ptr().add($st + $j + $q) as *const __m512i);
        let C = _mm512_loadu_si512($a.as_ptr().add($st + $j + 2*$q) as *const __m512i);
        let D = _mm512_loadu_si512($a.as_ptr().add($st + $j + 3*$q) as *const __m512i);
        let W1a = _mm512_loadu_si512(w1.as_ptr().add($j) as *const __m512i);
        let W1b = _mm512_loadu_si512(w1.as_ptr().add($j + $q) as *const __m512i);
        let W2  = _mm512_loadu_si512(w2.as_ptr().add($j) as *const __m512i);
        let u0 = add8(A, C, $pv);
        let d0 = mul8_fast(sub8(A, C, $pv), W1a, $niv, $pv);
        let u1 = add8(B, D, $pv);
        let d1 = mul8_fast(sub8(B, D, $pv), W1b, $niv, $pv);
        let b0 = add8(u0, u1, $pv);
        let b1 = mul8_fast(sub8(u0, u1, $pv), W2, $niv, $pv);
        let b2 = add8(d0, d1, $pv);
        let b3 = mul8_fast(sub8(d0, d1, $pv), W2, $niv, $pv);
        _mm512_storeu_si512($a.as_mut_ptr().add($st + $j) as *mut __m512i, b0);
        _mm512_storeu_si512($a.as_mut_ptr().add($st + $j + $q) as *mut __m512i, b1);
        _mm512_storeu_si512($a.as_mut_ptr().add($st + $j + 2*$q) as *mut __m512i, b2);
        _mm512_storeu_si512($a.as_mut_ptr().add($st + $j + 3*$q) as *mut __m512i, b3);
    }};
}

macro_rules! dif4_scalar {
    ($a:expr, $fp:expr, $wf:expr, $k:expr, $st:expr, $j:expr, $q:expr) => {{
        let w1 = &$wf[$k - 1]; let w2 = &$wf[$k - 2]; let f = $fp;
        let A=$a[$st+$j]; let B=$a[$st+$j+$q]; let C=$a[$st+$j+2*$q]; let D=$a[$st+$j+3*$q];
        let u0=f.add(A,C); let d0=f.mul_scalar(f.sub(A,C), w1[$j]);
        let u1=f.add(B,D); let d1=f.mul_scalar(f.sub(B,D), w1[$j+$q]);
        let b0=f.add(u0,u1); let b1=f.mul_scalar(f.sub(u0,u1), w2[$j]);
        let b2=f.add(d0,d1); let b3=f.mul_scalar(f.sub(d0,d1), w2[$j]);
        $a[$st+$j]=b0; $a[$st+$j+$q]=b1; $a[$st+$j+2*$q]=b2; $a[$st+$j+3*$q]=b3;
    }};
}

macro_rules! dit4_vec {
    ($a:expr, $fp:expr, $wi:expr, $k:expr, $st:expr, $j:expr, $q:expr,
     $pv:expr, $niv:expr) => {{
        let w2 = &$wi[$k - 1]; let w1 = &$wi[$k];
        let A = _mm512_loadu_si512($a.as_ptr().add($st + $j) as *const __m512i);
        let B = _mm512_loadu_si512($a.as_ptr().add($st + $j + $q) as *const __m512i);
        let C = _mm512_loadu_si512($a.as_ptr().add($st + $j + 2*$q) as *const __m512i);
        let D = _mm512_loadu_si512($a.as_ptr().add($st + $j + 3*$q) as *const __m512i);
        let W2  = _mm512_loadu_si512(w2.as_ptr().add($j) as *const __m512i);
        let W1a = _mm512_loadu_si512(w1.as_ptr().add($j) as *const __m512i);
        let W1b = _mm512_loadu_si512(w1.as_ptr().add($j + $q) as *const __m512i);
        let t0 = mul8_fast(B, W2, $niv, $pv);
        let s0 = add8(A, t0, $pv); let d0 = sub8(A, t0, $pv);
        let t1 = mul8_fast(D, W2, $niv, $pv);
        let e1 = add8(C, t1, $pv); let f1 = sub8(C, t1, $pv);
        let v0 = mul8_fast(e1, W1a, $niv, $pv);
        let v1 = mul8_fast(f1, W1b, $niv, $pv);
        let b0 = add8(s0, v0, $pv); let b2 = sub8(s0, v0, $pv);
        let b1 = add8(d0, v1, $pv); let b3 = sub8(d0, v1, $pv);
        _mm512_storeu_si512($a.as_mut_ptr().add($st + $j) as *mut __m512i, b0);
        _mm512_storeu_si512($a.as_mut_ptr().add($st + $j + $q) as *mut __m512i, b1);
        _mm512_storeu_si512($a.as_mut_ptr().add($st + $j + 2*$q) as *mut __m512i, b2);
        _mm512_storeu_si512($a.as_mut_ptr().add($st + $j + 3*$q) as *mut __m512i, b3);
    }};
}

macro_rules! dit4_scalar {
    ($a:expr, $fp:expr, $wi:expr, $k:expr, $st:expr, $j:expr, $q:expr) => {{
        let w2 = &$wi[$k - 1]; let w1 = &$wi[$k]; let f = $fp;
        let A=$a[$st+$j]; let B=$a[$st+$j+$q]; let C=$a[$st+$j+2*$q]; let D=$a[$st+$j+3*$q];
        let t0=f.mul_scalar(B,w2[$j]); let s0=f.add(A,t0); let d0=f.sub(A,t0);
        let t1=f.mul_scalar(D,w2[$j]); let e1=f.add(C,t1); let f1=f.sub(C,t1);
        let v0=f.mul_scalar(e1,w1[$j]); let v1=f.mul_scalar(f1,w1[$j+$q]);
        $a[$st+$j]=f.add(s0,v0); $a[$st+$j+$q]=f.add(d0,v1);
        $a[$st+$j+2*$q]=f.sub(s0,v0); $a[$st+$j+3*$q]=f.sub(d0,v1);
    }};
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dif4_pair(x: &mut [u64], y: &mut [u64],
                        fp: &Fp, fq: &Fp, wf: &[Vec<u64>], wg: &[Vec<u64>]) {
    let n=x.len(); let logn=wf.len();
    let pv=_mm512_set1_epi64(fp.p as i64); let niv=_mm512_set1_epi64(fp.neg_inv as i64);
    let qv=_mm512_set1_epi64(fq.p as i64); let niq=_mm512_set1_epi64(fq.neg_inv as i64);
    let mut k=logn;
    while k>=2 {
        let len=1usize<<k; let q=len>>2; let mut st=0;
        while st<n {
            let mut j=0;
            while j+8<=q {
                dif4_vec!(x, fp, wf, k, st, j, q, pv, niv);
                dif4_vec!(y, fq, wg, k, st, j, q, qv, niq);
                j+=8;
            }
            while j<q {
                dif4_scalar!(x, fp, wf, k, st, j, q);
                dif4_scalar!(y, fq, wg, k, st, j, q);
                j+=1;
            }
            st+=len;
        }
        k-=2;
    }
    if k==1 {
        let w=&wf[0]; let v=&wg[0]; let mut st=0;
        while st<n {
            let u=x[st]; let t=x[st+1];
            x[st]=fp.add(u,t); x[st+1]=fp.mul_scalar(fp.sub(u,t),w[0]);
            let u=y[st]; let t=y[st+1];
            y[st]=fq.add(u,t); y[st+1]=fq.mul_scalar(fq.sub(u,t),v[0]);
            st+=2;
        }
    }
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ntt_dit4_pair(x: &mut [u64], y: &mut [u64],
                        fp: &Fp, fq: &Fp, wi: &[Vec<u64>], wi2: &[Vec<u64>]) {
    let n=x.len(); let logn=wi.len();
    let pv=_mm512_set1_epi64(fp.p as i64); let niv=_mm512_set1_epi64(fp.neg_inv as i64);
    let qv=_mm512_set1_epi64(fq.p as i64); let niq=_mm512_set1_epi64(fq.neg_inv as i64);
    let mut k=1;
    while k+1<=logn {
        let q=1usize<<(k-1); let len=q<<2; let mut st=0;
        while st<n {
            let mut j=0;
            while j+8<=q {
                dit4_vec!(x, fp, wi, k, st, j, q, pv, niv);
                dit4_vec!(y, fq, wi2, k, st, j, q, qv, niq);
                j+=8;
            }
            while j<q {
                dit4_scalar!(x, fp, wi, k, st, j, q);
                dit4_scalar!(y, fq, wi2, k, st, j, q);
                j+=1;
            }
            st+=len;
        }
        k+=2;
    }
    if k<=logn {
        let len=1usize<<k; let half=len>>1; let w=&wi[k-1]; let v=&wi2[k-1];
        let mut st=0;
        while st<n {
            for j in 0..half {
                let u=x[st+j]; let t=fp.mul_scalar(x[st+j+half],w[j]);
                x[st+j]=fp.add(u,t); x[st+j+half]=fp.sub(u,t);
                let u=y[st+j]; let t=fq.mul_scalar(y[st+j+half],v[j]);
                y[st+j]=fq.add(u,t); y[st+j+half]=fq.sub(u,t);
            }
            st+=len;
        }
    }
}

/// 双模融合卷积：4 个数组同时驻留，但两个模数的蝶形在同一循环里交错。
/// 输出与 conv_dual_sel 完全相同的 Vec<u128>。
fn conv_dual_fused(a: &[u64], b: &[u64], n: usize,
                   f1: &Fp, w1f: &[Vec<u64>], w1i: &[Vec<u64>],
                   f2: &Fp, w2f: &[Vec<u64>], w2i: &[Vec<u64>]) -> Vec<u128> {
    let la=a.len();
    let mut x1=vec![0u64;n]; let mut x2=vec![0u64;n];
    let mut y1=vec![0u64;n]; let mut y2=vec![0u64;n];
    for (i,&v) in a.iter().enumerate() { x1[i]=v%f1.p; x2[i]=v%f2.p; }
    for (i,&v) in b.iter().enumerate() { y1[i]=v%f1.p; y2[i]=v%f2.p; }
    unsafe {
        vec_mul_const(&mut x1[..la], f1.r2, f1); vec_mul_const(&mut x2[..la], f2.r2, f2);
        vec_mul_const(&mut y1[..la], f1.r2, f1); vec_mul_const(&mut y2[..la], f2.r2, f2);
        ntt_dif4_pair(&mut x1, &mut x2, f1, f2, w1f, w2f);
        ntt_dif4_pair(&mut y1, &mut y2, f1, f2, w1f, w2f);
        vec_pointwise(&mut x1, &y1, f1); vec_pointwise(&mut x2, &y2, f2);
        ntt_dit4_pair(&mut x1, &mut x2, f1, f2, w1i, w2i);
        vec_mul_const(&mut x1, pow_mod(n as u64, f1.p-2, f1.p), f1);
        vec_mul_const(&mut x2, pow_mod(n as u64, f2.p-2, f2.p), f2);
        crt_fast(&x1, &x2, f1, f2)
    }
}

fn fused_selftest() {
    println!("=== 双模 ILP 交错：与 conv_dual_sel 逐元素对拍 ===");
    for logn in [8u32,10,12,14] {
        let n=1usize<<logn; let f1=p1(); let f2=p2();
        let w1f=f1.wtabs(logn,false); let w1i=f1.wtabs(logn,true);
        let w2f=f2.wtabs(logn,false); let w2i=f2.wtabs(logn,true);
        let mut a=vec![0u64;n/2]; let mut b=vec![0u64;n/2];
        let mut z:u64=1357;
        for v in a.iter_mut().chain(b.iter_mut()){
            z=z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);*v=(z%997) as u64;}
        let refv=conv_dual_sel(&a,&b,n,&f1,&w1f,&w1i,&f2,&w2f,&w2i,true,"vauto");
        let fused=conv_dual_fused(&a,&b,n,&f1,&w1f,&w1i,&f2,&w2f,&w2i);
        println!("  N=2^{:<2} 逐元素一致: {}",logn,if refv==fused {"OK ✓"} else {"FAIL ✗"});
    }
}

/// 双模：可选 PAI_PAR=1 让 p1/p2 两个卷积在 2 线程上并行（完全独立，无共享写）
fn conv_dual_sel(a: &[u64], b: &[u64], n: usize,
                 f1: &Fp, w1f: &[Vec<u64>], w1i: &[Vec<u64>],
                 f2: &Fp, w2f: &[Vec<u64>], w2i: &[Vec<u64>],
                 use_ifma: bool, version: &str) -> Vec<u128> {
    let (r1, r2) = if env::var("PAI_PAR").is_ok() {
        std::thread::scope(|sc| {
            let h1 = sc.spawn(|| conv_sel(a, b, n, f1, w1f, w1i, use_ifma, version));
            let h2 = sc.spawn(|| conv_sel(a, b, n, f2, w2f, w2i, use_ifma, version));
            (h1.join().unwrap(), h2.join().unwrap())
        })
    } else {
        (conv_sel(a, b, n, f1, w1f, w1i, use_ifma, version),
         conv_sel(a, b, n, f2, w2f, w2i, use_ifma, version))
    };
    if use_ifma && env::var("PAI_CRT_SCALAR").is_err() {
        unsafe { crt_fast(&r1, &r2, f1, f2) }
    } else {
        crt(&r1, &r2, f1, f2)
    }
}

fn conv_v2(al: &[u64], bl: &[u64], n: usize, fp: &Fp,
           wf: &[Vec<u64>], wi: &[Vec<u64>], use_ifma: bool) -> Vec<u64> {
    let mut a = vec![0u64; n];
    let mut b = vec![0u64; n];
    for (i, &v) in al.iter().enumerate() { a[i] = v % fp.p; }
    for (i, &v) in bl.iter().enumerate() { b[i] = v % fp.p; }
    if use_ifma {
        unsafe {
            vec_mul_const(&mut a, fp.r2, fp);
            vec_mul_const(&mut b, fp.r2, fp);
            if env::var("PAI_PAR_INNER").is_ok() {
                // 两个正变换独立 → 分到两线程，pointwise 前 join
                let (ra, rb) = (&mut a, &mut b);
                std::thread::scope(|sc| {
                    let h1 = sc.spawn(|| ntt_dif_ifma(ra, fp, wf));
                    let h2 = sc.spawn(|| ntt_dif_ifma(rb, fp, wf));
                    h1.join().unwrap(); h2.join().unwrap();
                });
            } else {
                ntt_dif_ifma(&mut a, fp, wf);
                ntt_dif_ifma(&mut b, fp, wf);
            }
            vec_pointwise(&mut a, &b, fp);
            ntt_dit_ifma(&mut a, fp, wi);
            vec_mul_const(&mut a, 1, fp);
        }
    } else {
        for x in a.iter_mut() { *x = fp.to_mont(*x); }
        for x in b.iter_mut() { *x = fp.to_mont(*x); }
        ntt_dif_scalar(&mut a, fp, wf);
        ntt_dif_scalar(&mut b, fp, wf);
        for i in 0..n { a[i] = fp.mul_scalar(a[i], b[i]); }
        ntt_dit_scalar(&mut a, fp, wi);
        for x in a.iter_mut() { *x = fp.from_mont(*x); }
    }
    a
}

/// 成对卷积共享前向变换：返回 (a·b, a·c)。
/// 独立做两次 = 2 正 + 2 正 + 1 逆 + 1 逆 = 6 变换；
/// 共享 a 的正变换 = 3 正 + 2 逆 = 5 变换，理论省 1/6。
/// DIF 输出位反序，两个 pointwise 都在位反序域，逐元素与顺序无关 → 成立。
fn conv2_shared(ain: &[u64], bin: &[u64], cin: &[u64], n: usize, fp: &Fp,
                wf: &[Vec<u64>], wi: &[Vec<u64>]) -> (Vec<u64>, Vec<u64>) {
    let mut a = vec![0u64; n]; let mut b = vec![0u64; n]; let mut c = vec![0u64; n];
    for (i, &v) in ain.iter().enumerate() { a[i] = v % fp.p; }
    for (i, &v) in bin.iter().enumerate() { b[i] = v % fp.p; }
    for (i, &v) in cin.iter().enumerate() { c[i] = v % fp.p; }
    unsafe {
        vec_mul_const(&mut a, fp.r2, fp);
        vec_mul_const(&mut b, fp.r2, fp);
        vec_mul_const(&mut c, fp.r2, fp);
        ntt_dif_ifma(&mut a, fp, wf);
        ntt_dif_ifma(&mut b, fp, wf);
        ntt_dif_ifma(&mut c, fp, wf);
        // 原地覆盖：b = a·b、c = a·c，a（共享前向变换）保持不动。
        // 这样零 clone —— 第一版两次 a.clone() 全量拷贝把省下的 1 次变换吃掉了。
        vec_pointwise(&mut b, &a, fp);
        vec_pointwise(&mut c, &a, fp);
        ntt_dit_ifma(&mut b, fp, wi);
        ntt_dit_ifma(&mut c, fp, wi);
        vec_mul_const(&mut b, 1, fp);
        vec_mul_const(&mut c, 1, fp);
        (b, c)
    }
}


/// 诊断：radix-4 前向变换每一级耗时，定位标量小-q 级占比
fn stage4() {
    let fp = p1();
    println!("=== radix-4 前向 DIF 分级耗时 (N=2^22, ms, 3 次取最小) ===");
    println!("{:<4} {:>6} {:>12} {:>10} {:>9}", "k", "q", "耗时", "占合计", "路径");
    let logn = 22u32; let n = 1usize << logn;
    let wf = fp.wtabs(logn, false);
    let mut src = vec![0u64; n]; let mut x: u64 = 9;
    for v in src.iter_mut() { x=x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *v=(x>>11)%fp.p; }
    let mut times = Vec::new();
    let mut k = logn;
    while k >= 2 {
        let len=1usize<<k; let q=len>>2;
        let w1=&wf[(k-1) as usize]; let w2=&wf[(k-2) as usize];
        let mut best=0f64;
        for _ in 0..3 {
            let mut a=src.clone();
            let t=Instant::now();
            // 与 ntt_dif4_ifma 同一级，逐元素标量复刻（只为计时，路径标注用）
            let mut st=0;
            while st<n {
                for j in 0..q {
                    let A=a[st+j]; let B=a[st+j+q]; let C=a[st+j+2*q]; let D=a[st+j+3*q];
                    let u0=fp.add(A,C); let d0=fp.mul_scalar(fp.sub(A,C), w1[j]);
                    let u1=fp.add(B,D); let d1=fp.mul_scalar(fp.sub(B,D), w1[j+q]);
                    let b0=fp.add(u0,u1); let b1=fp.mul_scalar(fp.sub(u0,u1), w2[j]);
                    let b2=fp.add(d0,d1); let b3=fp.mul_scalar(fp.sub(d0,d1), w2[j]);
                    a[st+j]=b0; a[st+j+q]=b1; a[st+j+2*q]=b2; a[st+j+3*q]=b3;
                }
                st+=len;
            }
            let d=t.elapsed().as_secs_f64()*1e3; if best==0.0||d<best{best=d;}
        }
        times.push((k,q,best)); k-=2;
    }
    let sum:f64=times.iter().map(|x|x.2).sum();
    for (k,q,d) in &times {
        println!("{:<4} {:>6} {:>12.2} {:>9.1}% {:>9}", k,q,d,100.0*d/sum,
                 if *q<8 {"标量 q<8"} else {"向量 q>=8"});
    }
    let small:f64=times.iter().filter(|x|x.1<8).map(|x|x.2).sum();
    println!("  标量小-q 级合计 {:.2} ms / {:.2} ms = {:.1}%  ← 向量化收益上限",
             small,sum,100.0*small/sum);
    println!("  合计 {:.2} ms（含 clone 开销，仅作占比参考）",sum);
}

fn bench4() {
    println!("=== 单次前向 DIF NTT：radix-2 vs radix-4（同输入、逐元素一致校验）===");
    println!("{:<6} {:>12} {:>12} {:>10} {:>9}",
             "logN", "radix-2(ms)", "radix-4(ms)", "加速", "一致性");
    let fp = p1();
    for logn in [14u32, 16, 18, 20, 22] {
        let n = 1usize << logn;
        let wf = fp.wtabs(logn, false);
        let mut src = vec![0u64; n];
        let mut x: u64 = 5;
        for v in src.iter_mut() {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (x >> 11) % fp.p;
        }
        let mut r2 = src.clone(); let mut r4 = src.clone();
        unsafe { ntt_dif_ifma(&mut r2, &fp, &wf); ntt_dif4_ifma(&mut r4, &fp, &wf); }
        let ok = r2 == r4;
        let mut t2 = 0f64; let mut t4 = 0f64;
        for rnd in 0..4 {
            if rnd % 2 == 0 {
                let mut a = src.clone();
                let t=Instant::now(); unsafe{ntt_dif_ifma(&mut a,&fp,&wf);}
                let d=t.elapsed().as_secs_f64()*1e3; if t2==0.0||d<t2{t2=d;}
                let mut a = src.clone();
                let t=Instant::now(); unsafe{ntt_dif4_ifma(&mut a,&fp,&wf);}
                let d=t.elapsed().as_secs_f64()*1e3; if t4==0.0||d<t4{t4=d;}
            } else {
                let mut a = src.clone();
                let t=Instant::now(); unsafe{ntt_dif4_ifma(&mut a,&fp,&wf);}
                let d=t.elapsed().as_secs_f64()*1e3; if t4==0.0||d<t4{t4=d;}
                let mut a = src.clone();
                let t=Instant::now(); unsafe{ntt_dif_ifma(&mut a,&fp,&wf);}
                let d=t.elapsed().as_secs_f64()*1e3; if t2==0.0||d<t2{t2=d;}
            }
        }
        println!("{:<6} {:>12.2} {:>12.2} {:>9.3}x {:>9}",
                 logn, t2, t4, t2/t4, if ok {"OK ✓"} else {"FAIL ✗"});
    }
}


/// 8×8 u64 块转置（512B，驻留 L1）：连续 64B load/store + 标量重排。
/// 返回是否转置正确。
#[inline(always)]
fn trans8(dst: &mut [u64], src: &[u64], cols: usize, r0: usize, c0: usize) {
    // 8 个 __m512i 装入 8 行（每行 8 个连续 u64）
    let mut v: [__m512i;8] = unsafe { core::mem::zeroed() };
    unsafe {
        for r in 0..8 {
            v[r] = _mm512_loadu_si512(src.as_ptr().add((r0+r)*cols+c0) as *const __m512i);
        }
        let mut t=[0u64;64];
        for r in 0..8 { _mm512_storeu_si512(t.as_mut_ptr().add(r*8) as *mut __m512i, v[r]); }
        for r in 0..8 {
            for c in 0..8 {
                dst[(c0+c)*cols + (r0+r)] = t[r*8+c];
            }
        }
    }
}

fn transpose_bench() {
    println!("=== 8×8 分块转置吞吐（N×N u64，3 次取最小）===");
    println!("{:<8} {:>10} {:>14} {:>14} {:>10} {:>9}",
             "N", "数据量MB", "分块(ms)", "朴素(ms)", "加速", "正确性");
    for logn in [10u32, 11, 12, 13] {
        let n=1usize<<logn; let sz=n*n;
        let mut a=vec![0u64;sz]; let mut x:u64=31;
        for v in a.iter_mut(){x=x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);*v=x;}
        let mut b=vec![0u64;sz];
        let mut tb=0f64; let mut tn=0f64;
        for rnd in 0..3 {
            if rnd%2==0 {
                let t=Instant::now();
                for r in (0..n).step_by(8) { for c in (0..n).step_by(8) { trans8(&mut b,&a,n,r,c); } }
                let d=t.elapsed().as_secs_f64()*1e3; if tb==0.0||d<tb{tb=d;}
                let t=Instant::now();
                for r in 0..n { for c in 0..n { b[c*n+r]=a[r*n+c]; } }
                let d=t.elapsed().as_secs_f64()*1e3; if tn==0.0||d<tn{tn=d;}
            } else {
                let t=Instant::now();
                for r in 0..n { for c in 0..n { b[c*n+r]=a[r*n+c]; } }
                let d=t.elapsed().as_secs_f64()*1e3; if tn==0.0||d<tn{tn=d;}
                let t=Instant::now();
                for r in (0..n).step_by(8) { for c in (0..n).step_by(8) { trans8(&mut b,&a,n,r,c); } }
                let d=t.elapsed().as_secs_f64()*1e3; if tb==0.0||d<tb{tb=d;}
            }
        }
        let ok=(0..n).step_by(97).all(|r|(0..n).step_by(97).all(|c|b[c*n+r]==a[r*n+c]));
        println!("{:<8} {:>10.1} {:>14.2} {:>14.2} {:>9.3}x {:>9}",
                 n, (sz*8) as f64/1e6, tb, tn, tn/tb, if ok {"OK ✓"} else {"FAIL ✗"});
    }
}

fn pairbench() {
    println!("=== 成对卷积：独立 2×conv_v2 vs 共享前向变换 ===");
    println!("{:<6} {:>12} {:>12} {:>10} {:>9}", "logN", "独立(ms)", "共享(ms)", "加速", "正确性");
    let fp = p1();
    for logn in [14u32, 16, 18, 20] {
        let n = 1usize << logn;
        let wf = fp.wtabs(logn, false); let wi = fp.wtabs(logn, true);
        let mut a = vec![0u64; n/2]; let mut b = vec![0u64; n/2]; let mut c = vec![0u64; n/2];
        let mut x: u64 = 42;
        for v in a.iter_mut().chain(b.iter_mut()).chain(c.iter_mut()) {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (x % 1000) as u64;
        }
        let (s1, s2) = conv2_shared(&a, &b, &c, n, &fp, &wf, &wi);
        let i1 = conv_v2(&a, &b, n, &fp, &wf, &wi, true);
        let i2 = conv_v2(&a, &c, n, &fp, &wf, &wi, true);
        let ok = s1 == i1 && s2 == i2;
        let mut ti = 0f64; let mut ts = 0f64;
        for rnd in 0..3 {
            if rnd % 2 == 0 {
                let t = Instant::now();
                std::hint::black_box(conv_v2(&a, &b, n, &fp, &wf, &wi, true));
                std::hint::black_box(conv_v2(&a, &c, n, &fp, &wf, &wi, true));
                let d = t.elapsed().as_secs_f64()*1e3; if ti==0.0||d<ti {ti=d;}
                let t = Instant::now();
                std::hint::black_box(conv2_shared(&a, &b, &c, n, &fp, &wf, &wi));
                let d = t.elapsed().as_secs_f64()*1e3; if ts==0.0||d<ts {ts=d;}
            } else {
                let t = Instant::now();
                std::hint::black_box(conv2_shared(&a, &b, &c, n, &fp, &wf, &wi));
                let d = t.elapsed().as_secs_f64()*1e3; if ts==0.0||d<ts {ts=d;}
                let t = Instant::now();
                std::hint::black_box(conv_v2(&a, &b, n, &fp, &wf, &wi, true));
                std::hint::black_box(conv_v2(&a, &c, n, &fp, &wf, &wi, true));
                let d = t.elapsed().as_secs_f64()*1e3; if ti==0.0||d<ti {ti=d;}
            }
        }
        println!("{:<6} {:>12.2} {:>12.2} {:>9.3}x {:>9}",
                 logn, ti, ts, ti/ts, if ok {"OK ✓"} else {"FAIL ✗"});
    }
}

/// v1 分阶段计时：定位标量收尾与 bitrev 的真实占比
fn conv_one_phases(al: &[u64], bl: &[u64], n: usize, fp: &Fp,
                   wf: &[Vec<u64>], wi: &[Vec<u64>]) -> (Vec<u64>, [f64; 6]) {
    let mut t = [0f64; 6];
    let mut q = Instant::now();
    let mut a = vec![0u64; n]; let mut b = vec![0u64; n];
    for (i, &v) in al.iter().enumerate() { a[i] = fp.to_mont(v); }
    for (i, &v) in bl.iter().enumerate() { b[i] = fp.to_mont(v); }
    t[0] = q.elapsed().as_secs_f64() * 1e3;
    q = Instant::now();
    // 把 bitrev 从 ntt 里单独拆出来计时
    bitrev(&mut a); bitrev(&mut b);
    t[1] = q.elapsed().as_secs_f64() * 1e3;
    q = Instant::now();
    unsafe {
        // 复制 ntt_ifma 的蝶形但跳过 bitrev
        let pv = _mm512_set1_epi64(fp.p as i64); let niv = _mm512_set1_epi64(fp.neg_inv as i64);
        for arr in [&mut a, &mut b] {
            for (ki, w) in wf.iter().enumerate() {
                let k = ki + 1; let len = 1usize << k; let half = len >> 1;
                let mut st = 0;
                while st < n {
                    let mut j = 0;
                    while j + 8 <= half {
                        let va = _mm512_loadu_si512(arr.as_ptr().add(st + j) as *const __m512i);
                        let vb = _mm512_loadu_si512(arr.as_ptr().add(st + j + half) as *const __m512i);
                        let wv = _mm512_loadu_si512(w.as_ptr().add(j) as *const __m512i);
                        let v = mul8(vb, wv, niv, pv);
                        let hi = add8(va, v, pv); let lo = sub8(va, v, pv);
                        _mm512_storeu_si512(arr.as_mut_ptr().add(st + j) as *mut __m512i, hi);
                        _mm512_storeu_si512(arr.as_mut_ptr().add(st + j + half) as *mut __m512i, lo);
                        j += 8;
                    }
                    st += len;
                }
            }
        }
    }
    t[2] = q.elapsed().as_secs_f64() * 1e3;
    q = Instant::now();
    for i in 0..n { a[i] = fp.mul_scalar(a[i], b[i]); }
    t[3] = q.elapsed().as_secs_f64() * 1e3;
    q = Instant::now();
    bitrev(&mut a);
    unsafe { ntt_ifma(&mut a, fp, wi, true); }
    t[4] = q.elapsed().as_secs_f64() * 1e3;
    q = Instant::now();
    for x in a.iter_mut() { *x = fp.from_mont(*x); }
    t[5] = q.elapsed().as_secs_f64() * 1e3;
    (a, t)
}

fn ntt(a: &mut [u64], fp: &Fp, w: &[Vec<u64>], inverse: bool, use_ifma: bool) {
    if use_ifma {
        unsafe { ntt_ifma(a, fp, w, inverse) }
    } else {
        ntt_scalar(a, fp, w, inverse)
    }
}

// --------------------------------------------------------------------------
// 单模卷积 → 自然域系数
// --------------------------------------------------------------------------
fn conv_one(
    al: &[u64], bl: &[u64], n: usize, fp: &Fp,
    wf: &[Vec<u64>], wi: &[Vec<u64>], use_ifma: bool,
) -> Vec<u64> {
    let mut a = vec![0u64; n];
    let mut b = vec![0u64; n];
    for (i, &v) in al.iter().enumerate() { a[i] = fp.to_mont(v); }
    for (i, &v) in bl.iter().enumerate() { b[i] = fp.to_mont(v); }
    ntt(&mut a, fp, wf, false, use_ifma);
    ntt(&mut b, fp, wf, false, use_ifma);
    for i in 0..n { a[i] = fp.mul_scalar(a[i], b[i]); }
    ntt(&mut a, fp, wi, true, use_ifma);
    a.iter_mut().for_each(|x| *x = fp.from_mont(*x));
    a
}

fn p1() -> Fp { Fp::new(4503597144342529, 4503597144342527, 3394299230888, 3513003846854629) }
fn p2() -> Fp { Fp::new(4503592312504321, 4503592312504319, 86893295292824, 767912098893771) }

/// 双模 CRT 合并：x ≡ r1 (mod p1), x ≡ r2 (mod p2)，返回 < p1*p2 的 u128 系数。
fn crt(r1: &[u64], r2: &[u64], f1: &Fp, f2: &Fp) -> Vec<u128> {
    let inv_p1 = pow_mod(f1.p % f2.p, f2.p - 2, f2.p);   // p1^{-1} mod p2
    let mut out = Vec::with_capacity(r1.len());
    for i in 0..r1.len() {
        // r1 ∈ [0,p1)，而 p1 比 p2 大约 1.8e9 → r1 可能 ≥ p2。
        // 不先归约就做 r2+p2-r1 会 u64 下溢（此前 16 组测试未触发，属低概率隐患）。
        let r1r = if r1[i] >= f2.p { r1[i] - f2.p } else { r1[i] };
        let d = if r2[i] >= r1r { r2[i] - r1r } else { r2[i] + f2.p - r1r };
        let t = ((d as u128) * (inv_p1 as u128) % (f2.p as u128)) as u64;
        out.push((r1[i] as u128) + (f1.p as u128) * (t as u128));
    }
    out
}

/// 系数 → base 2^b 的 limbs（进位传播）。
/// CRT 向量化：用 IFMA Montgomery 乘消掉 u128 % u64 除法。
///   t = (r2-r1)·p1^{-1} mod p2，全部在 zmm 里用 3 次 mul8_fast 完成
///   p1·t 的 104 位积由 madd52lo/hi 直接给出，无需标量宽乘
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn crt_fast(r1: &[u64], r2: &[u64], f1: &Fp, f2: &Fp) -> Vec<u128> {
    let n = r1.len();
    let z = _mm512_setzero_si512();
    let pv1 = _mm512_set1_epi64(f1.p as i64);
    let pv2 = _mm512_set1_epi64(f2.p as i64);
    let niv2 = _mm512_set1_epi64(f2.neg_inv as i64);
    let r2v = _mm512_set1_epi64(f2.r2 as i64);
    let one = _mm512_set1_epi64(1);
    let mask = _mm512_set1_epi64(MASK52 as i64);
    let inv_p1_nat = pow_mod(f1.p % f2.p, f2.p - 2, f2.p);
    let inv_p1_m = f2.to_mont(inv_p1_nat);
    let iv = _mm512_set1_epi64(inv_p1_m as i64);
    let mut out: Vec<u128> = Vec::with_capacity(n);
    let mut lob = [0u64; 8]; let mut hib = [0u64; 8];
    let mut i = 0;
    while i + 8 <= n {
        let a = _mm512_loadu_si512(r1.as_ptr().add(i) as *const __m512i);
        let b = _mm512_loadu_si512(r2.as_ptr().add(i) as *const __m512i);
        let k = _mm512_cmpge_epu64_mask(a, pv2);
        let ar = _mm512_mask_sub_epi64(a, k, a, pv2);   // r1 mod p2
        let d = sub8(b, ar, pv2);                        // (r2-r1) mod p2
        let dm = mul8_fast(d, r2v, niv2, pv2);           // mont(d)
        let tmp = mul8_fast(dm, iv, niv2, pv2);          // mont(d·inv_p1)
        let t = mul8_fast(tmp, one, niv2, pv2);          // 自然域 t
        let plo = _mm512_madd52lo_epu64(z, pv1, t);      // (p1·t) mod 2^52
        let phi = _mm512_madd52hi_epu64(z, pv1, t);      // (p1·t) >> 52
        let slo = _mm512_add_epi64(plo, a);              // + r1
        let carry = _mm512_srli_epi64(slo, 52);
        let lo = _mm512_and_si512(slo, mask);
        let hi = _mm512_add_epi64(phi, carry);
        _mm512_storeu_si512(lob.as_mut_ptr() as *mut __m512i, lo);
        _mm512_storeu_si512(hib.as_mut_ptr() as *mut __m512i, hi);
        for j in 0..8 { out.push((lob[j] as u128) + ((hib[j] as u128) << 52)); }
        i += 8;
    }
    while i < n {
        let r1r = if r1[i] >= f2.p { r1[i] - f2.p } else { r1[i] };
        let d = if r2[i] >= r1r { r2[i] - r1r } else { r2[i] + f2.p - r1r };
        let t = ((d as u128) * (inv_p1_nat as u128) % (f2.p as u128)) as u64;
        out.push((r1[i] as u128) + (f1.p as u128) * (t as u128));
        i += 1;
    }
    out
}

fn carry_prop(coeffs: &[u128], b: u32) -> Vec<u64> {
    let mask = (1u128 << b) - 1;
    let mut out = Vec::with_capacity(coeffs.len() + 8);
    let mut c: u128 = 0;
    for &v in coeffs {
        let s = v + c;
        out.push((s & mask) as u64);
        c = s >> b;
    }
    while c > 0 {
        out.push((c & mask) as u64);
        c >>= b;
    }
    out
}

// --------------------------------------------------------------------------
// 正确性自检
// --------------------------------------------------------------------------
fn naive_conv(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
    let n = a.len() + b.len() - 1;
    let mut c = vec![0u64; n];
    for i in 0..a.len() {
        for j in 0..b.len() {
            c[i + j] = ((c[i + j] as u128 + (a[i] as u128) * (b[j] as u128))
                        % (p as u128)) as u64;
        }
    }
    c
}

fn selftest() {
    println!("=== Rust IFMA NTT 正确性自检 ===");
    let fp = p1();
    // ① REDC 语义：IFMA 8 路 vs 标量，随机值逐 lane 比对
    unsafe {
        let mut av = [0u64; 8]; let mut bv = [0u64; 8];
        let mut x: u64 = 0x123456789abcdef;
        for i in 0..8 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            av[i] = (x >> 11) % fp.p;
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            bv[i] = (x >> 11) % fp.p;
        }
        let va = _mm512_loadu_si512(av.as_ptr() as *const __m512i);
        let vb = _mm512_loadu_si512(bv.as_ptr() as *const __m512i);
        let pv = _mm512_set1_epi64(fp.p as i64);
        let niv = _mm512_set1_epi64(fp.neg_inv as i64);
        let vr = mul8(va, vb, niv, pv);
        let mut r = [0u64; 8];
        _mm512_storeu_si512(r.as_mut_ptr() as *mut __m512i, vr);
        let mut ok = true;
        for i in 0..8 {
            let want = fp.mul_scalar(av[i], bv[i]);
            if r[i] != want { ok = false; println!("  lane {} IFMA={} scalar={}", i, r[i], want); }
        }
        println!("  ① Montgomery REDC (IFMA 8路 vs 标量): {}", if ok { "OK ✓" } else { "FAIL ✗" });
    }

    // ② NTT 往返（标量 / IFMA）
    for logn in [8u32, 12, 16] {
        let n = 1usize << logn;
        let wf = fp.wtabs(logn, false);
        let wi = fp.wtabs(logn, true);
        let mut src = vec![0u64; n];
        let mut x: u64 = 0xdeadbeefcafebabe;
        for v in src.iter_mut() {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (x >> 11) % fp.p;
        }
        let orig = src.clone();
        let mut s1 = src.clone(); ntt(&mut s1, &fp, &wf, false, false); ntt(&mut s1, &fp, &wi, true, false);
        let mut s2 = src.clone(); ntt(&mut s2, &fp, &wf, false, true);  ntt(&mut s2, &fp, &wi, true, true);
        println!("  ② N=2^{:<2} 往返 标量={} IFMA={} 两版互等={}", logn,
                 if s1 == orig { "OK" } else { "FAIL" },
                 if s2 == orig { "OK" } else { "FAIL" },
                 if s1 == s2 { "OK" } else { "FAIL" });
    }

    // ③ 卷积 vs 朴素（单模，系数 < p）
    for logn in [8u32, 10] {
        let n = 1usize << logn;
        let wf = fp.wtabs(logn, false); let wi = fp.wtabs(logn, true);
        let mut a = vec![0u64; n / 2]; let mut b = vec![0u64; n / 2];
        let mut x: u64 = 77;
        for v in a.iter_mut().chain(b.iter_mut()) {
            x = x.wrapping_mul(1103515245).wrapping_add(12345);
            *v = (x % 1000) as u64;          // 小系数保证卷积 < p
        }
        let want = naive_conv(&a, &b, fp.p);
        for ifma in [false, true] {
            let got = conv_one(&a, &b, n, &fp, &wf, &wi, ifma);
            let ok = got[..want.len()] == want[..];
            println!("  ③ N=2^{:<2} 卷积 vs 朴素 [{}]: {}", logn,
                     if ifma { "IFMA" } else { "标量" }, if ok { "OK ✓" } else { "FAIL ✗" });
        }
    }

    // ④ 双模 CRT 容量：base 2^38 的系数能被完整恢复
    let f1 = p1(); let f2 = p2();
    let logn = 12u32; let n = 1usize << logn;
    let bb = 38u32;
    let mut a = vec![0u64; n / 2]; let mut b = vec![0u64; n / 2];
    let mut x: u64 = 991;
    let mask = (1u128 << bb) - 1;
    for v in a.iter_mut().chain(b.iter_mut()) {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = ((x as u128) & mask) as u64;
    }
    let w1f = f1.wtabs(logn, false); let w1i = f1.wtabs(logn, true);
    let w2f = f2.wtabs(logn, false); let w2i = f2.wtabs(logn, true);
    let r1 = conv_one(&a, &b, n, &f1, &w1f, &w1i, true);
    let r2 = conv_one(&a, &b, n, &f2, &w2f, &w2i, true);
    let coeffs = crt(&r1, &r2, &f1, &f2);
    let got = carry_prop(&coeffs, bb);
    let want = naive_conv_u128(&a, &b);
    let mut w = carry_prop(&want, bb);
    while w.len() < got.len() { w.push(0); }
    // ⑤ V2：累加式 REDC 逐 lane 对照 + DIF/DIT 配对卷积 vs 朴素
    let fv = p1();
    unsafe {
        let mut av = [0u64; 8]; let mut bv = [0u64; 8];
        let mut z: u64 = 0xabcdef0123456789;
        for i in 0..8 {
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); av[i] = (z >> 11) % fv.p;
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); bv[i] = (z >> 11) % fv.p;
        }
        let va = _mm512_loadu_si512(av.as_ptr() as *const __m512i);
        let vb = _mm512_loadu_si512(bv.as_ptr() as *const __m512i);
        let pv = _mm512_set1_epi64(fv.p as i64); let niv = _mm512_set1_epi64(fv.neg_inv as i64);
        let rf = mul8_fast(va, vb, niv, pv);
        let mut r = [0u64; 8]; _mm512_storeu_si512(r.as_mut_ptr() as *mut __m512i, rf);
        let ok = (0..8).all(|i| r[i] == fv.mul_scalar(av[i], bv[i]));
        println!("  ⑤ mul8_fast 累加式 REDC vs 标量: {}", if ok { "OK ✓" } else { "FAIL ✗" });
    }
    for logn in [8u32, 10, 12] {
        let n = 1usize << logn;
        let wf = fv.wtabs(logn, false); let wi = fv.wtabs(logn, true);
        let mut aa = vec![0u64; n / 2]; let mut bb2 = vec![0u64; n / 2];
        let mut z: u64 = 31337;
        for v in aa.iter_mut().chain(bb2.iter_mut()) {
            z = z.wrapping_mul(1103515245).wrapping_add(12345); *v = (z % 997) as u64;
        }
        let want = naive_conv(&aa, &bb2, fv.p);
        for ifma in [false, true] {
            let got = conv_v2(&aa, &bb2, n, &fv, &wf, &wi, ifma);
            let ok = got[..want.len()] == want[..];
            println!("  ⑤ V2 DIF/DIT 卷积 N=2^{:<2} [{}]: {}", logn,
                     if ifma { "IFMA" } else { "标量" }, if ok { "OK ✓" } else { "FAIL ✗" });
        }
    }
    // ⑬ 双模 ILP 交错对拍
    for logn in [8u32,10,12] {
        let n=1usize<<logn; let f1=p1(); let f2=p2();
        let w1f=f1.wtabs(logn,false); let w1i=f1.wtabs(logn,true);
        let w2f=f2.wtabs(logn,false); let w2i=f2.wtabs(logn,true);
        let mut aa=vec![0u64;n/2]; let mut bb=vec![0u64;n/2];
        let mut z:u64=2468;
        for v in aa.iter_mut().chain(bb.iter_mut()){
            z=z.wrapping_mul(1103515245).wrapping_add(12345);*v=(z%997) as u64;}
        let r=conv_dual_sel(&aa,&bb,n,&f1,&w1f,&w1i,&f2,&w2f,&w2i,true,"vauto");
        let c=conv_dual_fused(&aa,&bb,n,&f1,&w1f,&w1i,&f2,&w2f,&w2i);
        println!("  ⑬ 双模交错 N=2^{:<2} vs 双模串行: {}",logn,if r==c{"OK ✓"}else{"FAIL ✗"});
    }
    // ⑫ NT-store 与对齐缓冲逐元素一致
    {
        let fv=p1(); let logn=12u32; let n=1usize<<logn;
        let wf=fv.wtabs(logn,false); let wi=fv.wtabs(logn,true);
        let mut aa=vec![0u64;n/2]; let mut bb=vec![0u64;n/2];
        let mut z:u64=616;
        for v in aa.iter_mut().chain(bb.iter_mut()){z=z.wrapping_mul(1103515245).wrapping_add(12345);*v=(z%997) as u64;}
        let b=conv_v5(&aa,&bb,n,&fv,&wf,&wi,true,true);
        let a=conv_aligned(&aa,&bb,n,&fv,&wf,&wi);
        let c=conv_nt(&aa,&bb,n,&fv,&wf,&wi);
        println!("  ⑫ NT-store / 对齐 vs V5r: {}",if b==a&&a==c{"OK ✓"}else{"FAIL ✗"});
    }
    // ⑪ radix-8 卷积 vs conv_v2（含奇数 logN 兜底）
    for logn in [9u32, 10, 12] {
        let n=1usize<<logn; let fv=p1();
        let wf=fv.wtabs(logn,false); let wi=fv.wtabs(logn,true);
        let mut aa=vec![0u64;n/2]; let mut bb8=vec![0u64;n/2];
        let mut z:u64=808;
        for v in aa.iter_mut().chain(bb8.iter_mut()){z=z.wrapping_mul(1103515245).wrapping_add(12345);*v=(z%997) as u64;}
        let r2=conv_v2(&aa,&bb8,n,&fv,&wf,&wi,true);
        let r8=conv_v8(&aa,&bb8,n,&fv,&wf,&wi);
        println!("  ⑪ radix-8 N=2^{:<2} vs V2: {}",logn,if r2==r8{"OK ✓"}else{"FAIL ✗"});
    }
    // ⑩ 向量化 w 表 vs 标量 w 表：逐元素一致
    {
        let fw = p1();
        let mut ok = true;
        for logn in [8u32, 12, 16] {
            for inv in [false, true] {
                let a = fw.wtabs(logn, inv);
                let b = unsafe { wtabs_fast(&fw, logn, inv) };
                if a != b { ok = false; println!("    w 表不一致 logN={} inv={}", logn, inv); }
            }
        }
        println!("  ⑩ 向量化 w 表 vs 标量: {}", if ok { "OK ✓" } else { "FAIL ✗" });
    }
    // ⑨ V5 / V5r：与 V2 逐元素一致
    for logn in [8u32, 10, 12] {
        let n=1usize<<logn; let fv=p1();
        let wf=fv.wtabs(logn,false); let wi=fv.wtabs(logn,true);
        let mut aa=vec![0u64;n/2]; let mut bb5=vec![0u64;n/2];
        let mut z:u64=1717;
        for v in aa.iter_mut().chain(bb5.iter_mut()) {
            z=z.wrapping_mul(1103515245).wrapping_add(12345); *v=(z%997) as u64;
        }
        let r2=conv_v2(&aa,&bb5,n,&fv,&wf,&wi,true);
        for (name,r4) in [("v5",conv_v5(&aa,&bb5,n,&fv,&wf,&wi,true,false)),
                          ("v5r",conv_v5(&aa,&bb5,n,&fv,&wf,&wi,true,true))] {
            println!("  ⑨ {} N=2^{:<2} vs V2: {}",name,logn,if r2==r4{"OK ✓"}else{"FAIL ✗"});
        }
    }
    // ⑧ V4 / V4n：与 V2 逐元素一致 + 与朴素卷积一致
    for logn in [8u32, 10, 12] {
        let n = 1usize << logn;
        let fv4 = p1();
        let wf = fv4.wtabs(logn, false); let wi = fv4.wtabs(logn, true);
        let mut aa = vec![0u64; n/2]; let mut bb4 = vec![0u64; n/2];
        let mut z: u64 = 909;
        for v in aa.iter_mut().chain(bb4.iter_mut()) {
            z = z.wrapping_mul(1103515245).wrapping_add(12345); *v = (z % 997) as u64;
        }
        let want = naive_conv(&aa, &bb4, fv4.p);
        for ifma in [false, true] {
            let r2v = conv_v2(&aa, &bb4, n, &fv4, &wf, &wi, ifma);
            let r4v = conv_v4(&aa, &bb4, n, &fv4, &wf, &wi, ifma);
            println!("  ⑧ V4  N=2^{:<2} [{}]: vs V2 {} | vs 朴素 {}", logn,
                     if ifma { "IFMA" } else { "标量" },
                     if r2v == r4v { "OK ✓" } else { "FAIL ✗" },
                     if r4v[..want.len()] == want[..] { "OK ✓" } else { "FAIL ✗" });
        }
        let r2v = conv_v2(&aa, &bb4, n, &fv4, &wf, &wi, true);
        let r4n = conv_v4n(&aa, &bb4, n, &fv4, &wf, &wi, true);
        println!("  ⑧ V4n N=2^{:<2} [IFMA]: vs V2 {}", logn,
                 if r2v == r4n { "OK ✓" } else { "FAIL ✗" });
    }

    // ⑦ V3：合并 DIF / 单次收尾 / 填充即 to_mont
    for logn in [8u32, 10, 12] {
        let n = 1usize << logn;
        let wf = fv.wtabs(logn, false); let wi = fv.wtabs(logn, true);
        let mut aa = vec![0u64; n / 2]; let mut bb2 = vec![0u64; n / 2];
        let mut z: u64 = 777;
        for v in aa.iter_mut().chain(bb2.iter_mut()) {
            z = z.wrapping_mul(1103515245).wrapping_add(12345); *v = (z % 997) as u64;
        }
        let want = naive_conv(&aa, &bb2, fv.p);
        for ifma in [false, true] {
            let got = conv_v3(&aa, &bb2, n, &fv, &wf, &wi, ifma);
            let ok = got[..want.len()] == want[..];
            println!("  ⑦ V3 卷积 N=2^{:<2} [{}]: {}", logn,
                     if ifma { "IFMA" } else { "标量" }, if ok { "OK ✓" } else { "FAIL ✗" });
        }
    }
    // ⑥ crt_fast vs 标量 crt，逐元素比对（含 r1 ≥ p2 的边界构造）
    let cf1 = p1(); let cf2 = p2();
    let mut s1v: Vec<u64> = (0..512).map(|i| ((i as u64).wrapping_mul(1000003)) % cf1.p).collect();
    let mut s2v: Vec<u64> = (0..512).map(|i| ((i as u64).wrapping_mul(7919)) % cf2.p).collect();
    s1v[7] = cf2.p + 12345;        // 强制 r1 > p2，验证归约分支
    s1v[8] = cf2.p + 1;
    s2v[7] = 3; s2v[8] = 0;
    let cref = crt(&s1v, &s2v, &cf1, &cf2);
    let cfast = unsafe { crt_fast(&s1v, &s2v, &cf1, &cf2) };
    println!("  ⑥ crt_fast vs 标量 CRT (含 r1≥p2 边界): {}",
             if cref == cfast { "OK ✓" } else { "FAIL ✗" });
    println!("  ④ 双模 CRT (base 2^{}) 恢复 limbs: {}", bb,
             if got[..w.len()] == w[..] { "OK ✓" } else { "FAIL ✗" });
    let prod = f1.p as u128 * f2.p as u128;
    println!("     p1*p2 = {} bit，单模 52 bit", 128 - prod.leading_zeros());
}

fn naive_conv_u128(a: &[u64], b: &[u64]) -> Vec<u128> {
    let mut c = vec![0u128; a.len() + b.len() - 1];
    for i in 0..a.len() {
        for j in 0..b.len() { c[i + j] += (a[i] as u128) * (b[j] as u128); }
    }
    c
}

// --------------------------------------------------------------------------
// 基准
// --------------------------------------------------------------------------
fn bench() {
    let fp = p1();
    println!("=== 单次前向 NTT 耗时 (ms，取 3 次最小) ===");
    println!("{:<7} {:>12} {:>12} {:>10}", "logN", "scalar", "IFMA", "加速");
    for logn in [14u32, 16, 18, 20, 22] {
        let n = 1usize << logn;
        let w = fp.wtabs(logn, false);
        let mut base = vec![0u64; n];
        let mut x: u64 = 5;
        for v in base.iter_mut() {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (x >> 11) % fp.p;
        }
        let mut ts = 0f64;
        let mut ti = 0f64;
        for _ in 0..3 {
            let mut a = base.clone();
            let t = Instant::now(); ntt(&mut a, &fp, &w, false, false); let d = t.elapsed().as_secs_f64() * 1e3;
            if ts == 0.0 || d < ts { ts = d; }
        }
        for _ in 0..3 {
            let mut a = base.clone();
            let t = Instant::now(); ntt(&mut a, &fp, &w, false, true); let d = t.elapsed().as_secs_f64() * 1e3;
            if ti == 0.0 || d < ti { ti = d; }
        }
        println!("{:<7} {:>12.2} {:>12.2} {:>9.2}x", logn, ts, ti, ts / ti);
    }
}

// --------------------------------------------------------------------------
// 端到端大整数乘法（输出 hex 供 GMP 逐位比对）
// --------------------------------------------------------------------------
fn bigint(logn: u32, bb: u32, use_ifma: bool, dual: bool, version: &str) {
    let n = 1usize << logn;
    let la = n / 2;
    let mut x: u64 = 0x9e3779b97f4a7c15;
    let mask = (1u128 << bb) - 1;
    let mut a = vec![0u64; la]; let mut b = vec![0u64; la];
    for v in a.iter_mut().chain(b.iter_mut()) {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = ((x as u128) & mask) as u64;
    }
    // 输入 hex（GMP 侧用同样文件）
    fs::write("/tmp/rust_ntt_a.hex", limbs_to_hex(&a, bb)).unwrap();
    fs::write("/tmp/rust_ntt_b.hex", limbs_to_hex(&b, bb)).unwrap();

    // 建表是一次性成本，必须与净卷积分开计时。
    // HEXL 接入 π 失败的根因正是「每尺寸建表 300~600 ms 摊不平」；
    // 若把它混进单次乘法耗时，会同时高估内核成本、掩盖真实摊销模型。
    let tb = Instant::now();
    let (prepared, np, bits): (Prepared, usize, u32) = if dual {
        let f1 = p1(); let f2 = p2();
        let w1f = wtabs_sel(&f1, logn, false); let w1i = wtabs_sel(&f1, logn, true);
        let w2f = wtabs_sel(&f2, logn, false); let w2i = wtabs_sel(&f2, logn, true);
        (Prepared::Dual(f1, w1f, w1i, f2, w2f, w2i), 2, 104)
    } else {
        let f = p1();
        (Prepared::Single(f, wtabs_sel(&f, logn, false), wtabs_sel(&f, logn, true)), 1, 52)
    };
    let build_ms = tb.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let coeffs: Vec<u128> = match &prepared {
        Prepared::Single(f, wf, wi) =>
            conv_sel(&a, &b, n, f, wf, wi, use_ifma, version).iter().map(|&v| v as u128).collect(),
        Prepared::Dual(f1, w1f, w1i, f2, w2f, w2i) =>
            if version == "fused" {
                conv_dual_fused(&a, &b, n, f1, w1f, w1i, f2, w2f, w2i)
            } else {
                conv_dual_sel(&a, &b, n, f1, w1f, w1i, f2, w2f, w2i, use_ifma, version)
            },
    };
    let limbs = carry_prop(&coeffs, bb);
    let dt = t.elapsed().as_secs_f64() * 1e3;
    let hex = limbs_to_hex(&limbs, bb);
    fs::write("/tmp/rust_ntt_result.hex", &hex).unwrap();
    let bitlen = la as u64 * bb as u64 * 2;
    println!("logN={} base=2^{} {} {} [{}] | 操作数≈{} bit | 建表 {:.2} ms | 净卷积 {:.2} ms | 合计 {:.2} ms | CRT {}模/{}bit",
             logn, bb, if use_ifma { "IFMA" } else { "scalar" },
             if dual { "dual" } else { "single" }, version, bitlen, build_ms, dt,
             build_ms + dt, np, bits);
    // 便于脚本解析：净卷积与建表分开
    println!("RESULT {} {} {} {} {} {:.3} {:.3}", logn, bb,
             if dual { "dual" } else { "single" },
             if use_ifma { "ifma" } else { "scalar" }, version, dt, build_ms);

    // ---- 摊销实验：同一张 w 表连续做 K 次同尺寸乘法 ----
    // 二进制分裂里同一「深度/尺寸」会有 2^depth 次乘法，
    // 表能否摊平决定了内核能不能接进 π（HEXL 当年就死在这）。
    let reps: usize = env::var("PAI_AMORT_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if reps > 1 {
        let mut a2 = a.clone();
        let t2 = Instant::now();
        for _k in 0..reps {
            a2[0] = a2[0].wrapping_add(1) & ((1u64 << bb.min(52)) - 1);
            let cc: Vec<u128> = match &prepared {
                Prepared::Single(f, wf, wi) =>
                    conv_sel(&a2, &b, n, f, wf, wi, use_ifma, version).iter().map(|&v| v as u128).collect(),
                Prepared::Dual(f1, w1f, w1i, f2, w2f, w2i) =>
                    if version == "fused" {
                        conv_dual_fused(&a2, &b, n, f1, w1f, w1i, f2, w2f, w2i)
                    } else {
                        conv_dual_sel(&a2, &b, n, f1, w1f, w1i, f2, w2f, w2i, use_ifma, version)
                    },
            };
            std::hint::black_box(carry_prop(&cc, bb));
        }
        let per = t2.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!("AMORT reps={} 单次净卷积 {:.2} ms | 含建表摊销 {:.2} ms | 建表占比 {:.1}%",
                 reps, per, per + build_ms / reps as f64,
                 100.0 * build_ms / (per * reps as f64 + build_ms));
    }
}

enum Prepared {
    Single(Fp, Vec<Vec<u64>>, Vec<Vec<u64>>),
    Dual(Fp, Vec<Vec<u64>>, Vec<Vec<u64>>, Fp, Vec<Vec<u64>>, Vec<Vec<u64>>),
}

/// limbs（低位在前，每 limb bb 位）→ 大端十六进制串（GMP mpz_get_str(16) 同格式）
fn limbs_to_hex(limbs: &[u64], bb: u32) -> String {
    // 先按 bit 拼成字节流，再整体转 u128 累加成十进制 hex
    // 简单做法：逐 limb 累加 value = sum(limb << (i*bb))，用 Vec<u8> 大数
    let mut acc: Vec<u8> = vec![0u8; 1];   // 小端字节，值为 0
    for (i, &v) in limbs.iter().enumerate() {
        add_shifted_u64(&mut acc, v, i * bb as usize);
    }
    // 转十六进制
    let mut s = String::new();
    let mut started = false;
    for &byte in acc.iter().rev() {
        if started || byte != 0 {
            if !started { s.push_str(&format!("{:x}", byte)); started = true; }
            else { s.push_str(&format!("{:02x}", byte)); }
        }
    }
    if s.is_empty() { s.push('0'); }
    s
}

/// acc += v << bitpos，acc 是小端 u8 数组（每个元素 0..255 表示该字节的值）
fn add_shifted_u64(acc: &mut Vec<u8>, v: u64, bitpos: usize) {
    let byte_shift = bitpos / 8;
    let bit_shift = bitpos % 8;
    let need = byte_shift + 12;
    if acc.len() < need { acc.resize(need, 0); }
    let shifted: u128 = (v as u128) << bit_shift;
    for k in 0..9usize {
        let byte = ((shifted >> (8 * k)) & 0xff) as u64;
        if byte == 0 { continue; }
        let idx = byte_shift + k;
        if acc.len() <= idx { acc.resize(idx + 1, 0); }
        let mut carry = byte;
        let mut p = idx;
        while carry > 0 {
            if acc.len() <= p { acc.resize(p + 1, 0); }
            let s = acc[p] as u64 + carry;
            acc[p] = (s & 0xff) as u8;
            carry = s >> 8;
            p += 1;
        }
    }
}

fn phases() {
    let fp = p1();
    println!("=== v1 单模卷积分阶段耗时 (ms) ===");
    println!("{:<6} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
             "logN", "to_mont", "bitrev×2", "2×正NTT", "点乘", "逆NTT", "from_mont", "合计");
    for logn in [16u32, 18, 20, 22] {
        let n = 1usize << logn;
        let wf = fp.wtabs(logn, false); let wi = fp.wtabs(logn, true);
        let mut a = vec![0u64; n/2]; let mut b = vec![0u64; n/2];
        let mut x: u64 = 7;
        for v in a.iter_mut().chain(b.iter_mut()) {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (x >> 11) % fp.p;
        }
        let mut best = [0f64; 6];
        for _ in 0..3 {
            let (_, t) = conv_one_phases(&a, &b, n, &fp, &wf, &wi);
            for i in 0..6 { if best[i] == 0.0 || t[i] < best[i] { best[i] = t[i]; } }
        }
        let sum: f64 = best.iter().sum();
        println!("{:<6} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9.2}",
                 logn, best[0], best[1], best[2], best[3], best[4], best[5], sum);
        // 只报硬测数据：best[1] 是两次 bitrev 的真实耗时；
        // 逆变换内部还有一次 bitrev 未单独剥离，故真实占比 ≥ 此值。
        println!("       实测 bitrev×2 = {:.2} ms（占合计 {:.1}%，逆变换内另有 1 次未剥离）| 标量收尾占 {:.1}%",
                 best[1], 100.0 * best[1] / sum,
                 100.0 * (best[0] + best[3] + best[5]) / sum);
    }
}

fn split() {
    println!("=== v2 双模卷积细分 (ms，3 次取最小) ===");
    println!("{:<6} {:>10} {:>10} {:>10} {:>10} {:>10} {:>9}",
             "logN", "2×conv_v2", "CRT", "carry", "合计", "CRT占比", "carry占比");
    for logn in [16u32, 18, 20, 22] {
        let n = 1usize << logn;
        let bb: u32 = match logn { 16=>44, 18=>43, 20=>42, _=>41 };
        let f1 = p1(); let f2 = p2();
        let w1f=f1.wtabs(logn,false); let w1i=f1.wtabs(logn,true);
        let w2f=f2.wtabs(logn,false); let w2i=f2.wtabs(logn,true);
        let mut a=vec![0u64;n/2]; let mut b=vec![0u64;n/2];
        let mut x:u64=991; let mask=(1u128<<bb)-1;
        for v in a.iter_mut().chain(b.iter_mut()){
            x=x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v=((x as u128)&mask) as u64;
        }
        let mut best=[0f64;3];
        for _ in 0..3 {
            let t0=Instant::now();
            let r1=conv_v2(&a,&b,n,&f1,&w1f,&w1i,true);
            let r2=conv_v2(&a,&b,n,&f2,&w2f,&w2i,true);
            let t1=Instant::now();
            let c=crt(&r1,&r2,&f1,&f2);
            let t2=Instant::now();
            let _l=carry_prop(&c,bb);
            let t3=Instant::now();
            let v=[(t1-t0).as_secs_f64()*1e3,(t2-t1).as_secs_f64()*1e3,(t3-t2).as_secs_f64()*1e3];
            for i in 0..3 { if best[i]==0.0||v[i]<best[i] { best[i]=v[i]; } }
        }
        let sum: f64=best.iter().sum();
        println!("{:<6} {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>9.1}% {:>9.1}%",
                 logn,best[0],best[1],best[2],sum,100.0*best[1]/sum,100.0*best[2]/sum);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("selftest");
    let has_ifma = std::is_x86_feature_detected!("avx512ifma")
        && std::is_x86_feature_detected!("avx512f");
    println!("rustc 1.100.1 | avx512ifma={} | avx512f={}", has_ifma,
             std::is_x86_feature_detected!("avx512f"));
    if !has_ifma && mode != "selftest" {
        println!("本机无 AVX-512 IFMA，无法运行向量路径"); return;
    }
    match mode {
        "selftest" => selftest(),
        "bench" => bench(),
        "phases" => phases(),
        "split" => split(),
        "pair" => pairbench(),
        "bench4" => bench4(),
        "stage4" => stage4(),
        "trans" => transpose_bench(),
        "fsselftest" => fs_selftest(),
        "fsbench" => fsbench(),
        "fsbreak" => fsbreak(),
        "ntbench" => ntbench(),
        "fusedselftest" => fused_selftest(),
        "bigint" => {
            let logn: u32 = args.get(2).unwrap().parse().unwrap();
            let bb: u32 = args.get(3).unwrap().parse().unwrap();
            let use_ifma = args.get(4).map(|s| s.as_str()) != Some("scalar");
            let dual = args.get(5).map(|s| s.as_str()) == Some("dual");
            let version = args.get(6).map(|s| s.as_str()).unwrap_or("v1");
            bigint(logn, bb, use_ifma, dual, version);
        }
        _ => println!("用法: rust_ntt selftest|bench|phases|bigint <logN> <basebits> <scalar|ifma> <single|dual> [v1..v8|vauto|fused]"),
    }
}
