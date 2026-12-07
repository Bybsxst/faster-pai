// 与 Rust main.rs 的 ntt_scalar 完全同构：同模数、同 Montgomery REDC、
// 同 w 表预计算、同 DIT 蝶形、同 bitrev。唯一变量是语言/编译器。
// 目的：把「Rust 语言层有没有损失」与「IFMA 向量化收益」分开量化。
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <cstring>

static const uint32_t K = 26;
static const uint64_t MASK52 = (1ULL << 52) - 1;
static const uint64_t P = 4503597144342529ULL;
static const uint64_t NEG_INV = 4503597144342527ULL;
static const uint64_t R2 = 3394299230888ULL;
static const uint64_t ROOT = 3513003846854629ULL;

static __attribute__((always_inline)) inline uint64_t mul_mod(uint64_t a, uint64_t b) {
    __uint128_t t = (__uint128_t)a * b;              // < 2^104
    uint64_t lo = (uint64_t)t & MASK52;
    uint64_t hi = (uint64_t)(t >> 52);
    uint64_t m = (lo * NEG_INV) & MASK52;
    __uint128_t mp = (__uint128_t)m * P;
    uint64_t mp_lo = (uint64_t)mp & MASK52;
    uint64_t mp_hi = (uint64_t)(mp >> 52);
    uint64_t sum_lo = lo + mp_lo;
    uint64_t carry = sum_lo >> 52;
    uint64_t u = hi + mp_hi + carry;
    if (u >= P) u -= P;
    return u;
}
static inline uint64_t pow_mod(uint64_t a, uint64_t e) {
    uint64_t r = 1;
    while (e) {
        if (e & 1) r = (uint64_t)((__uint128_t)r * a % P);
        a = (uint64_t)((__uint128_t)a * a % P);
        e >>= 1;
    }
    return r;
}
static inline uint64_t to_mont(uint64_t x) { return mul_mod(x % P, R2); }
static inline uint64_t add_mod(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return s >= P ? s - P : s;
}
static inline uint64_t sub_mod(uint64_t a, uint64_t b) {
    return a >= b ? a - b : a + P - b;
}
static void bitrev(std::vector<uint64_t>& a) {
    size_t n = a.size(), j = 0;
    for (size_t i = 1; i < n; i++) {
        size_t bit = n >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    printf("g++ scalar (同算法对照)\n");
    printf("%-7s %12s\n", "logN", "scalar(ms)");
    for (uint32_t logn = 14; logn <= 22; logn += 2) {
        size_t n = 1ULL << logn;
        // w 表
        std::vector<std::vector<uint64_t>> wt;
        for (uint32_t k = 1; k <= logn; k++) {
            size_t half = 1ULL << (k - 1);
            uint64_t wlen_nat = pow_mod(ROOT, 1ULL << (K - k));
            uint64_t wlen = to_mont(wlen_nat);
            std::vector<uint64_t> t; t.reserve(half);
            t.push_back((uint64_t)(((__uint128_t)1 << 52) % P));  // rep(1)
            for (size_t j = 1; j < half; j++) t.push_back(mul_mod(t[j-1], wlen));
            wt.push_back(std::move(t));
        }
        std::vector<uint64_t> base(n);
        uint64_t x = 5;
        for (auto& v : base) {
            x = x * 6364136223846793005ULL + 1442695040888963407ULL;
            v = (x >> 11) % P;
        }
        double best = 0;
        for (int rep = 0; rep < 3; rep++) {
            auto a = base;
            auto t0 = std::chrono::steady_clock::now();
            bitrev(a);
            for (uint32_t ki = 0; ki < logn; ki++) {
                const auto& w = wt[ki];
                size_t len = 1ULL << (ki + 1), half = len >> 1;
                for (size_t s = 0; s < n; s += len) {
                    for (size_t j = 0; j < half; j++) {
                        uint64_t u = a[s + j];
                        uint64_t v = mul_mod(a[s + j + half], w[j]);
                        a[s + j] = add_mod(u, v);
                        a[s + j + half] = sub_mod(u, v);
                    }
                }
            }
            double d = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (best == 0 || d < best) best = d;
        }
        printf("%-7u %12.2f\n", logn, best);
    }
    return 0;
}
