// ============================================================
// pi_fast.cpp —— π 计算「往死里优化」版
//
// 基线（pi_gmp.cpp）：100 万位 0.334 s
// 本版叠加的优化，全部可命令行开关，便于逐项测贡献：
//
//   [L] leaf=<n>    叶子区间循环累积，替代逐项递归（省 GMP 调用开销）
//   [P] norootp     根节点省略 P 的乘法（P 只在递归内部用，根不需要）
//   [T] trunc=<g>   截断二进制分裂：按精度需求右移丢弃冗余低位
//   [M] pool        按递归深度复用 mpz，避免反复 malloc/free limb 数组
//   [S] threads=<n> 顶层任务并行
//
// 编译:
//   g++ -O3 -march=native -flto -std=c++17 pi_fast.cpp -o pi_fast \
//       /usr/lib/x86_64-linux-gnu/libgmp.so.10 -fopenmp
// ============================================================
#include <iostream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <string>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <sys/resource.h>
#include <omp.h>
#include <thread>
#include "gmp_abi.h"

/* ---- FLINT fft_small 桥接（C 编译，见 flint_bridge.c）---- */
extern "C" {
    void flint_bridge_mul(mp_limb_t *r, const mp_limb_t *a, mp_size_t an,
                                        const mp_limb_t *b, mp_size_t bn);
    void flint_bridge_init(void);
    void flint_bridge_set_threads(int n);
    int  flint_bridge_suspend_threads(void);
    void flint_bridge_resume_threads(int n);
    char * flint_bridge_get_str(char *res, int base, const mp_limb_t *x, mp_size_t xn);
    void flint_mpz_sqrt(void *s, const void *a);
    void flint_mpz_tdiv_q(void *q, const void *a, const void *b);
}
static bool  g_useFlint = false;
// 2.8.0：默认值 1024 → 256。
// 2.4.0 修好 mpn_mul 的 an>=bn 约束后，库链路（_flint.py / pai_compute）
// 就一直显式传 flintmin=256，且 52 项测试与 1 亿位逐位校验全过；
// 但 C++ 源码里的默认值从未同步 —— 此后十几轮「C++ 直调」基准全在
// 用次优参数。同窗口严格交替：D1024/256 = 1.0232x（1亿位）、
// 1.0304x（2000万位，4/4 全胜）。
// 桥接层 FLINT_BRIDGE_MIN_LIMBS 硬下限也是 256，两层现在一致。
static long long g_flintMin = 256;

/* 用 FLINT 的 mpn_ctx_mpn_mul 替换 mpz_mul */
#include <chrono>
typedef std::chrono::steady_clock iclk;
static double g_tF = 0, g_tG = 0;
static long long g_nF = 0, g_nG = 0;
static long long g_limbsF = 0, g_limbsG = 0;
static bool g_inst = false;
static double g_splitF = 0.5;   // 分割比例：m = a + (b-a)*f。0.5 = 均匀二分
static bool g_powGmp = false;
static inline double imsf(iclk::time_point a, iclk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
static double g_tP=0,g_tQ=0,g_tT1=0,g_tT2=0;
static double g_sumS=0, g_sumLt=0, g_sumLq=0; static long long g_nNode=0;
static double g_dsS[64], g_dsLq[64], g_dsLt[64]; static long long g_dnN[64];
static double g_tLeaf=0; static long long g_nLeaf=0;
static double g_maxLq=0, g_maxLt=0;
struct DL { long long n=0; double t=0; double sumMax=0; double sumE=0; };
static DL g_dl[64];
static int g_curDepth = -1;
static double g_curE = 0;
static int g_site = 0;   // 0=P 1=Q 2=t1 3=t2
static inline void accDL(double dt, size_t mx) {
    int d = g_curDepth; if (d < 0 || d >= 64) return;
    g_dl[d].n++; g_dl[d].t += dt; g_dl[d].sumMax += (double)mx; g_dl[d].sumE += g_curE;
}
static inline void mul_auto(mpz_ptr r, mpz_srcptr a, mpz_srcptr b, int site = -1) {
    if (!g_useFlint) { __gmpz_mul(r, a, b); return; }
    iclk::time_point _t0 = iclk::now();
    // 节点内并行时各 task 传自己的 site，避免并发写全局 g_site
    int _site = (site < 0) ? g_site : site;
    int sa = a->_mp_size, sb = b->_mp_size;
    if (sa == 0 || sb == 0) { r->_mp_size = 0; return; }
    size_t an = (size_t)(sa < 0 ? -sa : sa);
    size_t bn = (size_t)(sb < 0 ? -sb : sb);
    if (an < (size_t)g_flintMin || bn < (size_t)g_flintMin) {
        __gmpz_mul(r, a, b);
        if (g_inst) { g_tG += imsf(_t0, iclk::now()); ++g_nG; g_limbsG += (long long)(an > bn ? an : bn); }
        return;
    }
    __gmpz_realloc2(r, (an + bn) * 64);
    // 无锁：桥接层 g_ctx 为 __thread，各 OpenMP task 独立持有 mpn_ctx
    flint_bridge_mul(r->_mp_d, a->_mp_d, (mp_size_t)an, b->_mp_d, (mp_size_t)bn);
    size_t n = an + bn;
    while (n > 0 && r->_mp_d[n - 1] == 0) --n;
    r->_mp_size = (int)(((sa < 0) ^ (sb < 0)) ? -(long long)n : (long long)n);
    if (g_inst) {
        double dt = imsf(_t0, iclk::now());
        g_tF += dt; ++g_nF; g_limbsF += (long long)(an > bn ? an : bn);
        accDL(dt, an > bn ? an : bn);
        if (_site==0) g_tP+=dt; else if (_site==1) g_tQ+=dt;
        else if (_site==2) g_tT1+=dt; else g_tT2+=dt;
    }
}
#include "dc_str.h"
#include <unistd.h>

using namespace std;
using clk = chrono::steady_clock;
static inline double msf(clk::time_point a, clk::time_point b) {
    return chrono::duration<double, milli>(b - a).count();
}

// ---------------- Chudnovsky 常数 ----------------
static const unsigned long C3_24 = 10939058860032000UL;   // 640320^3/24
static const long A0 = 13591409L;
static const long B0 = 545140134L;
// 每项贡献的 bit 数 = log2( (C^3/24) / 72 ) = log2(1.51931e14)
static const double BPT = 47.11041313821584;
static const double DPT = 14.181647462725477;

// ---------------- 配置 ----------------
struct Cfg {
    int digits = 1000000;
    int leaf = 32;        // 叶子区间大小；1 = 纯递归（无叶子优化）
    int threads = 1;
    // 2.8.1：默认值 0 → 64。
    // guard=0 不是「余量小一点」，而是整个截断逻辑（bs 里 if (CFG.guard > 0)）
    // 被完全跳过 —— Q/T/P 永不右移，操作数保持自然大小，所有乘法都更贵。
    // 库链路（_flint.py / pai_compute）自 2.0.0 起就显式传 trunc=64，
    // 但 C++ 源码默认值从未同步。同窗口严格交替：
    //   1 亿位  guard=0 / trunc=64 = 1.0814x（4/4 全胜）
    //   2000万位                    = 1.0698x（5/5 全胜）
    // 历史「guard 16/32/64/128 全在噪声内」结论正确，但扫描没覆盖 0。
    // 显式传 trunc=0 仍可关闭截断（kv() 返回 0，>=0 判定成立）。
    int guard = 64;       // 截断 guard bits；0 = 禁用截断
    bool norootp = true;  // 根省略 P
    bool pool = true;     // mpz 池复用
    bool verbose = true;
    bool dump = false;
    bool nopopt = false;   // true = 禁用「右子树跳过 P」优化
    bool dcstr = false;     // 用自实现的可并行分治十进制转换
    int dcstrT = 1;         // 十进制转换并行线程数
    long long bbpm = -1;     // BBP 校验位置；-1 = 不做
    int parDepth = -1;      // 任务派发深度；-1 = 自动（按操作数规模）
    int parBits = 0;        // >0 = 按目标 bit 数算深度（实验）；0 = 按线程数二分（2.5.0 默认）
    int nodePar = 0;        // 实验：节点内乘法并行 0=关 1=t1/t2 2/3=四路（默认关闭）
    int overlap = 0;        // 实验：pow+sqrt 与 bs 重叠（2.6.0 否决，guard=64 后重测）
    int dcstrF = 0;         // 外层两路拆分（2.7.0 默认关：FLINT 内部线程池更优，叠加会超订）
    int repeat = 1;
};
static Cfg CFG;

// 依据 cgroup CPU 配额决定默认线程数。
// 实测：2 核下并行有 1.05~1.09x 收益；1 核配额下反而变慢。
// 因此只有 >= 1.5 核才自动启用，避免单核环境倒退。
static double detect_cpu_quota() {
    FILE *f = fopen("/sys/fs/cgroup/cpu.max", "r");   // cgroup v2: "200000 100000"
    if (f) {
        long long q = 0, p = 0;
        if (fscanf(f, "%lld %lld", &q, &p) == 2 && p > 0) {
            fclose(f);
            if (q < 0) return (double)sysconf(_SC_NPROCESSORS_ONLN);
            return (double)q / (double)p;
        }
        fclose(f);
    }
    f = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r");  // v1
    if (f) {
        long long q = 0;
        if (fscanf(f, "%lld", &q) == 1) {
            fclose(f);
            FILE *g = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
            long long p = 100000;
            if (g) { if (fscanf(g, "%lld", &p) != 1) p = 100000; fclose(g); }
            if (q > 0 && p > 0) return (double)q / (double)p;
        } else fclose(f);
    }
    return (double)sysconf(_SC_NPROCESSORS_ONLN);
}

// ---------------- mpz 池 ----------------
// 递归第 d 层同时需要：左(P,Q,T) 右(P,Q,T) 临时(t1,t2) = 8 个槽位。
// 深度优先遍历下同一深度可安全复用。
struct Pool {
    mpz_t *a = nullptr;
    int depth = 0, total = 0, nt = 1;
    static const int SLOTS = 8;
    // 按 (线程号, 递归深度) 索引。
    // 并行任务在同一 depth 上并发，必须按线程分开槽位，否则互相覆盖。
    // 任务内部是串行 DFS，同一线程的同一 depth 同一时刻只有一个活跃帧，故安全。
    void build(int d, int nthreads) {
        depth = d; nt = max(1, nthreads);
        total = nt * d * SLOTS;
        a = new mpz_t[total];
        for (int i = 0; i < total; ++i) __gmpz_init(a[i]);
    }
    ~Pool() { release(); }
    mpz_ptr get(int d, int s) {
        int t = omp_get_thread_num();
        if (t >= nt) t = 0;                 // 防御：线程数超预期时退回 0 号段
        return a[(t * depth + d) * SLOTS + s];
    }
    // bs 结束后立即释放：池是最占内存的部分，收尾阶段用不到它
    void release() {
        if (a) { for (int i = 0; i < total; ++i) __gmpz_clear(a[i]); delete[] a; a = nullptr; total = 0; }
    }
};
static Pool POOL;

// 池未启用时的 RAII 包装
struct Mpz {
    mpz_t v;
    Mpz() { __gmpz_init(v); }
    ~Mpz() { __gmpz_clear(v); }
};

// ---------------- 叶子：循环累积 ----------------
// 递推： T(a,k+1) = Q_k·T(a,k) + P(a,k)·T_k
//        P(a,k+1) = P(a,k)·P_k ,  Q(a,k+1) = Q(a,k)·Q_k
// k=0 为特例：P_0=Q_0=1, T_0=A0
static void bs_leaf(int a, int b, mpz_ptr P, mpz_ptr Q, mpz_ptr T,
                    mpz_ptr t1, mpz_ptr t2, bool needP = true) {
    __gmpz_set_ui(P, 1);
    __gmpz_set_ui(Q, 1);
    __gmpz_set_ui(T, 0);
    int k0 = a;
    if (a == 0) {
        // T(0,1) = A0（P_0=Q_0=1）
        __gmpz_set_ui(T, (unsigned long)A0);
        k0 = 1;
    }
    for (int k = k0; k < b; ++k) {
        // Q_k = k^3 · C3_24
        // 致命陷阱：k 可达 7e6，k^3 ≈ 3.5e20 远超 uint64 上限 1.8e19。
        // 溢出后 k^3 mod 2^64 可能为 0（例如 k = 2^22 = 4194304 时 k^3 = 2^66 ≡ 0），
        // 于是 Q_k = 0 并沿连乘把整棵树的 Q 变成 0。必须用 128 位。
        unsigned __int128 k3 = (unsigned __int128)k * (unsigned __int128)k * (unsigned __int128)k;
        mpz_set_u128(t1, k3);
        __gmpz_mul_ui(t1, t1, C3_24);            // t1 = Q_k

        // T ← Q_k · T + P_acc · P_k · (A0+B0·k) · (-1)^k
        __gmpz_mul(T, T, t1);                    // T *= Q_k
        // P_k = (6k-5)(2k-1)(6k-1)，分两次避免 int64 溢出
        long f1 = 6LL * k - 5;
        long f2 = (2LL * k - 1) * (6LL * k - 1);
        __gmpz_mul_si(t2, P, f1);
        __gmpz_mul_si(t2, t2, f2);
        __gmpz_mul_si(t2, t2, A0 + B0 * (long)k);
        if (k & 1) __gmpz_neg(t2, t2);
        __gmpz_add(T, T, t2);

        // P_acc 是计算 T 的中间量（T ← Q_k·T + P_acc·P_k·lin），
        // 即使本节点对外不需要 P，这里也必须照常更新，否则 T 全错。
        __gmpz_mul_si(P, P, f1);                 // P_acc *= P_k
        __gmpz_mul_si(P, P, f2);
        (void)needP;
        __gmpz_mul(Q, Q, t1);                    // Q_acc *= Q_k
    }
}

// 用 mul_auto 做幂（自乘走 FLINT，比 GMP 快 2.48x）。
// tmp 隔开写入，避免 mul_auto(r,a,b) 中 r 与 a/b 别名导致 realloc 后悬空。
static void pow_hybrid(mpz_ptr r, unsigned long base, unsigned long e) {
    mpz_t b, tmp;
    __gmpz_init(b); __gmpz_init(tmp);
    __gmpz_set_ui(b, base);
    __gmpz_set_ui(r, 1UL);
    while (e) {
        if (e & 1) { mul_auto(tmp, r, b); __gmpz_swap(r, tmp); }
        e >>= 1;
        if (e) { mul_auto(tmp, b, b); __gmpz_swap(b, tmp); }
    }
    __gmpz_clear(b); __gmpz_clear(tmp);
}

// ---------------- 二进制分裂 ----------------
// 返回 P,Q,T 使 S = T/Q 的绝对误差 < 2^(-E)
// depth：当前递归深度（用于池索引）；E：所需绝对精度 bits
// needP：本节点的 P 是否需要计算。
// 递归式 T(a,b)=Q(m,b)·T(a,m)+P(a,m)·T(m,b) 只用【左子】的 P，
// 故所有右子节点（含根）的 P 都是无用功 —— 约占全部乘法的 1/8。
static void bs(int a, int b, int depth, double E, bool needP,
               mpz_ptr P, mpz_ptr Q, mpz_ptr T) {
    if (b - a <= CFG.leaf) {
        iclk::time_point _l0 = iclk::now();
        if (CFG.pool) bs_leaf(a, b, P, Q, T, POOL.get(depth, 6), POOL.get(depth, 7), needP);
        else { Mpz x1, x2; bs_leaf(a, b, P, Q, T, x1.v, x2.v, needP); }
        if (g_inst) { g_tLeaf += imsf(_l0, iclk::now()); ++g_nLeaf; }
        return;
    }
    if (g_inst) ++g_nNode;
    int m = a + (int)((double)(b - a) * g_splitF);
    if (m <= a) m = a + 1;
    if (m >= b) m = b - 1;

    if (g_inst) { g_curDepth = depth; g_curE = E; }

    mpz_ptr Pl, Ql, Tl, Pr, Qr, Tr, t1, t2;
    Mpz sl[8];
    if (CFG.pool) {
        Pl = POOL.get(depth, 0); Ql = POOL.get(depth, 1); Tl = POOL.get(depth, 2);
        Pr = POOL.get(depth, 3); Qr = POOL.get(depth, 4); Tr = POOL.get(depth, 5);
        t1 = POOL.get(depth, 6); t2 = POOL.get(depth, 7);
    } else {
        Pl = sl[0].v; Ql = sl[1].v; Tl = sl[2].v;
        Pr = sl[3].v; Qr = sl[4].v; Tr = sl[5].v;
        t1 = sl[6].v; t2 = sl[7].v;
    }

    // 精度预算下传：右子树贡献被 R(a,m) ~ 2^(-BPT·(m-a)) 衰减，需求降低
    double El = E + 1.0;
    double Er = E - BPT * (m - a) - 1.0;

    // 只在 depth == PAR-1 处派发任务，使任务根位于 depth == PAR。
    // 依据实测：大操作数并行会变慢（8.4 Mbit 仅 0.89x），
    // 小操作数才有收益（0.5 Mbit 1.91x），因此必须等操作数降下来再并行。
    // 更深不再派发：任务数会指数爆炸，且粒度太小。
    const int PAR = CFG.parDepth;
    if (CFG.threads > 1 && PAR > 0 && depth == PAR - 1) {
        // 指针与标量一律 firstprivate：task 延迟执行时 shared 可能已被改写
        #pragma omp task firstprivate(a, m, depth, El, Pl, Ql, Tl)
        bs(a, m, depth + 1, El, true, Pl, Ql, Tl);
        #pragma omp task firstprivate(m, b, depth, Er, Pr, Qr, Tr, needP)
        bs(m, b, depth + 1, Er, CFG.nopopt ? true : needP, Pr, Qr, Tr);
        #pragma omp taskwait
    } else {
        bs(a, m, depth + 1, El, true, Pl, Ql, Tl);
        bs(m, b, depth + 1, Er, CFG.nopopt ? true : needP, Pr, Qr, Tr);
    }

    // 合并： P = Pl·Pr ; Q = Ql·Qr ; T = Qr·Tl + Pl·Tr
    const bool doP = CFG.nopopt ? (CFG.norootp ? depth > 0 : true)
                              : (needP && (CFG.norootp || depth > 0));
    if (g_inst) { g_curDepth = depth; g_curE = E; }
    // 节点内并行：只对「尚未被子树 task 并行」的上层节点生效
    //（depth >= parDepth-1 的节点已有两个子树 task 在跑，再嵌套会超订 2 核）。
    // 四个乘法互相独立，输入都来自已就绪的子树结果。
    // 模式 3：不派子树 task，只对树顶若干层（depth<=6，最贵的乘法都在
    // 这里）做节点内四路；节点数 <=127，task 开销可控。
    const bool nodepar = (CFG.threads > 1 && CFG.nodePar > 0 &&
        (CFG.nodePar == 4 ? depth == 0            // 只并行根节点的合并乘法
         : CFG.nodePar >= 3 ? depth <= 6
         : (CFG.parDepth > 0 && depth < CFG.parDepth - 1)));
    if (CFG.nodePar >= 2 && nodepar) {
        #pragma omp task firstprivate(P,Q,T,t1,t2,Pl,Ql,Tl,Pr,Qr,Tr,doP)
        { if (doP) mul_auto(P, Pl, Pr, 0); }
        #pragma omp task firstprivate(Q,Ql,Qr)
        { mul_auto(Q, Ql, Qr, 1); }
        #pragma omp task firstprivate(t1,Qr,Tl)
        { mul_auto(t1, Qr, Tl, 2); }
        #pragma omp task firstprivate(t2,Pl,Tr)
        { mul_auto(t2, Pl, Tr, 3); }
        #pragma omp taskwait
    } else if (CFG.nodePar == 1 && nodepar) {
        #pragma omp task firstprivate(t1,Qr,Tl)
        { mul_auto(t1, Qr, Tl, 2); }
        #pragma omp task firstprivate(t2,Pl,Tr)
        { mul_auto(t2, Pl, Tr, 3); }
        #pragma omp taskwait
        g_site=0; if (doP) mul_auto(P, Pl, Pr, 0);
        g_site=1; mul_auto(Q, Ql, Qr, 1);
    } else {
        g_site=0; if (doP) mul_auto(P, Pl, Pr, 0);
        g_site=1; mul_auto(Q, Ql, Qr, 1);
        g_site=2; mul_auto(t1, Qr, Tl, 2);
        g_site=3; mul_auto(t2, Pl, Tr, 3);
    }
    __gmpz_add(T, t1, t2);

    // ---------- 截断 ----------
    // 三者同时右移 s：S=T/Q 与 R=P/Q 的比值近似不变，但规模下降。
    // 约束（详见报告）：
    //   自身 S 精度 : s < min(Lt,Lq) - Lt + Lq - E
    //   T 上传父节点: s < Lq - E
    //   P 不得移空  : s < Lp
    if (CFG.guard > 0) {
        double Lp = mpz_bits(P), Lq = mpz_bits(Q), Lt = mpz_bits(T);
        if (g_inst) { if (Lq > g_maxLq) g_maxLq = Lq; if (Lt > g_maxLt) g_maxLt = Lt; }
        double sSelf = (Lt > Lq ? 2.0 * Lq - Lt : Lq) - E;
        double sUp   = Lq - E;
        double s = min(sSelf, sUp);
        // 硬约束：三者都是乘积/被乘数，**任何一个被移成 0 都会让整棵树的 Q 变成 0**。
        // 右子树 E 会变成负值，此时 sUp = Lq - E > Lq，若不钳制就会把 Q 移空。
        double keep = (double)CFG.guard + 1.0;
        if (doP) s = min(s, Lp - keep);              // P 是连乘，不能空
        s = min(s, min(Lq, Lt) - keep);              // Q、T 同理
        s -= (double)CFG.guard;                      // 额外精度余量
        if (g_inst && Lt > 200000.0) { g_sumS += (s > 0 ? s : 0); g_sumLt += Lt; g_sumLq += Lq; ++g_nNode; }
        if (g_inst && g_curDepth >= 0 && g_curDepth < 64) {
            g_dsS[g_curDepth] += (s > 0 ? s : 0);
            g_dsLq[g_curDepth] += Lq; g_dsLt[g_curDepth] += Lt; g_dnN[g_curDepth]++;
        }
        if (s > 0) {
            unsigned long sh = (unsigned long)s;
            __gmpz_tdiv_q_2exp(Q, Q, sh);
            __gmpz_tdiv_q_2exp(T, T, sh);
            if (doP) __gmpz_tdiv_q_2exp(P, P, sh);
        }
        if (!doP) P->_mp_size = 0;   // 池槽复用会残留旧值，未算 P 时必须显式清零
        if (Q->_mp_size == 0 && CFG.guard > 0) {
            cerr << "[BUG] Q 被移空 depth=" << depth << " a=" << a << " b=" << b
                 << " E=" << E << " Lq=" << Lq << endl;
        }
    }
}


// ===================== BBP 校验 =====================
// Bailey–Borwein–Plouffe 公式可**跳位**取 π 的十六进制位，
// 无需计算前面的所有位 —— 因此能独立验证超深位置的数字：
//     π = Σ_k 1/16^k · [4/(8k+1) − 2/(8k+4) − 1/(8k+5) − 1/(8k+6)]
// frac(16^m·π) 的头部用模幂、尾部用浮点，两部分相加取小数部分。
static unsigned long long powmod16(unsigned long long e, unsigned long long m) {
    unsigned long long r = 1 % m, b = 16 % m;
    while (e) {
        if (e & 1) r = (unsigned long long)(((unsigned __int128)r * b) % m);
        b = (unsigned long long)(((unsigned __int128)b * b) % m);
        e >>= 1;
    }
    return r;
}

// 返回 frac(16^m · π)，long double 给出约 13 个可信十六进制位
static long double bbp_frac(long long m) {
    long double s = 0.0L;
    // 头部：k = 0..m，用 16^(m-k) mod (8k+j) 避免大数
    for (long long k = 0; k <= m; ++k) {
        long long r = 8 * k;
        long long e = m - k;
        long double t = 0.0L;
        t += 4.0L * (long double)powmod16(e, r + 1) / (long double)(r + 1);
        t -= 2.0L * (long double)powmod16(e, r + 4) / (long double)(r + 4);
        t -= 1.0L * (long double)powmod16(e, r + 5) / (long double)(r + 5);
        t -= 1.0L * (long double)powmod16(e, r + 6) / (long double)(r + 6);
        s += t - floorl(t);          // 只累加小数部分，控制误差累积
        s -= floorl(s);
    }
    // 尾部：k = m+1 .. m+60，贡献已 < 16^-60
    long double pw = 1.0L / 16.0L;
    for (long long k = m + 1; k <= m + 60; ++k) {
        long double r = 8.0L * k;
        long double t = 4.0L / (r + 1) - 2.0L / (r + 4) - 1.0L / (r + 5) - 1.0L / (r + 6);
        s += t * pw;
        pw /= 16.0L;
    }
    s -= floorl(s);
    return s;
}

// 由已算出的 P = floor(π·10^N) 反推 frac(16^m·π)
// f = ((P << 4m) << 64) / 10^N 的整数部分 / 2^64
static long double frac_from_pi(mpz_ptr P, long long m, int N) {
    mpz_t A, tenN, Q;
    __gmpz_init(A); __gmpz_init(tenN); __gmpz_init(Q);
    __gmpz_mul_2exp(A, P, (unsigned long)(4 * m));   // A = P · 16^m
    __gmpz_ui_pow_ui(tenN, 10UL, (unsigned long)N);
    __gmpz_tdiv_r(A, A, tenN);                       // A = (P·16^m) mod 10^N  ← 关键：先取模
    __gmpz_mul_2exp(A, A, 64);                       // 定点化：左移 64 位
    __gmpz_tdiv_q(Q, A, tenN);                       // Q < 2^64，即 f 的定点表示
    unsigned long long q = (unsigned long long)__gmpz_get_ui(Q);
    __gmpz_clear(A); __gmpz_clear(tenN); __gmpz_clear(Q);
    return (long double)q / 18446744073709551616.0L;
}

static void hex_digits(long double f, int n, char *out) {
    for (int i = 0; i < n; ++i) {
        f *= 16.0L;
        int d = (int)floorl(f);
        if (d > 15) d = 15; if (d < 0) d = 0;
        out[i] = "0123456789ABCDEF"[d];
        f -= d;
    }
    out[n] = 0;
}

// ---------------- 主流程 ----------------
static long long g_outLen = 0;
static double    g_outMs  = 0;

static int pai_main(int argc, char **argv) {
    int digits = 1000000, threads = 0, leaf = 32, guard = 64;  // guard 默认 64，见 CFG 说明
    bool norootp = true, pool = true, dump = false, nopopt = false;
    // 2.8.2：库侧专用。默认仍写换行（直调/参考文件/FFI 行为不变）；
    // 传 --no-newline 时结果文件末尾无 \n，Python 侧可 bytes 直读、
    // 直接对文件内容做 blake2b，省掉 strip 与 encode 各一次 100MB 拷贝。
    bool no_newline = false;
    int repeat = 1;
    bool dcstr = false;
    int dcstrT = 1;
    bool useFlint = false;
    long long flintMin = 256;
    int flintT = 0;
    int parDepth = -1, parBits = 0;   // 0 = 按线程数二分（2.5.0 实测最优）
    int nodePar = 0, dcstrF = 0, overlap = 0;      // 实验开关（默认全关）
    long long bbpm = -1;      // BBP 校验的十六进制位置；-1 = 不做
    const char *outpath = nullptr;   // 结果输出路径；nullptr = 不落盘

    bool bad_arg = false;   // 参数值非法时置位，循环结束后统一拒绝
    for (int i = 1; i < argc; ++i) {
        string s = argv[i];
        // 严格数值解析：值部分必须是完整纯数字，杜绝
        // atol("32x")==32 / atoll(超长)饱和 这类「静默接受半个值」。
        auto uint_val = [&](const char *p, long long &out) -> bool {
            if (s.rfind(p, 0) != 0) return false;
            string v = s.substr(strlen(p));
            if (v.empty() || v.find_first_not_of("0123456789") != string::npos) {
                cerr << "参数值非法: " << s << endl; bad_arg = true; return false;
            }
            errno = 0; char *e = nullptr;
            long long x = strtoll(v.c_str(), &e, 10);
            if (errno == ERANGE || (e && *e)) {
                cerr << "参数值溢出: " << s << endl; bad_arg = true; return false;
            }
            out = x; return true;
        };
        auto kv = [&](const char *p) -> long {
            long long v; return uint_val(p, v) ? (long)v : -1;
        };
        if (s == "--no-rootp") norootp = false;
        else if (s == "--no-pool") pool = false;
        else if (s == "--dump") dump = true;
        else if (s == "--no-popt") nopopt = true;
        else if (s == "--no-newline") no_newline = true;
        else if (s == "--dcstr") dcstr = true;
        else if (s.rfind("dcstrT=", 0) == 0) { long long v; if (uint_val("dcstrT=", v)) dcstrT = (int)v; }
        else if (s == "flint") useFlint = true;
        else if (s.rfind("flintmin=", 0) == 0) { long long v; if (uint_val("flintmin=", v)) flintMin = v; }
        else if (s.rfind("flintT=", 0) == 0) { long long v; if (uint_val("flintT=", v)) flintT = (int)v; }
        else if (s == "inst") g_inst = true;
        else if (s == "powgmp") g_powGmp = true;
        else if (s.rfind("splitf=", 0) == 0) {
            string v = s.substr(7);
            size_t dots = 0; bool ok = !v.empty();
            for (char c : v) { if (c == '.') ++dots; else if (c < '0' || c > '9') ok = false; }
            if (!ok || dots > 1) { cerr << "参数值非法: " << s << endl; bad_arg = true; }
            else { errno = 0; g_splitF = strtod(v.c_str(), nullptr); if (errno == ERANGE) { cerr << "参数值溢出: " << s << endl; bad_arg = true; } }
        }
        else if (s.rfind("pard=", 0) == 0) { long long v; if (uint_val("pard=", v)) parDepth = (int)v; }
        else if (s.rfind("parbits=", 0) == 0) { long long v; if (uint_val("parbits=", v)) parBits = (int)v; }
        else if (s.rfind("nodepar=", 0) == 0) { long long v; if (uint_val("nodepar=", v)) nodePar = (int)v; }
        else if (s.rfind("overlap=", 0) == 0) { long long v; if (uint_val("overlap=", v)) overlap = (int)v; }
        else if (s.rfind("dcstrf=", 0) == 0) { long long v; if (uint_val("dcstrf=", v)) dcstrF = (int)v; }
        else if (s.rfind("bbp=", 0) == 0) { long long v; if (uint_val("bbp=", v)) bbpm = v; }
        else if (s.rfind("repeat=", 0) == 0) { long long v; if (uint_val("repeat=", v)) repeat = (int)v; }
        else if (s == "--quiet") CFG.verbose = false;
        else if (s.rfind("--out=", 0) == 0) { outpath = argv[i] + 6; dump = true; }
        else { long v;
            if ((v = kv("leaf=")) >= 0) leaf = (int)v;
            else if ((v = kv("trunc=")) >= 0) guard = (int)v;
            else if ((v = kv("threads=")) >= 0) threads = (int)v;
            else if (!s.empty() && s.find_first_not_of("0123456789") == string::npos)
                digits = (int)atol(argv[i]);
            else {
                // 未知参数绝不能再落到 atol()：atol("dcstr=1") == 0，
                // 会把位数静默改成 0，程序照样打印 TOTAL=0.0ms 并返回成功。
                cerr << "未知参数: " << s << endl;
                return 2;
            }
        }
    }
    if (bad_arg) return 2;
    if (digits < 1) { cerr << "位数必须 >= 1（实际 " << digits << "）" << endl; return 2; }
    if (threads <= 0) {
        double cpus = detect_cpu_quota();
        threads = (cpus >= 1.5) ? 2 : 1;
        if (CFG.verbose)
            cout << "  自动线程数=" << threads << " (检测到 CPU 配额 "
                 << fixed << setprecision(1) << cpus << " 核)" << endl;
    }
    CFG.digits = digits; CFG.threads = threads; CFG.leaf = leaf;
    CFG.guard = guard; CFG.norootp = norootp; CFG.pool = pool; CFG.dump = dump;
    CFG.nopopt = nopopt; CFG.repeat = repeat; CFG.bbpm = bbpm;
    CFG.dcstr = dcstr; CFG.dcstrT = dcstrT;
    g_useFlint = useFlint; g_flintMin = flintMin;
    // 2.7.0：启用 FLINT 内部线程池。此前从未生效的根因是手工 config 漏了
    // FLINT_USES_TLS —— _flint_num_workers 是 FLINT_TLS_PREFIX，编译成全局后
    // worker 线程里 flint_set_num_workers() 会改到主线程的值，嵌套并行自我关闭。
    // TLS 修好后，sqrt/div/mul/str 这些单线程调用内部能真正并行（1.7~2.2x）。
    // 2 核上 flintT=2 最优；bs 期间由 flint_bridge_suspend_threads() 挂起，
    // 避免与 OpenMP 抢带宽（不挂起时 bs 慢 6~8%）。
    if (useFlint) {
        if (flintT == 0 && threads > 1) flintT = 2;   // 0 = 自动
        if (flintT > 0) flint_bridge_set_threads(flintT);
        flint_bridge_init();
    }
    CFG.parBits = parBits;
    CFG.nodePar = nodePar; CFG.overlap = overlap;
    CFG.dcstrF = dcstrF;
    omp_set_num_threads(max(threads, 2));

    int NTERMS = (int)(digits / DPT + 2);
    // 池深度：log2(NTERMS/leaf) + 余量
    int maxd = 1;
    { int n = max(1, NTERMS / max(1, leaf)); while (n > 1) { n >>= 1; ++maxd; } maxd += 4; }
    auto pb0 = clk::now();
    if (pool) POOL.build(maxd, max(threads, 1) + 1);
    auto pb1 = clk::now();
    double tpoolbuild = msf(pb0, pb1);

    if (CFG.verbose) {
        cout << "位数=" << digits << " 项数=" << NTERMS
             << " leaf=" << leaf << " trunc=" << guard
             << " norootp=" << (norootp ? "on" : "off")
             << " pool=" << (pool ? "on" : "off")
             << " threads=" << threads << endl;
    }

    mpz_t P, Q, T;                       // 收尾阶段需手动 clear，不用 RAII（避免二次释放）
    __gmpz_init(P); __gmpz_init(Q); __gmpz_init(T);
    double E0 = 3.321928094887362 * digits + 64;   // 根：绝对精度 bits + 余量

    auto t0 = clk::now();
    double tbs = 0, tbsMin = 1e30, tbsMax = 0;
    // sqrt(10005 · 10^(2d)) —— 只依赖 digits，不依赖 bs 结果。
    // 2.8.2 实验 overlap=1：把这段放到独立线程，与 bs 重叠。
    // 2.6.0 曾在 guard=0 时代否决（1 亿位 0.9970x），理由是三个带宽密集
    // 任务抢 2 核。guard=64 后 bs 操作数小了 611MB，前提变了，重测。
    mpz_t ten, tgt, sq;
    __gmpz_init(ten); __gmpz_init(tgt); __gmpz_init(sq);
    double tpow = 0, tsq = 0;
    auto computeSqrt = [&]() {
        // 2.8.3：这里**不再挂起** FLINT 线程池。
        // 原注释说「独立线程里挂起，避免与 bs 的 2 个 OpenMP 子树超订」，
        // 但默认路径（CFG.overlap 关闭）是 `else computeSqrt();` —— 它在
        // **主线程**、且 bs 已结束后执行。flint_bridge_suspend_threads() 改的是
        // 调用线程 TLS 的 _flint_num_workers，于是主线程的 2 个 worker 被永久
        // 关掉且无人恢复：之后 mul / div / str 全部退化成单线程。
        // 实测 1000 万位：div 132→51ms、mul 81→51ms、str 423→304ms。
        // 只有真正与 bs 重叠的 ovTh 独立线程才需要挂起（见下）。
        auto p0_ = clk::now();
        if (g_powGmp) {
            __gmpz_ui_pow_ui(tgt, 10UL, (unsigned long)(2 * digits));
            __gmpz_mul_ui(tgt, tgt, 10005UL);
        } else {
            pow_hybrid(tgt, 5UL, (unsigned long)(2 * digits));
            __gmpz_mul_ui(tgt, tgt, 10005UL);
            __gmpz_mul_2exp(tgt, tgt, (unsigned long)(2 * digits));
        }
        auto p1_ = clk::now();
        if (g_useFlint) flint_mpz_sqrt(sq, tgt); else __gmpz_sqrt(sq, tgt);
        auto s1_ = clk::now();
        tpow = msf(p0_, p1_); tsq = msf(p1_, s1_);
    };
    std::thread *ovTh = nullptr;
    if (CFG.overlap && threads > 1)
        // 与 bs 重叠时 2 核已被 OpenMP 子树占满：只在这个**独立线程**里挂起
        // FLINT worker（TLS，不影响主线程），避免 4 线程超订。
        // 2.6.0 实测重叠在 1 亿位只有 0.997x，故默认不启用，仅保留正确性。
        ovTh = new std::thread([&]() {
            flint_bridge_suspend_threads();
            computeSqrt();
        });

    int R = CFG.repeat;
    for (int r = 0; r < R; ++r) {
        auto t0 = clk::now();
        // 自动选择并行切入深度：让任务根的操作数规模降到 target bits。
    // 操作数规模 ≈ BPT·NTERMS / 2^D
    if (parDepth >= 0) CFG.parDepth = parDepth;
    else if (threads > 1) {
        // 2.5.0：去锁后重扫 1~7 全部深度发现，**粗粒度二分才是最优**。
        // 旧策略按「子树顶端操作数降到 3.5 Mbit」推出 pard=7（128 个 task），
        // 但那时 FLINT 乘法被全局锁串行化，只能靠细粒度 task 填满两核。
        // 去锁后大乘法本身就能并发，128 个 task 只剩创建/同步开销和带宽争抢。
        // 1 亿位实测：pard=1 23.14s vs pard=7 27.44s（1.186x）。
        int D;
        if (CFG.parBits > 0) {
            double ratio = (double)(BPT * NTERMS) / (double)CFG.parBits;
            D = (int)ceil(log2(ratio > 1 ? ratio : 1.0));
        } else {
            D = (int)ceil(log2((double)threads));   // 2 核 -> 1，4 核 -> 2
        }
        int maxDepth = 1; { int n = max(1, NTERMS / max(1, CFG.leaf)); while (n > 1) { n >>= 1; ++maxDepth; } }
        CFG.parDepth = min(D, maxDepth - 1);
        // 小规模不启动并行：子树太小，task 开销 > 收益
        if (NTERMS < 4096) CFG.parDepth = 0;
        if (CFG.verbose)
            cout << "  并行切入深度=" << CFG.parDepth << " (任务数 "
                 << (1LL << CFG.parDepth) << ", "
                 << (CFG.parBits > 0 ? "按 parbits" : "按核数二分") << ")" << endl;
    } else CFG.parDepth = -1;

    if (CFG.verbose && threads > 1)
        cout << "  生效并行深度 pard=" << CFG.parDepth << " (任务数 "
             << (CFG.parDepth > 0 ? (1LL << CFG.parDepth) : 1) << ")" << endl;

    // bs 期间挂起 FLINT 内部线程池，但**只在真的派了 OpenMP 子树任务时**：
    // 两棵子树已占满 2 核，再派生 FLINT worker 只会争抢带宽（实测 bs 慢 6~8%）。
    // 若 pard=0（整棵树串行），反而要保留线程池，让每次大乘法内部并行。
    const bool useOmp = (CFG.parDepth > 0 || (CFG.nodePar >= 3 && CFG.threads > 1));
    int savedWorkers = useOmp ? flint_bridge_suspend_threads() : 0;
    if (useOmp) {
        #pragma omp parallel num_threads(threads)
        #pragma omp single
        bs(0, NTERMS, 0, E0, false, P, Q, T);
    } else {
        bs(0, NTERMS, 0, E0, false, P, Q, T);
    }
    if (useOmp) flint_bridge_resume_threads(savedWorkers);
        auto t1 = clk::now();
        double d = msf(t0, t1);
        tbs += d; tbsMin = min(tbsMin, d); tbsMax = max(tbsMax, d);
    }
    tbs = tbsMin;   // 取最小：调度噪声只会让结果变慢

    if (getenv("PAI_DBG")) {
        cout << "[dbg] Q bits=" << (double)__gmpz_sizeinbase(Q, 2)
             << "  T bits=" << (double)__gmpz_sizeinbase(T, 2)
             << "  E0=" << E0 << endl;
    }
    // bs 一结束就释放池 —— 它是峰值内存的主要来源，收尾完全用不到
    auto pr0 = clk::now();
    if (pool) POOL.release();
    __gmpz_clear(P);            // 根层的 P 无人消费，立即释放
    auto pr1 = clk::now();
    double tpoolrel = msf(pr0, pr1);

    // 重叠模式下 join 独立线程；否则在主线程按原顺序执行（口径不变）。
    if (ovTh) { ovTh->join(); delete ovTh; }
    else computeSqrt();
    __gmpz_clear(ten); __gmpz_clear(tgt);   // 各 ~83MB（1亿位时），尽早还回去

    // π = (Q · 426880 · sqrtC) / T
    mpz_t num, pi;
    __gmpz_init(num); __gmpz_init(pi);
    auto u0 = clk::now();
    __gmpz_mul_ui(num, Q, 426880UL);
    auto u1 = clk::now();
    double tmului = msf(u0, u1);
    auto n0 = clk::now();
    mul_auto(num, num, sq);          // 此前用 GMP，未计入任何计时器
    auto n1 = clk::now();
    double tmul = msf(n0, n1);
    if (getenv("PAI_DBG")) {
        cout << "[dbg] num bits=" << (double)__gmpz_sizeinbase(num, 2)
             << "  sqrtC bits=" << (double)__gmpz_sizeinbase(sq, 2) << endl;
    }
    auto d0 = clk::now();
    if (g_useFlint) flint_mpz_tdiv_q(pi, num, T); else __gmpz_tdiv_q(pi, num, T);
    auto d1 = clk::now();
    double tdiv = msf(d0, d1);
    auto c0 = clk::now();
    __gmpz_clear(Q); __gmpz_clear(T); __gmpz_clear(sq); __gmpz_clear(num);
    auto c1 = clk::now();
    double tclear = msf(c0, c1);

    // 十进制转换：GMP 单线程 vs 自实现可并行分治
    auto g0 = clk::now();
    char *raw;
    size_t slen;
    if (CFG.dcstr) {
        // 2 路拆分 + 并行调用 GMP 的 mpz_get_str。
        // 关键：拆成两半后才调用 GMP，底层仍是最优实现；
        // 而两半位数相同 → 负载完美平衡（二进制分裂做不到这点）。
        // 成本：多一次 tdiv_qr（O(M(n))）+ 一次 10^m（O(M(n))）。
        // 收益：wall time 从 2·T(n/2) 降到 T(n/2)。
        slen = (size_t)__gmpz_sizeinbase(pi, 10);
        raw = (char *)malloc(slen + 1);
        raw[slen] = 0;
        if (CFG.dcstrT > 1 && slen > 200000) {
            long long m = (long long)slen >> 1;
            long long lenQ = (long long)slen - m;
            mpz_t pw, Q, R;
            __gmpz_init(pw); __gmpz_init(Q); __gmpz_init(R);
            __gmpz_ui_pow_ui(pw, 10UL, (unsigned long)m);
            __gmpz_tdiv_qr(Q, R, pi, pw);
            __gmpz_clear(pw); __gmpz_clear(pi);
            char *sQ = nullptr, *sR = nullptr;
            #pragma omp parallel num_threads(2)
            #pragma omp single
            {
                #pragma omp task shared(sQ) firstprivate(Q)
                sQ = (char *)__gmpz_get_str(nullptr, 10, Q);
                #pragma omp task shared(sR) firstprivate(R)
                sR = (char *)__gmpz_get_str(nullptr, 10, R);
                #pragma omp taskwait
            }
            __gmpz_clear(Q); __gmpz_clear(R);
            size_t lQ = strlen(sQ), lR = strlen(sR);
            // 防御：位数不符说明拆分逻辑有问题，直接回退
            if ((long long)lQ == lenQ && (long long)lR <= m) {
                memcpy(raw, sQ, lQ);
                memset(raw + lenQ, '0', (size_t)m - lR);
                memcpy(raw + lenQ + ((size_t)m - lR), sR, lR);
            } else {
                free(raw);
                raw = (char *)__gmpz_get_str(nullptr, 10, R);  // 占位，下面会重算
                free(raw);
                cerr << "[warn] 拆分位数不符，回退单线程" << endl;
                raw = nullptr;
            }
            free(sQ); free(sR);
            if (!raw) {
                // 重算：pi 已被 clear，只能报错退出
                cerr << "[fatal] 拆分失败且 pi 已释放" << endl;
                return 1;
            }
        } else {
            dc_str(pi, (long long)slen, raw, 0, false, CFG.dcstrT);
            __gmpz_clear(pi);
        }
        POW10.release();
    } else if (g_useFlint && CFG.dcstrF >= 2 && threads > 1) {
        // 实验：把 pi 按 10^m 拆成高/低两半，各用 FLINT radix 转换并并行。
        // 可行性依赖 default_decimal_ctx 为 __thread（源码本来就是
        // FLINT_TLS_PREFIX，我们的手工 config 漏了 FLINT_USES_TLS 才退化成全局，
        // 两个 task 并发写同一 ctx 会静默给出长度错乱的结果）。
        slen = (size_t)__gmpz_sizeinbase(pi, 10);
        raw = (char *)malloc(slen + 1);
        raw[slen] = 0;
        long long m = (long long)slen >> 1;
        long long lenQ = (long long)slen - m;
        mpz_t pw, Qh, Rl;
        __gmpz_init(pw); __gmpz_init(Qh); __gmpz_init(Rl);
        pow_hybrid(pw, 5UL, (unsigned long)m);
        __gmpz_mul_2exp(pw, pw, (unsigned long)m);   // 10^m = 5^m · 2^m
        // GMP __gmpz_tdiv_qr 在 2000 万位要 422 ms，比两路 radix 并行本身
        // (450 ms) 还贵。改用 FLINT 的 FFT 除法求商 + 一次乘法减法求余数。
        // 注：2.7.0 起 dcstrf 默认关闭（FLINT 内部线程池更优），此路径保留为实验开关。
        if (g_useFlint) {
            mpz_t qpw; __gmpz_init(qpw);
            flint_mpz_tdiv_q(Qh, pi, pw);
            mul_auto(qpw, Qh, pw);
            __gmpz_sub(Rl, pi, qpw);
            __gmpz_clear(qpw);
        } else {
            __gmpz_tdiv_qr(Qh, Rl, pi, pw);
        }
        __gmpz_clear(pw); __gmpz_clear(pi);
        char *sQ = nullptr, *sR = nullptr;
        int qn = Qh->_mp_size, rn = Rl->_mp_size;
        mp_limb_t *qd = Qh->_mp_d, *rd = Rl->_mp_d;
        #pragma omp parallel num_threads(2)
        #pragma omp single
        {
            #pragma omp task shared(sQ) firstprivate(qd, qn)
            sQ = flint_bridge_get_str(nullptr, 10, qd, (mp_size_t)qn);
            #pragma omp task shared(sR) firstprivate(rd, rn)
            sR = flint_bridge_get_str(nullptr, 10, rd, (mp_size_t)rn);
            #pragma omp taskwait
        }
        __gmpz_clear(Qh); __gmpz_clear(Rl);
        size_t lQ = strlen(sQ), lR = strlen(sR);
        if ((long long)lQ == lenQ && (long long)lR <= m) {
            memcpy(raw, sQ, lQ);
            memset(raw + lenQ, '0', (size_t)m - lR);
            memcpy(raw + lenQ + ((size_t)m - lR), sR, lR);
        } else {
            free(raw); raw = nullptr; free(sQ); free(sR);
            cerr << "[fatal] radix 拆分位数不符 (lQ=" << lQ << " 期望 "
                 << lenQ << ", lR=" << lR << " <= " << m << ")" << endl;
            return 2;
        }
        free(sQ); free(sR);
    } else if (g_useFlint) {
        // FLINT radix 模块：FFT 加速的十进制转换（仅 base 10）
        int psz = pi->_mp_size;
        size_t xn = (size_t)(psz < 0 ? -psz : psz);
        raw = flint_bridge_get_str(nullptr, 10, pi->_mp_d, (mp_size_t)xn);
        slen = strlen(raw);
    } else {
        raw = (char *)__gmpz_get_str(nullptr, 10, pi);
        slen = strlen(raw);
    }
    auto g1 = clk::now();
    double tstr = msf(g0, g1);

    double total = msf(t0, g1);

    // ---- 隐藏开销审计：所有不属于任何阶段计时器的部分 ----
    if (CFG.verbose) {
        double sum = tbs + tsq + tmul + tdiv + tstr + tpow + tmului;
        cout << "  [hidden] POOL.build=" << tpoolbuild
             << "  POOL.release+clearP=" << tpoolrel
             << "  mul_ui(Q,426880)=" << tmului
             << "  clear(Q,T,sq,num)=" << tclear << " ms" << endl;
        cout << "  [hidden] 已计时阶段合计=" << sum
             << " ms  TOTAL=" << total
             << " ms  未覆盖=" << total - sum << " ms ("
             << 100.0*(total-sum)/total << "%)" << endl;
    }

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double peakMB = ru.ru_maxrss / 1024.0;

    // 库调用模式：静音所有 stdout，避免干扰 Python 侧输出
    int pai_quiet = getenv("PAI_LIB_QUIET") != nullptr;
    std::ostringstream pai_sink;
    std::streambuf *pai_old = nullptr;
    if (pai_quiet) { pai_old = cout.rdbuf(pai_sink.rdbuf()); }

    const char *KNOWN = "3141592653589793238462643383279502884197169399375105820974944";
    bool ok = slen >= 61 && memcmp(raw, KNOWN, 61) == 0;

    if (CFG.verbose) {
        cout << fixed << setprecision(3);
        if (R > 1) cout << "  [bs min=" << tbsMin << " max=" << tbsMax << "] ";
        cout << "  bs=" << tbs << "ms sqrt=" << tsq << "ms div=" << tdiv
             << "ms mul=" << tmul << "ms str=" << tstr << "ms  | TOTAL=" << total << "ms" << endl;
        if (g_inst) cout << "  [mul] FLINT " << g_nF << "次 " << g_tF << "ms ("
                         << g_limbsF/1000 << "K limbs) / GMP " << g_nG << "次 "
                         << g_tG << "ms (" << g_limbsG/1000 << "K limbs)" << endl;
        if (g_inst) {
            cout << "  [depth] 深度  节点数   乘法次数   耗时ms   Σmax操作数(Mbit)  平均E(Mbit)" << endl;
            for (int d = 0; d < 40; ++d) if (g_dl[d].n > 0)
                cout << "          " << setw(4) << d << "  " << setw(7) << g_dl[d].n
                     << "  " << setw(9) << g_dl[d].n << "  " << setw(8) << fixed << setprecision(1) << g_dl[d].t
                     << "  " << setw(14) << fixed << setprecision(1) << g_dl[d].sumMax * 64 / 1e6
                     << "  " << setw(12) << fixed << setprecision(1) << g_dl[d].sumE / g_dl[d].n / 1e6 << endl;
        }
        if (g_inst) {
            cout << "  [trunc/depth] 深度  节点  平均Lq(Mbit)  平均s(Mbit)   s/Lq" << endl;
            for (int d = 0; d < 20; ++d) if (g_dnN[d] > 0)
                cout << "                " << setw(4) << d << "  " << setw(6) << g_dnN[d]
                     << "  " << setw(12) << fixed << setprecision(1) << g_dsLq[d]/g_dnN[d]/1e6
                     << "  " << setw(12) << fixed << setprecision(1) << g_dsS[d]/g_dnN[d]/1e6
                     << "  " << setw(7) << fixed << setprecision(1) << 100.0*g_dsS[d]/g_dsLq[d] << "%" << endl;
        }
        if (g_inst) cout << "  [pow] 10^(2d) 构造 = " << fixed << setprecision(1) << tpow << " ms" << endl;
        if (g_inst) cout << "  [tree] 叶子 " << g_nLeaf << " 个耗时 " << g_tLeaf
                         << " ms / 内部节点 " << g_nNode << " 个 (bs-leaf = "
                         << (tbs - g_tLeaf) << " ms)  最大 Lq=" << g_maxLq
                         << " Lt=" << g_maxLt << " bits" << endl;
        if (g_inst) cout << "  [trunc] 大节点 " << g_nNode << " 个: 平均 s=" << g_sumS/g_nNode
                         << " Lt=" << g_sumLt/g_nNode << " Lq=" << g_sumLq/g_nNode
                         << " (s/Lt=" << g_sumS/g_sumLt << ")" << endl;
        if (g_inst) cout << "  [split] P=" << g_tP << " Q=" << g_tQ
                         << " t1(Qr*Tl)=" << g_tT1 << " t2(Pl*Tr)=" << g_tT2 << " ms" << endl;
        cout << "  位数=" << slen << " 校验=" << (ok ? "OK" : "FAIL")
             << " 峰值RSS=" << fixed << setprecision(1) << peakMB << " MB" << endl;
    } else {
        cout << fixed << setprecision(3) << total << " " << (ok ? "OK" : "FAIL")
             << " " << fixed << setprecision(1) << peakMB << endl;
    }

    if (dump && outpath) {
        if (outpath[0] == '-' && outpath[1] == '\0') {
            // "--out=-"：直接写 C stdout。
            // 注意：--quiet 只重定向了 C++ 的 cout.rdbuf，不影响 C 的 FILE* stdout，
            // 因此这里不会被静音，也不产生日志文件 IO。
            fwrite(raw, 1, slen, stdout);
            if (!no_newline) fputc('\n', stdout);
            fflush(stdout);
        } else {
            FILE *fp = fopen(outpath, "w");
            if (!fp) { cerr << "[fatal] 无法写入 " << outpath << endl; return 2; }
            // 磁盘满 / 配额耗尽时 fwrite 可能只写一部分且 fclose 静默失败，
            // 旧版不查返回值 -> rc=0 但文件被截断。下游（pai Python 库）读到
            // 长度不符会把 flint 后端永久标记为 failed，后果远超一次失败。
            size_t nw = fwrite(raw, 1, slen, fp);
            // 2.8.2：--no-newline 时不写换行，nl 置 0（非 EOF）以复用下面的检查。
            int nl = no_newline ? 0 : fputc('\n', fp);
            int ff = fflush(fp);
            int fc = fclose(fp);
            if (nw != (size_t)slen || nl == EOF || ff != 0 || fc != 0) {
                cerr << "[fatal] 写入不完整 (" << nw << "/" << slen
                     << " 字节): " << outpath << endl;
                remove(outpath);   // 不留半成品，避免下游误读
                return 2;
            }
        }
    }
    // ---------- BBP 独立校验 ----------
    if (CFG.bbpm >= 0) {
        long long m = CFG.bbpm;
        cout << "\n[BBP 独立校验] 十六进制位置 m=" << m
             << "  (约对应十进制第 " << (long long)(m * 1.2041199826559248) << " 位)" << endl;
        auto b0 = clk::now();
        long double fb = bbp_frac(m);
        auto b1 = clk::now();
        long double fp_ = frac_from_pi(pi, m, digits);
        char hb[17], hp[17];
        hex_digits(fb, 12, hb);
        hex_digits(fp_, 12, hp);
        int same = 0;
        while (same < 12 && hb[same] == hp[same]) ++same;
        cout << "  BBP  独立算得 : " << hb << endl;
        cout << "  本程序结果    : " << hp << endl;
        cout << "  连续一致      : " << same << " / 12 位  -> "
             << (same >= 8 ? "OK ✓" : "FAIL ✗") << "   (BBP 耗时 "
             << fixed << setprecision(3) << msf(b0, b1) << " ms)" << endl;
        if (same < 8) ok = false;
    }

    if (pai_quiet) cout.rdbuf(pai_old);
    g_outLen = (long long)slen;
    g_outMs  = total;
    free(raw);
    return ok ? 0 : 1;
}

// ---------------- 共享库导出接口 ----------------
extern "C" int pai_compute(long long digits, const char *outpath,
                           double *p_ms, long long *p_len)
{
    g_outLen = 0; g_outMs = 0;
    // 参考 pai_main 的 OPTIMAL 配置：FLINT 全线替换 + 5^N 构造 + 桥接门槛 256
    // （2.8.0 起 flintmin=256、2.8.1 起 guard=64 也都是进程默认值；
    //  此处保留显式传参，避免默认值再被改动时静默漂移）
    char buf[64];
    snprintf(buf, sizeof(buf), "%lld", digits);
    std::string outopt = std::string("--out=") + outpath;
    char opt1[] = "pai";
    char opt2[] = "flint";
    char opt3[] = "flintmin=256";
    char opt4[] = "leaf=32";
    char opt5[] = "trunc=64";
    char opt6[] = "--quiet";
    char *argv[] = { opt1, buf, opt2, opt3, opt4, opt5, opt6,
                     (char *)outopt.c_str(), nullptr };
    int argc = 8;
    int rc = pai_main(argc, argv);
    if (p_ms)  *p_ms  = g_outMs;
    if (p_len) *p_len = g_outLen;
    return rc;
}

int main(int argc, char **argv) { return pai_main(argc, argv); }
