/* ============================================================
 * flint_bridge.c —— 把 FLINT fft_small 的乘法桥接到 GMP 工作流
 *
 * 为什么需要 C 文件：FLINT 的头文件在 C++ 下会与 stdatomic 冲突
 * （_Atomic 在 C++ 里不是类型），所以桥接层必须用 C 编译。
 *
 * 对外只暴露一个 C 符号：
 *     void flint_bridge_mul(mp_limb_t *r, const mp_limb_t *a, mp_size_t an,
 *                           const mp_limb_t *b, mp_size_t bn);
 * 语义与 mpn_mul 一致：r 需预分配 an+bn 个 limb。
 *
 * 编译：
 *   gcc -O3 -march=native -std=c11 -I flintq/flint-main/src -I fakegmp \
 *       -c flint_bridge.c -o fo/flint_bridge.o
 * ============================================================ */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif
#include "gmp.h"
#include "flint.h"
#include "mpn_extras.h"
#include "nmod.h"
#include "fft_small.h"
#include "radix.h"

/* FLINT 默认素数：50 位、p-1 的 2-adic 赋值为 44 */
#define FLINT_BRIDGE_PRIME UWORD(0x0003f00000000001)

/* 全局上下文。FLINT fft_small 非线程安全，并行时由调用方
 * （pi_flint.cpp 的 omp critical(flint_mul)）串行化访问。 */
static __thread mpn_ctx_t g_ctx;
static __thread int g_ctx_ready = 0;

/* 低于此规模走 GMP mpn_mul（实测 66 Kbit 时 FLINT 仅 1.75x，
   而小乘法 GMP 手写汇编 + 无上下文开销更划算） */
#define FLINT_BRIDGE_MIN_LIMBS 256

void flint_bridge_set_threads(int n)
{
    if (n > 0)
        flint_set_num_threads(n);
}

/* 只改调用线程的 _flint_num_workers（TLS），不动 global_thread_pool。
   bs 阶段由 OpenMP 占满 2 核，若主线程的 FLINT 线程池也开着，
   根节点的几个大乘法会再派生 worker 抢带宽（实测 bs +6~8%）。
   挂起后 bs 保持单线程 FLINT；收尾 sqrt/div/mul/str 再恢复并行。 */
int flint_bridge_suspend_threads(void)
{
    return flint_set_num_workers(0);
}

void flint_bridge_resume_threads(int n)
{
    flint_reset_num_workers(n);
}

void flint_bridge_init(void)
{
    if (!g_ctx_ready)
    {
        mpn_ctx_init(g_ctx, FLINT_BRIDGE_PRIME);
        g_ctx_ready = 1;
    }
}

void flint_bridge_mul_range(unsigned long *z, unsigned long lo, unsigned long hi,
                            const unsigned long *a, unsigned long an,
                            const unsigned long *b, unsigned long bn)
{
    if (!g_ctx_ready)
        flint_bridge_init();
    _mpn_ctx_mpn_mul_range(g_ctx, z, lo, hi, a, an, b, bn);
}

/* FLINT 的 FFT 加速十进制转换（radix 模块，仅 base 10，xn>=1400） */
char * flint_bridge_get_str(char *res, int base, const mp_limb_t *x, mp_size_t xn)
{
    if (!g_ctx_ready)
        flint_bridge_init();
    return flint_mpn_get_str(res, base, (mp_srcptr) x, xn, 0);
}

void flint_bridge_clear(void)
{
    if (g_ctx_ready)
    {
        mpn_ctx_clear(g_ctx);
        g_ctx_ready = 0;
    }
}

void flint_bridge_mul(mp_limb_t *r, const mp_limb_t *a, mp_size_t an,
                                    const mp_limb_t *b, mp_size_t bn)
{
    if (an < FLINT_BRIDGE_MIN_LIMBS || bn < FLINT_BRIDGE_MIN_LIMBS)
    {
        /*
         * GMP 的 mpn_mul 要求 an >= bn（第二操作数不得更长）；违反时结果错误
         * 且不报错。实测：二进制分裂里 t1 = Qr·Tl 等操作经常 an < bn，
         * 在 flintmin=512 下会静默多出 22 位十进制数字。
         * 乘法可交换，故直接交换两操作数即可安全绕过该约束。
         */
        if (an < bn)
        {
            const mp_limb_t * t = a; a = b; b = t;
            mp_size_t tn = an; an = bn; bn = tn;
        }
        mpn_mul(r, a, an, b, bn);
        return;
    }
    if (!g_ctx_ready)
        flint_bridge_init();
    mpn_ctx_mpn_mul(g_ctx, (ulong *) r, (const ulong *) a, (ulong) an,
                                        (const ulong *) b, (ulong) bn);
}

/* ------------------------------------------------------------------
 * 共享前向变换的双乘法：r1 = a·b, r2 = a·c
 *
 * 独立做两次卷积需要 2×(2 正变换 + 1 逆变换) = 6 次变换；
 * 共享 a 的正变换后是 3 正 + 2 逆 = 5 次，理论省 1/6。
 *
 * 返回 1 成功，0 表示 plan 创建失败（调用方应回退到两次独立乘法）。
 * ------------------------------------------------------------------ */
int flint_bridge_mul2_shared(ulong * r1, const ulong * a, ulong an,
                             const ulong * b, ulong bn,
                             ulong * r2, const ulong * c, ulong cn)
{
    fft_small_plan_t P;
    fft_small_op_t Xa, Xb, Xc, Z1, Z2;
    ulong an_max = an;
    ulong bn_max = FLINT_MAX(bn, cn);
    ulong nslots;

    if (!g_ctx_ready)
        flint_bridge_init();

    if (an < (ulong) FLINT_BRIDGE_MIN_LIMBS || bn_max < (ulong) FLINT_BRIDGE_MIN_LIMBS)
        return 0;

    /* hi = 最长输出；terms = 1（单个乘积，无累加）→ 无需 signed */
    if (!fft_small_plan_init_mpn_window(P, g_ctx, an_max, bn_max, 1, 0,
                                        0, an_max + bn_max))
        return 0;

    nslots = fft_small_plan_mpn_nslots(P, an_max, bn_max);

    fft_small_op_init(Xa, P);
    fft_small_op_init(Xb, P);
    fft_small_op_init(Xc, P);
    fft_small_op_init(Z1, P);
    fft_small_op_init(Z2, P);

    fft_small_fft_mpn(Xa, a, an, P);
    fft_small_fft_mpn(Xb, b, bn, P);
    fft_small_fft_mpn(Xc, c, cn, P);

    fft_small_op_mul(Z1, Xa, Xb, P);
    fft_small_op_mul(Z2, Xa, Xc, P);

    {
        ulong e1 = n_cdiv((an + bn) * FLINT_BITS, P->bits);
        ulong e2 = n_cdiv((an + cn) * FLINT_BITS, P->bits);
        fft_small_ifft_trunc(Z1, nslots, e1, NULL, P);
        fft_small_export_mpn(r1, an + bn, Z1, P);

        fft_small_ifft_trunc(Z2, nslots, e2, NULL, P);
        fft_small_export_mpn(r2, an + cn, Z2, P);
    }

    fft_small_op_clear(Z2);
    fft_small_op_clear(Z1);
    fft_small_op_clear(Xc);
    fft_small_op_clear(Xb);
    fft_small_op_clear(Xa);
    fft_small_plan_clear(P);

    return 1;
}

/* 只做 plan 创建 + op 分配/释放，不做任何变换 —— 用于测量建表开销占比 */
double flint_bridge_plan_overhead(ulong an, ulong bn)
{
    fft_small_plan_t P;
    fft_small_op_t Xa, Xb, Xc, Z1, Z2;
    if (!g_ctx_ready) flint_bridge_init();

    /* 用单调时钟，避免依赖外部计时工具 */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (!fft_small_plan_init_mpn_window(P, g_ctx, an, bn, 1, 0, 0, an + bn))
        return -1.0;
    fft_small_op_init(Xa, P); fft_small_op_init(Xb, P);
    fft_small_op_init(Xc, P); fft_small_op_init(Z1, P); fft_small_op_init(Z2, P);
    fft_small_op_clear(Z2); fft_small_op_clear(Z1);
    fft_small_op_clear(Xc); fft_small_op_clear(Xb); fft_small_op_clear(Xa);
    fft_small_plan_clear(P);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
}
