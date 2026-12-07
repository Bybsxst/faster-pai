/* 与 Rust NTT 用同一份输入做 mpn_mul 对比：
 *   GMP  mpn_mul  /  FLINT mpn_ctx_mpn_mul(经 flint_bridge_mul)
 * 输入为 /tmp/rust_ntt_{a,b}.hex（大端 hex），结果写 /tmp/gmp_result.hex。
 * 编译： gcc -O3 -march=native -std=c11 -I ../fakegmp -I ../flintq/flint-main/src \
 *          tri_bench.c ../libflintmini.a /usr/lib/x86_64-linux-gnu/libgmp.so.10 \
 *          -lpthread -fopenmp -lm -o tri_bench
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "gmp.h"

extern void flint_bridge_init(void);
extern void flint_bridge_set_threads(int);
extern void flint_bridge_clear(void);
extern void flint_bridge_mul(mp_limb_t *r, const mp_limb_t *a, mp_size_t an,
                             const mp_limb_t *b, mp_size_t bn);

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* 大端 hex → 小端 64-bit limb 数组 */
static mp_limb_t *parse_hex(const char *path, mp_size_t *out_n) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *s = malloc(sz + 1); fread(s, 1, sz, f); fclose(f);
    s[sz] = 0;
    while (sz > 0 && (s[sz-1] == '\n' || s[sz-1] == '\r' || s[sz-1] == ' ')) s[--sz] = 0;
    long i = sz; mp_size_t n = 0;
    while (i > 0) { n++; i -= 16; if (i < 0) i = 0; }
    mp_limb_t *v = calloc(n ? n : 1, sizeof(mp_limb_t));
    i = sz; mp_size_t k = 0;
    while (i > 0) {
        long start = i - 16 > 0 ? i - 16 : 0;
        uint64_t x = 0;
        for (long j = start; j < i; j++) x = (x << 4) | (uint64_t)hexval(s[j]);
        v[k++] = (mp_limb_t)x;
        i = start;
    }
    free(s);
    /* 去掉高位零 limb */
    while (n > 1 && v[n-1] == 0) n--;
    *out_n = n;
    return v;
}

static void write_hex(const char *path, const mp_limb_t *r, mp_size_t n) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    int started = 0;
    for (mp_size_t i = n; i-- > 0; ) {
        if (!started) {
            if (r[i] == 0) continue;
            fprintf(f, "%lx", (unsigned long)r[i]); started = 1;
        } else fprintf(f, "%016lx", (unsigned long)r[i]);
    }
    if (!started) fprintf(f, "0");
    fprintf(f, "\n");
    fclose(f);
}

static int cmp_hex(const char *pa, const char *pb) {
    FILE *fa = fopen(pa, "r"), *fb = fopen(pb, "r");
    if (!fa || !fb) return -1;
    fseek(fa, 0, SEEK_END); long na = ftell(fa); fseek(fa, 0, SEEK_SET);
    fseek(fb, 0, SEEK_END); long nb = ftell(fb); fseek(fb, 0, SEEK_SET);
    char *a = malloc(na+1), *b = malloc(nb+1);
    fread(a, 1, na, fa); fread(b, 1, nb, fb);
    a[na]=0; b[nb]=0;
    /* 去空白，前导 0 归一化 */
    while (na && (a[na-1]=='\n'||a[na-1]=='\r'||a[na-1]==' ')) a[--na]=0;
    while (nb && (b[nb-1]=='\n'||b[nb-1]=='\r'||b[nb-1]==' ')) b[--nb]=0;
    char *sa = a, *sb = b;
    while (*sa == '0') sa++;
    while (*sb == '0') sb++;
    int r = strcmp(sa, sb);
    free(a); free(b); fclose(fa); fclose(fb);
    return r;
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    mp_size_t an, bn;
    mp_limb_t *a = parse_hex("/tmp/rust_ntt_a.hex", &an);
    mp_limb_t *b = parse_hex("/tmp/rust_ntt_b.hex", &bn);
    mp_size_t rn = an + bn;
    mp_limb_t *rg = calloc(rn, sizeof(mp_limb_t));
    mp_limb_t *rf = calloc(rn, sizeof(mp_limb_t));
    printf("输入: an=%ld bn=%ld limbs (64-bit) → 操作数 %.2f Mbit, 乘积 %.2f Mbit\n",
           (long)an, (long)bn, an*64.0/1e6, rn*64.0/1e6);

    /* GMP */
    double best_g = 0;
    for (int k = 0; k < 3; k++) {
        memset(rg, 0, rn*sizeof(mp_limb_t));
        double t = now_ms(); mpn_mul(rg, a, an, b, bn); double d = now_ms() - t;
        if (best_g == 0 || d < best_g) best_g = d;
    }
    write_hex("/tmp/gmp_result.hex", rg, rn);
    printf("GMP  mpn_mul        : %8.2f ms\n", best_g);

    /* FLINT */
    flint_bridge_init();
    flint_bridge_set_threads(1);
    double best_f = 0;
    for (int k = 0; k < 3; k++) {
        memset(rf, 0, rn*sizeof(mp_limb_t));
        double t = now_ms(); flint_bridge_mul(rf, a, an, b, bn); double d = now_ms() - t;
        if (best_f == 0 || d < best_f) best_f = d;
    }
    write_hex("/tmp/flint_result.hex", rf, rn);
    printf("FLINT mpn_ctx_mul   : %8.2f ms   (GMP/FLINT = %.2fx)\n", best_f, best_g/best_f);
    printf("GMP vs FLINT 结果一致: %s\n", memcmp(rg, rf, rn*sizeof(mp_limb_t)) ? "FAIL ✗" : "OK ✓");

    /* 与 Rust 结果比对 */
    int c1 = cmp_hex("/tmp/gmp_result.hex", "/tmp/rust_ntt_result.hex");
    int c2 = cmp_hex("/tmp/flint_result.hex", "/tmp/rust_ntt_result.hex");
    printf("Rust NTT vs GMP 结果一致: %s\n", c1 == 0 ? "OK ✓" : "FAIL ✗");
    printf("Rust NTT vs FLINT 一致  : %s\n", c2 == 0 ? "OK ✓" : "FAIL ✗");
    flint_bridge_clear();
    return (c1 == 0 && c2 == 0) ? 0 : 1;
}
