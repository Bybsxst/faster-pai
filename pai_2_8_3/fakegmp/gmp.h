/* ============================================================
 * gmp.h —— 手工构造的最小 GMP 头文件
 *
 * 沙盒无 libgmp-dev、无法 git clone，但系统自带 libgmp.so.10。
 * GMP 导出符号带 __gmpn_ / __gmpz_ 前缀（libtool 历史约定），
 * 官方 gmp.h 用 `#define mpn_xxx __gmpn_xxx` 做映射。
 * 这里复刻该机制，只声明 FLINT 实际用到的符号。
 * __mpz_struct 布局与 x86-64 实测一致（16 字节）。
 * ============================================================ */
#ifndef __GMP_H__
#define __GMP_H__

#include <stddef.h>

/* ---- 基础类型 ---- */
typedef unsigned long int  mp_limb_t;
typedef long int           mp_size_t;
typedef unsigned long int  mp_bitcnt_t;
typedef mp_limb_t         *mp_ptr;
typedef const mp_limb_t   *mp_srcptr;
typedef long int           mp_exp_t;

#define GMP_LIMB_BITS  64
#define GMP_NAIL_BITS  0
#define __GNU_MP_VERSION            6
#define __GNU_MP_VERSION_MINOR      2
#define __GNU_MP_VERSION_PATCHLEVEL 1
#define GMP_NUMB_BITS  64
#define GMP_NUMB_MASK  (~(mp_limb_t) 0)
#define GMP_LIMB_MAX   (~(mp_limb_t) 0)

/* ---- mpz ---- */
typedef struct { int _mp_alloc; int _mp_size; mp_limb_t *_mp_d; } __mpz_struct;
typedef __mpz_struct  mpz_t[1];
typedef __mpz_struct *mpz_ptr;
typedef const __mpz_struct *mpz_srcptr;

/* ---- mpq / mpf / randstate（FLINT 头文件可能引用） ---- */
typedef struct { __mpz_struct _mp_num; __mpz_struct _mp_den; } __mpq_struct;
typedef __mpq_struct mpq_t[1];
typedef struct { int _mp_prec; int _mp_size; mp_exp_t _mp_exp; mp_limb_t *_mp_d; } __mpf_struct;
typedef __mpf_struct mpf_t[1];
typedef struct { mp_limb_t *_mp_p; int _mp_nsegs; size_t _mp_dsize;
                 mp_limb_t _mp_freed_vals, _mp_dc; } __gmp_randstate_struct;
typedef __gmp_randstate_struct gmp_randstate_t[1];

#ifdef __cplusplus
extern "C" {
#endif

/* GMP 官方头的核心机制：公开名 → __gmp*_ 内部符号 */
#define mpn_add             __gmpn_add
#define mpn_add_1           __gmpn_add_1
#define mpn_add_n           __gmpn_add_n
#define mpn_add_n_sub_n     __gmpn_add_n_sub_n
#define mpn_add_nc          __gmpn_add_nc
#define mpn_addlsh1_n       __gmpn_addlsh1_n
#define mpn_addlsh1_n_ip1   __gmpn_addlsh1_n_ip1
#define mpn_addlsh2_n       __gmpn_addlsh2_n
#define mpn_addlsh_n        __gmpn_addlsh_n
#define mpn_addmul_1        __gmpn_addmul_1
#define mpn_addmul_2        __gmpn_addmul_2
#define mpn_and_n           __gmpn_and_n
#define mpn_andn_n          __gmpn_andn_n
#define mpn_cmp             __gmpn_cmp
#define mpn_com             __gmpn_com
#define mpn_copyi           __gmpn_copyi
#define mpn_copyd           __gmpn_copyd
#define mpn_divexact        __gmpn_divexact
#define mpn_divexact_1      __gmpn_divexact_1
#define mpn_divexact_by3    __gmpn_divexact_by3
#define mpn_divrem          __gmpn_divrem
#define mpn_divrem_1        __gmpn_divrem_1
#define mpn_divrem_2        __gmpn_divrem_2
#define mpn_gcd             __gmpn_gcd
#define mpn_gcdext          __gmpn_gcdext
#define mpn_invert          __gmpn_invert
#define mpn_invert_3by2     __gmpn_invert_3by2
#define mpn_invert_limb     __gmpn_invert_limb
#define mpn_ior_n           __gmpn_ior_n
#define mpn_iorn_n          __gmpn_iorn_n
#define mpn_lshift          __gmpn_lshift
#define mpn_lshiftc         __gmpn_lshiftc
#define mpn_mod_1           __gmpn_mod_1
#define mpn_mod_34lsub1     __gmpn_mod_34lsub1
#define mpn_modexact_1_odd  __gmpn_modexact_1_odd
#define mpn_mul             __gmpn_mul
#define mpn_mul_1           __gmpn_mul_1
#define mpn_mul_1c          __gmpn_mul_1c
#define mpn_mul_2           __gmpn_mul_2
#define mpn_mul_basecase    __gmpn_mul_basecase
#define mpn_mul_n           __gmpn_mul_n
#define mpn_mullow_basecase __gmpn_mullow_basecase
#define mpn_mullow_n        __gmpn_mullow_n
#define mpn_nand_n          __gmpn_nand_n
#define mpn_nior_n          __gmpn_nior_n
#define mpn_neg             __gmpn_neg
#define mpn_popcount        __gmpn_popcount
#define mpn_pow_1           __gmpn_pow_1
#define mpn_random          __gmpn_random
#define mpn_random2         __gmpn_random2
#define mpn_rshift          __gmpn_rshift
#define mpn_scan0           __gmpn_scan0
#define mpn_scan1           __gmpn_scan1
#define mpn_sec_mul         __gmpn_sec_mul
#define mpn_sqr             __gmpn_sqr
#define mpn_sqr_basecase    __gmpn_sqr_basecase
#define mpn_sqrlo           __gmpn_sqrlo
#define mpn_sqrlo_basecase  __gmpn_sqrlo_basecase
#define mpn_sub             __gmpn_sub
#define mpn_sub_1           __gmpn_sub_1
#define mpn_sub_n           __gmpn_sub_n
#define mpn_sub_nc          __gmpn_sub_nc
#define mpn_sublsh1_n       __gmpn_sublsh1_n
#define mpn_submul_1        __gmpn_submul_1
#define mpn_tdiv_qr         __gmpn_tdiv_qr
#define mpn_zero            __gmpn_zero
#define mpn_zero_p          __gmpn_zero_p

/* ---- mpn 原型 ---- */
mp_limb_t  mpn_add(mp_ptr, mp_srcptr, mp_size_t, mp_srcptr, mp_size_t);
mp_limb_t  mpn_add_1(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t  mpn_add_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_add_n_sub_n(mp_ptr, mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_add_nc(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t  mpn_addlsh1_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_addlsh1_n_ip1(mp_ptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_addlsh2_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_addlsh_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t, unsigned int);
mp_limb_t  mpn_addmul_1(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t  mpn_addmul_2(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t *);
void       mpn_and_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
void       mpn_andn_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
int        mpn_cmp(mp_srcptr, mp_srcptr, mp_size_t);
void       mpn_com(mp_ptr, mp_srcptr, mp_size_t);
void       mpn_copyi(mp_ptr, mp_srcptr, mp_size_t);
void       mpn_copyd(mp_ptr, mp_srcptr, mp_size_t);
void       mpn_divexact(mp_ptr, mp_srcptr, mp_size_t, mp_srcptr, mp_size_t);
mp_limb_t  mpn_divexact_1(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t  mpn_divexact_by3(mp_ptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_divrem(mp_ptr, mp_size_t, mp_ptr, mp_size_t, mp_srcptr, mp_size_t);
mp_limb_t  mpn_divrem_1(mp_ptr, mp_size_t, mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t  mpn_divrem_2(mp_ptr, mp_size_t, mp_ptr, mp_size_t, mp_srcptr);
mp_size_t  mpn_gcd(mp_ptr, mp_ptr, mp_size_t, mp_ptr, mp_size_t);
mp_size_t  mpn_gcdext(mp_ptr, mp_ptr, mp_ptr, mp_ptr, mp_size_t, mp_ptr, mp_size_t);
void       mpn_invert(mp_ptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_invert_3by2(mp_limb_t, mp_limb_t);
mp_limb_t  mpn_invert_limb(mp_limb_t);
void       mpn_ior_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
void       mpn_iorn_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_lshift(mp_ptr, mp_srcptr, mp_size_t, unsigned int);
mp_limb_t  mpn_lshiftc(mp_ptr, mp_srcptr, mp_size_t, unsigned int);
mp_limb_t  mpn_mod_1(mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t  mpn_mod_34lsub1(mp_srcptr, mp_size_t);
mp_limb_t  mpn_modexact_1_odd(mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t  mpn_mul(mp_ptr, mp_srcptr, mp_size_t, mp_srcptr, mp_size_t);
mp_limb_t  mpn_mul_1(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t);
void       mpn_mul_1c(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t, mp_limb_t);
void       mpn_mul_2(mp_ptr, mp_srcptr, mp_size_t, mp_srcptr);
void       mpn_mul_basecase(mp_ptr, mp_srcptr, mp_size_t, mp_srcptr, mp_size_t);
void       mpn_mul_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
void       mpn_mullow_basecase(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
void       mpn_mullow_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
void       mpn_nand_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
void       mpn_nior_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_neg(mp_ptr, mp_srcptr, mp_size_t);
mp_bitcnt_t mpn_popcount(mp_srcptr, mp_size_t);
void       mpn_pow_1(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t, mp_ptr);
void       mpn_random(mp_ptr, mp_size_t);
void       mpn_random2(mp_ptr, mp_size_t);
mp_limb_t  mpn_rshift(mp_ptr, mp_srcptr, mp_size_t, unsigned int);
mp_bitcnt_t mpn_scan0(mp_srcptr, mp_bitcnt_t);
mp_bitcnt_t mpn_scan1(mp_srcptr, mp_bitcnt_t);
void       mpn_sec_mul(mp_ptr, mp_srcptr, mp_size_t, mp_srcptr, mp_size_t, mp_ptr);
void       mpn_sqr(mp_ptr, mp_srcptr, mp_size_t);
void       mpn_sqr_basecase(mp_ptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_sqrlo(mp_ptr, mp_srcptr, mp_size_t);
void       mpn_sqrlo_basecase(mp_ptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_sub(mp_ptr, mp_srcptr, mp_size_t, mp_srcptr, mp_size_t);
mp_limb_t  mpn_sub_1(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t  mpn_sub_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_sub_nc(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t  mpn_sublsh1_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t  mpn_submul_1(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t);
void       mpn_tdiv_qr(mp_ptr, mp_ptr, mp_size_t, mp_srcptr, mp_size_t, mp_srcptr, mp_size_t);
void       mpn_zero(mp_ptr, mp_size_t);
int        mpn_zero_p(mp_srcptr, mp_size_t);

/* ---- mpz ---- */
#define mpz_add         __gmpz_add
#define mpz_clear       __gmpz_clear
#define mpz_cmp         __gmpz_cmp
#define mpz_divisible_p __gmpz_divisible_p
#define mpz_get_ui      __gmpz_get_ui
#define mpz_init        __gmpz_init
#define mpz_init_set_ui __gmpz_init_set_ui
#define mpz_mul         __gmpz_mul
#define mpz_mul_2exp    __gmpz_mul_2exp
#define mpz_neg         __gmpz_neg
#define mpz_set         __gmpz_set
#define mpz_set_ui      __gmpz_set_ui
#define mpz_get_str     __gmpz_get_str
#define mpz_realloc     __gmpz_realloc
#define mpz_size        __gmpz_size
#define mpz_sizeinbase  __gmpz_sizeinbase
#define mpz_sub         __gmpz_sub
#define mpz_sub_ui      __gmpz_sub_ui
#define mpz_tdiv_q      __gmpz_tdiv_q
#define mpz_tdiv_q_ui   __gmpz_tdiv_q_ui
#define mpz_tdiv_r      __gmpz_tdiv_r
#define mpz_tdiv_qr     __gmpz_tdiv_qr

void         mpz_add(mpz_ptr, mpz_srcptr, mpz_srcptr);
void         mpz_clear(mpz_ptr);
int          mpz_cmp(mpz_srcptr, mpz_srcptr);
int          mpz_divisible_p(mpz_srcptr, mpz_srcptr);
unsigned long mpz_get_ui(mpz_srcptr);
void         mpz_init(mpz_ptr);
void         mpz_init_set_ui(mpz_ptr, unsigned long);
void         mpz_mul(mpz_ptr, mpz_srcptr, mpz_srcptr);
void         mpz_mul_2exp(mpz_ptr, mpz_srcptr, unsigned long);
void         mpz_neg(mpz_ptr, mpz_srcptr);
void         mpz_set(mpz_ptr, mpz_srcptr);
void         mpz_set_ui(mpz_ptr, unsigned long);
char *       mpz_get_str(char *, int, mpz_srcptr);
void *       mpz_realloc(mpz_ptr, mp_size_t);
size_t       mpz_size(mpz_srcptr);
size_t       mpz_sizeinbase(mpz_srcptr, int);
void         mpz_sub(mpz_ptr, mpz_srcptr, mpz_srcptr);
void         mpz_sub_ui(mpz_ptr, mpz_srcptr, unsigned long);
void         mpz_tdiv_q(mpz_ptr, mpz_srcptr, mpz_srcptr);
unsigned long mpz_tdiv_q_ui(mpz_ptr, mpz_srcptr, unsigned long);
void         mpz_tdiv_r(mpz_ptr, mpz_srcptr, mpz_srcptr);
void         mpz_tdiv_qr(mpz_ptr, mpz_ptr, mpz_srcptr, mpz_srcptr);

#ifdef __cplusplus
}
#endif
#endif /* __GMP_H__ */
