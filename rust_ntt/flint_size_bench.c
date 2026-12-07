/* bs 不规则尺寸基准：GMP mpn_mul vs FLINT mpn_ctx_mpn_mul
 * 用法: ./flint_size_bench <an> <bn>   (64-bit limbs, 要求 an>=bn)
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "gmp.h"
extern void flint_bridge_init(void);
extern void flint_bridge_clear(void);
extern void flint_bridge_mul(mp_limb_t*, const mp_limb_t*, mp_size_t,
                             const mp_limb_t*, mp_size_t);
static double now_ms(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
  return t.tv_sec*1e3+t.tv_nsec/1e6;}
int main(int argc,char**argv){
  if(argc<3){fprintf(stderr,"usage: %s an bn\n",argv[0]);return 2;}
  long an=atol(argv[1]), bn=atol(argv[2]);
  if(an<bn){long t=an;an=bn;bn=t;}
  mp_limb_t *a=malloc(an*8),*b=malloc(bn*8);
  mp_limb_t *rg=calloc(an+bn,8),*rf=calloc(an+bn,8);
  uint64_t x=88172645463325252ULL;
  for(long i=0;i<an;i++){x^=x<<13;x^=x>>7;x^=x<<17;a[i]=x;}
  for(long i=0;i<bn;i++){x^=x<<13;x^=x>>7;x^=x<<17;b[i]=x;}
  a[an-1]|=(mp_limb_t)1<<63; b[bn-1]|=(mp_limb_t)1<<63;
  flint_bridge_init();
  double bg=0,bf=0;
  for(int k=0;k<3;k++){
    memset(rg,0,(an+bn)*8);double t=now_ms();mpn_mul(rg,a,an,b,bn);double d=now_ms()-t;
    if(!bg||d<bg)bg=d;
    memset(rf,0,(an+bn)*8);t=now_ms();flint_bridge_mul(rf,a,an,b,bn);d=now_ms()-t;
    if(!bf||d<bf)bf=d;
  }
  int ok=memcmp(rg,rf,(an+bn)*8)==0;
  printf("SIZE %ld %ld gmp=%.3f flint=%.3f ratio=%.3f %s\n",
         an,bn,bg,bf,bg/bf,ok?"OK":"FAIL");
  flint_bridge_clear();
  free(a);free(b);free(rg);free(rf);
  return ok?0:1;
}
