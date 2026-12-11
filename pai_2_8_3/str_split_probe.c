/* 把 flint_mpn_get_str 拆成三段精确计时：
   radix_set_mpn_need_alloc / radix_set_mpn（含 powers 表 + 分治）
   radix_get_str_decimal（纯 O(n) 十进制串生成） */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "gmp.h"
#include "flint.h"
#include "mpn_extras.h"
#include "radix.h"

extern int __gmpz_set_str(void*,const char*,int);
extern char * flint_bridge_get_str(char*,int,const mp_limb_t*,mp_size_t);
extern char * flint_mpn_get_str(char*,int,const mp_limb_t*,mp_size_t,int);
extern radix_struct * get_default_decimal_ctx(void);
static double ms(struct timespec a,struct timespec b){
    return (b.tv_sec-a.tv_sec)*1e3+(b.tv_nsec-a.tv_nsec)/1e6;
}
extern void flint_bridge_set_threads(int);
extern void flint_bridge_init(void);

int main(int argc,char**argv){
    const char*fn=argc>1?argv[1]:"/data/workspace/pi_100m.txt";
    int T=argc>2?atoi(argv[2]):1;
    int reps=argc>3?atoi(argv[3]):2;
    if(T>1) flint_bridge_set_threads(T);
    FILE*f=fopen(fn,"r");if(!f){perror("fopen");return 2;}
    size_t cap=110000000;char*buf=malloc(cap);
    size_t n=fread(buf,1,cap-1,f);buf[n]=0;fclose(f);
    while(n&&(buf[n-1]=='\n'||buf[n-1]=='\r'))buf[--n]=0;
    mpz_t x;__gmpz_init(x);__gmpz_set_str(x,buf,10);
    size_t xn=(size_t)(x->_mp_size<0?-x->_mp_size:x->_mp_size);
    free(buf);
    printf("T=%d 输入 %zu 位 / %zu limbs (%.1f Mbit)\n",T,n,xn,xn*64/1e6);
    fprintf(stderr,"[dbg] after set_str\n");

    fprintf(stderr,"[dbg] before get_default_decimal_ctx\n");
    radix_struct *radix=get_default_decimal_ctx();
    fprintf(stderr,"[dbg] ctx=%p\n",(void*)radix);
    slong alloc=radix_set_mpn_need_alloc((slong)xn,radix);
    fprintf(stderr,"[dbg] alloc=%ld\n",(long)alloc);
    nn_ptr t=flint_malloc(alloc*sizeof(ulong));
    struct timespec a,b,c;double bSet=0,bStr=0,bTot=0;
    fprintf(stderr,"[dbg] before warmup\n");
    char *ref=flint_bridge_get_str(NULL,10,x->_mp_d,(mp_size_t)xn);
    fprintf(stderr,"[dbg] warmup done ref=%p len=%zu\n",(void*)ref,ref?strlen(ref):0);
    free(ref);
    for(int k=0;k<reps;k++){
        clock_gettime(CLOCK_MONOTONIC,&a);
        slong dl=radix_set_mpn(t,x->_mp_d,(slong)xn,radix);
        clock_gettime(CLOCK_MONOTONIC,&b);
        char*s=radix_get_str_decimal(NULL,t,dl,0,radix);
        clock_gettime(CLOCK_MONOTONIC,&c);
        double d1=ms(a,b),d2=ms(b,c),dt=ms(a,c);
        if(!bSet||d1<bSet)bSet=d1;
        if(!bStr||d2<bStr)bStr=d2;
        if(!bTot||dt<bTot)bTot=dt;
        if(k==0)printf("串长度=%zu 前60一致=%d\n",strlen(s),
            strncmp(s,"3141592653589793238462643383279502884197169399375105820974944",60)==0);
        free(s);
    }
    printf("radix_set_mpn=%8.2f ms (%5.1f%%)  radix_get_str_decimal=%8.2f ms (%5.1f%%)  合计=%8.2f ms\n",
           bSet,100*bSet/bTot,bStr,100*bStr/bTot,bTot);
    flint_free(t);__gmpz_clear(x);
    return 0;
}
