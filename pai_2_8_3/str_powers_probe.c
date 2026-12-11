/* 测量 FLINT radix 转换里 radix_powers_init 表的构造成本。
   对同一个 1 亿位十进制整数连续转换两次，比较首次/第二次；
   再用 -DCACHE_BIG 版（提高 RADIX_SET_MPN_CACHE_MAX_EXP）看第二次是否变快。 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "gmp.h"
#include "flint.h"
#include "mpn_extras.h"
#include "radix.h"

static double ms(struct timespec a,struct timespec b){
    return (b.tv_sec-a.tv_sec)*1e3+(b.tv_nsec-a.tv_nsec)/1e6;
}
extern char * flint_bridge_get_str(char*,int,const mp_limb_t*,mp_size_t);

int main(int argc,char**argv){
    const char *fn = argc>1?argv[1]:"/data/workspace/pi_100m.txt";
    int reps = argc>2?atoi(argv[2]):3;
    FILE *f=fopen(fn,"r");
    if(!f){perror("fopen");return 2;}
    size_t cap=110000000;char *buf=malloc(cap);
    size_t n=fread(buf,1,cap-1,f);buf[n]=0;fclose(f);
    /* 去掉换行 */
    while(n && (buf[n-1]=='\n'||buf[n-1]=='\r')) buf[--n]=0;
    mpz_t x;__gmpz_init(x);
    if(__gmpz_set_str(x,buf,10)){fprintf(stderr,"set_str failed\n");return 2;}
    size_t xn=(size_t)(x->_mp_size<0?-x->_mp_size:x->_mp_size);
    printf("输入十进制位数=%zu  limbs=%zu (%.1f Mbit)\n",n,xn,xn*64/1e6);
    free(buf);

    struct timespec t0,t1;
    double best1=0,best2=0;
    for(int k=0;k<reps;k++){
        clock_gettime(CLOCK_MONOTONIC,&t0);
        char *s1=flint_bridge_get_str(NULL,10,x->_mp_d,(mp_size_t)xn);
        clock_gettime(CLOCK_MONOTONIC,&t1);
        double d1=ms(t0,t1);if(!best1||d1<best1)best1=d1;
        clock_gettime(CLOCK_MONOTONIC,&t0);
        char *s2=flint_bridge_get_str(NULL,10,x->_mp_d,(mp_size_t)xn);
        clock_gettime(CLOCK_MONOTONIC,&t1);
        double d2=ms(t0,t1);if(!best2||d2<best2)best2=d2;
        if(k==0)printf("首结果长度=%zu 与前60位一致=%d\n",strlen(s1),
                       strncmp(s1,"3141592653589793238462643383279502884197169399375105820974944",60)==0);
        if(strcmp(s1,s2)){fprintf(stderr,"两次结果不一致!\n");return 3;}
        free(s1);free(s2);
    }
    printf("第1次=%8.2f ms  第2次=%8.2f ms  差=%8.2f ms (%.1f%%)\n",
           best1,best2,best1-best2,100.0*(best1-best2)/best1);
    __gmpz_clear(x);
    return 0;
}
