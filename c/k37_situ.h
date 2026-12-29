/* K3.1 tile16 CPU activation. Keep the two divisions and the product
 * order of situf_. Other builds and unselected paths use situf_ directly. */
#ifndef K37_SITU_H
#define K37_SITU_H
#if defined(K31_ZEN4_KERNELS) && defined(EXP_F8)
#define K37_SITU8 1

/* Eight lanes of k3_exact.h's tanh. Evaluate expm1(2*abs(x)) in double
 * to avoid cancellation near zero. As in exp_f8, let the original library
 * decide any rounding boundary. Restore the sign, including -0. */
static inline __m256 k37_tanh8(__m256 x){
    const __m256 sign=_mm256_and_ps(x,_mm256_set1_ps(-0.0f));
    __m256 a=_mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f),x),_mm256_set1_ps(20));
    const __m512d z=_mm512_cvtps_pd(_mm256_add_ps(a,a));
    const __m512d shift=_mm512_set1_pd(0x1.8p52);
    __m512d t=_mm512_fmadd_pd(z,_mm512_set1_pd(0x1.71547652b82fep0),shift);
    __m512d n=_mm512_sub_pd(t,shift);
    __m512d r=_mm512_fnmadd_pd(n,_mm512_set1_pd(0x1.62e42fefa39efp-1),z);
    r=_mm512_fnmadd_pd(n,_mm512_set1_pd(0x1.abc9e3b39803fp-56),r);
    __m512d q=_mm512_set1_pd(1.0/1307674368000.0);
#define K37_TERM(f) q=_mm512_fmadd_pd(q,r,_mm512_set1_pd(1.0/(f)))
    K37_TERM(87178291200.0); K37_TERM(6227020800.0); K37_TERM(479001600.0);
    K37_TERM(39916800.0); K37_TERM(3628800.0); K37_TERM(362880.0);
    K37_TERM(40320.0); K37_TERM(5040.0); K37_TERM(720.0); K37_TERM(120.0);
    K37_TERM(24.0); K37_TERM(6.0); K37_TERM(2.0); K37_TERM(1.0);
#undef K37_TERM
    __m512d em=_mm512_mul_pd(r,q);
    __m512d p=_mm512_castsi512_pd(_mm512_slli_epi64(
            _mm512_add_epi64(_mm512_castpd_si512(t),_mm512_set1_epi64(1023)),52));
    em=_mm512_fmadd_pd(p,em,_mm512_sub_pd(p,_mm512_set1_pd(1.0)));
    __m512d y=_mm512_div_pd(em,_mm512_add_pd(em,_mm512_set1_pd(2.0)));
    const __m512d d=_mm512_set1_pd(0x1p-44);
    __m256 lo=_mm512_cvtpd_ps(_mm512_fnmadd_pd(y,d,y));
    __m256 hi=_mm512_cvtpd_ps(_mm512_fmadd_pd(y,d,y));
    unsigned fix=_mm256_cmp_ps_mask(lo,hi,_CMP_NEQ_UQ)|_mm256_cmp_ps_mask(x,x,_CMP_UNORD_Q);
    __m256 v=_mm256_or_ps(lo,sign);
    if(__builtin_expect(fix!=0,0)){
        float src[8],out[8];
        _mm256_storeu_ps(src,x);
        _mm256_storeu_ps(out,v);
        for(;fix;fix&=fix-1){
            int i=__builtin_ctz(fix);
            out[i]=tanhf(src[i]);
        }
        v=_mm256_loadu_ps(out);
    }
    return v;
}

static inline __m256 k37_situ8(__m256 gate,__m256 up,float b1,float b2){
    __m256 a=_mm256_set1_ps(b1),b=_mm256_set1_ps(b2),one=_mm256_set1_ps(1.0f);
    __m256 v=k37_tanh8(_mm256_div_ps(gate,a));
    __m256 w=k37_tanh8(_mm256_div_ps(up,b));
    __m256 e=exp_f8(_mm256_xor_ps(gate,_mm256_set1_ps(-0.0f)));
    __m256 s=_mm256_div_ps(one,_mm256_add_ps(one,e));
    v=_mm256_mul_ps(_mm256_mul_ps(a,v),s);
    return _mm256_mul_ps(_mm256_mul_ps(v,b),w);
}
static void k37_activate(float *dst,const float *g,const float *u,int len,float b1,float b2){
    int i=0;
    for(;i+8<=len;i+=8){
        __m256 gate=_mm256_loadu_ps(g+i),up=_mm256_loadu_ps(u+i);
        _mm256_storeu_ps(dst+i,k37_situ8(gate,up,b1,b2));
    }
    for(;i<len;i++) dst[i]=situf_(g[i],u[i],b1,b2);
}
#endif
#endif
