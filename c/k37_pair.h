/* K3.1 Pro full tile16 only. The input row and its eight VNNI
 * corrections are shared by all experts that route to this token.
 * The down input and its corrections are published by the gate task. */
#ifndef K37_PAIR_H
#define K37_PAIR_H
typedef struct {
    const int *pos;
    const int8_t *q;
    const float *sc;
    const int32_t *bias;
    int32_t *down;
} K37Inputs;

#ifdef K37_SITU8
static inline void k37_correct(int32_t *dst,const int8_t *x,int groups){
    for(int i=0;i<groups;i++){
        __m256i a=_mm256_loadu_si256((const __m256i *)(x+32*i));
        __m256i b=_mm256_dpbusd_epi32(_mm256_setzero_si256(),_mm256_set1_epi8(12),a);
        _mm256_storeu_si256((__m256i *)(dst+8*i),_mm256_sub_epi32(_mm256_setzero_si256(),b));
    }
}

typedef struct {
    const int8_t *q;
    const float *sc;
    const int32_t *bias;
} K37Row;

static inline __m512 k37_reduce(__m512 *a){
    for(int j=4;j;j/=2) for(int k=0;k<j;k++) a[k]=_mm512_add_ps(a[k],a[k+j]);
    return a[0];
}

/* Compile four fixed shapes. S=1 uses eight accumulators. S=2 reuses
 * both permutes of the same packed cache line for sixteen accumulators.
 * Each output advances through the groups in native order. */
static inline __attribute__((always_inline)) void k37_dot16(
        __m512 *out,const K37Row *in,const uint8_t *t,int groups,int n){
    const __m512i table=_mm512_broadcast_i32x4(
        _mm_setr_epi8(12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0));
    __m512 acc[2][8];
    for(int r=0;r<n;r++) for(int k=0;k<8;k++) acc[r][k]=_mm512_setzero_ps();
    for(int g=0;g<groups;g++){
        __m128i e=_mm_loadu_si128((const __m128i *)(t+groups*256+16*g));
        __m512 sw=_mm512_mul_ps(_mm512_set1_ps(.5f),
                _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(e),23)));
        __m512 scale[2];
        for(int r=0;r<n;r++) scale[r]=_mm512_mul_ps(sw,_mm512_set1_ps(in[r].sc[g]));
        #pragma GCC unroll 4
        for(int k=0;k<4;k++){
            __m512i packed=_mm512_loadu_si512(t+256*g+64*k);
            __m512i lo=_mm512_permutexvar_epi8(packed,table);
            __m512i hi=_mm512_permutexvar_epi8(_mm512_srli_epi16(packed,4),table);
            for(int r=0;r<n;r++) for(int h=0;h<2;h++){
                int j=k+4*h,word;
                memcpy(&word,in[r].q+32*g+4*j,4);
                __m512i v=_mm512_dpbusd_epi32(_mm512_set1_epi32(in[r].bias[8*g+j]),
                                              h?hi:lo,_mm512_set1_epi32(word));
                acc[r][j]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v),scale[r],acc[r][j]);
            }
        }
    }
    for(int r=0;r<n;r++) out[r]=k37_reduce(acc[r]);
}

/* Only one complete quantization group of activated values is materialized.
 * No gate or up array spanning the entire output block is needed. */
static inline __attribute__((always_inline)) void k37_gate_pair(
        const K37Inputs *src,int first,const uint8_t *t,int rows,int offset,
        int8_t *gq,float *gs,float b1,float b2,int n){
    enum { LT=3584,MI=3072,G=LT/32,T=G*16*17 };
    K37Row x[2];
    for(int r=0;r<n;r++){
        int i=src->pos[first+r];
        x[r]=(K37Row){src->q+i*LT,src->sc+i*G,src->bias+i*G*8};
    }
    for(int o=0;o<rows;o+=32){
        float active[2][32];
        for(int half=0;half<32;half+=16,t+=2*T){
            __m512 gate[2],up[2];
            k37_dot16(gate,x,t,G,n);
            k37_dot16(up,x,t+T,G,n);
            for(int r=0;r<n;r++){
                __m256 a=k37_situ8(_mm512_castps512_ps256(gate[r]),_mm512_castps512_ps256(up[r]),b1,b2);
                __m256 b=k37_situ8(_mm512_extractf32x8_ps(gate[r],1),_mm512_extractf32x8_ps(up[r],1),b1,b2);
                _mm256_storeu_ps(active[r]+half,a);
                _mm256_storeu_ps(active[r]+half+8,b);
            }
        }
        for(int r=0;r<n;r++){
            size_t at=(size_t)(first+r)*MI+offset+o;
            mxfp4_qx(active[r],1,32,gq+at,gs+at/32);
            k37_correct(src->down+at/4,gq+at,1);
        }
    }
}

static inline __attribute__((always_inline)) void k37_down_pair(
        float *y,const int8_t *gq,const float *gs,const int32_t *bias,
        const uint8_t *t,int rows,int n){
    enum { LT=3584,MI=3072,G=MI/32,T=G*16*17 };
    K37Row x[2];
    for(int r=0;r<n;r++) x[r]=(K37Row){gq+r*MI,gs+r*G,bias+r*G*8};
    for(int o=0;o<rows;o+=16,t+=T){
        __m512 out[2];
        k37_dot16(out,x,t,G,n);
        for(int r=0;r<n;r++) _mm512_storeu_ps(y+r*LT+o,out[r]);
    }
}

#define K37_FIXED(N) \
static __attribute__((noinline)) void k37_gate_s##N(const K37Inputs *src,int first, \
        const uint8_t *t,int rows,int offset,int8_t *gq,float *gs,float b1,float b2){ \
    k37_gate_pair(src,first,t,rows,offset,gq,gs,b1,b2,N); \
} \
static __attribute__((noinline)) void k37_down_s##N(float *y,const int8_t *gq,const float *gs, \
        const int32_t *bias,const uint8_t *t,int rows){ \
    k37_down_pair(y,gq,gs,bias,t,rows,N); \
}
K37_FIXED(1)
K37_FIXED(2)
#undef K37_FIXED

static inline int k37_pair_enabled(int rows){
    return (k37_fast&16)&&(rows==1||rows==2)&&k36_bias(rows);
}
#endif
#endif
