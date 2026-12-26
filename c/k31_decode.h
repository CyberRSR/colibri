/* Small MXFP4 batches inside k3_wave's output blocks. quant.h supplies
 * mx4_scale and hsum256. The caller already distributes blocks over workers. */
#ifndef K31_DECODE_H
#define K31_DECODE_H

/* Kept in the binary so benchmark and packaging scripts cannot accidentally
 * run an r27 matrix against an older host executable. */
#if defined(__GNUC__)
static const char k31_r27_dense_rows_marker[] __attribute__((used)) = "K3_R27_DENSE_ROWS_8";
#endif

#if defined(__AVX2__) && defined(__FMA__)
/* The scalar scan accepts only values strictly above floor, skips NaNs
 * and takes the first equal score. Reduce values first, then locate the
 * first match in input order. The second operand of MAXPS wins on NaN. */
static inline int k31_best_score(const float *v, int n, float floor_score){
    __m256 a=_mm256_set1_ps(floor_score), b=a;
    int i=0;
    for(;i+16<=n;i+=16){
        a=_mm256_max_ps(_mm256_loadu_ps(v+i),a);
        b=_mm256_max_ps(_mm256_loadu_ps(v+i+8),b);
    }
    a=_mm256_max_ps(a,b);
    __m128 m=_mm_max_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
    m=_mm_max_ps(m,_mm_movehl_ps(m,m));
    float best=_mm_cvtss_f32(_mm_max_ss(m,_mm_shuffle_ps(m,m,1)));
    for(;i<n;i++) if(v[i]>best) best=v[i];
    if(!(best>floor_score)) return -1;
    const __m256 target=_mm256_set1_ps(best);
    for(i=0;i+8<=n;i+=8){
        unsigned mask=(unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v+i),target,_CMP_EQ_OQ));
        if(mask) return i+__builtin_ctz(mask);
    }
    for(;i<n;i++) if(v[i]==best) return i;
    return -1;
}

/* Dense int4, groups of 64. Use each decoded vector for the actual
 * verification rows and preserve matmul_i4_grouped's eight FMA lanes,
 * reduction tree and group order. The row count is constant per call.
 *
 * The generic path fills 8 lanes by repeating the final input row.
 * Specialize for the real count and schedule 16 outputs per task. */
static inline __attribute__((always_inline)) void k31_i4_rows(
        float *y, const float *x, const uint8_t *q, const float *sc,
        int I, int O, int o, int n){
    const int ng=I/64;
    const __m128i mask=_mm_set1_epi8(15);
    const __m256i offset=_mm256_set1_epi32(8);
    const uint8_t *w=q+(size_t)o*(I/2);
    const float *scale=sc+(size_t)o*ng;
    float sum[8]={0};
    for(int g=0;g<ng;g++){
        __m256 acc[8];
        for(int r=0;r<n;r++) acc[r]=_mm256_setzero_ps();
        for(int i=g*64;i<g*64+64;i+=16){
            const __m128i p=_mm_loadl_epi64((const __m128i *)(w+i/2));
            const __m128i nib=_mm_and_si128(_mm_unpacklo_epi8(p,_mm_srli_epi16(p,4)),mask);
            const __m256 lo=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(nib),offset));
            const __m256 hi=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(nib,8)),offset));
            for(int r=0;r<n;r++){
                const float *xr=x+(size_t)r*I+i;
                acc[r]=_mm256_fmadd_ps(_mm256_loadu_ps(xr),lo,acc[r]);
                acc[r]=_mm256_fmadd_ps(_mm256_loadu_ps(xr+8),hi,acc[r]);
            }
        }
        for(int r=0;r<n;r++) sum[r]=fmaf(hsum256(acc[r]),scale[g],sum[r]);
    }
    for(int r=0;r<n;r++) y[(size_t)r*O+o]=sum[r];
}

static void k31_i4_decode(float *y, const float *x, const uint8_t *q, const float *sc, int n, int I, int O){
    #pragma omp parallel for schedule(dynamic,16)
    for(int o=0;o<O;o++){
        switch(n){
        case 1: k31_i4_rows(y,x,q,sc,I,O,o,1); break;
        case 2: k31_i4_rows(y,x,q,sc,I,O,o,2); break;
        case 3: k31_i4_rows(y,x,q,sc,I,O,o,3); break;
        case 4: k31_i4_rows(y,x,q,sc,I,O,o,4); break;
        case 5: k31_i4_rows(y,x,q,sc,I,O,o,5); break;
        case 6: k31_i4_rows(y,x,q,sc,I,O,o,6); break;
        case 7: k31_i4_rows(y,x,q,sc,I,O,o,7); break;
        case 8: k31_i4_rows(y,x,q,sc,I,O,o,8); break;
        }
    }
}

static inline __m256i k31_unpack32(const uint8_t *w){
    const __m128i lut=_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m256i table=_mm256_broadcastsi128_si256(lut);
    /* Each word's low byte contains the even code. Shift its high
     * nibble into the adjacent byte to get the odd code. The VBMI
     * index uses five bits, so repeat the 16 entries in both halves. */
    const __m256i b=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)w));
    const __m256i codes=_mm256_or_si256(b,_mm256_slli_epi16(b,4));
#if defined(__AVX512VBMI__) && defined(__AVX512VL__)
    return _mm256_permutexvar_epi8(codes,table);
#else
    return _mm256_shuffle_epi8(table,_mm256_and_si256(codes,_mm256_set1_epi8(15)));
#endif
}

/* Preserve the eight integer lanes and each lane's FMA order in
 * matmul_mxfp4_i8_pre. One scale per 32 weights, activations in [-127,127].
 * No eight-row padding and no nested OpenMP launch. */
static inline __attribute__((always_inline)) void k31_dot_rows(
        float *y, int stride, const int8_t *xq, const float *xs,
        const uint8_t *packed, const uint8_t *scale, int I, int rows, int n){
    const int ng=I/32;
    for(int o=0;o<rows;o++){
        const uint8_t *w=packed+(size_t)o*(I/2), *sc=scale+(size_t)o*ng;
        __m256 acc[8];
        for(int r=0;r<n;r++) acc[r]=_mm256_setzero_ps();
        for(int g=0;g<ng;g++){
            const __m256i v=k31_unpack32(w+16*g), av=_mm256_abs_epi8(v);
            const float sw=mx4_scale(sc[g])*0.5f;
            for(int r=0;r<n;r++){
                const __m256i x=_mm256_loadu_si256((const __m256i *)(xq+(size_t)r*I+32*g));
                const __m256i sx=_mm256_sign_epi8(x,v);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                const __m256i dot=_mm256_dpbusd_epi32(_mm256_setzero_si256(),av,sx);
#else
                const __m256i dot=_mm256_madd_epi16(_mm256_maddubs_epi16(av,sx),_mm256_set1_epi16(1));
#endif
                acc[r]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dot),_mm256_set1_ps(sw*xs[(size_t)r*ng+g]),acc[r]);
            }
        }
        for(int r=0;r<n;r++) y[(size_t)r*stride+o]=hsum256(acc[r]);
    }
}

static void k31_block_a(float *y, int stride, const int8_t *xq, const float *xs,
                      const uint8_t *w, const uint8_t *sc, int n, int I, int rows){
#define K31_ROWS(N) case N: k31_dot_rows(y,stride,xq,xs,w,sc,I,rows,N); break
    switch(n){
        K31_ROWS(1); K31_ROWS(2); K31_ROWS(3); K31_ROWS(4);
        K31_ROWS(5); K31_ROWS(6); K31_ROWS(7); K31_ROWS(8);
    }
#undef K31_ROWS
}

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#define K31_ZEN4_KERNELS 1
#include "k31_zen4.h"
#endif

/* The old kernel handles every portable build, all tails and larger batches. */
static void k31_block(float *y,int stride,const int8_t *xq,const float *xs,
                      const uint8_t *w,const uint8_t *sc,int n,int I,int rows){
#ifdef K31_ZEN4_KERNELS
    if(k31_variant=='J'&&n>=3&&n<=8&&!(rows&1)){
#define K34_PAIR(N) case N: k31_zmm(y,stride,xq,xs,w,sc,I,rows,N); return
        switch(n){
            K34_PAIR(3); K34_PAIR(4); K34_PAIR(5);
            K34_PAIR(6); K34_PAIR(7); K34_PAIR(8);
        }
#undef K34_PAIR
    }
    if(k31_variant!='A' && k31_variant!='F' && n<=2){
        if(k31_variant=='K'&&I<=3584&&!(rows&1)){
            if(n==1) k34_bias(y,stride,xq,xs,w,sc,I,rows,1);
            else k34_bias(y,stride,xq,xs,w,sc,I,rows,2);
            return;
        }
        int used=k31_zen4_block(y,stride,xq,xs,w,sc,n,I,rows,k31_variant>='J'?'I':k31_variant);
        if(used==rows) return;
        w+=(size_t)used*(I/2); sc+=(size_t)used*(I/32); y+=used; rows-=used;
    }
#endif
    k31_block_a(y,stride,xq,xs,w,sc,n,I,rows);
}

static void k31_gate_up(float *yg,float *yu,const int8_t *xq,const float *xs,
                        const uint8_t *wg,const uint8_t *sg,const uint8_t *wu,const uint8_t *su,
                        int n,int I,int rows){
#ifdef K31_ZEN4_KERNELS
    if(k31_variant=='F'&&n<=2){
        if(n==1) k31_paired(yg,yu,rows,xq,xs,wg,sg,wu,su,I,rows,1,2,1);
        else     k31_paired(yg,yu,rows,xq,xs,wg,sg,wu,su,I,rows,2,2,1);
        return;
    }
#endif
    k31_block(yg,rows,xq,xs,wg,sg,n,I,rows);
    k31_block(yu,rows,xq,xs,wu,su,n,I,rows);
}
#endif
#endif
