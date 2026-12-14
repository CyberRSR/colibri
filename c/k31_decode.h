/* Small MXFP4 batches inside k3_wave's output blocks. quant.h supplies
 * mx4_scale and hsum256. The caller already distributes blocks over workers. */
#ifndef K31_DECODE_H
#define K31_DECODE_H

#if defined(__AVX2__) && defined(__FMA__)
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

static void k31_block(float *y, int stride, const int8_t *xq, const float *xs,
                      const uint8_t *w, const uint8_t *sc, int n, int I, int rows){
#define K31_ROWS(N) case N: k31_dot_rows(y,stride,xq,xs,w,sc,I,rows,N); break
    switch(n){
        K31_ROWS(1); K31_ROWS(2); K31_ROWS(3); K31_ROWS(4);
        K31_ROWS(5); K31_ROWS(6); K31_ROWS(7); K31_ROWS(8);
    }
#undef K31_ROWS
}
#endif
#endif
