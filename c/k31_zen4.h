/* Kimi K3.1 MXFP4 experiments. Called by k31_decode.h for the dominant
 * one- and two-token experts. All variants retain the eight independent
 * sums and advance each output one group at a time in the original order. */
#ifndef K31_ZEN4_H
#define K31_ZEN4_H
static char k31_variant='A';

static inline __m256i k31_signed_dot(__m256i w,__m256i x){
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(),_mm256_abs_epi8(w),_mm256_sign_epi8(x,w));
}

/* B and C interleave two or four outputs. F pairs corresponding rows
 * from gate and up, with a single activation load per input and group. */
static inline __attribute__((always_inline)) void k31_paired(
        float *y,float *yu,int stride,const int8_t *xq,const float *xs,
        const uint8_t *w,const uint8_t *sc,const uint8_t *wu,const uint8_t *su,
        int I,int rows,int n,int count,int fused){
    const int ng=I/32, rb=I/2;
    for(int o=0;o<rows;o+=fused?1:count){
        __m256 acc[4][2];
        for(int k=0;k<count;k++) for(int r=0;r<n;r++) acc[k][r]=_mm256_setzero_ps();
        for(int g=0;g<ng;g++){
            __m256i x[2];
            for(int r=0;r<n;r++)
                x[r]=_mm256_loadu_si256((const __m256i *)(xq+(size_t)r*I+32*g));
            for(int k=0;k<count;k++){
                const int up=fused&&k;
                const size_t j=fused?o:o+k;
                const __m256i v=k31_unpack32((up?wu:w)+j*rb+16*g);
                const float sw=mx4_scale((up?su:sc)[j*ng+g])*0.5f;
                for(int r=0;r<n;r++){
                    const __m256 d=_mm256_cvtepi32_ps(k31_signed_dot(v,x[r]));
                    acc[k][r]=_mm256_fmadd_ps(d,_mm256_set1_ps(sw*xs[(size_t)r*ng+g]),acc[k][r]);
                }
            }
        }
        for(int k=0;k<count;k++) for(int r=0;r<n;r++)
            (fused&&k?yu:y)[(size_t)r*stride+o+(fused?0:k)]=hsum256(acc[k][r]);
    }
}

/* D keeps two different output rows in the two halves of one ZMM.
 * The activation is signed, in [-127,127]. A zero weight has zero magnitude. */
static inline __attribute__((always_inline)) void k31_zmm(
        float *y,int stride,const int8_t *xq,const float *xs,
        const uint8_t *w,const uint8_t *sc,int I,int rows,int n){
    const int ng=I/32, rb=I/2;
    const __m512i table=_mm512_broadcast_i32x4(
        _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    for(int o=0;o<rows;o+=2){
        __m512 acc[8];
        for(int r=0;r<n;r++) acc[r]=_mm512_setzero_ps();
        for(int g=0;g<ng;g++){
            const uint8_t *p=w+(size_t)o*rb+16*g;
            const __m256i packed=_mm256_loadu2_m128i((const __m128i *)(p+rb),(const __m128i *)p);
            const __m512i b=_mm512_cvtepu8_epi16(packed);
            const __m512i v=_mm512_permutexvar_epi8(_mm512_or_si512(b,_mm512_slli_epi16(b,4)),table);
            const __mmask64 neg=_mm512_movepi8_mask(v);
            const uint8_t *s=sc+(size_t)o*ng+g;
            const float lo=mx4_scale(s[0])*0.5f, hi=mx4_scale(s[ng])*0.5f;
            for(int r=0;r<n;r++){
                const __m256i x=_mm256_loadu_si256((const __m256i *)(xq+(size_t)r*I+32*g));
                const __m512i xx=_mm512_broadcast_i64x4(x);
                const __m512i sx=_mm512_mask_sub_epi8(xx,neg,_mm512_setzero_si512(),xx);
                const __m512i dot=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_abs_epi8(v),sx);
                const float scale=xs[(size_t)r*ng+g];
                const __m512 sv=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(lo*scale),_mm512_set1_ps(hi*scale));
                acc[r]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dot),sv,acc[r]);
            }
        }
        for(int r=0;r<n;r++){
            y[(size_t)r*stride+o]=hsum256(_mm512_castps512_ps256(acc[r]));
            y[(size_t)r*stride+o+1]=hsum256(_mm512_extractf32x8_ps(acc[r],1));
        }
    }
}

/* K. Compute the eight integer corrections once per activation group,
 * outside the output loop. The per-task table for two rows is <= 7 KiB.
 * The low and high halves remain independent output accumulators. */
static inline __attribute__((always_inline)) void k34_bias(
        float *y,int stride,const int8_t *xq,const float *xs,
        const uint8_t *w,const uint8_t *sc,int I,int rows,int n){
    const int ng=I/32,rb=I/2;
    const __m512i table=_mm512_broadcast_i32x4(
        _mm_setr_epi8(12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0));
    __m256i corr[2*112];
    for(int i=0;i<ng*n;i++){
        __m256i x=_mm256_loadu_si256((const __m256i *)(xq+32*i));
        corr[i]=_mm256_sub_epi32(_mm256_setzero_si256(),
            _mm256_dpbusd_epi32(_mm256_setzero_si256(),_mm256_set1_epi8(12),x));
    }
    for(int o=0;o<rows;o+=2){
        __m512 acc[2]={_mm512_setzero_ps(),_mm512_setzero_ps()};
        for(int g=0;g<ng;g++){
            const uint8_t *p=w+(size_t)o*rb+16*g,*s=sc+(size_t)o*ng+g;
            const __m512i z=_mm512_cvtepu8_epi16(_mm256_loadu2_m128i(
                (const __m128i *)(p+rb),(const __m128i *)p));
            const __m512i v=_mm512_permutexvar_epi8(_mm512_or_si512(z,_mm512_slli_epi16(z,4)),table);
            const float lo=mx4_scale(s[0])*0.5f,hi=mx4_scale(s[ng])*0.5f;
            for(int r=0;r<n;r++){
                int j=r*ng+g;
                const __m512i x=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(xq+32*j)));
                const __m512i dot=_mm512_dpbusd_epi32(_mm512_broadcast_i64x4(corr[j]),v,x);
                const __m512 scale=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(lo*xs[j]),_mm512_set1_ps(hi*xs[j]));
                acc[r]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dot),scale,acc[r]);
            }
        }
        for(int r=0;r<n;r++){
            y[(size_t)r*stride+o]=hsum256(_mm512_castps512_ps256(acc[r]));
            y[(size_t)r*stride+o+1]=hsum256(_mm512_extractf32x8_ps(acc[r],1));
        }
    }
}

/* E adds 12 to each LUT entry and subtracts 12*sum(x) independently in
 * each group of four bytes. G converts eight E8M0 scales in parallel.
 * Multiply by 0.5 after constructing the float, including 0 and 255. */
static inline __attribute__((always_inline)) void k31_scaled(
        float *y,int stride,const int8_t *xq,const float *xs,
        const uint8_t *w,const uint8_t *sc,int I,int rows,int n,int biased){
    const int ng=I/32;
    const __m256i lut=_mm256_broadcastsi128_si256(
        _mm_setr_epi8(12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0));
    for(int o=0;o<rows;o++){
        __m256 acc[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
        const uint8_t *s=sc+(size_t)o*ng;
        const uint8_t *p=w+(size_t)o*(I/2);
        for(int first=0;first<ng;first+=biased?1:8){
            __m256 sw;
            if(!biased){
                const __m256i e=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(s+first)));
                sw=_mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(e,23)),_mm256_set1_ps(0.5f));
            }
            for(int k=0;k<(biased?1:8);k++){
                const int g=first+k;
                __m256i v;
                if(biased){
                    const __m256i b=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p+g*16)));
                    v=_mm256_permutexvar_epi8(_mm256_or_si256(b,_mm256_slli_epi16(b,4)),lut);
                } else v=k31_unpack32(p+g*16);
                const __m256 ws=biased?_mm256_set1_ps(mx4_scale(s[g])*0.5f):
                    _mm256_permutevar8x32_ps(sw,_mm256_set1_epi32(k));
                for(int r=0;r<n;r++){
                    const __m256i x=_mm256_loadu_si256((const __m256i *)(xq+(size_t)r*I+32*g));
                    __m256i dot;
                    if(biased){
                        const __m256i zero=_mm256_setzero_si256();
                        const __m256i corr=_mm256_dpbusd_epi32(zero,_mm256_set1_epi8(12),x);
                        dot=_mm256_sub_epi32(_mm256_dpbusd_epi32(zero,v,x),corr);
                    } else dot=k31_signed_dot(v,x);
                    const __m256 scale=_mm256_mul_ps(ws,_mm256_set1_ps(xs[(size_t)r*ng+g]));
                    acc[r]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dot),scale,acc[r]);
                }
            }
        }
        for(int r=0;r<n;r++) y[(size_t)r*stride+o]=hsum256(acc[r]);
    }
}

/* H. Reuse an activation and its exact signed correction across four
 * output rows. Each ZMM contains two independent sets of eight lanes.
 * The nibble LUT stores 2*weight+12, so DPBUSD can consume x unchanged. */
static inline __attribute__((always_inline)) void k32_four(
        float *y,int stride,const int8_t *xq,const float *xs,
        const uint8_t *w,const uint8_t *sc,int I,int rows,int n){
    const int ng=I/32,rb=I/2;
    const __m512i table=_mm512_broadcast_i32x4(
        _mm_setr_epi8(12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0));
    for(int o=0;o<rows;o+=4){
        __m512 acc[2][2];
        for(int p=0;p<2;p++) for(int r=0;r<n;r++) acc[p][r]=_mm512_setzero_ps();
        for(int g=0;g<ng;g++){
            __m512i xx[2],bias[2];
            for(int r=0;r<n;r++){
                const __m256i x=_mm256_loadu_si256((const __m256i *)(xq+(size_t)r*I+g*32));
                const __m256i c=_mm256_dpbusd_epi32(_mm256_setzero_si256(),_mm256_set1_epi8(12),x);
                xx[r]=_mm512_broadcast_i64x4(x);
                bias[r]=_mm512_broadcast_i64x4(_mm256_sub_epi32(_mm256_setzero_si256(),c));
            }
            for(int p=0;p<2;p++){
                size_t j=o+2*p;
                const uint8_t *q=w+j*rb+16*g,*s=sc+j*ng+g;
                const __m256i packed=_mm256_loadu2_m128i((const __m128i *)(q+rb),(const __m128i *)q);
                const __m512i z=_mm512_cvtepu8_epi16(packed);
                const __m512i v=_mm512_permutexvar_epi8(_mm512_or_si512(z,_mm512_slli_epi16(z,4)),table);
                const float lo=mx4_scale(s[0])*0.5f,hi=mx4_scale(s[ng])*0.5f;
                for(int r=0;r<n;r++){
                    const __m512i dot=_mm512_dpbusd_epi32(bias[r],v,xx[r]);
                    const float x=xs[(size_t)r*ng+g];
                    const __m512 scale=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(lo*x),_mm512_set1_ps(hi*x));
                    acc[p][r]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dot),scale,acc[p][r]);
                }
            }
        }
        for(int p=0;p<2;p++) for(int r=0;r<n;r++){
            float *out=y+(size_t)r*stride+o+2*p;
            out[0]=hsum256(_mm512_castps512_ps256(acc[p][r]));
            out[1]=hsum256(_mm512_extractf32x8_ps(acc[p][r],1));
        }
    }
}

/* Preserve the router's 32 independent lanes and its exact halving tree.
 * Each output row reads the BF16 matrix once even for 5..8 inputs. */
static inline __attribute__((always_inline)) void k32_route_rows(
        float *out,const float *x,const uint16_t *w,int D,int E,int n){
    __m512 a[8],b[8];
    for(int r=0;r<n;r++) a[r]=b[r]=_mm512_setzero_ps();
    for(int i=0;i<D;i+=32){
        __m512 lo=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256((const __m256i *)(w+i))),16));
        __m512 hi=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256((const __m256i *)(w+i+16))),16));
        for(int r=0;r<n;r++){
            const float *v=x+(size_t)r*D+i;
            a[r]=_mm512_fmadd_ps(_mm512_loadu_ps(v),lo,a[r]);
            b[r]=_mm512_fmadd_ps(_mm512_loadu_ps(v+16),hi,b[r]);
        }
    }
    for(int r=0;r<n;r++){
        __m512 ab=_mm512_add_ps(a[r],b[r]);
        __m256 h=_mm256_add_ps(_mm512_castps512_ps256(ab),_mm512_extractf32x8_ps(ab,1));
        __m128 l=_mm_add_ps(_mm256_castps256_ps128(h),_mm256_extractf128_ps(h,1));
        l=_mm_add_ps(l,_mm_movehl_ps(l,l));
        out[(size_t)r*E]=_mm_cvtss_f32(_mm_add_ss(l,_mm_shuffle_ps(l,l,1)));
    }
}
static void k32_route(float *out,const float *x,const uint16_t *w,int D,int E,int n){
    #pragma omp parallel for schedule(static)
    for(int e=0;e<E;e++){
#define K32_ROUTE(N) case N: k32_route_rows(out+e,x,w+(size_t)e*D,D,E,N); break
        switch(n){
            K32_ROUTE(1); K32_ROUTE(2); K32_ROUTE(3); K32_ROUTE(4);
            K32_ROUTE(5); K32_ROUTE(6); K32_ROUTE(7); K32_ROUTE(8);
        }
#undef K32_ROUTE
    }
}

static int k31_zen4_block(float *y,int stride,const int8_t *xq,const float *xs,
                          const uint8_t *w,const uint8_t *sc,int n,int I,int rows,int variant){
    int take=rows;
#define K31_BC(N,K) k31_paired(y,NULL,stride,xq,xs,w,sc,NULL,NULL,I,take,N,K,0)
#define K31_D(N) k31_zmm(y,stride,xq,xs,w,sc,I,take,N)
#define K31_EG(N,B) k31_scaled(y,stride,xq,xs,w,sc,I,take,N,B)
    switch(variant){
    case 'B': take&=~1; if(n==1) K31_BC(1,2); else K31_BC(2,2); break;
    case 'C': take&=~3; if(n==1) K31_BC(1,4); else K31_BC(2,4); break;
    case 'D': take&=~1; if(n==1) K31_D(1); else K31_D(2); break;
    case 'I': if(n==1){ take&=~1; K31_D(1); break; }
              /* fall through */
    case 'H': take&=~3;
              if(n==1) k32_four(y,stride,xq,xs,w,sc,I,take,1);
              else k32_four(y,stride,xq,xs,w,sc,I,take,2);
              break;
    case 'E': if(n==1) K31_EG(1,1); else K31_EG(2,1); break;
    case 'G': if(I%256) return 0;
              if(n==1) K31_EG(1,0); else K31_EG(2,0); break;
    default: return 0;
    }
#undef K31_BC
#undef K31_D
#undef K31_EG
    return take;
}
#endif
