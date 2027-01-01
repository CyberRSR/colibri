/* Lossless K3.1 MXFP4 tile experiment. Each 32-input group holds
 * 8 independent dot4 lanes. The first 4 use the low nibbles and the
 * last 4 the high nibbles of the same words. Each word belongs to one
 * output. Scales follow the last group of the tile. No padding. */
#ifndef K34_LAYOUT_H
#define K34_LAYOUT_H
#ifdef K31_ZEN4_KERNELS
static int k35_kernel;
static int k38_bias_cache;
static inline __m128i k38_scales(const uint8_t *ex,int g,int bits){
    if(bits==2){
        __m128i b=_mm_loadu_si32(ex+4*g);
        __m128i m=_mm_unpacklo_epi8(b,_mm_srli_epi16(b,4));
        __m128i v=_mm_unpacklo_epi8(m,_mm_srli_epi16(m,2));
        return _mm_add_epi8(_mm_set1_epi8(119),_mm_and_si128(_mm_set1_epi8(3),v));
    }
    __m128i b=_mm_loadl_epi64((const __m128i *)(ex+8*g));
    __m128i v=_mm_unpacklo_epi8(b,_mm_srli_epi16(b,4));
    return _mm_add_epi8(_mm_set1_epi8(109),_mm_and_si128(_mm_set1_epi8(15),v));
}
/* K3_TILE_FAST bits: 1 vector SiTU, 2 stream one/two rows, 4 reuse
 * the current tile across row pairs, 8 software prefetch, 16 fixed S=1/2,
 * 32 quantize and store directly in CPU prompt waves. */
static int k37_fast;
/* Kernel 3 chooses independently for the number of input rows USING this
 * expert. Bit 0 selects bias for one row, bit 7 for eight rows. */
static unsigned k36_mask;
static inline int k36_bias(int rows){
    if(k35_kernel==3)
        return rows>=1&&rows<=8&&((k36_mask>>(rows-1))&1u);
    return k35_kernel==1||(k35_kernel==2&&rows==1);
}
#ifdef __x86_64__
/* Four independent CRC32C streams over whole records, then fold. */
static unsigned k34_crc(const uint8_t *bytes,size_t size){
    uint64_t a=0,b=0,c=0,d=0;
    for(size_t i=0;i<size;i+=32){
        uint64_t v[4]; memcpy(v,bytes+i,32);
        a=_mm_crc32_u64(a,v[0]); b=_mm_crc32_u64(b,v[1]);
        c=_mm_crc32_u64(c,v[2]); d=_mm_crc32_u64(d,v[3]);
    }
    return (unsigned)_mm_crc32_u64(_mm_crc32_u64(a,b),c|(d<<32));
}
#endif

static inline void k34_tile(uint8_t *tile,uint8_t *w,uint8_t *s,int groups,int width,int unpack){
    uint8_t *ex=tile+16*groups*width;
    for(int g=0;g<groups;g++){
        for(int j=0;j<width;j++){
            uint8_t *p=w+16*(j*groups+g);
            uint8_t *e=s+j*groups+g;
            if(unpack) *e=ex[g*width+j];
            else ex[g*width+j]=*e;
            for(int k=0;k<4;k++){
                uint8_t *q=tile+4*((g*4+k)*width+j);
                uint8_t *a=p+2*k,*b=a+8;
                if(unpack){
                    a[0]=(q[0]&15)|(q[1]<<4); a[1]=(q[2]&15)|(q[3]<<4);
                    b[0]=(q[0]>>4)|(q[1]&240); b[1]=(q[2]>>4)|(q[3]&240);
                }else{
                    q[0]=(a[0]&15)|(b[0]<<4); q[1]=(a[0]>>4)|(b[0]&240);
                    q[2]=(a[1]&15)|(b[1]<<4); q[3]=(a[1]>>4)|(b[1]&240);
                }
            }
        }
    }
}

/* Three 17/32-byte matrices in gate, up, down order. Corresponding
 * gate/up tiles alternate so each task streams a single contiguous run. */
static void k34_transform(uint8_t *tiles,uint8_t *raw,int lt,int mi,int width,int unpack){
    const size_t size=(size_t)lt*mi/32*17;
    #pragma omp parallel for schedule(static)
    for(int i=0;i<(2*mi+lt)/width;i++){
        int down=i>=2*mi/width;
        int g=(down?mi:lt)/32;
        int mat=down?1:2*(i&1);
        int row=down?i*width-2*mi:i/2*width;
        uint8_t *base=raw+mat*size;
        uint8_t *t=tiles+(down?2*size+row*g*17:(size_t)i*width*g*17);
        k34_tile(t,base+row*g*16,base+size/17*16+row*g,g,width,unpack);
    }
}

/* No FP reassociation. Transpose the eight original accumulators, then
 * apply hsum256's exact tree lane by lane to a vector of outputs. */
static inline __attribute__((always_inline)) void k34_rows(float *out,int stride,
        const int8_t *xq,const float *xs,const uint8_t *t,int groups,int width,int n,int rows,int step,
        const int32_t *bias,int ahead,int bits){
    const __m512i table=_mm512_broadcast_i32x4(
        _mm_setr_epi8(12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0));
    const __mmask16 mask=(1u<<width)-1;
    for(int o=0;o<rows;o+=width,t+=step*width*groups*(128+bits)/8){
        const uint8_t *ex=t+width*groups*16;
        __m512 acc[2][8];
        for(int r=0;r<n;r++) for(int k=0;k<8;k++) acc[r][k]=_mm512_setzero_ps();
        for(int g=0;g<groups;g++){
            if(ahead&&g+ahead<groups){
                const uint8_t *next=t+16*width*(g+ahead);
                for(int line=0;line<4;line++) _mm_prefetch((const char *)next+64*line,_MM_HINT_T0);
            }
            const __m128i e=bits==8?_mm_maskz_loadu_epi8(mask,ex+g*width):k38_scales(ex,g,bits);
            const __m512 sw=_mm512_mul_ps(_mm512_set1_ps(.5f),
                  _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(e),23)));
            __m512 scale[2];
            for(int r=0;r<n;r++) scale[r]=_mm512_mul_ps(sw,_mm512_set1_ps(xs[r*groups+g]));
            #pragma GCC unroll 4
            for(int k=0;k<4;k++){
                const __m512i p=_mm512_maskz_loadu_epi32(mask,t+4*width*(4*g+k));
                const __m512i lo=_mm512_permutexvar_epi8(p,table);
                const __m512i hi=_mm512_permutexvar_epi8(_mm512_srli_epi16(p,4),table);
                for(int r=0;r<n;r++){
                    const int8_t *x=xq+32*(r*groups+g)+4*k;
                    for(int h=0;h<2;h++){
                        int word;
                        memcpy(&word,x+h*16,4);
                        const __m512i a=_mm512_set1_epi32(word);
                        int j=k+4*h;
                        const __m512i c=bias?_mm512_set1_epi32(bias[8*(r*groups+g)+j]):
                            _mm512_sub_epi32(_mm512_setzero_si512(),
                                _mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_set1_epi8(12),a));
                        const __m512i v=_mm512_dpbusd_epi32(c,h?hi:lo,a);
                        acc[r][j]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v),scale[r],acc[r][j]);
                    }
                }
            }
        }
        for(int r=0;r<n;r++){
            __m512 *a=acc[r];
            for(int j=4;j;j/=2) for(int k=0;k<j;k++) a[k]=_mm512_add_ps(a[k],a[k+j]);
            _mm512_mask_storeu_ps(out+r*stride+o,mask,a[0]);
        }
    }
}
/* Compact tiles use the same dot products and FP32 reduction tree.
 * Specialize the scale width and row count outside the group loop.
 * Large batches need an external correction buffer or the no-bias loop. */
static inline __attribute__((always_inline)) void k38_projection(
        float *y,float *up,int stride,const int8_t *xq,const float *xs,
        const uint8_t *tile,int n,int I,int rows,int bits,int bias_on,const int32_t *cached){
    const int groups=I/32, width=K38_TILE(groups,bits);
    int32_t bias[8*112*8];
    if(bias_on&&!cached){
        for(int i=0;i<groups*n;i++){
            __m256i v=_mm256_loadu_si256((const __m256i *)(xq+32*i));
            __m256i b=_mm256_dpbusd_epi32(_mm256_setzero_si256(),_mm256_set1_epi8(12),v);
            _mm256_storeu_si256((__m256i *)(bias+8*i),_mm256_sub_epi32(_mm256_setzero_si256(),b));
        }
        cached=bias;
    }
    const int block=bias_on&&(k37_fast&(n<=2?2:4))?16:rows;
    for(int o=0;o<rows;o+=block) for(int p=0;p<=(up!=NULL);p++){
        const int step=up?2:1;
        const uint8_t *t=tile+width*(o/16*step+p);
        for(int r=0;r<n;r+=2){
            float *out=(p?up:y)+r*stride+o;
            const int8_t *x=xq+r*I;
            const float *s=xs+r*groups;
            const int32_t *b=bias_on?cached+8*r*groups:NULL;
            int ahead=bias_on&&(k37_fast&8)&&!r?8:0;
            if(n-r==1) k34_rows(out,stride,x,s,t,groups,16,1,block,step,b,ahead,bits);
            else k34_rows(out,stride,x,s,t,groups,16,2,block,step,b,ahead,bits);
        }
    }
}
static void k38_block(float *y,float *up,int stride,const int8_t *xq,const float *xs,
                      const uint8_t *base,int n,int I,int rows,int o,int bits,int decode,
                      const int32_t *bias){
    int group=(up?0:2*K38_GROUPS)+o*(I/32)*(up?2:1);
    const uint8_t *t=base+(size_t)group*(128+bits)/8;
    if(decode?(n<=8&&k36_bias(n)):(bias!=NULL)){
        if(bits==2) k38_projection(y,up,stride,xq,xs,t,n,I,rows,2,1,bias);
        else k38_projection(y,up,stride,xq,xs,t,n,I,rows,4,1,bias);
    }else{
        if(bits==2) k38_projection(y,up,stride,xq,xs,t,n,I,rows,2,0,NULL);
        else k38_projection(y,up,stride,xq,xs,t,n,I,rows,4,0,NULL);
    }
}
/* One signed correction per dot4, reusable across all 16-output tiles
 * in a work item, including the matching up projection. No FP changes. */
static void k35_block(float *y,float *up,int stride,const int8_t *xq,const float *xs,const uint8_t *tile,
                      int n,int I,int rows){
    const int groups=I/32;
    int32_t bias[2*112*8];
    for(int r=0;r<n;r+=2){
        int nr=n-r==1?1:2;
        const int8_t *x=xq+r*I;
        const float *s=xs+r*groups;
        for(int i=0;i<groups*nr;i++){
            __m256i v=_mm256_loadu_si256((const __m256i *)(x+32*i));
            __m256i b=_mm256_dpbusd_epi32(_mm256_setzero_si256(),_mm256_set1_epi8(12),v);
            _mm256_storeu_si256((__m256i *)(bias+8*i),_mm256_sub_epi32(_mm256_setzero_si256(),b));
        }
        for(int p=0;p<=(up!=NULL);p++){
            const uint8_t *t=tile+p*16*groups*17;
            float *out=(p?up:y)+r*stride;
            if(nr==1) k34_rows(out,stride,x,s,t,groups,16,1,rows,up?2:1,bias,0,8);
            else k34_rows(out,stride,x,s,t,groups,16,2,rows,up?2:1,bias,0,8);
        }
    }
}

static void k34_block(float *y,int stride,const int8_t *xq,const float *xs,const uint8_t *tile,
                      int n,int I,int rows,int width,int step){
    for(int r=0;r<n;r+=2){
        float *out=y+r*stride;
        const int8_t *x=xq+r*I;
        const float *s=xs+r*(I/32);
#define K34_RUN(W) if(n-r==1) k34_rows(out,stride,x,s,tile,I/32,W,1,rows,step,NULL,0,8); \
                   else k34_rows(out,stride,x,s,tile,I/32,W,2,rows,step,NULL,0,8)
        if(width==16){ K34_RUN(16); }
        else if(width==8){ K34_RUN(8); }
        else { K34_RUN(4); }
#undef K34_RUN
    }
}
/* Visit consecutive gate/up tiles in storage order. At 3..8 rows
 * finish all pairs on this 25.5/29.75 KiB tile before advancing.
 * The old order revisited the entire 128-output block for each pair. */
static void k37_block(float *y,float *up,int stride,const int8_t *xq,const float *xs,
                      const uint8_t *tile,int n,int I,int rows){
    const int groups=I/32;
    int32_t bias[8*112*8];
    for(int i=0;i<groups*n;i++){
        __m256i v=_mm256_loadu_si256((const __m256i *)(xq+32*i));
        __m256i b=_mm256_dpbusd_epi32(_mm256_setzero_si256(),_mm256_set1_epi8(12),v);
        _mm256_storeu_si256((__m256i *)(bias+8*i),_mm256_sub_epi32(_mm256_setzero_si256(),b));
    }
    for(int o=0;o<rows;o+=16) for(int p=0;p<=(up!=NULL);p++,tile+=16*groups*17){
        for(int r=0;r<n;r+=2){
            float *out=(p?up:y)+r*stride+o;
            const int8_t *x=xq+r*I;
            const float *s=xs+r*groups;
            const int32_t *b=bias+8*r*groups;
            int ahead=(k37_fast&8)&&!r?8:0;
            if(n-r==1) k34_rows(out,stride,x,s,tile,groups,16,1,16,1,b,ahead,8);
            else k34_rows(out,stride,x,s,tile,groups,16,2,16,1,b,ahead,8);
        }
    }
}
static inline void k37_dispatch(float *y,float *up,int stride,const int8_t *xq,const float *xs,
                                const uint8_t *tile,int n,int I,int rows){
    if(n<=8&&(k37_fast&(n<=2?2:4))) k37_block(y,up,stride,xq,xs,tile,n,I,rows);
    else k35_block(y,up,stride,xq,xs,tile,n,I,rows);
}
#endif
#endif
