/* Compare complete K3.1 MXFP4 waves with quant.h, including SiTU and
 * requantization. Pass "bench" to stream full-sized experts from RAM. */
#define main k31_unused_main
#include "../kimi_k3.c"
#undef main

#if defined(__AVX2__) && defined(__FMA__)
static uint32_t seed=37;
static uint32_t next_bits(void){
    seed=1664525u*seed+1013904223u;
    return seed>>8;
}

static int check(int lt, int mi, int ne, int rows, int bench){
    Model *m=calloc(1,sizeof *m);
    if(!m) return 1;
    m->c.latent=lt; m->c.moe_inter=mi; m->c.index_hd=128;
    m->c.situ_b1=4; m->c.situ_b2=25;
    m->e_w1p=m->e_w2p=(int64_t)lt*mi/2;
    m->e_w1s=m->e_w2s=(int64_t)lt*mi/32;
    m->e_slot=3*(m->e_w1p+m->e_w1s);
    int wave[32], first[32], cnt[32], pairs=0;
    Slot slots[32]={0}, *sl[32];
    for(int j=0;j<ne;j++){
        wave[j]=ne-1-j;
        first[j]=pairs; cnt[j]=rows?rows:1+(j%8); pairs+=cnt[j];
        sl[j]=slots+j;
        sl[j]->base=malloc((size_t)m->e_slot+31);
        if(!sl[j]->base) return 1;
        uint8_t *p=sl[j]->buf=sl[j]->base+(j*7%32);
        for(int w=0;w<3;w++){
            for(int i=0;i<m->e_w1p;i++) *p++=(uint8_t)next_bits();
            for(int i=0;i<m->e_w1s;i++) *p++=(uint8_t)(110+next_bits()%21);
        }
    }
    if(!k31_small_wave(m,cnt,ne)||k31_small_wave(m,(int[]){1,9},2)) return 1;
    int8_t *xq=malloc((size_t)pairs*lt), *gq=malloc((size_t)pairs*mi);
    float *xs=falloc(pairs*lt/32), *gs=falloc(pairs*mi/32), *g=falloc(pairs*mi);
    float *ref=falloc(pairs*lt), *out=falloc(pairs*lt);
    if(!xq||!gq) return 1;
    for(int i=0;i<pairs*lt;i++) xq[i]=(int8_t)((int)(next_bits()%255)-127);
    for(int i=0;i<pairs*lt/32;i++) xs[i]=i%29?(float)(next_bits()%1000+1)*1e-4f:1e-20f;
    const size_t bytes=(size_t)pairs*lt*sizeof(float);
    k3_wave(m,wave,ne,sl,first,cnt,xq,xs,NULL,g,gq,gs,ref);
    memset(gq,0x55,(size_t)pairs*mi); memset(gs,0,(size_t)pairs*mi/32*sizeof(float));
    memset(out,0xff,bytes);
    k3_wave(m,wave,ne,sl,first,cnt,xq,xs,NULL,NULL,gq,gs,out);
    int bad=memcmp(ref,out,bytes)!=0;
    if(bench&&!bad){
        /* Alternate order to distribute cache warm-up and clock changes. */
        double ms[2][9];
        for(int i=0;i<9;i++) for(int z=0;z<2;z++){
            int fast=(i+z)&1;
            double t=now_s();
            k3_wave(m,wave,ne,sl,first,cnt,xq,xs,NULL,fast?NULL:g,gq,gs,out);
            ms[fast][i]=1e3*(now_s()-t);
            if(memcmp(ref,out,bytes)) bad=1;
        }
        for(int f=0;f<2;f++) for(int i=0;i<9;i++) for(int j=i+1;j<9;j++)
            if(ms[f][i]>ms[f][j]){ double t=ms[f][i]; ms[f][i]=ms[f][j]; ms[f][j]=t; }
        printf("%d experts, %d rows each, %.1f MB, median of 9: old %.3f ms, small %.3f ms\n",
               ne,rows,ne*m->e_slot/1e6,ms[0][4],ms[1][4]);
    }
    if(bad) fprintf(stderr,"K3.1 wave differs: lt=%d mi=%d rows=%d\n",lt,mi,rows);
    for(int j=0;j<ne;j++) free(sl[j]->base);
    free(xq); free(gq); free(xs); free(gs); free(g); free(ref); free(out); free(m);
    return bad;
}
#endif

int main(int argc,char **argv){
#if defined(__AVX2__) && defined(__FMA__)
    int bad=check(96,160,8,0,0)+check(32,32,1,1,0)+check(3584,3072,1,3,0);
    if(argc>1&&!strcmp(argv[1],"bench"))
        for(int r=1;r<=4;r++) bad+=check(3584,3072,16,r,1);
    puts(bad?"K3.1 decode: FAIL":"K3.1 decode: identical output bytes");
    return bad!=0;
#else
    puts("K3.1 small waves require AVX2 and FMA, skipped");
    return 0;
#endif
}
