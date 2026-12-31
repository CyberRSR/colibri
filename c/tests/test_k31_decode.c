/* Compare K3.1 routing, int4 and complete MXFP4 waves with the older paths.
 * Pass "bench" for full-size experts or "dense" for int4 matrices. */
#define main k31_unused_main
#include "../kimi_k3.c"
#undef main

static int check_draft_cost(void){
    K31Cost a;
    k31_cost_init(&a);
    float p[7]={1,1,1,1,1,1,1};
    double rate;
    for(int k=0;k<8;k++) spec_gate_forward(&a.gate,k+1,1+.5*k);
    if(k31_best(&a,0,p,7,.01,&rate)!=7) return 1;
    p[2]=0;
    if(k31_best(&a,0,p,7,.01,&rate)!=2) return 2;
    p[0]=0;
    if(k31_best(&a,0,p,7,.01,&rate)!=0) return 3;
    p[0]=.8f;
    if(k31_best(&a,0,p,1,.01,&rate)!=1) return 4;
    a.back=5;
    if(k31_best(&a,0,p,1,.01,&rate)!=0) return 5;
    int suffix[36],copy[7]={0};
    for(int i=0;i<36;i++) suffix[i]=i%12;
    if(k38_suffix(suffix,31,7,7,copy)!=7||copy[0]!=8||copy[6]!=2||
       k38_suffix(suffix,31,7,2,copy)!=2||k38_suffix(suffix,31,77,2,copy)) return 17;
    for(int curve=1;curve<=3;curve++){
        a.curve=curve;
        double first;
        int n=k31_best(&a,0,p,7,.01,&first);
        if(n!=2) return 13;
        a.head=10; a.back=17; a.gate.t[1]=100;
        if(k31_best(&a,0,p,7,3,&rate)!=n||rate!=first) return 14;
    }
    a.curve=0;
    k31_cost_result(&a,7,2,1,.02);
    k31_cost_result(&a,7,2,0,.03);
    if(a.gate.hit[0][1]!=2||a.gate.prop[0][2]!=1||a.gate.prop[0][3]!=0) return 6;

    static Model m;
    int ids[]={1,2,3,4,5,6,7,8,1,2,3,4}, d[7]={0};
    m.kvp.fed=ids; m.kvp.len=12; m.c.vocab=20;
    g_k3d.max_n=7; g_k3d.lookup=1;
    k31_cost_init(&g_k3d.timing);
    int n=k31_choose(&m,5,12,2,d,0,now_s());
    if(n<1||n>2||d[0]!=6||g_k3d.timing.src!=SPEC_SRC_LOOKUP) return 7;
    m.kvp.tainted=1;
    if(k31_choose(&m,5,12,2,d,0,now_s())) return 8;
    m.kvp.tainted=0; ids[5]=-1;
    if(k31_choose(&m,5,12,2,d,0,now_s())) return 9;
    ids[5]=6; m.kvp.len=11;
    if(k31_choose(&m,5,12,2,d,0,now_s())) return 10;
    float taps[310], tail[K31_TAIL], prompt[K31_KEEP];
    for(int i=0;i<310;i++) taps[i]=(float)i;
    g_k3d.on=g_k3d.T=g_k3d.D=1; g_k3d.tail=tail; g_k3d.prompt_rows=prompt;
    k31_tail_push(&g_k3d,taps,0,303);
    k31_tail_push(&g_k3d,taps+303,303,7);
    k31_tail_cut(&g_k3d,303,1); g_k3d.ph_pos=303;
    k31_prompt_copy(&g_k3d,303);
    if(g_k3d.prompt_pos!=303||memcmp(prompt,taps+303-K31_KEEP,sizeof prompt)) return 11;
    k31_tail_cut(&g_k3d,303,0);
    k31_prompt_copy(&g_k3d,303);
    if(g_k3d.prompt_pos!=0) return 12;
    memset(&g_k3d,0,sizeof g_k3d);
    return 0;
}

#if defined(__AVX2__) && defined(__FMA__)
static uint32_t seed=37;
static uint32_t next_bits(void){
    seed=1664525u*seed+1013904223u;
    return seed>>8;
}

static int check_best(void){
    float v[896];
    for(int n=1;n<=896;n++){
        for(int i=0;i<n;i++) v[i]=(float)(next_bits()%17)-8;
        v[0]=NAN;
        if(n>5) v[4]=v[n-1]=INFINITY;
        for(int k=0;k<16;k++){
            float bv=k%2?-1e30f:-INFINITY;
            int best=-1;
            for(int i=0;i<n;i++) if(v[i]>bv){ bv=v[i]; best=i; }
            if(k31_best_score(v,n,k%2?-1e30f:-INFINITY)!=best) return 1;
            if(best<0) break;
            v[best]=-INFINITY;
        }
    }
    for(int i=0;i<896;i++) v[i]=i%2?NAN:-INFINITY;
    if(k31_best_score(v,896,-INFINITY)!=-1) return 1;
    v[79]=-0.f; v[80]=0.f;
    if(k31_best_score(v,896,-1e30f)!=79) return 1;
    v[79]=v[80]=-1e30f;
    return k31_best_score(v,896,-1e30f)!=-1;
}

static int check_router(void){
    Model *m=calloc(1,sizeof *m);
    if(!m) return 1;
    enum { E=896, K=16, C=4 };
    m->c.topk=K; m->c.n_experts=E; m->c.index_hd=128;
    float raw[C*E], st[C*E], bias[E], weights[2][C*K];
    int idx[2][C*K], kept[2][C], saved=g_k31_cpu_decode, bad=0;
    Moe o={.rbias=bias};
    for(int e=0;e<E;e++){
        bias[e]=(float)(e%7)*0.0625f;
        raw[e]=0.f;                         /* many ties */
        raw[E+e]=(float)(e-400);             /* sigmoid saturation */
        raw[2*E+e]=((int)(next_bits()%2001)-1000)*0.006f;
        raw[3*E+e]=e%17?0.f:3.f;
    }
    for(int mode=0;mode<2;mode++){
        g_k31_cpu_decode=mode;
        memcpy(st,raw,sizeof st);
        k3_moe_route(m,&o,0,st,C,idx[mode],weights[mode],kept[mode]);
        for(int i=0;i<C*E;i++) if(st[i]!=sigmoidf_(raw[i])) bad=1;
    }
    g_k31_cpu_decode=saved;
    free(m);
    return bad||memcmp(idx[0],idx[1],sizeof idx[0])||memcmp(kept[0],kept[1],sizeof kept[0])||
           memcmp(weights[0],weights[1],sizeof weights[0]);
}

static double median9(double *ms){
    for(int i=0;i<9;i++) for(int j=i+1;j<9;j++)
        if(ms[i]>ms[j]){ double t=ms[i]; ms[i]=ms[j]; ms[j]=t; }
    return ms[4];
}

static int check_i4(int I,int O,int count,int bench){
    const size_t weights=(size_t)I*O*count;
    uint8_t *q=malloc(weights/2);
    float *sc=falloc(weights/64), *x=falloc(8*I), *ref=falloc(8*O*count), *out=falloc(8*O*count);
    if(!q) return 1;
    for(size_t i=0;i<weights/2;i++) q[i]=(uint8_t)next_bits();
    for(size_t i=0;i<weights/64;i++) sc[i]=(next_bits()%1234+1)*1e-5f;
    for(int i=0;i<8*I;i++) x[i]=((int)(next_bits()%8191)-4095)*0.0007f;
    int bad=0;
    for(int r=1;r<=8;r++){
        double ms[2][9];
        size_t bytes=(size_t)r*O*count*sizeof(float);
        for(int trial=0;trial<(bench?10:1);trial++){
            memset(out,0xff,bytes);
            for(int z=0;z<2;z++){
                int fast=(trial+z)&1;
                double start=now_s();
                for(int j=0;j<count;j++){
                    size_t base=(size_t)j*I*O;
                    if(fast) k31_i4_decode(out+j*r*O,x,q+base/2,sc+base/64,r,I,O);
                    else matmul_i4_grouped(ref+j*r*O,x,q+base/2,sc+base/64,r,I,O,64);
                }
                if(trial) ms[fast][trial-1]=1e3*(now_s()-start);
            }
            if(memcmp(ref,out,bytes)) bad=1;
        }
        if(bench) printf("int4 %dx%d x%d, rows %d: old %.3f ms, small %.3f ms\n",
                        I,O,count,r,median9(ms[0]),median9(ms[1]));
    }
    free(x); free(q); free(sc); free(ref); free(out);
    return bad;
}

#ifdef K31_ZEN4_KERNELS
/* Compare gate and up before SiTU/quantization can hide a one-bit difference.
 * Odd output count, nonzero stride padding, unaligned buffers and E8M0 0..255. */
static int check_group_bytes(void){
    enum { I=256, O=10, N=8, G=I/32 };
    uint8_t wg[O*I/2+1],wu[O*I/2+1],sg[O*G+1],su[O*G+1];
    int8_t x[N*I+1];
    float xs[N*G],ref[2*N*O],out[2*N*O],down[N*(O+1)],original[N*(O+1)];
    for(int i=0;i<O*I/2+1;i++){ wg[i]=(uint8_t)next_bits(); wu[i]=(uint8_t)next_bits(); }
    for(int i=0;i<N*I+1;i++) x[i]=(int8_t)(i%255-127);
    for(int i=0;i<N*G;i++) xs[i]=i%3?0.003f:1e-20f;
    for(int pass=0;pass<4;pass++){
        for(int i=0;i<O*G+1;i++){
            sg[i]=(uint8_t)(pass*64+i); su[i]=255-sg[i];
        }
        for(int n=1;n<=N;n++){
            memset(original,0x55,sizeof original);
            memset(down,0x55,sizeof down);
            memset(out,0xa5,sizeof out);
            k31_block_a(ref,O,x+1,xs,wg+1,sg+1,n,I,O);
            k31_block_a(ref+n*O,O,x+1,xs,wu+1,su+1,n,I,O);
            k31_gate_up(out,out+n*O,x+1,xs,wg+1,sg+1,wu+1,su+1,n,I,O);
            k31_block_a(original,O+1,x+1,xs,wg+1,sg+1,n,I,O);
            k31_block(down,O+1,x+1,xs,wg+1,sg+1,n,I,O);
            if(memcmp(out,ref,2*n*O*sizeof(float))||memcmp(original,down,sizeof down)){
                fprintf(stderr,"K3.1 %c raw mismatch pass=%d rows=%d\n",k31_variant,pass,n);
                return 1;
            }
            memset(original,0x55,sizeof original);
            memset(down,0x55,sizeof down);
            k31_block_a(original,O+1,x+1,xs,wg+1,sg+1,n,I,O-1);
            k31_block(down,O+1,x+1,xs,wg+1,sg+1,n,I,O-1);
            if(memcmp(original,down,sizeof down)) return 1;
        }
    }
    return 0;
}
#endif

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
        sl[j]->base=malloc((size_t)m->e_slot+127);
        if(!sl[j]->base) return 1;
        size_t pad=(64-((uintptr_t)sl[j]->base&63))&63;
        uint8_t *p=sl[j]->buf=sl[j]->base+pad+(bench==2?7:(bench?0:j*7%32));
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
    if(!bench){
        /* Reuse the unfused reference. Poison both intermediates so a
         * missing producer cannot pass by reusing the last invocation. */
        for(int mode=0;mode<=2;mode++) for(int br=32;br<=256;br*=2){
            k31_cpu.mode=mode; k31_cpu.block=br;
            for(int trial=0;trial<(ne>1&&mode==2?16:1);trial++){
                memset(gq,0x55,(size_t)pairs*mi);
                memset(gs,0xff,(size_t)pairs*mi/32*sizeof(float));
                memset(out,0xff,bytes);
                k3_wave(m,wave,ne,sl,first,cnt,xq,xs,NULL,NULL,gq,gs,out);
                if(memcmp(ref,out,bytes)){
                    fprintf(stderr,"K3.1 wave mode %d block %d mismatch\n",mode,br);
                    bad=1; break;
                }
            }
        }
        k31_cpu.mode=k31_cpu.block=0;
    }
#ifdef K31_ZEN4_KERNELS
    for(char variant='A';variant<='K'&&!bad;variant++){
        k31_variant=variant;
        double ms[9];
        for(int trial=0;trial<(bench?10:1);trial++){
            memset(out,0xff,bytes);
            double t=now_s();
            k3_wave(m,wave,ne,sl,first,cnt,xq,xs,NULL,NULL,gq,gs,out);
            if(trial) ms[trial-1]=1e3*(now_s()-t);
            if(memcmp(ref,out,bytes)){
                fprintf(stderr,"K3.1 %c wave differs in trial %d\n",variant,trial);
                bad=1; break;
            }
        }
        if(bench&&!bad) printf("MX %c %d experts %.1f MB %s rows=%d median_ms=%.4f\n",
                variant,ne,ne*m->e_slot/1e6,bench==2?"unaligned":"aligned",rows,median9(ms));
    }
    k31_variant='A';
#else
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
        printf("%d experts, %d rows each, %.1f MB, median of 9: old %.3f ms, small %.3f ms\n",
               ne,rows,ne*m->e_slot/1e6,median9(ms[0]),median9(ms[1]));
    }
#endif
    if(bad) fprintf(stderr,"K3.1 wave differs: lt=%d mi=%d rows=%d\n",lt,mi,rows);
    for(int j=0;j<ne;j++) free(sl[j]->base);
    free(xq); free(gq); free(xs); free(gs); free(g); free(ref); free(out); free(m);
    return bad;
}

/* A read-only working set larger than both L3 caches combined. Uses the
 * engine's page allocator. Check every pass and release each slot. */
static int stream_read(void){
    enum { N=32, BYTES=16*1024*1024 };
    Slot slots[N]={0};
    k31_cpu_init();
    k31_pages_init(BYTES);
    k31_cpu_phase(1);
    for(int i=0;i<N;i++){
        slots[i].pin_ok=1;
        if(!k31_large_slot(slots+i)&&posix_memalign((void**)&slots[i].base,4096,BYTES)) return 1;
        memset(slots[i].base,i+1,BYTES);
    }
    double ms[9];
    for(int trial=-1;trial<9;trial++){
        double t=now_s();
        uint64_t sums[N*16]={0},total=0;
        #pragma omp parallel for schedule(static)
        for(int b=0;b<N*16;b++){
            const uint64_t *p=(const uint64_t*)(slots[b/16].base+(b%16)*(BYTES/16));
            uint64_t sum=0;
            for(int i=0;i<BYTES/16/8;i++) sum+=p[i];
            sums[b]=sum;
        }
        for(int i=0;i<N*16;i++) total+=sums[i];
        if(total!=0x0101010101010101ULL*(N*(N+1)/2)*(BYTES/8)) return 1;
        if(trial>=0) ms[trial]=1e3*(now_s()-t);
    }
    double elapsed=median9(ms);
    printf("[K31-STREAM] threads=%d mb=%d large=%llu error=%d gb_s=%.3f\n",
           k31_cpu.dec,N*BYTES/1048576,(unsigned long long)atomic_load(&k31_lp.live),
           atomic_load(&k31_lp.error),N*BYTES/1e6/elapsed);
    /* Exercise the engine's KV lending path against the same live mappings.
     * Lend eight slots, leave a busy slot alone, then revive the cache.
     * The allocator must release exactly the large mappings it retired. */
    static Model model;
    Layer layer={.sparse=1};
    int index[N];
    LCache cache={.s=slots,.n=N,.cap=N,.slot_by_expert=index};
    model.c.n_layers=1; model.c.n_experts=N; model.c.topk=2;
    model.e_slot=BYTES-8192; model.ecache=&cache; model.L=&layer;
    for(int i=0;i<N;i++){ index[i]=slots[i].eid=i; slots[i].used=i; }
    slots[0].busy=1;
    size_t before=atomic_load(&k31_lp.live), large=0;
    for(int i=1;i<=8;i++) large+=slots[i].large;
    g_k3_lend=1;
    g_k3_kv_bytes=8.0*BYTES;
    if(k3_cache_lent_sync(&model)!=8.0*BYTES||cache.gone!=8||!slots[0].base||
       atomic_load(&k31_lp.live)!=before-large) return 1;
    for(int i=1;i<=8;i++) if(slots[i].base||slots[i].large||index[i]!=-1) return 1;
    g_k3_kv_bytes=0;
    k3_cache_lent_sync(&model);
    if(cache.gone||g_k3_gone) return 1;
    fprintf(stderr,"[K31-LEND] 8 slots retired and revived, %llu large mappings released\n",
            (unsigned long long)large);
    for(int i=0;i<N;i++) k31_slot_free(slots+i);
    return atomic_load(&k31_lp.live)!=0||atomic_load(&k31_lp.released)!=atomic_load(&k31_lp.peak);
}
#endif

#include "k34_sample.h"
#include "k38_pack.h"
#include "k35_replay.h"
#ifdef K37_SITU8
/* Shared, permuted source rows. Poison every gathered copy that must be skipped. */
static int k37_pair_check(void){
    enum { LT=3584,MI=3072,N=3,PAIRS=6,BYTES=LT*MI/32*17*3 };
    static Model m;
    m.c.latent=LT; m.c.moe_inter=MI; m.c.index_hd=128;
    m.c.situ_b1=4; m.c.situ_b2=25;
    m.e_w1p=m.e_w2p=LT*MI/2;
    m.e_w1s=m.e_w2s=LT*MI/32;
    m.e_slot=BYTES;
    int wave[]={2,1,0},first[]={3,4,0},cnt[]={1,2,3},pos[]={2,1,0,1,2,0};
    uint8_t *raw=malloc(BYTES),*tile=malloc(BYTES);
    float *out=falloc(PAIRS*LT),*ref=falloc(PAIRS*LT);
    int8_t *x=malloc(PAIRS*LT),*g=malloc(PAIRS*MI);
    float *xs=falloc(PAIRS*LT/32),*gs=falloc(PAIRS*MI/32);
    int32_t *down=malloc(PAIRS*MI);
    if(!raw||!tile||!x||!g||!down) return 1;
    for(int i=0;i<3;i++){
        uint8_t *base=raw+i*(BYTES/3);
        for(int k=0;k<LT*MI/2;k++) base[k]=(uint8_t)next_bits();
        for(int k=0;k<LT*MI/32;k++) base[LT*MI/2+k]=117+next_bits()%16;
    }
    k34_transform(tile,raw,LT,MI,16,0);
    Slot s={.buf=tile,.tile=16}, *sl[]={&s,&s,&s};
    int8_t source[3*LT];
    int32_t bias[3*LT/4];
    float scale[3*LT/32];
    for(int i=0;i<3*LT;i++) source[i]=(int8_t)(next_bits()%255-127);
    for(int i=0;i<3*LT/32;i++) scale[i]=(1+next_bits()%1000)*1e-5f;
    for(int i=0;i<PAIRS;i++){
        memcpy(x+i*LT,source+pos[i]*LT,LT);
        memcpy(xs+i*LT/32,scale+pos[i]*LT/32,LT/8);
    }
    k37_correct(bias,source,3*LT/32);
    K37Inputs direct={pos,source,scale,bias,down};
    k35_kernel=3; k36_mask=239; k37_fast=0;
    k3_wave(&m,wave,N,sl,first,cnt,x,xs,NULL,NULL,g,gs,ref);
    for(int mode=0;mode<=2;mode++) for(int br=32;br<=256;br*=2) for(int mask=0;mask<4;mask++){
        k31_cpu.mode=mode; k31_cpu.block=br; k36_mask=236+mask; k37_fast=21;
        for(int i=3;i<PAIRS;i++){
            int skip=mask&(i==3?1:2);
            if(skip){ memset(x+i*LT,0x55,LT); memset(xs+i*LT/32,0xff,LT/8); }
            else{
                memcpy(x+i*LT,source+pos[i]*LT,LT);
                memcpy(xs+i*LT/32,scale+pos[i]*LT/32,LT/8);
            }
        }
        memset(down,0x55,PAIRS*MI); memset(out,0xff,PAIRS*LT*4);
        k3_wave_inputs(&m,wave,N,sl,first,cnt,x,xs,NULL,NULL,g,gs,out,&direct);
        if(memcmp(ref,out,PAIRS*LT*4)){
            fprintf(stderr,"K37 S1/S2 mismatch mode=%d br=%d mask=%d\n",mode,br,mask); return 1;
        }
    }
    k31_cpu.mode=k31_cpu.block=k35_kernel=k36_mask=k37_fast=0;
    free(raw); free(tile); free(out); free(ref); free(x); free(g); free(xs); free(gs); free(down);
    puts("r37 S1/S2 direct input: 48 wave comparisons identical");
    return 0;
}
/* All binary32 inputs including both signed zeros, infinities and NaNs.
 * The default test subsamples the domain and checks mixed activation rows. */
static int k37_check(int full){
    uint64_t blocks=full?1ULL<<29:1ULL<<15;
    long long bad=0;
    #pragma omp parallel for reduction(+:bad) schedule(static)
    for(int64_t b=0;b<(int64_t)blocks;b++){
        float src[8],out[8];
        for(unsigned i=0;i<8;i++){
            uint32_t bits=(uint32_t)(8*b+i)*(full?1u:2654435761u);
            memcpy(src+i,&bits,4);
        }
        _mm256_storeu_ps(out,k37_tanh8(_mm256_loadu_ps(src)));
        for(int i=0;i<8;i++){
            float ref=tanhf(src[i]);
            if(memcmp(&ref,out+i,4)) bad++;
        }
    }
    printf("r37 tanhf inputs=%llu mismatches=%lld\n",(unsigned long long)blocks*8,bad);
    for(int t=0;t<256;t++){
        float g[260],u[260],ref[260];
        int n=251+t%8;
        for(int i=0;i<n;i++){
            g[i]=(int32_t)next_bits()*5e-8f;
            u[i]=(int32_t)next_bits()*1e-8f;
            ref[i]=situf_(g[i],u[i],4,25);
        }
        k37_activate(g,g,u,n,4,25);
        if(memcmp(g,ref,n*sizeof(float))) return 1;
    }
    return bad!=0;
}
#endif
int main(int argc,char **argv){
#if defined(_WIN64) && defined(K31_ZEN4_KERNELS)
    if(argc==4&&!strcmp(argv[1],"pack38")) return k38_convert(argv[2],argv[3],0);
    if(argc==4&&!strcmp(argv[1],"pack38x4")) return k38_convert(argv[2],argv[3],1);
#endif
#if defined(K31_ZEN4_KERNELS) && defined(__x86_64__)
    if(argc==3&&!strcmp(argv[1],"replay36")) return k35_replay(argv[2],NULL,0);
#ifdef K37_SITU8
    if(argc==3&&!strcmp(argv[1],"replay38")) return k35_replay(argv[2],NULL,2);
    if(argc==3&&!strcmp(argv[1],"replay37")) return k35_replay(argv[2],NULL,1);
    if(argc==2&&!strcmp(argv[1],"situ37")) return k37_check(1);
    if(argc==1&&(k37_check(0)||k37_pair_check())) return 1;
#endif
    if(k36_dispatch_check()) return 1;
    if(argc==1){
        uint8_t *t=malloc(K38_BYTES(8)),*packed=malloc(K38_BYTES(4)),*back=malloc(K38_BYTES(8));
        if(!t||!packed||!back) return 1;
        for(int i=0;i<K38_BYTES(8);i++) t[i]=(uint8_t)(119+(i&3));
        for(int bits=2;bits<=4;bits+=2){
            if(k38_encode(packed,t,bits==4)!=bits) return 1;
            k38_restore(back,packed,bits);
            if(memcmp(back,t,K38_BYTES(8))) return 1;
        }
        t[K38_BYTES(8)-1]=124;
        if(k38_encode(packed,t,0)!=4) return 1;
        t[K38_BYTES(8)-1]=125;
        if(k38_encode(packed,t,0)!=0) return 1;
        t[K38_BYTES(8)-1]=108;
        if(k38_encode(packed,t,1)!=0) return 1;
        free(t); free(packed); free(back);
        puts("K38 scale boundaries and round trips passed");
    }
    if(argc==4&&!strcmp(argv[1],"layout")) return k34_sample(argv[2],atoi(argv[3]));
    if(argc==4&&!strcmp(argv[1],"replay35")) return k35_replay(argv[2],argv[3],0);
    if(argc==2&&!strcmp(argv[1],"pack16")) return k34_pack(NULL);
    if(argc==3&&!strcmp(argv[1],"verify16")) return k34_pack(argv[2]);
#endif
    int code=check_draft_cost();
    if(code){ fprintf(stderr,"K3.1 draft cost failure %d\n",code); return 1; }
#if defined(__AVX2__) && defined(__FMA__)
    if(argc>1&&!strcmp(argv[1],"stream")) return stream_read();
    int bad=check(96,160,8,0,0)+check(32,32,1,1,0)+check(3584,3072,1,3,0);
    bad+=check(384,320,12,0,0);
    if(check_best()||check_router()){ fprintf(stderr,"K3.1 router mismatch\n"); bad++; }
    bad+=check_i4(64,17,1,0)+check_i4(320,33,1,0);
#ifdef K31_ZEN4_KERNELS
    for(k31_variant='A';k31_variant<='K';k31_variant++) bad+=check_group_bytes();
    {
        enum { D=7168,E=19 };
        uint16_t *w=malloc((E*D+1)*sizeof *w);
        float *x=falloc(8*D+1),ref[8*E],out[8*E];
        for(int i=0;i<=E*D;i++) w[i]=(next_bits()&0x807f)|((115+next_bits()%18)<<7);
        for(int i=0;i<=8*D;i++) x[i]=((int)(next_bits()%65535)-32767)*1e-4f;
        for(int n=1;n<=8;n++){
            for(int r=0;r<n;r++) for(int e=0;e<E;e++)
                ref[r*E+e]=k3_dot_bf16w(x+1+r*D,w+1+e*D,D);
            memset(out,0xff,sizeof out);
            k32_route(out,x+1,w+1,D,E,n);
            if(memcmp(ref,out,n*E*sizeof(float))){ fprintf(stderr,"Router mismatch n=%d\n",n); bad++; }
        }
        free(x); free(w);
    }
    k31_variant='A';
    bad+=check(3584,3072,1,1,0)+check(3584,3072,1,2,0);
#endif
    if(argc>1&&!strcmp(argv[1],"dense")){
        bad+=check_i4(7168,6144,10,1);
        bad+=check_i4(3584,7168,16,1);
    }
    if(argc>1&&!strcmp(argv[1],"bench")){
        for(int layout=1;layout<=2;layout++){
            for(int r=1;r<=2;r++){
                bad+=check(3584,3072,1,r,layout);
                bad+=check(3584,3072,16,r,layout);
            }
            bad+=check(3584,3072,16,0,layout);
        }
    }
    puts(bad?"K3.1 decode: FAIL":"K3.1 decode: identical output bytes");
    return bad!=0;
#else
    puts("K3.1 small waves require AVX2 and FMA, skipped");
    return 0;
#endif
}
