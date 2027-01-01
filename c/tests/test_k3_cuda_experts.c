/* coli_cuda_k3.dll against kimi_k3.c, bit for bit.
 *
 * 1. The device's exp_f (in float pairs, and its fallback in doubles: k3_exact.h and its
 *    table) and tanhf against exp_f.h's exp_f and the C library's tanhf: every 4099th float,
 *    or with --all-floats every one of the 2^32.
 * 2. A prompt step's routed experts: random MXFP4 experts of Kimi K3's widths (latent 3584,
 *    moe_inter 3072, SiTU's 4 and 25) and of the tiny model's, over rows quantized by
 *    mxfp4_qx, through k3_wave (the CPU's gate and up, SiTU, quantization and down) and
 *    through k3cu_moe_*: every output the same bytes. Experts of 1 row to more than a device
 *    piece (1024 rows), handed out over the device's 8 slots more than once.
 * Says "skipped" and passes when there is no CUDA device or no coli_cuda_k3.dll beside the
 * test or in c/ (build_k3_cuda.bat).
 *   make tests/test_k3_cuda_experts.exe CUDA_DLL=1 && tests/test_k3_cuda_experts.exe */
#define main coli_k3_main_unused
#include "../kimi_k3.c"
#undef main
#include "../backend_cuda_k3.h"
#include "k38_pack.h"

static uint32_t rng = 20261031;
static uint32_t rnd32(void){ rng = rng * 1664525u + 1013904223u; return rng; }
static float rndf(void){ return ((float)(rnd32() >> 8) / 16777216.0f - 0.5f) * 4.0f; }

static int check_exact(int all){
    const uint32_t chunk = 1u << 24;
    uint32_t *out = malloc((size_t)chunk * 4);
    unsigned long long n = 0, bad = 0;
    if(!out){ printf("OOM\n"); return 1; }
    for(int kind = 0; kind < 3; kind++)   /* exp_f, tanhf, exp_f's fallback in doubles */
        for(uint64_t first = 0; first < (1ull << 32); first += all ? chunk : (uint64_t)chunk * 97){
            if(!k3cu_exact_eval(kind, (uint32_t)first, chunk, out)){ printf("exact eval failed\n"); free(out); return 1; }
            unsigned long long b = 0;
            #pragma omp parallel for reduction(+:b) schedule(static)
            for(int64_t i = 0; i < (int64_t)chunk; i++){
                if(!all && i % 4099) continue;
                uint32_t xb = (uint32_t)(first + (uint64_t)i);
                float x; memcpy(&x, &xb, 4);
                float r = kind == 1 ? tanhf(x) : exp_f(x);
                uint32_t rb; memcpy(&rb, &r, 4);
                if(rb != out[i]){
                    if(b < 3) printf("  %s(%a = 0x%08x): device 0x%08x, host 0x%08x\n", kind == 1 ? "tanhf" : kind ? "exp_f (doubles)" : "exp_f", x, xb, out[i], rb);
                    b++;
                }
            }
            bad += b; n += all ? chunk : chunk / 4099 + 1;
        }
    printf("exp_f, tanhf and exp_f's fallback on the device: %llu floats each%s, %llu differ\n", n / 3,
           all ? " (all)" : " (every 4099th)", bad);
    free(out);
    return bad != 0;
}

static int scale_test;
static int check_experts(int LT, int MI, float b1, float b2, const int *rs, int ne){
    Model *m = calloc(1, sizeof(Model));
    m->c.latent = LT; m->c.moe_inter = MI; m->c.situ_b1 = b1; m->c.situ_b2 = b2;
    m->e_w1p = (int64_t)MI * LT / 2; m->e_w1s = (int64_t)MI * LT / 32;
    m->e_w2p = (int64_t)LT * MI / 2; m->e_w2s = (int64_t)LT * MI / 32;
    size_t off[6] = { 0, (size_t)m->e_w1p, (size_t)(m->e_w1p + m->e_w1s), (size_t)(m->e_w1p + m->e_w1s + m->e_w2p),
                      (size_t)(m->e_w1p + m->e_w1s + m->e_w2p + m->e_w2s), 0 };
    off[5] = off[4] + (size_t)m->e_w1p;
    size_t eb = off[5] + (size_t)m->e_w1s;
    int nrows = 1200, tot = 0, gb1 = LT / 32, gb2 = MI / 32;
    for(int e = 0; e < ne; e++) tot += rs[e];
    /* the experts: random codes, scales of 2^-17 .. 2^3; the rows: mostly within +-2, a few up to 60 */
    Slot *slots = calloc((size_t)ne, sizeof(Slot)); Slot **sl = malloc((size_t)ne * sizeof(Slot *));
    for(int e = 0; e < ne; e++){
        uint8_t *b = malloc(eb);
        for(size_t i = 0; i < eb; i++) b[i] = (uint8_t)(rnd32() >> 24);
        for(int k = 0; k < 3; k++){
            size_t s0 = off[2 * k + 1], s1 = s0 + (size_t)(k == 1 ? m->e_w2s : m->e_w1s);
            for(size_t i = s0; i < s1; i++) b[i] = scale_test ?
                (uint8_t)(e%2?109+(rnd32()>>28):119+(rnd32()>>30)) :
                (uint8_t)(110 + (rnd32() >> 24) % 21);
        }
        slots[e].buf = b; sl[e] = &slots[e];
    }
    float *z = malloc((size_t)nrows * LT * sizeof(float));
    for(size_t i = 0; i < (size_t)nrows * LT; i++){ z[i] = rndf(); if(rnd32() % 997 == 0) z[i] *= 30.0f; }
    int8_t *zq = malloc((size_t)nrows * LT); float *zs = malloc((size_t)nrows * gb1 * sizeof(float));
    mxfp4_qx(z, nrows, LT, zq, zs);
    int *first = malloc((size_t)ne * sizeof(int)), *pos = malloc((size_t)tot * sizeof(int)), *wave = malloc((size_t)ne * sizeof(int));
    for(int e = 0, f = 0; e < ne; e++){ first[e] = f; wave[e] = e; for(int i = 0; i < rs[e]; i++) pos[f + i] = (int)(rnd32() % (uint32_t)nrows); f += rs[e]; }
    /* the CPU: k3_wave over the pairs' gathered inputs, as k3_waves_run hands them over */
    int8_t *XQ = malloc((size_t)tot * LT), *GQ = malloc((size_t)tot * MI);
    float *XS = malloc((size_t)tot * gb1 * sizeof(float)), *GS = malloc((size_t)tot * gb2 * sizeof(float));
    float *G = malloc((size_t)tot * MI * sizeof(float)), *Yc = malloc((size_t)tot * LT * sizeof(float));
    for(int e = 0; e < tot; e++){
        memcpy(XQ + (size_t)e * LT, zq + (size_t)pos[e] * LT, (size_t)LT);
        memcpy(XS + (size_t)e * gb1, zs + (size_t)pos[e] * gb1, (size_t)gb1 * sizeof(float));
    }
    k3_wave(m, wave, ne, sl, first, rs, XQ, XS, NULL, G, GQ, GS, Yc);
    /* the device: the same experts, twice over its slots */
    float *Yg = k3cu_host_alloc((size_t)tot * LT * sizeof(float));
    int bad = 0, seen = 0;
    if(!Yg){ printf("no pinned memory\n"); return 1; }
    memset(Yg, 0xff, (size_t)tot * LT * sizeof(float));
    if(!k3cu_moe_begin(zq, zs, nrows, LT, MI, b1, b2, eb, off, Yg, tot)){ printf("k3cu_moe_begin failed\n"); return 1; }
    int *got = calloc((size_t)ne, sizeof(int)), tags[64];
    for(int e = 0; e < ne; e++){
        if(!k3cu_moe_expert(slots[e].buf, pos + first[e], rs[e], first[e], e)){ printf("k3cu_moe_expert failed\n"); return 1; }
        int n = k3cu_moe_poll(tags, 64);
        for(int i = 0; i < n; i++){ got[tags[i]]++; seen++; }
    }
    while(seen < ne){
        int n = k3cu_moe_poll(tags, 64);
        if(n < 0){ printf("k3cu_moe_poll failed\n"); return 1; }
        for(int i = 0; i < n; i++){ got[tags[i]]++; seen++; }
    }
    if(!k3cu_moe_end()){ printf("k3cu_moe_end failed\n"); return 1; }
    for(int e = 0; e < ne; e++) if(got[e] != 1){ printf("  expert %d reported %d times\n", e, got[e]); bad++; }
    size_t diff = 0, firstd = (size_t)-1;
    for(size_t i = 0; i < (size_t)tot * LT; i++)
        if(memcmp(Yc + i, Yg + i, 4)){ if(firstd == (size_t)-1) firstd = i; diff++; }
    if(diff){
        size_t p = firstd / LT, o = firstd % LT;
        printf("  pair %zu output %zu: CPU %a, device %a\n", p, o, Yc[firstd], Yg[firstd]);
        bad++;
    }
    printf("experts %dx%d (SiTU %g, %g): %d experts, %d pairs, %zu outputs: %zu differ\n",
           LT, MI, b1, b2, ne, tot, (size_t)tot * LT, diff);
#ifdef K31_ZEN4_KERNELS
    if(LT==3584&&MI==3072){
        uint8_t *tmp=malloc(eb);
        if(!tmp) return 1;
        for(int e=0;e<ne;e++){
            k34_transform(tmp,slots[e].buf,LT,MI,16,0);
            memcpy(slots[e].buf,tmp,eb);
            slots[e].tile=16;
        }
        free(tmp);
        float *yt=falloc((size_t)tot*LT);
        k3_wave(m,wave,ne,sl,first,rs,XQ,XS,NULL,G,GQ,GS,yt);
        if(memcmp(yt,Yc,(size_t)tot*LT*4)){ fprintf(stderr,"tile16 CPU prompt mismatch\n"); return 1; }
#ifdef K37_SITU8
        k34_full_mode=1; k37_fast=33;
        memset(yt,0xff,(size_t)tot*LT*4);
        memset(GQ,0x55,(size_t)tot*MI);
        memset(GS,0xff,(size_t)tot*MI/32*4);
        k3_wave(m,wave,ne,sl,first,rs,XQ,XS,NULL,G,GQ,GS,yt);
        if(k34.fused_rows!=(unsigned long long)tot||memcmp(yt,Yc,(size_t)tot*LT*4)){
            fprintf(stderr,"r37 fused CPU prompt mismatch\n"); return 1;
        }
        printf("r37 fused CPU prompt: %zu outputs identical\n",(size_t)tot*LT);
        k34_full_mode=k37_fast=0;
        k34.fused_rows=0;
#endif
        memset(Yg,0xff,(size_t)tot*LT*4);
        if(!k3cu_moe_begin(zq,zs,nrows,LT,MI,b1,b2,eb,off,Yg,tot)) return 1;
        int count=0;
        for(int e=0;e<ne;e++){
            if(k3cu_moe_tile16(slots[e].buf,pos+first[e],rs[e],first[e],e)!=1) return 1;
            int k=k3cu_moe_poll(tags,64);
            if(k<0) return 1;
            count+=k;
        }
        while(count<ne){
            if(k3cu_moe_wait()!=1) return 1;
            int k=k3cu_moe_poll(tags,64);
            if(k<=0) return 1;
            count+=k;
        }
        if(!k3cu_moe_end()||count!=ne||memcmp(Yg,Yc,(size_t)tot*LT*4)){
            fprintf(stderr,"tile16 CUDA prompt mismatch\n"); return 1;
        }
        printf("tile16 CPU and CUDA prompt vs native: %zu outputs identical\n",(size_t)tot*LT);
        if(scale_test){
            uint8_t *packed=malloc(eb), *back=malloc(eb);
            if(!packed||!back) return 1;
            for(int e=0;e<ne;e++){
                int bits=k38_encode(packed,slots[e].buf,0);
                if(bits!=(e%2?4:2)) return 1;
                k38_restore(back,packed,bits);
                if(memcmp(back,slots[e].buf,eb)) return 1;
                memset(slots[e].buf,0xcc,eb);
                memcpy(slots[e].buf,packed,K38_BYTES(bits));
                slots[e].scale_bits=bits;
            }
            free(packed); free(back);
            k34_full_mode=k38_compact=k34.decode=1;
            k37_fast=37; k35_kernel=3;
            if(scale_test==1) for(int mode=0;mode<3;mode++) for(int mask=0;mask<3;mask++)
                for(int cache=0;cache<=1;cache++){
                    k31_cpu.mode=mode; k31_cpu.block=128;
                    k36_mask=mask==0?239:mask==1?255:0;
                    k38_bias_cache=cache;
                    memset(yt,0xff,(size_t)tot*LT*4);
                    k3_wave(m,wave,ne,sl,first,rs,XQ,XS,NULL,NULL,GQ,GS,yt);
                    if(memcmp(yt,Yc,(size_t)tot*LT*4)){
                        fprintf(stderr,"K38 decode mismatch mode=%d mask=%u bias=%d\n",mode,k36_mask,cache);
                        return 1;
                    }
                }
            memset(yt,0xff,(size_t)tot*LT*4);
            k3_wave(m,wave,ne,sl,first,rs,XQ,XS,NULL,G,GQ,GS,yt);
            if(memcmp(yt,Yc,(size_t)tot*LT*4)) return 1;
            prompt40=1; k34.decode=0; corrected40=0;
            memset(yt,0xff,(size_t)tot*LT*4);
            k3_wave(m,wave,ne,sl,first,rs,XQ,XS,NULL,G,GQ,GS,yt);
            if(corrected40!=(unsigned)tot||memcmp(yt,Yc,(size_t)tot*LT*4)) return 1;
            printf("K40 CPU corrections: %zu outputs identical\n",(size_t)tot*LT);
            prompt40=0; k34.decode=1;
            memset(Yg,0xff,(size_t)tot*LT*4);
            if(!k3cu_moe_begin(zq,zs,nrows,LT,MI,b1,b2,eb,off,Yg,tot)) return 1;
            if(k3cu_moe_scale24(slots[0].buf,pos,1,0,0,3)) return 1;
            count=0;
            for(int e=0;e<ne;e++){
                if(!k3cu_moe_scale24(slots[e].buf,pos+first[e],rs[e],first[e],e,slots[e].scale_bits)) return 1;
                int k=k3cu_moe_poll(tags,64);
                if(k<0) return 1;
                count+=k;
            }
            while(count<ne){
                if(!k3cu_moe_wait()) return 1;
                int k=k3cu_moe_poll(tags,64);
                if(k<=0) return 1;
                count+=k;
            }
            if(!k3cu_moe_end()||count!=ne||memcmp(Yg,Yc,(size_t)tot*LT*4)) return 1;
            const uint8_t *src=slots[0].buf;
            if(!k3cu_moe_begin(zq,zs,nrows,LT,MI,b1,b2,eb,off,Yg,tot)||
               k3cu_moe_piece40(src,0,4097,77,2)||k3cu_moe_piece40(src,0,eb,77,2)||
               !k3cu_moe_piece40(src,0,4096,77,2)||k3cu_moe_piece40(src,0,8192,77,2)||
               k3cu_moe_piece40(src,4096,4096,78,2)||k3cu_moe_piece40(src,4096,4096,77,4)||
               k3cu_moe_submit40(src,pos,1,0,77,2,4)||!k3cu_moe_end()) return 1;
            for(int mode=1;mode<=4;mode++){
                /* Drain a cancelled step without polling. Its tags must
                 * never alias the next generation, even on slot wrap. */
                if(!k3cu_moe_begin(zq,zs,nrows,LT,MI,b1,b2,eb,off,Yg,tot)) return 1;
                if(k3cu_moe_submit40(slots[0].buf,pos,1,0,0,3,mode)||
                   k3cu_moe_submit40(slots[0].buf,pos,1,tot,0,2,mode)||
                   !k3cu_moe_submit40(slots[0].buf,pos,rs[0],0,1234,2,mode)||
                   !k3cu_moe_end()) return 1;
                memset(Yg,0xff,(size_t)tot*LT*4);
                memset(got,0,sizeof(int)*ne);
                if(!k3cu_moe_begin(zq,zs,nrows,LT,MI,b1,b2,eb,off,Yg,tot)) return 1;
                count=0;
                for(int e=0;e<ne;e++){
                    if(mode==4&&!(e&1)){
                        int bits=slots[e].scale_bits;
                        const uint8_t *p=slots[e].buf;
                        size_t n=eb/136*(128+bits), cut=n/3&~(size_t)4095;
                        if(!k3cu_moe_piece40(p,cut,cut,e,bits)||!k3cu_moe_piece40(p,2*cut,n-2*cut,e,bits)||
                           !k3cu_moe_piece40(p,0,cut,e,bits)||k3cu_moe_submit40(p,pos,1,0,e+1,bits,4)) return 1;
                    }
                    if(!k3cu_moe_submit40(slots[e].buf,pos+first[e],rs[e],first[e],e,slots[e].scale_bits,mode)) return 1;
                    if((e&3)!=3) continue;
                    int k=k3cu_moe_poll(tags,64);
                    if(k<0) return 1;
                    for(int i=0;i<k;i++) if((unsigned)tags[i]>=(unsigned)ne||got[tags[i]]++) return 1;
                    count+=k;
                }
                while(count<ne){
                    if(k3cu_moe_wait()!=1) return 1;
                    int k=k3cu_moe_poll(tags,64);
                    if(k<=0) return 1;
                    for(int i=0;i<k;i++) if((unsigned)tags[i]>=(unsigned)ne||got[tags[i]]++) return 1;
                    count+=k;
                }
                if(!k3cu_moe_end()||count!=ne||memcmp(Yg,Yc,(size_t)tot*LT*4)){
                    fprintf(stderr,"K40 mismatch mode=%d rows=%d\n",mode,tot);
                    return 1;
                }
                printf("K40 mode=%d jobs=%d %zu outputs identical\n",mode,ne,(size_t)tot*LT);
            }
            if(scale_test==1)
                printf("K38 S=1..8 x 2/4 bits, 18 decode variants, CPU and CUDA prompt vs native: %zu outputs identical\n",(size_t)tot*LT);
            else printf("K38 S=9..1100, CPU and CUDA prompt vs native: %zu outputs identical\n",(size_t)tot*LT);
        }
        free(yt);
    }
#endif
    k3cu_host_free(Yg);
    for(int e = 0; e < ne; e++) free(slots[e].buf);
    free(slots); free(sl); free(z); free(zq); free(zs); free(first); free(pos); free(wave);
    free(XQ); free(GQ); free(XS); free(GS); free(G); free(Yc); free(got); free(m);
    return bad;
}

static int check_dense_dev(int fmt, int S, int I, int O, int gs);
static int check_router(int C, int D, int E);
static int check_shared(int C, int D, int MI, int ns, int gs);
static int check_kda(int C, int D, int H, int hd, int K, int card);
/* g_pin: the card's calls given registered host rows (k3cu_host_register), which they move on a copy
 * stream beside their kernels (backend_cuda_k3.cu, pipe_rows); 0: pageable rows, the driver's staging */
static int g_pin;
static int pin_rows(void *a, size_t na, void *b, size_t nb){
    if(!g_pin) return 1;
    if(!k3cu_host_register(a, na)) return 0;
    if(!k3cu_host_register(b, nb)){ k3cu_host_unregister(a); return 0; }
    return 1;
}
static void unpin_rows(void *a, void *b){ if(g_pin){ k3cu_host_unregister(a); k3cu_host_unregister(b); } }
static const char *pin_tag(void){ return g_pin ? " (registered rows)" : ""; }

/* 3. The dense matrices the device does not hold: k3cu_matmul against matmul_i4_grouped
 *    (fmt 4) and matmul_q (fmt 1), every output the same bytes. */
static int check_dense(int fmt, int S, int I, int O, int gs){
    size_t wb = fmt == 4 ? (size_t)O * (I / 2) : (size_t)O * I, ns = fmt == 4 ? (size_t)O * (I / gs) : (size_t)O;
    uint8_t *w = malloc(wb); float *sc = malloc(ns * sizeof(float));
    float *x = malloc((size_t)S * I * sizeof(float)), *yc = malloc((size_t)S * O * sizeof(float)), *yg = malloc((size_t)S * O * sizeof(float));
    for(size_t i = 0; i < wb; i++) w[i] = (uint8_t)(rnd32() >> 24);
    for(size_t i = 0; i < ns; i++) sc[i] = rndf() * 0.01f;
    for(size_t i = 0; i < (size_t)S * I; i++) x[i] = rndf();
    if(fmt == 4) matmul_i4_grouped(yc, x, w, sc, S, I, O, gs);
    else matmul_q(yc, x, (const int8_t *)w, sc, S, I, O);
    memset(yg, 0xff, (size_t)S * O * sizeof(float));
    int ok = pin_rows(x, (size_t)S * I * 4, yg, (size_t)S * O * 4) && k3cu_matmul(fmt, yg, x, w, sc, S, I, O, gs);
    unpin_rows(x, yg);
    size_t diff = 0;
    for(size_t i = 0; i < (size_t)S * O; i++) if(memcmp(yc + i, yg + i, 4)) diff++;
    printf("dense %s %dx%d%s%s, %d rows%s: %s%zu of %zu differ\n", fmt == 4 ? "int4" : "int8", O, I,
           fmt == 4 ? ", groups of " : "", fmt == 4 ? (gs == 64 ? "64" : gs == 32 ? "32" : "128") : "", S, pin_tag(),
           ok ? "" : "FAILED to run; ", diff, (size_t)S * O);
    free(w); free(sc); free(x); free(yc); free(yg);
    return !ok || diff;
}

/* 4. A prompt step's gated MLA attention: k3cu_mla against mla_forward's loop, copied here
 *    with the functions it calls (w_addrow, k3_mla_scores_g, softmax_, k3_rowdot8_i8,
 *    sigmoidf_): every output the same bytes. K > 0: Kimi K3.1's sparse rows, k3cu_mla_mask
 *    against the loop over each row's K picked positions (k3_dsa_pick of random scores; a row
 *    with no more than K positions attends all of them). */
static int check_mla_ks(int H, int qn, int qr, int vh, int kvl, int pos0, int C, int K, int lists);
static int check_mla(int H, int qn, int qr, int vh, int kvl, int pos0, int C){ return check_mla_ks(H, qn, qr, vh, kvl, pos0, C, 0, 0); }
/* K3.1's rows: k3cu_mla_mask (every position, the unselected weighing 0), then k3cu_mla_sel (the
 * selecting rows over their lists), each against the CPU's loop */
static int check_mla_k(int H, int qn, int qr, int vh, int kvl, int pos0, int C, int K){
    return check_mla_ks(H, qn, qr, vh, kvl, pos0, C, K, 0) + check_mla_ks(H, qn, qr, vh, kvl, pos0, C, K, 1);
}
static int check_mla_ks(int H, int qn, int qr, int vh, int kvl, int pos0, int C, int K, int lists){
    const int N = pos0 + C, qh = qn + qr, O = H * (qn + vh);
    float *Lc = malloc((size_t)N * kvl * sizeof(float)), *Rc = malloc((size_t)N * (qr ? qr : 1) * sizeof(float));
    float *qv = malloc((size_t)C * H * qh * sizeof(float)), *gv = malloc((size_t)C * H * vh * sizeof(float));
    float *cc = malloc((size_t)C * H * vh * sizeof(float)), *cg = malloc((size_t)C * H * vh * sizeof(float));
    W kvb; memset(&kvb, 0, sizeof kvb);
    kvb.fmt = 1; kvb.O = O; kvb.I = kvl;
    kvb.q8 = malloc((size_t)O * kvl); kvb.s = malloc((size_t)O * sizeof(float));
    for(size_t i = 0; i < (size_t)N * kvl; i++) Lc[i] = rndf();
    for(size_t i = 0; i < (size_t)N * qr; i++) Rc[i] = rndf();
    for(size_t i = 0; i < (size_t)C * H * qh; i++) qv[i] = rndf();
    for(size_t i = 0; i < (size_t)C * H * vh; i++) gv[i] = rndf();
    for(size_t i = 0; i < (size_t)O * kvl; i++){ int v = (int)(rnd32() >> 24) - 128; kvb.q8[i] = (int8_t)(v < -127 ? -127 : v); }
    for(int r = 0; r < O; r++) kvb.s[r] = 0.004f * (1.0f + 0.1f * rndf());
    const float scale = 1.0f / sqrtf((float)qh);
    int *sel = K ? malloc((size_t)C * K * sizeof(int)) : NULL, *ns = K ? malloc((size_t)C * sizeof(int)) : NULL;
    if(K){
        float *sc = falloc(N), *tmp = falloc(N);
        for(int tt = 0; tt < C; tt++){
            const int nt = pos0 + tt + 1;
            ns[tt] = -1;
            if(nt <= K) continue;
            for(int t = 0; t < nt; t++) sc[t] = rndf();
            ns[tt] = k3_dsa_pick(sel + (int64_t)tt * K, sc, tmp, nt, K);
        }
        free(sc); free(tmp);
    }
    for(int tt = 0; tt < C; tt++){
        const int *sl = K && ns[tt] >= 0 ? sel + (int64_t)tt * K : NULL;
        int nt = sl ? ns[tt] : pos0 + tt + 1;
        const float *qvt = qv + (int64_t)tt * H * qh, *gvt = gv + (int64_t)tt * H * vh;
        float *ctxt = cc + (int64_t)tt * H * vh;
        const int ngr = (H + K3_MLA_G - 1) / K3_MLA_G;
        #pragma omp parallel for schedule(dynamic)
        for(int hg = 0; hg < ngr; hg++){
            const int h0 = hg * K3_MLA_G, nh = H - h0 < K3_MLA_G ? H - h0 : K3_MLA_G;
            float *qab = falloc((int64_t)K3_MLA_G * kvl), *scs = falloc((int64_t)K3_MLA_G * nt);
            const float *qrps[K3_MLA_G];
            for(int g = 0; g < nh; g++){
                const float *qp = qvt + (int64_t)(h0 + g) * qh;
                int rbase = (h0 + g) * (qn + vh);
                float *qabs = qab + (int64_t)g * kvl; memset(qabs, 0, kvl * sizeof(float));
                for(int d = 0; d < qn; d++) w_addrow(&kvb, rbase + d, qp[d], qabs);
                qrps[g] = qp + qn;
            }
            k3_mla_scores_g(scs, qab, qrps, nh, Lc, Rc, nt, kvl, qr, scale, sl);
            for(int g = 0; g < nh; g++){
                const int h = h0 + g, rbase = h * (qn + vh);
                float *sc = scs + (int64_t)g * nt;
                softmax_(sc, nt);
                float clat[4096]; memset(clat, 0, kvl * sizeof(float));
                for(int t = 0; t < nt; t++){
                    const float *Lt = Lc + (int64_t)(sl ? sl[t] : t) * kvl; float s2 = sc[t];
                    for(int i = 0; i < kvl; i++) clat[i] += s2 * Lt[i];
                }
                float *cx = ctxt + (int64_t)h * vh;
                int d = 0;
                for(; d + 8 <= vh; d += 8){
                    float rd[8];
                    k3_rowdot8_i8(&kvb, rbase + qn + d, clat, rd);
                    for(int j = 0; j < 8; j++) cx[d + j] = rd[j] * sigmoidf_(gvt[(int64_t)h * vh + d + j]);
                }
                for(; d < vh; d++) cx[d] = w_rowdot(&kvb, rbase + qn + d, clat) * sigmoidf_(gvt[(int64_t)h * vh + d]);
            }
            free(qab); free(scs);
        }
    }
    memset(cg, 0xff, (size_t)C * H * vh * sizeof(float));
    int ok;
    if(K){
        const int mw = (N + 31) / 32;
        uint32_t *mask = calloc((size_t)C * mw, sizeof(uint32_t));
        for(int tt = 0; tt < C; tt++){
            uint32_t *mrow = mask + (size_t)tt * mw;
            if(ns[tt] < 0) for(int t = 0; t < pos0 + tt + 1; t++) mrow[t >> 5] |= 1u << (t & 31);
            else for(int j = 0; j < ns[tt]; j++){ const int t = sel[(int64_t)tt * K + j]; mrow[t >> 5] |= 1u << (t & 31); }
        }
        ok = lists ? k3cu_mla_sel(Lc, Rc, N, pos0, C, qv, gv, kvb.q8, kvb.s, H, qn, qr, vh, kvl, scale, mask, mw, K, cg)
                   : k3cu_mla_mask(Lc, Rc, N, pos0, C, qv, gv, kvb.q8, kvb.s, H, qn, qr, vh, kvl, scale, mask, mw, cg);
        free(mask);
    } else
        ok = k3cu_mla(Lc, Rc, N, pos0, C, qv, gv, kvb.q8, kvb.s, H, qn, qr, vh, kvl, scale, cg);
    size_t diff = 0, first = (size_t)-1;
    for(size_t i = 0; i < (size_t)C * H * vh; i++) if(memcmp(cc + i, cg + i, 4)){ if(first == (size_t)-1) first = i; diff++; }
    if(diff) printf("  output %zu: CPU %a, device %a\n", first, cc[first], cg[first]);
    printf("MLA %d heads (%d+%d, v %d, latent %d), rows %d..%d%s: %s%zu of %zu differ\n", H, qn, qr, vh, kvl,
           pos0, N - 1, !K ? "" : lists ? ", K3.1's picks over their lists (k3cu_mla_sel)" : ", K3.1's picks (k3cu_mla_mask)",
           ok ? "" : "FAILED to run; ", diff, (size_t)C * H * vh);
    free(Lc); free(Rc); free(qv); free(gv); free(cc); free(cg); free(kvb.q8); free(kvb.s); free(sel); free(ns);
    return !ok || diff;
}

/* 5. The bf16 router: k3cu_router against k3_router_scores, every score the same bytes. */
static int check_router(int C, int D, int E){
    Moe o; memset(&o, 0, sizeof o);
    o.router16 = malloc((size_t)E * D * sizeof(uint16_t));
    float *x = malloc((size_t)C * D * sizeof(float)), *sc = malloc((size_t)C * E * sizeof(float)), *sg = malloc((size_t)C * E * sizeof(float));
    for(size_t i = 0; i < (size_t)E * D; i++){ float v = rndf() * 0.02f; uint32_t b; memcpy(&b, &v, 4); o.router16[i] = (uint16_t)(b >> 16); }
    for(size_t i = 0; i < (size_t)C * D; i++) x[i] = rndf();
    k3_router_scores(&o, sc, x, C, D, E);
    memset(sg, 0xff, (size_t)C * E * sizeof(float));
    int ok = pin_rows(x, (size_t)C * D * 4, sg, (size_t)C * E * 4) && k3cu_router(sg, x, o.router16, C, D, E);
    unpin_rows(x, sg);
    size_t diff = 0;
    for(size_t i = 0; i < (size_t)C * E; i++) if(memcmp(sc + i, sg + i, 4)) diff++;
    printf("router %d experts x %d, %d rows%s: %s%zu of %zu differ\n", E, D, C, pin_tag(), ok ? "" : "FAILED to run; ", diff, (size_t)C * E);
    free(o.router16); free(x); free(sc); free(sg);
    return !ok || diff;
}

/* 6. The shared experts: k3cu_shared against k3_shared (three matmul_i4_grouped and situf_). */
static void rand_i4(W *w, int O, int I, int gs){
    memset(w, 0, sizeof *w);
    w->fmt = 4; w->O = O; w->I = I; w->gs = gs;
    w->q4 = malloc((size_t)O * (I / 2)); w->s = malloc((size_t)O * (I / gs) * sizeof(float));
    for(size_t i = 0; i < (size_t)O * (I / 2); i++) w->q4[i] = (uint8_t)(rnd32() >> 24);
    for(size_t i = 0; i < (size_t)O * (I / gs); i++) w->s[i] = 0.01f * (1.0f + 0.2f * rndf());
}
static int check_shared(int C, int D, int MI, int ns, int gs){
    Model *m = calloc(1, sizeof(Model));
    m->c.hidden = D; m->c.moe_inter = MI; m->c.n_shared = ns; m->c.situ_b1 = 4.0f; m->c.situ_b2 = 25.0f;
    const int I = MI * ns;
    Moe o; memset(&o, 0, sizeof o);
    rand_i4(&o.sh_gate, I, D, gs); rand_i4(&o.sh_up, I, D, gs); rand_i4(&o.sh_down, D, I, gs);
    float *x = malloc((size_t)C * D * sizeof(float)), *sg = malloc((size_t)C * D * sizeof(float));
    for(size_t i = 0; i < (size_t)C * D; i++) x[i] = rndf();
    float *sc = k3_shared(m, &o, x, C);
    memset(sg, 0xff, (size_t)C * D * sizeof(float));
    int ok = pin_rows(x, (size_t)C * D * 4, sg, (size_t)C * D * 4) &&
             k3cu_shared(sg, x, C, D, I, o.sh_gate.q4, o.sh_gate.s, o.sh_up.q4, o.sh_up.s, gs, o.sh_down.q4, o.sh_down.s, gs, 4.0f, 25.0f);
    unpin_rows(x, sg);
    size_t diff = 0;
    for(size_t i = 0; i < (size_t)C * D; i++) if(memcmp(sc + i, sg + i, 4)) diff++;
    printf("shared experts %dx%d (%d of %d), %d rows%s: %s%zu of %zu differ\n", D, I, ns, MI, C, pin_tag(), ok ? "" : "FAILED to run; ", diff, (size_t)C * D);
    free(sc); free(sg); free(x);
    W *ws[3] = {&o.sh_gate, &o.sh_up, &o.sh_down};
    for(int k = 0; k < 3; k++){ free(ws[k]->q4); free(ws[k]->s); }
    free(m);
    return !ok || diff;
}

/* 7. A prompt step's KDA layer: kda_forward through k3cu_kda against its by-step path on the
 *    CPU, the output, the recurrent state and the conv windows the same bytes. The projections
 *    in the mask `card` (1 q, 2 k, 4 v, 8 g, 16 o) go to coli_cuda.dll first: the CPU path then
 *    multiplies them there (w_matmul), the GPU path on that copy in its own kernel; the others
 *    stay the host's. Rows in several of k3cu_kda's pieces. */
static int g_cuda_up = -1;
/* One upload per matrix, many overlapping calls. Compare every output
 * with the CPU, including the small decode kernels and the 5-8 row path. */
static int check_shared_decode(void){
    if(g_cuda_up<0){ int dev=0; g_cuda_up=coli_cuda_init(&dev,1)?1:0; }
    if(!g_cuda_up||!k3cu_shared_available()){ puts("resident shared decode: unavailable"); return 1; }
    const int D=7168, I=6144;
    Model *m=calloc(1,sizeof *m);
    if(!m) return 1;
    m->c.hidden=D; m->c.moe_inter=I/2; m->c.n_shared=2;
    m->c.situ_b1=4; m->c.situ_b2=25; m->c.index_hd=128;
    Moe o={0}; W *w[]={&o.sh_gate,&o.sh_up,&o.sh_down};
    K3cuShared j={.D=D,.I=I,.b1=4,.b2=25};
    ColiCudaTensor *t[3]={0};
    int ok=1;
    for(int k=0;k<3;k++){
        rand_i4(w[k],k==2?D:I,k==2?I:D,64);
        ok=ok&&coli_cuda_tensor_upload_g(&t[k],w[k]->q4,w[k]->s,4,w[k]->I,w[k]->O,0,64)&&
           coli_cuda_tensor_dev_ptrs(t[k],&j.w[k],&j.s[k],&j.gs[k])==4;
    }
    float *x=falloc(8*D), *out=falloc(8*D);
    int ns[]={1,2,3,4,5,6,7,8,1};
    j.rows=9;
    if(k3cu_shared_submit(&j,x)||k3cu_shared_finish(out)) ok=0;
    for(size_t a=0;a<sizeof ns/sizeof *ns&&ok;a++){
        j.rows=ns[a];
        size_t bytes=(size_t)j.rows*D*sizeof(float);
        for(int p=0;p<j.rows*D;p++) x[p]=rndf();
        ok=k3cu_shared_submit(&j,x)&&!k3cu_shared_submit(&j,x);
        float *ref=k3_shared(m,&o,x,j.rows);
        memset(x,0,bytes);
        if(!k3cu_shared_finish(out)||k3cu_shared_finish(out)||memcmp(out,ref,bytes)) ok=0;
        if(!ok) fprintf(stderr,"shared decode failed at %d rows\n",j.rows);
        free(ref);
    }
    if(ok){
        j.rows=31;
        if(k3cu_shared_prompt40(&j,x,out)) return 1;
        free(x); free(out);
        const int rows[]={33,1025};
        for(int i=0;i<2;i++){
            j.rows=rows[i];
            size_t count=(size_t)j.rows*D;
            x=falloc(count); out=falloc(count);
            for(size_t p=0;p<count;p++) x[p]=rndf();
            float *ref=k3_shared(m,&o,x,j.rows);
            if(i&&(!k3cu_host_register(x,count*4)||!k3cu_host_register(out,count*4))) return 1;
            if(!k3cu_shared_prompt40(&j,x,out)||memcmp(ref,out,count*4)) return 1;
            if(i){ k3cu_host_unregister(x); k3cu_host_unregister(out); }
            printf("resident shared prompt %d rows, %zu outputs identical\n",j.rows,count);
            free(ref);
            if(!i){ free(x); free(out); }
        }
    }
    for(int k=0;k<3;k++){
        if(t[k]) coli_cuda_tensor_free(t[k]);
        free(w[k]->q4); free(w[k]->s);
    }
    free(x); free(out); free(m);
    printf("resident shared decode 7168x6144, rows 1..8: %s\n",ok?"identical":"FAILED");
    return !ok;
}
/* 3b. The same on coli_cuda.dll's copy of the matrix (its int4 nibbles flipped), k3cu_matmul_dev: a
 *     decode step's 1 to 4 rows (k3_mv4, k3_mv8), a few more (k3_dense), a prompt's (k3_dense_s4,
 *     k3_dense_o8), pieces cut short by K3_MMBYTES; every output matmul_i4_grouped's or matmul_q's bytes. */
static int check_dense_dev(int fmt, int S, int I, int O, int gs){
    if(g_cuda_up < 0){ int dev = 0; g_cuda_up = coli_cuda_init(&dev, 1) ? 1 : 0; }
    if(!g_cuda_up){ printf("dense on the card: no coli_cuda.dll: skipped\n"); return 0; }
    size_t wb = fmt == 4 ? (size_t)O * (I / 2) : (size_t)O * I, ns = fmt == 4 ? (size_t)O * (I / gs) : (size_t)O;
    uint8_t *w = malloc(wb); float *sc = malloc(ns * sizeof(float));
    float *x = malloc((size_t)S * I * sizeof(float)), *yc = malloc((size_t)S * O * sizeof(float)), *yg = malloc((size_t)S * O * sizeof(float));
    for(size_t i = 0; i < wb; i++) w[i] = (uint8_t)(rnd32() >> 24);
    for(size_t i = 0; i < ns; i++) sc[i] = rndf() * 0.01f;
    for(size_t i = 0; i < (size_t)S * I; i++) x[i] = rndf();
    if(fmt == 4) matmul_i4_grouped(yc, x, w, sc, S, I, O, gs);
    else matmul_q(yc, x, (const int8_t *)w, sc, S, I, O);
    memset(yg, 0xff, (size_t)S * O * sizeof(float));
    ColiCudaTensor *t = NULL;
    const void *dw = NULL; const float *ds = NULL; int tgs = 0;
    int ok = coli_cuda_tensor_upload_g(&t, w, sc, fmt, I, O, 0, fmt == 4 ? gs : 0) &&
             coli_cuda_tensor_dev_ptrs(t, &dw, &ds, &tgs) == fmt && pin_rows(x, (size_t)S * I * 4, yg, (size_t)S * O * 4) &&
             k3cu_matmul_dev(fmt, yg, x, dw, ds, S, I, O, tgs);
    unpin_rows(x, yg);
    size_t diff = 0, first = (size_t)-1;
    for(size_t i = 0; i < (size_t)S * O; i++) if(memcmp(yc + i, yg + i, 4)){ if(first == (size_t)-1) first = i; diff++; }
    if(diff) printf("  output %zu: CPU %a, device %a\n", first, yc[first], yg[first]);
    printf("dense on the card %s %dx%d%s%s, %d rows%s: %s%zu of %zu differ\n", fmt == 4 ? "int4" : "int8", O, I,
           fmt == 4 ? ", groups of " : "", fmt == 4 ? (gs == 64 ? "64" : gs == 32 ? "32" : "128") : "", S, pin_tag(),
           ok ? "" : "FAILED to run; ", diff, (size_t)S * O);
    if(t) coli_cuda_tensor_free(t);
    free(w); free(sc); free(x); free(yc); free(yg);
    return !ok || diff;
}
static int check_pool(void){
    int dev=0;
    if(!coli_cuda_init(&dev,1)) return 1;
    Model *m=calloc(1,sizeof *m);
    enum { D=256,H=128,E=17 };
    Moe o={0};
    W b={.fmt=1,.I=D,.O=E};
    b.q8=malloc(D*E); b.s=falloc(E);
    for(int i=0;i<D*E;i++) b.q8[i]=(int8_t)rnd32();
    for(int i=0;i<E;i++) b.s[i]=rndf()*.01f;
    rand_i4(&o.sh_gate,H,D,64); rand_i4(&o.sh_up,H,D,64); rand_i4(&o.sh_down,D,H,64);
    m->c.hidden=D; m->c.moe_inter=H; m->c.n_shared=1; m->c.situ_b1=4; m->c.situ_b2=25;
    K32Group g[2];
    if(!k32_group(g,0,&o.sh_gate,&o.sh_up,&o.sh_down)||!k32_group(g+1,1,&b,NULL,NULL)) return 1;
    size_t cursor=0,size=k32_group_size(g)+k32_group_size(g+1);
    if(k32_pool(m,g,0,2,1,0,1,0)||k32_pool(m,g,0,2,1,0,64u<<20,0)!=size) return 1;
    uint8_t tmp[1031];
    m->dense_pool_bytes=k32_group_size(g)-1;
    if(k32_pack_group(m,g,&cursor,tmp,sizeof tmp)||cursor||o.sh_gate.packed_w) return 1;
    m->dense_pool_bytes=size;
    for(int i=0;i<2;i++) if(!k32_pack_group(m,g+i,&cursor,tmp,sizeof tmp)) return 1;
    if(cursor!=size) return 1;
    float x[8*D],out[8*D],ref[8*E];
    for(int i=0;i<8*D;i++) x[i]=rndf();
    for(int n=1;n<=8;n++){
        g_k3_cuda_dense=0;
        float *sd=k3_shared(m,&o,x,n);
        matmul_q(ref,x,b.q8,b.s,n,D,E);
        g_k3_cuda_dense=g_k3_cuda_exact=g_k31_shared=1;
        if(!k31_shared_submit(m,&o,x,n)||!k3cu_shared_finish(out)||memcmp(sd,out,n*D*sizeof(float))) return 1;
        free(sd);
        w_matmul(out,x,&b,n);
        if(!g_k3_cuda_dense||memcmp(ref,out,n*E*sizeof(float))) return 1;
    }
    g_k3_cuda_dense=g_k3_cuda_exact=g_k31_shared=0;
    for(int i=0;i<2;i++) for(int k=0;k<g[i].n;k++) w_release_host(g[i].w[k]);
    coli_cuda_pipe_free(dev,m->dense_pool);
    free(m);
    puts("K3.1 packed INT4 triples and INT8 projections, rows 1..8: identical");
    return 0;
}
static void kda_rand(float *p, size_t n, float s){ for(size_t i = 0; i < n; i++) p[i] = rndf() * s; }
static int chain_test;
static int check_kda(int C, int D, int H, int hd, int K, int card){
    const int P = H * hd;
    Model *m = calloc(1, sizeof(Model));
    Layer *l = calloc(1, sizeof(Layer));
    m->c.hidden = D; m->c.kda_heads = H; m->c.kda_hd = hd; m->c.kda_proj = P; m->c.conv_k = K;
    m->c.gate_lb = -5.0f; m->c.eps = 1e-5f;
    l->kda = 1;
    Kda *a = &l->a;
    W *ws[5] = {&a->q, &a->k, &a->v, &a->g, &a->o};
    for(int i = 0; i < 5; i++){ const int I = i < 4 ? D : P; rand_i4(ws[i], i < 4 ? P : D, I, I < 64 ? I : 64); }
    a->fa = malloc((size_t)hd * D * 4); a->fb = malloc((size_t)P * hd * 4); a->bp = malloc((size_t)H * D * 4);
    a->conv_q = malloc((size_t)P * K * 4); a->conv_k = malloc((size_t)P * K * 4); a->conv_v = malloc((size_t)P * K * 4);
    a->dt = malloc((size_t)P * 4); a->A = malloc((size_t)H * 4); a->onw = malloc((size_t)hd * 4);
    kda_rand(a->fa, (size_t)hd * D, 0.02f); kda_rand(a->fb, (size_t)P * hd, 0.2f); kda_rand(a->bp, (size_t)H * D, 0.02f);
    kda_rand(a->conv_q, (size_t)P * K, 0.5f); kda_rand(a->conv_k, (size_t)P * K, 0.5f); kda_rand(a->conv_v, (size_t)P * K, 0.5f);
    kda_rand(a->dt, (size_t)P, 0.5f);
    for(int h = 0; h < H; h++) a->A[h] = 1.0f + 0.25f * rndf();
    for(int e = 0; e < hd; e++) a->onw[e] = 1.0f + 0.1f * rndf();
    float *kst = malloc((size_t)H * hd * hd * 4), *win[3], *st0 = malloc((size_t)H * hd * hd * 4), *w0[3], *stc = malloc((size_t)H * hd * hd * 4), *wc[3];
    kda_rand(st0, (size_t)H * hd * hd, 0.1f);
    for(int w = 0; w < 3; w++){
        win[w] = malloc((size_t)P * K * 4); w0[w] = malloc((size_t)P * K * 4); wc[w] = malloc((size_t)P * K * 4);
        kda_rand(w0[w], (size_t)P * K, 1.0f);
    }
    m->kstate = &kst; m->cwq = &win[0]; m->cwk = &win[1]; m->cwv = &win[2];
    float *x = malloc((size_t)C * D * 4), *oc = malloc((size_t)C * D * 4), *og = malloc((size_t)C * D * 4);
    kda_rand(x, (size_t)C * D, 1.0f);
    int up = 1;
    if(card){
        if(g_cuda_up < 0){ int dev = 0; g_cuda_up = coli_cuda_init(&dev, 1) ? 1 : 0; g_k3_cuda_dev = 0; }
        if(!g_cuda_up){ printf("KDA: no coli_cuda.dll: the card's projections skipped\n"); card = 0; }
        for(int i = 0; i < 5 && card; i++)
            if(card >> i & 1)
                up &= coli_cuda_tensor_upload_g((ColiCudaTensor **)&ws[i]->cuda, ws[i]->q4, ws[i]->s, 4, ws[i]->I, ws[i]->O, 0, 64);
        g_k3_cuda_exact = 1;
    }
    /* the CPU's: the by-step path, every projection the host's */
    memcpy(kst, st0, (size_t)H * hd * hd * 4);
    for(int w = 0; w < 3; w++) memcpy(win[w], w0[w], (size_t)P * K * 4);
    g_k3_kda_gpu = 0; g_k3g_on = 0; g_k3_cuda_dense = 0;
    kda_forward(m, l, 0, x, C, oc);
    memcpy(stc, kst, (size_t)H * hd * hd * 4);
    for(int w = 0; w < 3; w++) memcpy(wc[w], win[w], (size_t)P * K * 4);
    /* the GPU's, the card's projections there */
    memcpy(kst, st0, (size_t)H * hd * hd * 4);
    for(int w = 0; w < 3; w++) memcpy(win[w], w0[w], (size_t)P * K * 4);
    g_k3_kda_gpu = 1; g_k3g_on = 1; m->t_kda_gpu = 0; g_k3_cuda_dense = card != 0;
    memset(og, 0xff, (size_t)C * D * 4);
    const int pinned = pin_rows(x, (size_t)C * D * 4, og, (size_t)C * D * 4);
    kda_forward(m, l, 0, x, C, og);
    if(pinned) unpin_rows(x, og);
    const int ran = m->t_kda_gpu > 0 && pinned;
    g_k3g_on = 0;
    size_t dout = 0, dst = 0, dwin = 0, first = (size_t)-1;
    for(size_t i = 0; i < (size_t)C * D; i++) if(memcmp(oc + i, og + i, 4)){ if(first == (size_t)-1) first = i; dout++; }
    for(size_t i = 0; i < (size_t)H * hd * hd; i++) if(memcmp(stc + i, kst + i, 4)) dst++;
    for(int w = 0; w < 3; w++) for(size_t i = 0; i < (size_t)P * K; i++) if(memcmp(wc[w] + i, win[w] + i, 4)) dwin++;
    if(dout) printf("  output %zu: CPU %a, device %a\n", first, oc[first], og[first]);
    printf("KDA %d heads of %d, %d columns, conv %d, card's projections 0x%02x, %d rows%s: %s%zu of %zu outputs, %zu of %zu state, "
           "%zu of %zu window values differ\n", H, hd, D, K, card, C, pin_tag(), ran && up ? "" : "FAILED to run on the GPU; ",
           dout, (size_t)C * D, dst, (size_t)H * hd * hd, dwin, (size_t)3 * P * K);
    if(card){   /* the by-step path with the card's projections: w_matmul's k3cu_matmul_dev */
        memcpy(kst, st0, (size_t)H * hd * hd * 4);
        for(int w = 0; w < 3; w++) memcpy(win[w], w0[w], (size_t)P * K * 4);
        g_k3_kda_gpu = 0;
        memset(og, 0xff, (size_t)C * D * 4);
        kda_forward(m, l, 0, x, C, og);
        size_t d2 = 0;
        for(size_t i = 0; i < (size_t)C * D; i++) d2 += memcmp(oc + i, og + i, 4) != 0;
        for(size_t i = 0; i < (size_t)H * hd * hd; i++) d2 += memcmp(stc + i, kst + i, 4) != 0;
        printf("KDA by step, the card's projections 0x%02x, %d rows: %zu of the outputs and state differ\n", card, C, d2);
        dout += d2;
    }
    if(chain_test){
        /* Every accepted prefix including the first token alone. */
        m->L=l; m->c.n_layers=1; m->c.index_hd=128;
        int ok=1;
        memset(&k33,0,sizeof k33);
        k33.layers=1; k33.dsa=2; k33.aux_bytes=k33_aux(m,1,&ok);
        k33.aux=coli_cuda_pipe_alloc(0,k33.aux_bytes);
        if(!k33.aux||!ok||k33_aux(m,1,&ok)!=k33.aux_bytes||!ok) return 1;
        k33_bind(m);
        if(k33.nk!=1) return 1;
        g_k3g_on=1;
        for(int r=1;r<=8;r++) for(int keep=1;keep<=r;keep++){
            g_k3_cuda_dense=0;
            memcpy(kst,st0,(size_t)P*hd*4);
            for(int w=0;w<3;w++) memcpy(win[w],w0[w],(size_t)P*K*4);
            kda_forward(m,l,0,x,keep,oc);
            memcpy(stc,kst,(size_t)P*hd*4);
            for(int w=0;w<3;w++) memcpy(wc[w],win[w],(size_t)P*K*4);
            memcpy(kst,st0,(size_t)P*hd*4);
            for(int w=0;w<3;w++) memcpy(win[w],w0[w],(size_t)P*K*4);
            g_k3_cuda_dense=1;
            k33_begin(); g_k3d_blk=r>1?r:0;
            kda_forward(m,l,0,x,r,og);
            g_k3d_blk=0;
            if(r>1) k33_settle(keep,keep);
            k33_end(m);
            if(k33.stats.kda!=1||k33.stats.fallback||memcmp(oc,og,(size_t)keep*D*4)||
               memcmp(stc,kst,(size_t)P*hd*4)) dout++;
            for(int w=0;w<3;w++) if(memcmp(wc[w],win[w],(size_t)P*K*4)) dwin++;
        }
        printf("K33 KDA 36 prefixes, outputs/state differences %zu, window differences %zu\n",dout,dwin);
        coli_cuda_pipe_free(0,k33.aux);
        memset(&k33,0,sizeof k33); g_k3g_on=0;
    }
    g_k3_cuda_dense = 0;
    for(int i = 0; i < 5; i++){ if(ws[i]->cuda) coli_cuda_tensor_free((ColiCudaTensor *)ws[i]->cuda); free(ws[i]->q4); free(ws[i]->s); }
    free(a->fa); free(a->fb); free(a->bp); free(a->conv_q); free(a->conv_k); free(a->conv_v); free(a->dt); free(a->A); free(a->onw);
    free(kst); free(st0); free(stc);
    for(int w = 0; w < 3; w++){ free(win[w]); free(w0[w]); free(wc[w]); }
    free(x); free(oc); free(og); free(l); free(m);
    return !ran || !up || dout || dst || dwin;
}

/* 7. A prompt step's gated MLA layer whole: mla_forward through k3cu_mla_layer against its
 *    call-by-call path (the CPU's core, w_matmul's matrices): the output and the cache rows it
 *    writes the same bytes. The matrices in the mask `card` (1 qa, 2 qb, 4 kva, 8 g, 16 o) go to
 *    coli_cuda.dll first; i4 makes g and o int4 in groups of 64 (else int8 rows, as qa, qb, kva
 *    and kv_b). `want`: whether the layer path takes the step (not with qb on the card: no
 *    quant_matmul_blocked shape, the call-by-call path's bytes still). */
static void rand_i8(W *w, int O, int I){
    memset(w, 0, sizeof *w);
    w->fmt = 1; w->O = O; w->I = I;
    w->q8 = malloc((size_t)O * I); w->s = malloc((size_t)O * sizeof(float));
    for(size_t i = 0; i < (size_t)O * I; i++){ int v = (int)(rnd32() >> 24) - 128; w->q8[i] = (int8_t)(v < -127 ? -127 : v); }
    for(int r = 0; r < O; r++) w->s[r] = 0.0004f * (1.0f + 0.1f * rndf());
}
static int check_mla_layer(int C, int pos0, int D, int H, int qn, int qr, int vh, int kvl, int ql, int card, int i4, int want){
    const int N = pos0 + C, qh = qn + qr, KD = kvl + qr;
    Model *m = calloc(1, sizeof(Model));
    Layer *l = calloc(1, sizeof(Layer));
    Cfg *c = &m->c;
    c->hidden = D; c->n_heads = H; c->qk_nope = qn; c->qk_rope = qr; c->qk_head = qh; c->v_head = vh; c->kv_lora = kvl;
    c->q_lora = ql; c->eps = 1e-5f; c->attn_scale = 1.0f / sqrtf((float)qh);
    Mla *a = &l->m;
    rand_i8(&a->qa, ql, D); rand_i8(&a->qb, H * qh, ql); rand_i8(&a->kva, KD, D); rand_i8(&a->kvb, H * (qn + vh), kvl);
    if(i4){ rand_i4(&a->g, H * vh, D, 64); rand_i4(&a->o, D, H * vh, 64); }
    else { rand_i8(&a->g, H * vh, D); rand_i8(&a->o, D, H * vh); }
    a->qa_ln = malloc((size_t)ql * 4); a->kva_ln = malloc((size_t)kvl * 4);
    for(int i = 0; i < ql; i++) a->qa_ln[i] = 1.0f + 0.1f * rndf();
    for(int i = 0; i < kvl; i++) a->kva_ln[i] = 1.0f + 0.1f * rndf();
    const size_t nl = (size_t)N * kvl, nr = (size_t)N * (qr ? qr : 1);
    float *Lc = malloc(nl * 4), *Rc = malloc(nr * 4), *L0 = malloc(nl * 4), *R0 = malloc(nr * 4), *Lg = malloc(nl * 4), *Rg = malloc(nr * 4);
    for(size_t i = 0; i < nl; i++) L0[i] = i < (size_t)pos0 * kvl ? rndf() : -1.0f;   /* the steps before; this one's rows written */
    for(size_t i = 0; i < nr; i++) R0[i] = i < (size_t)pos0 * qr ? rndf() : -1.0f;
    m->Lc = &Lc; m->Rc = &Rc;
    float *x = malloc((size_t)C * D * 4), *oc = malloc((size_t)C * D * 4), *og = malloc((size_t)C * D * 4);
    for(size_t i = 0; i < (size_t)C * D; i++) x[i] = rndf();
    W *ws[5] = {&a->qa, &a->qb, &a->kva, &a->g, &a->o};
    int up = 1;
    if(card){
        if(g_cuda_up < 0){ int dev = 0; g_cuda_up = coli_cuda_init(&dev, 1) ? 1 : 0; g_k3_cuda_dev = 0; }
        if(!g_cuda_up){ printf("MLA layer: no coli_cuda.dll: the card's matrices skipped\n"); card = 0; }
        for(int i = 0; i < 5 && card; i++)
            if(card >> i & 1)
                up &= ws[i]->fmt == 4 ? coli_cuda_tensor_upload_g((ColiCudaTensor **)&ws[i]->cuda, ws[i]->q4, ws[i]->s, 4, ws[i]->I, ws[i]->O, 0, 64)
                                      : coli_cuda_tensor_upload_g((ColiCudaTensor **)&ws[i]->cuda, ws[i]->q8, ws[i]->s, 1, ws[i]->I, ws[i]->O, 0, 0);
        g_k3_cuda_exact = 1;
    }
    /* the call-by-call path, its core and every matrix the CPU's */
    memcpy(Lc, L0, nl * 4); memcpy(Rc, R0, nr * 4);
    g_k3_mla_gpu = 0; g_k3g_on = 0; g_k3_cuda_dense = 0;
    mla_forward(m, l, 0, x, pos0, C, oc);
    memcpy(Lg, Lc, nl * 4); memcpy(Rg, Rc, nr * 4);
    /* the layer path, the card's matrices there */
    memcpy(Lc, L0, nl * 4); memcpy(Rc, R0, nr * 4);
    const int min_rows = g_k3g_min_rows;
    g_k3_mla_gpu = 1; g_k3g_on = 1; g_k3g_min_rows = 1; g_k3_cuda_dense = card != 0;
    const unsigned long long before = g_k3_mla_layers;
    memset(og, 0xff, (size_t)C * D * 4);
    mla_forward(m, l, 0, x, pos0, C, og);
    const int ran = g_k3_mla_layers > before;
    g_k3g_on = 0; g_k3g_min_rows = min_rows;
    size_t dout = 0, dl = 0, dr = 0, first = (size_t)-1;
    for(size_t i = 0; i < (size_t)C * D; i++) if(memcmp(oc + i, og + i, 4)){ if(first == (size_t)-1) first = i; dout++; }
    for(size_t i = 0; i < nl; i++) if(memcmp(Lg + i, Lc + i, 4)) dl++;
    for(size_t i = 0; i < nr; i++) if(memcmp(Rg + i, Rc + i, 4)) dr++;
    if(card){   /* call by call with the card's matrices: w_matmul's k3cu_matmul_dev */
        memcpy(Lc, L0, nl * 4); memcpy(Rc, R0, nr * 4);
        g_k3_mla_gpu = 0;
        float *o2 = malloc((size_t)C * D * 4);
        mla_forward(m, l, 0, x, pos0, C, o2);
        size_t d2 = 0;
        for(size_t i = 0; i < (size_t)C * D; i++) d2 += memcmp(oc + i, o2 + i, 4) != 0;
        for(size_t i = 0; i < nl; i++) d2 += memcmp(Lg + i, Lc + i, 4) != 0;
        printf("MLA call by call, the card's 0x%02x, rows %d..%d: %zu of the outputs and cache values differ\n", card, pos0, N - 1, d2);
        dout += d2;
        free(o2);
    }
    g_k3_cuda_dense = 0;
    if(dout) printf("  output %zu: CPU %a, device %a\n", first, oc[first], og[first]);
    printf("MLA layer %d heads (%d+%d, v %d, latent %d, q %d), %d columns, card's 0x%02x%s, rows %d..%d: %s%zu of %zu outputs, "
           "%zu of %zu cache values differ\n", H, qn, qr, vh, kvl, ql, D, card, i4 ? " (g, o int4)" : "", pos0, N - 1,
           !up ? "FAILED to upload; " : ran != want ? (want ? "FAILED to run on the GPU; " : "RAN where it should not; ") : "",
           dout, (size_t)C * D, dl + dr, nl + (size_t)N * qr);
    for(int i = 0; i < 5; i++){ if(ws[i]->cuda) coli_cuda_tensor_free((ColiCudaTensor *)ws[i]->cuda); free(ws[i]->q8); free(ws[i]->q4); free(ws[i]->s); }
    free(a->kvb.q8); free(a->kvb.s); free(a->qa_ln); free(a->kva_ln);
    free(Lc); free(Rc); free(L0); free(R0); free(Lg); free(Rg); free(x); free(oc); free(og); free(l); free(m);
    return !up || ran != want || dout || dl || dr;
}
/* The calls again with registered rows, in several chunks: chunk 3 into the buffers chunk 1 used. */
static int pinned_rows(void){
    int bad = 0;
    g_pin = 1;
    bad += check_dense(4, 3000, 7168, 3584, 64);    /* 3 chunks of 1,024 rows (the latent's down) */
    bad += check_dense(4, 2500, 3584, 7168, 64);    /* the latent's up: 3 chunks */
    bad += check_dense(1, 2100, 512, 40, 0);        /* int8, 3 chunks */
    bad += check_dense(4, 300, 7168, 200, 64);      /* one chunk */
    bad += check_dense_dev(4, 5000, 7168, 200, 64); /* 3 chunks of 2,048 */
    bad += check_dense_dev(1, 300, 12288, 100, 0);
    bad += check_router(5000, 7168, 896);           /* 3 chunks of 2,048 */
    bad += check_router(70, 128, 13);
    bad += check_shared(2500, 7168, 3072, 2, 64);   /* 3 chunks of 1,024 */
    bad += check_shared(300, 7168, 3072, 2, 64);
    bad += check_kda(1100, 7168, 96, 128, 4, 0x1f); /* 3 pieces of 512 rows, every projection on the card */
    bad += check_kda(600, 7168, 96, 128, 4, 0x12);  /* some projections the host's: their rows on the compute stream */
    g_pin = 0;
    return bad;
}
int dense_dev(void){
    int bad = 0;
    const int rows[] = { 1, 2, 3, 4, 5, 37, 64, 300, 1030 };
    for(int i = 0; i < 9; i++) bad += check_dense_dev(4, rows[i], 7168, 200, 64) + check_dense_dev(1, rows[i], 7168, 200, 0);
    bad += check_dense_dev(4, 1, 12288, 72, 64) + check_dense_dev(4, 300, 12288, 72, 64);   /* KDA's o_proj */
    bad += check_dense_dev(1, 1, 12288, 100, 0) + check_dense_dev(1, 260, 12288, 100, 0);  /* MLA's o_proj */
    bad += check_dense_dev(1, 300, 1536, 300, 0);   /* qb */
    bad += check_dense_dev(4, 70, 1024, 96, 32) + check_dense_dev(4, 1, 1024, 96, 32);     /* groups of 32: k3_dense */
    bad += check_dense_dev(1, 100, 1040, 50, 0) + check_dense_dev(1, 1, 1032, 50, 0);      /* widths k3_dense_o8 and k3_mv8 leave to k3_dense */
    bad += check_dense_dev(4, 130, 1600, 136, 64);   /* k3_dense_s4: 25 stages, 2 rows past two blocks, 8 outputs past one */
    bad += check_dense_dev(1, 1100, 7168, 60000, 0);   /* pieces of 998 rows (K3_MMBYTES), the head's case */
    return bad;
}
int mla_layers(void){
    return check_mla_layer(300, 200, 7168, 96, 128, 64, 128, 512, 1536, 8 | 16, 0, 1)   /* g and o on the card: K3's own */
         + check_mla_layer(40, 0, 7168, 96, 128, 64, 128, 512, 1536, 0, 1, 1)          /* every matrix the host's */
         + check_mla_layer(130, 3000, 7168, 96, 128, 64, 128, 512, 1536, 1 | 4 | 8 | 16, 1, 1)   /* chunks cut by their scores */
         + check_mla_layer(50, 10, 7168, 96, 128, 64, 128, 512, 1536, 2 | 8 | 16, 0, 1)     /* qb on the card too */
         + check_mla_layer(3, 20, 7168, 96, 128, 64, 128, 512, 1536, 1 | 2 | 4 | 8 | 16, 0, 1)   /* 3 rows: every matrix k3_mv8's */
         + check_mla_layer(600, 50, 128, 8, 16, 8, 16, 32, 64, 0, 0, 1);                 /* the tiny model's shapes, 3 chunks */
}

/* Kimi K3.1's picks: k3cu_dsa_mask against k3_dsa_row on the CPU, every mask word the same
 * (mode 1: zero head weights, every score +0, the ties to the lower positions) */
static int check_dsa_pick(int nh, int hd, int K, int pos0, int C, int mode){
    const int N = pos0 + C, mw = (N + 31) / 32, r0 = K > pos0 ? K - pos0 : 0, R = C - r0;
    float *Ic = falloc((int64_t)N * hd), *q = falloc((int64_t)(R > 0 ? R : 1) * nh * hd), *w = falloc((int64_t)(R > 0 ? R : 1) * nh);
    for(int64_t i = 0; i < (int64_t)N * hd; i++) Ic[i] = rndf();
    for(int64_t i = 0; i < (int64_t)R * nh * hd; i++) q[i] = rndf();
    for(int64_t i = 0; i < (int64_t)R * nh; i++) w[i] = mode == 1 ? 0.0f : rndf();
    uint32_t *mc = calloc((size_t)C * mw, sizeof(uint32_t)), *mg = calloc((size_t)C * mw, sizeof(uint32_t));
    float *sc = falloc(N), *tmp = falloc(N); int *sel = malloc((size_t)K * sizeof(int));
    for(int r = r0; r < C; r++){
        const int n = k3_dsa_row(sel, q + (int64_t)(r - r0) * nh * hd, w + (int64_t)(r - r0) * nh, Ic, pos0 + r + 1, nh, hd, K, sc, tmp, 0);
        for(int j = 0; j < n; j++) mc[(size_t)r * mw + (sel[j] >> 5)] |= 1u << (sel[j] & 31);
    }
    const int ok = k3cu_dsa_mask(Ic, N, pos0, C, q, w, nh, hd, K, mg, mw);
    size_t diff = 0;
    if(chain_test){
        Mla a={.Ic=Ic};
        k33.decode=1; k33.mirror_limit=512u<<20;
        const float *keys=k33_keys(&a,0,pos0,C,hd);
        if(!keys||k33.stats.uploaded!=(uint64_t)N) return 1;
        for(int serial=0;serial<=1;serial++){
            memset(mg,0,(size_t)C*mw*4);
            K33Pick j={.C=R,.pos=pos0+r0,.nh=nh,.hd=hd,.topk=K,.serial=serial,
                       .keys=keys,.q=q,.w=w,.mask=mg+(size_t)r0*mw};
            if(!k3cu_chain_pick(&j)){ fprintf(stderr,"K33 pick failed, serial=%d\n",serial); diff++; }
            for(int t=0;t<C*mw;t++) if(mc[t]!=mg[t]){
                fprintf(stderr,"K33 serial=%d row=%d word=%d CPU=%08x CUDA=%08x\n",serial,t/mw,t%mw,mc[t],mg[t]);
                diff++;
            }
        }
        k33_settle(1,pos0+1);
        if(k33.l[0].keys.valid!=pos0+1) diff++;
        if(!k33_keys(&a,0,pos0,C,hd)||k33.stats.reused!=(uint64_t)pos0) diff++;
        if(!k33_room(&k33.l[0].keys,k33.l[0].keys.cap+1,hd)) diff++;
        if(k33.l[0].keys.valid!=N||!coli_cuda_pipe_download(0,k33.l[0].keys.data,sc,(size_t)N*4)
           ||memcmp(sc,Ic,(size_t)N*4)){ fprintf(stderr,"K33 growth failed\n"); diff++; }
        k33.mirror_limit=k33.mirror_bytes;
        if(k33_room(&k33.l[0].keys,k33.l[0].keys.cap+1,hd)) diff++;
        Model *m=calloc(1,sizeof *m);
        m->c.n_layers=1; k33_end(m); free(m);
        if(k33.l[0].keys.data||k33.l[0].keys.valid) diff++;
        memset(&k33,0,sizeof k33);
    }
    for(int r = r0; r < C; r++) for(int i = 0; i < mw; i++) diff += mc[(size_t)r * mw + i] != mg[(size_t)r * mw + i];
    printf("K3.1 picks %d heads of %d, K %d, rows %d..%d%s: %s%zu of %zu mask words differ\n", nh, hd, K, pos0, N - 1,
           mode == 1 ? " (all ties)" : "", ok ? "" : "FAILED to run; ", diff, (size_t)(R > 0 ? R : 0) * mw);
    free(Ic); free(q); free(w); free(mc); free(mg); free(sc); free(tmp); free(sel);
    return !ok || diff;
}
/* Kimi K3.1: k3cu_dsa_mask's picks, and k3cu_mla_mask against the CPU's loop over the picked rows */
static int mla_dsa(void){
    return check_dsa_pick(32, 128, 2048, 3000, 200, 0)            /* K3.1's widths */
         + check_dsa_pick(32, 128, 2048, 1900, 300, 0)            /* rows 0..147 attend all, the rest pick */
         + check_dsa_pick(32, 128, 2048, 30000, 40, 0)            /* a long context: a mask of 939 words */
         + check_dsa_pick(4, 16, 16, 0, 90, 1)                    /* every score +0 */
         + check_dsa_pick(4, 16, 16, 10, 60, 0)                   /* the tiny fixture's widths */
         + check_mla_k(96, 128, 64, 128, 512, 3000, 200, 2048)   /* every row picks 2,048 of 3,001..3,200 */
         + check_mla_k(96, 128, 64, 128, 512, 1900, 300, 2048)   /* rows 0..147 attend all, the rest pick */
         + check_mla_k(8, 16, 8, 16, 32, 10, 60, 16)             /* the tiny K3.1 fixture's shapes */
         + check_mla_k(8, 16, 8, 16, 32, 50, 600, 16)            /* three chunks, masks of 21 words */
         + check_mla_k(96, 128, 64, 128, 512, 30000, 40, 2048)   /* a long context: lists of 2,048 out of 30,000 */
         + check_mla_k(96, 128, 64, 128, 512, 2040, 400, 2048)   /* 8 rows attend all, 392 pick: three list chunks */
         + check_mla_k(8, 16, 8, 16, 32, 0, 300, 20)             /* a K that is no multiple of 8, from position 0 */
         + check_mla_k(8, 16, 8, 16, 32, 700, 3, 16);            /* three rows */
}
int main(int argc, char **argv){
    int all = argc > 1 && !strcmp(argv[1], "--all-floats");
    if(!k3cu_init(0)){ printf("no CUDA device or coli_cuda_k3.dll: skipped\n"); return 0; }
#ifdef K37_SITU8
    if(argc>1&&!strcmp(argv[1],"--scale24")){
        const int rows[]={1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8};
        scale_test=1;
        if(check_experts(3584,3072,4,25,rows,16)) return 1;
        const int large[]={9,9,32,32,63,63,1100,1100};
        k34_full_mode=k38_compact=k34.decode=k38_bias_cache=k37_fast=k35_kernel=k36_mask=0;
        k31_cpu.mode=k31_cpu.block=0;
        k34.fused_rows=0;
        scale_test=2;
        return check_experts(3584,3072,4,25,large,8);
    }
#endif
    if(argc>1&&!strcmp(argv[1],"--chain")){
        int dev=0;
        if(!coli_cuda_init(&dev,1)||!k3cu_chain_ready()) return 1;
        chain_test=1;
        int bad=check_kda(40,256,2,128,4,31);
        for(int n=1;n<=8;n++) bad+=check_dsa_pick(32,128,2048,2051,n,n==6);
        bad+=check_dsa_pick(32,128,2048,2045,8,0);
        for(int n=16384;n<=131072;n*=2) bad+=check_dsa_pick(32,128,2048,n-8,8,0);
        puts(bad?"FAILED":"K33 chain passed");
        return bad?1:0;
    }
    if(argc>1&&!strcmp(argv[1],"--shared-decode")) return check_shared_decode();
    if(argc>1&&!strcmp(argv[1],"--pool")) return check_pool();
    if(argc > 1 && !strcmp(argv[1], "--kda")){   /* the KDA layer's cases alone */
        int bad = check_kda(40, 128, 2, 16, 4, 0) + check_kda(1100, 7168, 96, 128, 4, 0x1f) + check_kda(600, 7168, 96, 128, 4, 0x12);
        k3cu_report();
        printf(bad ? "FAILED\n" : "ok\n");
        return bad ? 1 : 0;
    }
    if(argc > 1 && !strcmp(argv[1], "--dev")){   /* coli_cuda.dll's matrices alone */
        int bad = dense_dev();
        k3cu_report();
        printf(bad ? "FAILED\n" : "ok\n");
        return bad ? 1 : 0;
    }
    if(argc > 1 && !strcmp(argv[1], "--dsa")){   /* Kimi K3.1's masked attention alone */
        int bad = mla_dsa();
        k3cu_report();
        printf(bad ? "FAILED\n" : "ok\n");
        return bad ? 1 : 0;
    }
    if(argc > 1 && !strcmp(argv[1], "--pin")){   /* the calls with registered rows (the pipe) alone */
        int bad = pinned_rows();
        k3cu_report();
        printf(bad ? "FAILED\n" : "ok\n");
        return bad ? 1 : 0;
    }
    if(argc > 1 && !strcmp(argv[1], "--mla")){   /* the MLA layer's cases alone */
        int bad = mla_layers();
        k3cu_report();
        printf(bad ? "FAILED\n" : "ok\n");
        return bad ? 1 : 0;
    }
    int bad = check_exact(all);
    const int real[] = { 1, 9, 64, 300, 1100, 2, 17, 8, 33, 5, 3 };
    bad += check_experts(3584, 3072, 4.0f, 25.0f, real, (int)(sizeof real / sizeof real[0]));
    const int tiny[] = { 1, 7, 8, 9, 40 };
    bad += check_experts(64, 32, 1.0f, 1.0f, tiny, 5);
    bad += check_dense(4, 37, 7168, 200, 64);
    bad += check_dense(4, 1100, 1024, 96, 32);
    bad += check_dense(4, 9, 3584, 71, 128);
    bad += check_dense(4, 100, 7168, 64, 64);   /* half a block of outputs; rows 64 and 36 */
    bad += check_dense(4, 300, 7168, 200, 64);  /* k3_dense_s4: 4 blocks of 64 rows and one of 44, 128 outputs and 72 */
    bad += check_dense(4, 1030, 3584, 7168, 64);/* the latent's up: a 1024-row piece by k3_dense_s4, 6 rows by k3_dense */
    bad += check_dense(4, 100, 64, 96, 64);     /* one group: one stage */
    bad += check_dense(4, 70, 1024, 132, 64);   /* the second block's outputs 128..131: half a thread's 8 */
    bad += check_dense(4, 100, 7168, 70, 64);   /* outputs not a multiple of 4: k3_dense */
    bad += check_dense(1, 33, 7168, 100, 0);
    bad += check_dense(1, 1030, 512, 40, 0);    /* k3_dense_o8: a 1024-row piece; 6 rows by k3_dense */
    bad += check_dense(1, 200, 576, 52, 0);     /* 9 stages, 6 blocks of 32 rows and one of 8 */
    bad += check_dense(1, 70, 64, 40, 0);       /* one stage */
    bad += check_dense(4, 1, 7168, 300, 64);    /* k3_mv4 */
    bad += check_dense(4, 3, 3584, 70, 64);
    bad += check_dense(1, 1, 7168, 300, 0);     /* k3_mv8 */
    bad += check_dense(1, 4, 1536, 70, 0);
    bad += dense_dev();
    bad += check_shared_decode();
    bad += check_pool();
    bad += check_mla(96, 128, 64, 128, 512, 100, 40);
    bad += check_mla(96, 128, 64, 128, 512, 1000, 300);   /* two chunks of rows, the scores' blocks past nt skipped */
    bad += check_mla(96, 128, 64, 128, 512, 3000, 200);   /* chunks cut to their scores' 128 MB */
    bad += check_mla(8, 16, 8, 16, 32, 0, 37);
    bad += check_mla(8, 16, 8, 16, 32, 50, 600);          /* three chunks: a buffer used twice */
    bad += check_mla(5, 24, 8, 40, 64, 7, 300);           /* partial tiles every way */
    bad += check_router(37, 7168, 896);
    bad += check_router(70, 128, 13);
    bad += check_shared(40, 1024, 768, 2, 64);
    bad += check_shared(1030, 256, 128, 1, 32);
    bad += check_shared(300, 7168, 3072, 2, 64);   /* Kimi K3's, through k3_dense_s4 */
    bad += check_kda(40, 128, 2, 16, 4, 0);         /* the tiny model's shapes, every projection the host's */
    bad += check_kda(1100, 7168, 96, 128, 4, 0x1f); /* Kimi K3's, every projection on the card: 3 pieces */
    bad += check_kda(600, 7168, 96, 128, 4, 0x12);  /* k and o on the card, q, v and g the host's */
    bad += mla_layers();
    bad += mla_dsa();
    bad += pinned_rows();
    k3cu_report();
    printf(bad ? "FAILED\n" : "ok\n");
    return bad ? 1 : 0;
}
