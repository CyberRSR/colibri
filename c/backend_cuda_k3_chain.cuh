// Native K3.1 decode. All inputs except explicit host rows are resident.
// The prompt workspace is idle between steps. Reuse it for rows 1..8.
extern "C" int k3cu_chain_ready(void) { return ready && !failed && on_device(); }

static bool c33_done(cudaStream_t s) {
    cudaError_t e = cudaGetLastError(), sync = cudaStreamSynchronize(s);
    return e == cudaSuccess && sync == cudaSuccess;
}
static bool c33_copy(void *dst, const void *src, size_t n, cudaMemcpyKind kind, cudaStream_t s) {
    if (cudaMemcpyAsync(dst, src, n, kind, s) == cudaSuccess) return true;
    c33_done(s);
    return false;
}

// Only 1..8 rows. Use a warp per output and the same 32 lanes,
// FMAs and reduction tree as k3_lanes32 without its 32-row padding.
template<typename W>
__global__ void c33_proj(const W *w, const float *x, int R, int D, int O, float *y) {
    const int o = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
    if (o >= O) return;
    float acc[8]={};
    for (int i=lane;i<D;i+=32) {
        const float a = k3d_wval(w[(size_t)o*D+i]);
#pragma unroll
        for (int r=0;r<8;r++) if (r<R) acc[r]=__fmaf_rn(x[r*D+i],a,acc[r]);
    }
#pragma unroll
    for (int r=0;r<8;r++) if (r<R) {
        float v=acc[r];
        for (int h=16;h;h>>=1) v=__fadd_rn(v,__shfl_down_sync(0xffffffffu,v,h));
        if (!lane) y[r*O+o]=v;
    }
}

// A pending block never overwrites its starting state. Replay only the
// accepted prefix, including row zero. Windows are built from the original
// window and the last min(accepted,K) raw inputs in projection order.
__global__ void c33_replay(float *state, const float *u, int P, int R, int accepted) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P * 128) return;
    const int row = i / 128, col = (row & ~127) + (i & 127);
    float v = state[i];
    for (int t = 0; t < accepted; t++, u += P)
        v = __fmaf_rn(u[row + R * P], u[col + 2 * R * P], __fmul_rn(v, u[row]));
    state[i] = v;
}
__global__ void c33_windows(float *win, const float *raw, int P, int R, int K, int accepted) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * P) return;
    for (int j = 0; j < K; j++) {
        const int t = j + accepted;
        win[i*K+j] = t < K ? win[i*K+t] : raw[((i/P)*R+t-K)*P+i%P];
    }
}
extern "C" int k3cu_chain_kda(const K33Kda *j) {
    if (!j || !k3cu_chain_ready()) return 0;
    const K3cuKda &a = j->a;
    const int D = a.D, R = a.C, H = a.H, K = a.K, hd = a.hd;
    if (R < 1 || R > 8 || D < 32 || D > 65536 || D%32 || H < 1 || H > 256 || K < 1 || K > 7 ||
        hd != 128 || !a.state || !a.win[0] || !j->next || !j->history || j->commit < 0 || j->commit > R) return 0;
    if (!s_kda && cudaStreamCreateWithFlags(&s_kda, cudaStreamNonBlocking) != cudaSuccess) return 0;
    const int P = H*hd, N = R*P, M = R*H;
    cudaStream_t s = s_kda;
    float *hist = j->history;
    if (j->commit) {
        if (j->commit < R)
            c33_replay<<<(P*128+255)/256,256,0,s>>>(a.state,hist+3*N,P,R,j->commit);
        // Full block: the engine swaps the state pointers after success.
        c33_windows<<<(3*P+255)/256,256,0,s>>>(a.win[0],hist,P,R,K,j->commit);
        return c33_done(s);
    }
    if (!j->input || !j->output || !a.fa || !a.fb || !a.bp || !a.dt || !a.A || !a.onw || !a.taps[0] ||
        !kd_dev_ok(&a.q,D,P) || !kd_dev_ok(&a.k,D,P) || !kd_dev_ok(&a.v,D,P) ||
        !kd_dev_ok(&a.g,D,P) || !kd_dev_ok(&a.o,P,D)) return 0;
    float *x, *q, *k, *v, *al, *win, *tmp;
    void **ptr[] = {(void**)&x,(void**)&q,(void**)&k,(void**)&v,(void**)&al,(void**)&win,(void**)&tmp};
    const size_t bytes[] = {4u*D*R,4u*N,4u*N,4u*N,4u*N,12u*P*K,4u*(R*hd+4*M)};
    if (!ar_carve(ptr,bytes,7) || !c33_copy(x,j->input,bytes[0],cudaMemcpyHostToDevice,s)) return 0;
    float *br = tmp+R*hd, *rq = br+M, *rk = rq+M, *be = rk+M;
    kd_mm(&a.q,hist,x,R,D,P,s);
    kd_mm(&a.k,hist+N,x,R,D,P,s);
    kd_mm(&a.v,hist+2*N,x,R,D,P,s);
    if (!c33_copy(q,hist,4u*N,cudaMemcpyDeviceToDevice,s) ||
        !c33_copy(k,hist+N,4u*N,cudaMemcpyDeviceToDevice,s) ||
        !c33_copy(v,hist+2*N,4u*N,cudaMemcpyDeviceToDevice,s) ||
        !c33_copy(win,a.win[0],bytes[5],cudaMemcpyDeviceToDevice,s)) return 0;
    kd_conv(K,q,k,v,win,a.taps[0],R,P,s);
    c33_proj<float><<<dim3(hd/8,1),256,0,s>>>(a.fa,x,R,D,hd,tmp);
    c33_proj<float><<<dim3(P/8,1),256,0,s>>>(a.fb,tmp,R,hd,P,al);
    c33_proj<float><<<dim3((H+7)/8,1),256,0,s>>>(a.bp,x,R,D,H,br);
    k3_kda_norms<<<(M+255)/256,256,0,s>>>(q,k,br,M,hd,rq,rk,be);
    k3_kda_prep<<<(N+255)/256,256,0,s>>>(q,k,al,rq,rk,a.A,a.dt,N,H,hd,a.qscale,a.gate_lb);
    k3_kda_rec<128,true><<<H,128,0,s>>>(a.state,q,k,al,v,be,R,H,hist+3*N,j->next);
    k3_kda_rms<<<(M+255)/256,256,0,s>>>(v,M,hd,a.eps,rq);
    kd_mm(&a.g,k,x,R,D,P,s);
    k3_kda_gate<<<(N+255)/256,256,0,s>>>(v,k,rq,a.onw,N,hd);
    kd_mm(&a.o,x,k,R,P,D,s);
    return c33_copy(j->output,x,bytes[0],cudaMemcpyDeviceToHost,s) && c33_done(s);
}

// One block per 32 positions and query row. Stage 128-component keys
// transposed, then accumulate independent heads in the original order.
// The 32-row prompt tile otherwise wastes most of its work at decode.
__global__ void c33_scores(const float *keys, const float *q, const float *w,
                           int first, int nh, float *scores, int stride) {
    __shared__ float tile[128][33];
    int row = blockIdx.y, base = blockIdx.x * 32;
    int lane = threadIdx.x & 31, group = threadIdx.x >> 5;
    const int nt = first + row + 1;
    for (int i = threadIdx.x; i < 32*128; i += 256) {
        int pos = base+i/128;
        tile[i%128][i/128] = pos < nt ? keys[(size_t)pos*128+i%128] : 0.f;
    }
    __syncthreads();
    __shared__ float dots[32][32];
    q += (size_t)row*nh*128;
    for (int h = group; h < nh; h += 8) {
        float a = 0;
#pragma unroll 8
        for (int d = 0; d < 128; d++) a = __fmaf_rn(tile[d][lane],q[h*128+d],a);
        dots[h][lane] = a > 0 ? a : 0;
    }
    __syncthreads();
    if (!group && base+lane < nt) {
        float a = 0;
        for (int h = 0; h < nh; h++) a = __fmaf_rn(w[row*nh+h],dots[h][lane],a);
        scores[(size_t)row*stride+base+lane] = a != a ? -INFINITY : a == 0 ? 0.f : a;
    }
}
static void c33_select(const float *keys, const float *q, const float *w, int rows, int pos, int nh,
                       int topk, float *scores, int stride, uint32_t *mask, int mw, cudaStream_t s) {
    c33_scores<<<dim3((pos+rows+31)/32,rows),256,0,s>>>(keys,q,w,pos,nh,scores,stride);
    k3_dsa_pick<<<rows,256,0,s>>>(scores,stride,pos,topk,mask,mw);
}
extern "C" int k3cu_chain_pick(const K33Pick *j) {
    if (!j || !k3cu_chain_ready() || j->C < 1 || j->C > 8 || j->pos < 0 || j->pos > 1048576 ||
        j->nh < 1 || j->nh > 32 || j->hd != 128 || j->topk < 1 ||
        !j->keys || !j->q || !j->w || !j->mask || !ml_streams()) return 0;
    int R=j->C, nh=j->nh, N=j->pos+R, mw=(N+31)/32;
    float *q,*w,*scores; uint32_t *mask;
    void **p[]={(void**)&q,(void**)&w,(void**)&scores,(void**)&mask};
    size_t b[]={4u*R*nh*128,4u*R*nh,4u*R*N,4u*R*mw};
    cudaStream_t s=s_mla;
    if (!ar_carve(p,b,4) || !c33_copy(q,j->q,b[0],cudaMemcpyHostToDevice,s) ||
        !c33_copy(w,j->w,b[1],cudaMemcpyHostToDevice,s)) return 0;
    for(int r=0;r<R;r+=j->serial?1:R)
        c33_select(j->keys,q+r*nh*128,w+r*nh,j->serial?1:R,j->pos+r,nh,j->topk,scores,N,mask+r*mw,mw,s);
    return c33_copy(j->mask,mask,b[3],cudaMemcpyDeviceToHost,s) && c33_done(s);
}

extern "C" int k3cu_chain_route(const K33Route *j) {
    if (!j || !k3cu_chain_ready() || !j->router || !j->scores || !j->latent || !j->input ||
        j->C<1 || j->C>8 || j->D<32 || j->D%32 || j->D>65536 || j->L<1 || j->L>65536 ||
        j->E<1 || j->E>65536 || !kd_dev_ok(&j->down,j->D,j->L) || !ml_streams()) return 0;
    int R=j->C, D=j->D, E=j->E;
    float *x,*sc,*z;
    void **p[]={(void**)&x,(void**)&sc,(void**)&z};
    size_t b[]={4u*R*D,4u*R*E,4u*R*j->L};
    cudaStream_t s=s_mla;
    if (!ar_carve(p,b,3) || !c33_copy(x,j->input,b[0],cudaMemcpyHostToDevice,s)) return 0;
    c33_proj<uint16_t><<<dim3((E+7)/8,1),256,0,s>>>(j->router,x,R,D,E,sc);
    kd_mm(&j->down,z,x,R,D,j->L,s);
    return c33_copy(j->scores,sc,b[1],cudaMemcpyDeviceToHost,s) &&
           c33_copy(j->latent,z,b[2],cudaMemcpyDeviceToHost,s) && c33_done(s);
}

// The latent cache is interleaved on the card. Only the new rows return
// to the host. A block crossing top-k is split into dense and sparse cores.
extern "C" int k3cu_chain_mla(const K33Mla *j) {
    if (!j || !k3cu_chain_ready() || !j->input || !j->output || !j->lr || !ml_streams()) return 0;
    const K3cuMlaLayer &a = j->a;
    const int R=a.C, pos=a.pos0, D=a.D, H=a.H, kv=a.kvl, qr=a.qr, ql=a.ql, qn=a.qn, vh=a.vh;
    if (R<1 || R>8 || pos<0 || pos>1048576 || j->from<0 || j->from>pos || D<8 || D>65536 ||
        H<1 || H>MG_T || kv<8 || kv>4096 || kv%8 || qr<0 || qr>512 || qr%8 || ql<8 || ql>8192 ||
        qn<8 || qn>512 || qn%8 || vh<1 || vh>512 || !a.qa_ln || !a.kva_ln || !a.kvb || !a.kvbs ||
        !a.Lc || (qr && !a.Rc) || j->topk<1 || j->topk>4096) return 0;
    const int K=j->topk, N=pos+R, KD=kv+qr, OQ=H*(qn+qr), P=H*vh, mw=(N+31)/32;
    const int lead=pos>=K?0:(N<=K?R:K-pos), sparse=R-lead, nh=j->nh;
    if (sparse && (!j->keys || nh<1 || nh>32 || j->hd!=128 ||
                   !kd_dev_ok(&j->query,ql,nh*128) || !kd_dev_ok(&j->weights,D,nh))) return 0;
    const K3cuMat *m[]={&a.qa,&a.qb,&a.kva,&a.g,&a.o};
    const int I[]={D,ql,D,D,P}, O[]={ql,OQ,KD,P,D};
    for(int i=0;i<5;i++) if (!m[i]->w || !ml_mat_ok(m[i],I[i],O[i])) return 0;
    float *x,*qa,*qv,*ckv,*gv,*ctx,*Q,*S,*pm,*sm,*cl,*iq,*iw,*scores;
    int *idx,*cnt; uint32_t *mask;
    const size_t M=(size_t)R*H;
    void **ptr[]={(void**)&x,(void**)&qa,(void**)&qv,(void**)&ckv,(void**)&gv,(void**)&ctx,
        (void**)&Q,(void**)&S,(void**)&pm,(void**)&sm,(void**)&cl,(void**)&iq,(void**)&iw,
        (void**)&scores,(void**)&idx,(void**)&cnt,(void**)&mask};
    const size_t b[]={4u*R*D,4u*R*ql,4u*R*OQ,4u*R*KD,4u*R*P,4u*R*P,4*M*KD,4*M*ml_ld(K),
        4*M*((K+MG_T-1)/MG_T),4*M,4*M*kv,4u*sparse*nh*128,4u*sparse*nh,4u*sparse*N,
        4u*sparse*ml_ld(K),4u*sparse,4u*sparse*mw};
    if (!ar_carve(ptr,b,17)) return 0;
    cudaStream_t s=s_mla;
    float *lr=j->lr;
    const size_t start=j->from;
    auto cache = [&](float *host, int w, int offset, bool upload) {
        if (!w || (upload && start==(size_t)pos)) return true;
        const size_t first=upload?start:pos;
        float *h=host+first*w, *d=lr+first*KD+offset;
        cudaError_t e=upload ?
            cudaMemcpy2DAsync(d,4u*KD,h,4u*w,4u*w,pos-start,cudaMemcpyHostToDevice,s) :
            cudaMemcpy2DAsync(h,4u*w,d,4u*KD,4u*w,R,cudaMemcpyDeviceToHost,s);
        if (e==cudaSuccess) return true;
        c33_done(s); return false;
    };
    if (!cache(a.Lc,kv,0,true) || !cache(a.Rc,qr,kv,true) ||
        !c33_copy(x,j->input,b[0],cudaMemcpyHostToDevice,s)) return 0;
    ml_mm(&a.qa,nullptr,nullptr,qa,x,R,D,ql,s);
    k3_rms_rows<<<R,256,0,s>>>(qa,ql,ql,a.qa_ln,a.eps,qa,ql);
    ml_mm(&a.qb,nullptr,nullptr,qv,qa,R,ql,OQ,s);
    ml_mm(&a.kva,nullptr,nullptr,ckv,x,R,D,KD,s);
    k3_rms_rows<<<R,256,0,s>>>(ckv,kv,KD,a.kva_ln,a.eps,lr+(size_t)pos*KD,KD);
    if (qr && cudaMemcpy2DAsync(lr+(size_t)pos*KD+kv,4u*KD,ckv+kv,4u*KD,4u*qr,R,
                               cudaMemcpyDeviceToDevice,s)!=cudaSuccess) { c33_done(s); return 0; }
    ml_mm(&a.g,nullptr,nullptr,gv,x,R,D,P,s);
    if (lead) ml_core(lr,a.kvb,a.kvbs,Q,S,pm,sm,cl,qv,gv,ctx,lead,pos,H,qn,qr,vh,kv,a.scale,s);
    if (sparse) {
        kd_mm(&j->query,iq,qa+lead*ql,sparse,ql,nh*128,s);
        kd_mm(&j->weights,iw,x+lead*D,sparse,D,nh,s);
        c33_select(j->keys,iq,iw,sparse,pos+lead,nh,K,scores,N,mask,mw,s);
        ml_core_sel(lr,a.kvb,a.kvbs,Q,S,pm,sm,cl,qv+lead*OQ,gv+lead*P,ctx+lead*P,
                    sparse,pos+lead,H,qn,qr,vh,kv,a.scale,s,mask,mw,K,idx,cnt);
    }
    ml_mm(&a.o,nullptr,nullptr,x,ctx,R,P,D,s);
    return c33_copy(j->output,x,b[0],cudaMemcpyDeviceToHost,s) &&
           cache(a.Lc,kv,0,false) && cache(a.Rc,qr,kv,false) && c33_done(s);
}
