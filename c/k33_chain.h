/* Decode-only CUDA chains for native Kimi K3.1. The host still owns
 * residuals, prefetch, sampling, KV, sessions and all prompt processing. */
#ifndef K33_CHAIN_H
#define K33_CHAIN_H
typedef struct {
    float *data;
    int cap, valid;
} K33Mirror;
typedef struct {
    K33Kda kd;
    K33Mla ml;
    K33Route rt;
    K33Mirror keys, lr;
    int dirty, pending;
} K33Layer;
typedef struct {
    int kda, mla, route, fallback, partial, growth;
    uint64_t picked, uploaded, reused, kv_up, kv_reuse, rows;
    double kd_s, ml_s, pick_s, rt_s, settle_s, sync_s;
} K33Stats;
static struct {
    int requested, layers, dsa, routing, decode, nk, nm, nr;
    size_t aux_bytes, mirror_bytes, mirror_limit;
    unsigned char *aux;
    K33Layer l[128];
    K33Stats stats;
} k33;

static int k33_enabled(const char *key){
    const char *s=getenv(key);
    return !s||!*s||atoi(s);
}
static size_t k33_align(size_t b){ return (b+255)&~(size_t)255; }
static void *k33_slice(size_t *at,const void *src,size_t bytes,int *ok){
    size_t off=*at;
    *at+=k33_align(bytes);
    if(!k33.aux||!*ok) return NULL;
    if(*at>k33.aux_bytes){ *ok=0; return NULL; }
    void *p=k33.aux+off;
    if(src&&!coli_cuda_pipe_upload(g_k3_cuda_dev,p,src,bytes)) *ok=0;
    return p;
}

/* First measure, then carve a single auxiliary pool. The matrix planner
 * sees the remaining budget and gives these layers priority in order. */
static size_t k33_aux(Model *m,int n,int *ok){
    Cfg *c=&m->c;
    size_t at=0;
    for(int i=0;i<n;i++){
        Layer *l=&m->L[i]; K33Layer *u=&k33.l[i];
        if(l->kda){
            Kda *a=&l->a;
            K3cuKda *d=&u->kd.a;
            size_t H=c->kda_heads, P=c->kda_proj, K=c->conv_k, D=c->hidden, hd=c->kda_hd;
            d->D=(int)D; d->H=(int)H; d->hd=(int)hd; d->K=(int)K;
            d->qscale=1.f/sqrtf((float)hd); d->gate_lb=c->gate_lb; d->eps=c->eps;
            d->fa=k33_slice(&at,a->fa,4*hd*D,ok);
            d->fb=k33_slice(&at,a->fb,4*P*hd,ok);
            d->bp=k33_slice(&at,a->bp,4*H*D,ok);
            d->A=k33_slice(&at,a->A,4*H,ok);
            d->dt=k33_slice(&at,a->dt,4*P,ok);
            d->onw=k33_slice(&at,a->onw,4*hd,ok);
            d->taps[0]=k33_slice(&at,NULL,12*P*K,ok);
            const float *taps[]={a->conv_q,a->conv_k,a->conv_v};
            if(d->taps[0]) for(int w=0;w<3;w++)
                if(!coli_cuda_pipe_upload(g_k3_cuda_dev,(float*)d->taps[0]+w*P*K,taps[w],4*P*K)) *ok=0;
            d->state=k33_slice(&at,NULL,4*P*hd,ok);
            d->win[0]=k33_slice(&at,NULL,12*P*K,ok);
            u->kd.next=k33_slice(&at,NULL,4*P*hd,ok);
            u->kd.history=k33_slice(&at,NULL,4*6*8*P,ok);
        }else{
            Mla *a=&l->m;
            K3cuMlaLayer *d=&u->ml.a;
            d->D=c->hidden; d->H=c->n_heads; d->qn=c->qk_nope; d->qr=c->qk_rope;
            d->vh=c->v_head; d->kvl=c->kv_lora; d->ql=c->q_lora;
            d->scale=c->attn_scale; d->eps=c->eps;
            u->ml.nh=c->index_nh; u->ml.hd=c->index_hd; u->ml.topk=c->index_topk;
            d->qa_ln=k33_slice(&at,a->qa_ln,4u*d->ql,ok);
            d->kva_ln=k33_slice(&at,a->kva_ln,4u*d->kvl,ok);
            d->kvb=k33_slice(&at,a->kvb.q8,(size_t)a->kvb.I*a->kvb.O,ok);
            d->kvbs=k33_slice(&at,a->kvb.s,4u*a->kvb.O,ok);
        }
        if(k33.routing&&l->sparse){
            u->rt.D=c->hidden; u->rt.E=c->n_experts; u->rt.L=c->latent;
            u->rt.router=k33_slice(&at,l->moe.router16,(size_t)c->hidden*c->n_experts*2,ok);
        }
    }
    return at;
}

static int k33_matrices(Layer *l,W **ws){
    int n=0;
    if(l->kda){
        Kda *a=&l->a;
        ws[n++]=&a->q; ws[n++]=&a->k; ws[n++]=&a->v; ws[n++]=&a->g; ws[n++]=&a->o;
    }else{
        Mla *a=&l->m;
        ws[n++]=&a->qa; ws[n++]=&a->qb; ws[n++]=&a->kva; ws[n++]=&a->g; ws[n++]=&a->o;
        ws[n++]=&a->wq; ws[n++]=&a->wp;
    }
    if(k33.routing&&l->sparse) ws[n++]=&l->moe.lat_down;
    return n;
}
static void k33_configure(Model *m,double *budget,double reserve,int enabled){
    Cfg *c=&m->c;
    if(!enabled||!k3cu_chain_ready()||!k33_enabled("K3_GPU_EXPERTS")||
       c->index_hd!=128||c->index_nh>32||c->index_nh<1||c->index_topk<1||c->index_topk>4096||
       c->n_layers>128||!k33_enabled("K3_DSA_GPU")||!k33_enabled("K3_MLA_SEL")) return;
    k33.dsa=k31_option("K3_DSA_MIRROR",2);
    k33.requested=k31_option("K3_CHAIN_LAYERS",48);
    k33.routing=k31_option("K3_CHAIN_ROUTE",1);
    k33.mirror_limit=(size_t)k31_option("K3_CHAIN_MB",8192)<<20;
    if(!k33.mirror_limit) k33.mirror_limit=512u<<20;
    if(!k33.requested||k33.dsa!=2||c->kda_hd!=128||c->conv_k<1||c->conv_k>7||
       c->hidden%32||!k33_enabled("K3_GPU_KDA")||!k33_enabled("K3_GPU_MLA")) return;
    int n=0,ok=1;
    double weights=m->has_head?k3_w_nbytes(&m->lm_head):0;
    for(;n<k33.requested&&n<c->n_layers;n++){
        Layer *l=&m->L[n]; W *ws[8];
        if((!l->kda&&(!c->idx_type[n]||l->m.kvb.fmt!=1||!l->m.kvb.q8||!l->m.kvb.s))||
           (k33.routing&&l->sparse&&!l->moe.router16)) break;
        int count=k33_matrices(l,ws);
        for(int k=0;k<count;k++){
            if(!ws[k]->s||!(ws[k]->fmt==1||ws[k]->fmt==4)) ok=0;
            weights+=k3_w_nbytes(ws[k])+512;
        }
        size_t bytes=k33_aux(m,n+1,&ok);
        if(!ok||weights+bytes+(1152u<<20)>*budget) break;
    }
    if(!n) return;
    ok=1;
    k33.aux_bytes=k33_aux(m,n,&ok);
    k33.aux=coli_cuda_pipe_alloc(g_k3_cuda_dev,k33.aux_bytes);
    if(!k33.aux||k33_aux(m,n,&ok)!=k33.aux_bytes||!ok||!coli_cuda_pipe_sync(g_k3_cuda_dev)||k3cu_free_bytes()<reserve){
        if(k33.aux) coli_cuda_pipe_free(g_k3_cuda_dev,k33.aux);
        k33.aux=NULL; k33.aux_bytes=0;
        return;
    }
    k33.layers=n;
    *budget-=k33.aux_bytes;
    double free_room=(double)k3cu_free_bytes()-reserve;
    if(free_room<*budget) *budget=free_room;
}
static int k33_proj(W *w,K3cuProj *p){
    p->fmt=w->fmt;
    return k32_on_card(w)&&k32_ptrs(w,&p->w,&p->s,&p->gs)==w->fmt;
}
static void k33_bind(Model *m){
    for(int i=0;i<k33.layers;i++){
        K33Layer *u=&k33.l[i]; Layer *l=&m->L[i];
        W *ws[8]; int count=k33_matrices(l,ws),ok=1;
        K3cuProj p[8]={0};
        for(int k=0;k<count;k++) if(!k33_proj(ws[k],p+k)) ok=0;
        if(!ok){ k33.layers=i; break; }
        if(l->kda){
            K3cuKda *a=&u->kd.a;
            a->q=p[0]; a->k=p[1]; a->v=p[2]; a->g=p[3]; a->o=p[4];
            k33.nk++;
        }else{
            K3cuMlaLayer *a=&u->ml.a;
            K3cuMat *dst[]={&a->qa,&a->qb,&a->kva,&a->g,&a->o};
            for(int k=0;k<5;k++) *dst[k]=(K3cuMat){.w=p[k].w,.s=p[k].s,.fmt=p[k].fmt,.gs=p[k].gs};
            u->ml.query=p[5]; u->ml.weights=p[6];
            k33.nm++;
        }
        if(k33.routing&&l->sparse){ u->rt.down=p[count-1]; k33.nr++; }
    }
}

// The device owns recurrent state only between begin and end of one
// decode. Host snapshots, park, cancel and session writes see settled rows.
static void k33_begin(void){
    k33.decode=k33.dsa&&g_k3g_on&&g_k3_cuda_dense;
    k33.mirror_bytes=0;
    memset(&k33.stats,0,sizeof k33.stats);
}
static void k33_sync(Model *m,int i){
    K33Layer *u=&k33.l[i];
    if(!u->dirty) return;
    double start=now_s();
    const size_t P=m->c.kda_proj,K=m->c.conv_k;
    float *win[]={m->cwq[i],m->cwk[i],m->cwv[i]};
    int ok=!u->pending&&coli_cuda_pipe_download(g_k3_cuda_dev,u->kd.a.state,m->kstate[i],4*P*128);
    for(int w=0;ok&&w<3;w++)
        ok=coli_cuda_pipe_download(g_k3_cuda_dev,u->kd.a.win[0]+w*P*K,win[w],4*P*K);
    if(!ok){ fprintf(stderr,"[K33] could not recover committed KDA state at L%d\n",i); exit(1); }
    u->dirty=0;
    k33.stats.sync_s+=now_s()-start;
}
static void k33_end(Model *m){
    if(!k33.decode) return;
    for(int i=0;i<k33.layers;i++) k33_sync(m,i);
    // Drop both watermarks even when the next session has the same length.
    for(int i=0;i<m->c.n_layers;i++){
        K33Layer *u=&k33.l[i];
        if(u->lr.data) coli_cuda_pipe_free(g_k3_cuda_dev,u->lr.data);
        if(u->keys.data) coli_cuda_pipe_free(g_k3_cuda_dev,u->keys.data);
        u->lr=(K33Mirror){0}; u->keys=(K33Mirror){0};
    }
    k33.decode=0;
}
static void k33_report(void){
    if(!k32_stats&&!k33.dsa&&!k33.requested) return;
    K33Stats *a=&k33.stats;
    fprintf(stderr,"[K33-CHAIN] requested=%d layers=%d route=%d dsa=%d nk=%d nm=%d nr=%d aux=%zu "
            "kda=%d mla=%d routed=%d partial=%d rows=%llu fallback=%d kda_s=%.6f mla_s=%.6f route_s=%.6f "
            "settle_s=%.6f sync_s=%.6f\n",k33.requested,k33.layers,k33.routing,k33.dsa,k33.nk,k33.nm,k33.nr,
            k33.aux_bytes,a->kda,a->mla,a->route,a->partial,(unsigned long long)a->rows,a->fallback,
            a->kd_s,a->ml_s,a->rt_s,a->settle_s,a->sync_s);
    fprintf(stderr,"[K33-KV] limit=%zu allocated=%zu growth=%d picks=%llu uploaded=%llu reused=%llu "
            "kv_up=%llu kv_reuse=%llu pick_s=%.6f\n",k33.mirror_limit,k33.mirror_bytes,a->growth,
            (unsigned long long)a->picked,(unsigned long long)a->uploaded,(unsigned long long)a->reused,
            (unsigned long long)a->kv_up,(unsigned long long)a->kv_reuse,a->pick_s);
}

static void k33_commit(K33Layer *u,int accepted){
    K33Kda *j=&u->kd;
    j->commit=accepted;
    if(!k3cu_chain_kda(j)){
        fprintf(stderr,"[K33] failed to settle CUDA state, refusing a stale continuation\n"); exit(1);
    }
    if(accepted==j->a.C){
        float *t=j->a.state; j->a.state=j->next; j->next=t;
    }else k33.stats.partial++;
    u->pending=0;
}
static int k33_kda(Model *m,int i,const float *x,int C,float *out){
    K33Layer *u=&k33.l[i];
    K33Kda *j=&u->kd;
    if(C<1||C>8||!g_k3_cuda_dense||!g_k3g_on) goto fallback;
    double start=now_s();
    if(!u->dirty){
        const size_t P=m->c.kda_proj,K=m->c.conv_k;
        float *win[]={m->cwq[i],m->cwk[i],m->cwv[i]};
        if(!coli_cuda_pipe_upload(g_k3_cuda_dev,j->a.state,m->kstate[i],4*P*128)) goto fallback;
        for(int w=0;w<3;w++)
            if(!coli_cuda_pipe_upload(g_k3_cuda_dev,j->a.win[0]+w*P*K,win[w],4*P*K)) goto fallback;
        if(!coli_cuda_pipe_sync(g_k3_cuda_dev)) goto fallback;
    }
    j->a.C=C; j->input=x; j->output=out; j->commit=0;
    if(!k3cu_chain_kda(j)) goto fallback;
    u->dirty=u->pending=1;
    if(!g_k3d_blk) k33_commit(u,1);
    double dt=now_s()-start;
    k33.stats.kda++; k33.stats.rows+=C; k33.stats.kd_s+=dt;
    m->t_kda_gpu+=dt;
    if(k32_record) {
        W *ws[8]; k33_matrices(&m->L[i],ws);
        for(int k=0;k<5;k++) k32_note(ws[k],1,k?0:dt);
    }
    return 1;
fallback:
    k33_sync(m,i);
    k33.stats.fallback++;
    return 0;
}
static int k33_route(Model *m,int i,const float *x,int C,float *sco,float *z){
    if(!k33.decode||i>=k33.layers||!k33.routing) return 0;
    K33Route *j=&k33.l[i].rt;
    j->input=x; j->C=C; j->scores=sco; j->latent=z;
    double t=now_s();
    if(!g_k3_cuda_dense||!k3cu_chain_route(j)){ k33.stats.fallback++; return 0; }
    double dt=now_s()-t;
    k33.stats.route++; k33.stats.rt_s+=dt;
    if(k32_record) k32_note(&m->L[i].moe.lat_down,1,dt);
    return 1;
}

// Allocate in 1K-row pages, grow geometrically, never reserve max context.
// Copy the valid prefix device-to-device on growth. A refusal is local to
// this mirror. It does not poison the CUDA backend or release host KV.
static int k33_room(K33Mirror *r,int N,int width){
    if(N<1||N>1048576||width<1) return 0;
    if(N<=r->cap) return 1;
    int cap=(N+1023)&~1023;
    if(cap<2*r->cap) cap=2*r->cap;
    size_t bytes=(size_t)cap*width*4, old=(size_t)r->cap*width*4;
    size_t available=k3cu_free_bytes();
    if(k33.mirror_bytes<old||k33.mirror_bytes-old>k33.mirror_limit||
       bytes>k33.mirror_limit-(k33.mirror_bytes-old)||
       available<bytes+(512u<<20)){
        if(!k33.stats.fallback) fprintf(stderr,"[K33] no mirror room rows=%d bytes=%zu free=%zu\n",N,bytes,available);
        return 0;
    }
    float *p=coli_cuda_pipe_alloc(g_k3_cuda_dev,bytes);
    if(!p) return 0;
    if(k3cu_free_bytes()<(512u<<20)){
        if(!k33.stats.fallback) fprintf(stderr,"[K33] mirror reserve rows=%d bytes=%zu free=%zu\n",N,bytes,k3cu_free_bytes());
        coli_cuda_pipe_free(g_k3_cuda_dev,p); return 0;
    }
    if(r->valid&&!coli_cuda_pipe_copy2d(g_k3_cuda_dev,p,width,r->data,width,width,r->valid)){
        coli_cuda_pipe_free(g_k3_cuda_dev,p); return 0;
    }
    if(r->data) coli_cuda_pipe_free(g_k3_cuda_dev,r->data);
    k33.mirror_bytes=k33.mirror_bytes-old+bytes;
    r->cap=cap; r->data=p;
    k33.stats.growth++;
    return 1;
}
static float *k33_keys(Mla *a,int i,int pos,int C,int hd){
    K33Mirror *r=&k33.l[i].keys;
    int N=pos+C;
    if(r->valid>pos) r->valid=pos;
    if(!k33_room(r,N,hd)) return NULL;
    const size_t off=(size_t)r->valid*hd;
    /* A pageable upload on the base DLL's default stream can return
     * after staging. s_mla is nonblocking and must not race that DMA. */
    if(!coli_cuda_pipe_upload(g_k3_cuda_dev,r->data+off,a->Ic+off,(size_t)(N-r->valid)*hd*4)||
       !coli_cuda_pipe_sync(g_k3_cuda_dev)) return NULL;
    k33.stats.uploaded+=N-r->valid;
    k33.stats.reused+=r->valid;
    r->valid=N;
    return r->data;
}
static void k33_settle(int accepted,int pos){
    if(!k33.decode) return;
    double start=now_s();
    for(int i=0;i<128;i++){
        K33Layer *u=&k33.l[i];
        if(u->pending) k33_commit(u,accepted);
        if(u->keys.valid>pos) u->keys.valid=pos;
        if(u->lr.valid>pos) u->lr.valid=pos;
    }
    k33.stats.settle_s+=now_s()-start;
}
static int k33_mla(Model *m,int i,const float *x,int pos,int C,float *out){
    K33Layer *u=&k33.l[i];
    K33Mla *j=&u->ml;
    Mla *a=&m->L[i].m;
    const int N=pos+C, K=j->topk;
    if(u->lr.valid>pos) u->lr.valid=pos;
    if(u->keys.valid>pos) u->keys.valid=pos;
    if(!g_k3_cuda_dense||!g_k3g_on||C>8||!k33_room(&u->lr,N,j->a.kvl+j->a.qr)) goto fallback;
    double t=now_s();
    j->from=u->lr.valid; j->lr=u->lr.data;
    j->a.C=C; j->a.pos0=pos; j->a.Lc=m->Lc[i]; j->a.Rc=m->Rc[i];
    j->input=x; j->output=out;
    j->keys=N>K?k33_keys(a,i,pos,C,j->hd):NULL;
    if((N>K&&!j->keys)||!k3cu_chain_mla(j)){
        if(!k33.stats.fallback) fprintf(stderr,"[K33] MLA declined layer=%d pos=%d rows=%d free=%zu\n",i,pos,C,k3cu_free_bytes());
        goto fallback;
    }
    double dt=now_s()-t;
    u->lr.valid=N;
    k33.stats.kv_up+=pos-j->from; k33.stats.kv_reuse+=j->from;
    k33.stats.mla++; k33.stats.ml_s+=dt; m->t_mla_gpu+=dt;
    if(k32_record){
        W *ws[8]; k33_matrices(&m->L[i],ws);
        for(int k=0;k<(N>K?7:5);k++) k32_note(ws[k],1,k?0:dt);
    }
    for(int p=pos;p<N;p++) if(p>=K){
        g_k3_dsa_rows++; g_k3_dsa_gpu_rows++; g_k3_dsa_pos+=p+1; k33.stats.picked++;
    }
    return 1;
fallback:
    k33.stats.fallback++;
    return 0;
}
#endif
