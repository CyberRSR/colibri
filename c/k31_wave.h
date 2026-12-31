/* Native K3.1 small waves. A block always owns complete groups of 32.
 * The outer loop still reduces Y in the original token and expert order. */
#if defined(__AVX2__) && defined(__FMA__)
typedef struct {
    const Model *m;
    const int *wave,*first,*cnt;
    Slot *const *sl;
    const int8_t *xq;
    const float *xs;
    int8_t *gq;
    float *gs,*y;
    int lt,mi,br,up,dn,sample;
    const K37Inputs *direct;
    const int32_t *bias;
    int32_t *down_bias;
} K31Wave;

static inline void k31_up_task(const K31Wave *a,int w,int blk){
    double t=a->sample?now_s():0;
    int j=a->wave[w],r=a->cnt[j],lt=a->lt,mi=a->mi;
    const Model *m=a->m;
    if(g_k3_check) k3_ck_fpu("a wave's gate and up");
    int o=blk*a->br,rows=mi-o<a->br?mi-o:a->br;
    const uint8_t *w1=a->sl[j]->buf,*s1=w1+m->e_w1p,*w3=s1+m->e_w1s+m->e_w2p+m->e_w2s,*s3=a->sl[j]->tile?NULL:w3+m->e_w1p;
    const size_t x=(size_t)a->first[j]*lt, off=(size_t)o*lt;
#ifdef K37_SITU8
    if(a->direct&&k37_pair_enabled(r)){
        const uint8_t *tiled=w1+off/32*34;
        if(r==1) k37_gate_s1(a->direct,a->first[j],tiled,rows,o,a->gq,a->gs,m->c.situ_b1,m->c.situ_b2);
        else k37_gate_s2(a->direct,a->first[j],tiled,rows,o,a->gq,a->gs,m->c.situ_b1,m->c.situ_b2);
        if(a->sample) k31_task_time(t,2ULL*rows*lt*r,0);
        return;
    }
#endif
    float *sg=k3_task_scratch((size_t)2*r*rows), *su=sg+(size_t)r*rows;
#ifdef K31_ZEN4_KERNELS
    int width=a->sl[j]->tile;
    if(a->sl[j]->scale_bits){
        k38_block(sg,su,rows,a->xq+x,a->xs+x/32,w1,r,lt,rows,o,a->sl[j]->scale_bits,1,
                  a->bias?a->bias+x/4:NULL);
    }else if(width){
        const uint8_t *t=w1+off/32*34;
        if(width==16&&lt<=3584&&k36_bias(r))
            k37_dispatch(sg,su,rows,a->xq+x,a->xs+x/32,t,r,lt,rows);
        else{
            k34_block(sg,rows,a->xq+x,a->xs+x/32,t,r,lt,rows,width,2);
            k34_block(su,rows,a->xq+x,a->xs+x/32,t+width*(lt/32)*17,r,lt,rows,width,2);
        }
    }else
#endif
    k31_gate_up(sg,su,a->xq+x,a->xs+x/32,w1+off/2,s1+off/32,w3+off/2,s3+off/32,r,lt,rows);
    for(int i=0;i<r;i++){
        float *g=sg+(size_t)i*rows;
#ifdef K37_SITU8
        if((k37_fast&1)&&width==16)
            k37_activate(g,g,su+(size_t)i*rows,rows,m->c.situ_b1,m->c.situ_b2);
        else
#endif
            for(int k=0;k<rows;k++) g[k]=situf_(g[k],su[(size_t)i*rows+k],m->c.situ_b1,m->c.situ_b2);
        const size_t at=(size_t)(a->first[j]+i)*mi+o;
        mxfp4_qx(g,1,rows,a->gq+at,a->gs+at/32);
#ifdef K37_SITU8
        if(a->down_bias) k37_correct(a->down_bias+at/4,a->gq+at,rows/32);
#endif
    }
    if(a->sample) k31_task_time(t,2ULL*rows*lt*r,0);
}
static inline void k31_down_task(const K31Wave *a,int w,int blk,int early){
    double t=a->sample?now_s():0;
    int j=a->wave[w],r=a->cnt[j],lt=a->lt,mi=a->mi;
    if(g_k3_check) k3_ck_fpu("a wave's down");
    int o=blk*a->br,rows=lt-o<a->br?lt-o:a->br;
    const uint8_t *w2=a->sl[j]->buf+a->m->e_w1p+a->m->e_w1s,*s2=w2+a->m->e_w2p;
    const size_t g=(size_t)a->first[j]*mi, off=(size_t)o*mi;
#ifdef K31_ZEN4_KERNELS
    int width=a->sl[j]->tile;
    if(a->sl[j]->scale_bits){
        k38_block(a->y+(size_t)a->first[j]*lt+o,NULL,lt,a->gq+g,a->gs+g/32,a->sl[j]->buf,
                  r,mi,rows,o,a->sl[j]->scale_bits,1,a->down_bias?a->down_bias+g/4:NULL);
    }else if(width){
        const uint8_t *t=a->sl[j]->buf+2*(a->m->e_w1p+a->m->e_w1s)+off/32*17;
#ifdef K37_SITU8
        if(a->direct&&k37_pair_enabled(r)){
            float *out=a->y+(size_t)a->first[j]*lt+o;
            if(r==1) k37_down_s1(out,a->gq+g,a->gs+g/32,a->direct->down+g/4,t,rows);
            else k37_down_s2(out,a->gq+g,a->gs+g/32,a->direct->down+g/4,t,rows);
        }else
#endif
        if(width==16&&mi<=3584&&k36_bias(r))
            k37_dispatch(a->y+(size_t)a->first[j]*lt+o,NULL,lt,a->gq+g,a->gs+g/32,t,r,mi,rows);
        else k34_block(a->y+(size_t)a->first[j]*lt+o,lt,a->gq+g,a->gs+g/32,t,r,mi,rows,width,1);
    }else
#endif
    k31_block(a->y+(size_t)a->first[j]*lt+o,lt,a->gq+g,a->gs+g/32,w2+off/2,s2+off/32,r,mi,rows);
    if(a->sample) k31_task_time(t,(uint64_t)rows*mi*r,early);
}

/* Last gate/up block releases a queue entry. Its acq_rel decrement
 * collects all other blocks' stores. No consumer may read GQ or GS before
 * acquiring that entry. No worker waits for a job assigned to itself. */
typedef struct { _Atomic int value; char pad[60]; } K31Counter;
#define K31_PIPE_MAX 1024
static struct {
    K31Counter up,down,tail;
    K31Counter left[K31_PIPE_MAX];
    _Atomic int ready[K31_PIPE_MAX];
} k31_queue;
static void k31_pipeline(const K31Wave *a,int nw){
    atomic_store(&k31_queue.up.value,0);
    atomic_store(&k31_queue.down.value,0);
    atomic_store(&k31_queue.tail.value,0);
    for(int i=0;i<nw;i++){
        atomic_store_explicit(&k31_queue.left[i].value,a->up,memory_order_relaxed);
        atomic_store_explicit(&k31_queue.ready[i],-1,memory_order_relaxed);
    }
    const int nu=nw*a->up, nd=nw*a->dn;
    #pragma omp parallel
    {
        int gates=1;
        for(;;){
            int d=atomic_load_explicit(&k31_queue.down.value,memory_order_relaxed);
            if(d>=nd) break;
            int w=atomic_load_explicit(&k31_queue.ready[d/a->dn],memory_order_acquire);
            if(w>=0){
                if(atomic_compare_exchange_weak_explicit(&k31_queue.down.value,&d,d+1,
                                                          memory_order_relaxed,memory_order_relaxed)){
                    int early=a->sample&&atomic_load_explicit(&k31_queue.tail.value,memory_order_relaxed)<nw;
                    k31_down_task(a,w,d%a->dn,early);
                }
            }else if(gates){
                int u=atomic_fetch_add_explicit(&k31_queue.up.value,1,memory_order_relaxed);
                if(u>=nu){ gates=0; continue; }
                w=u/a->up;
                k31_up_task(a,w,u%a->up);
                if(atomic_fetch_sub_explicit(&k31_queue.left[w].value,1,memory_order_acq_rel)==1){
                    int q=atomic_fetch_add_explicit(&k31_queue.tail.value,1,memory_order_relaxed);
                    atomic_store_explicit(&k31_queue.ready[q],w,memory_order_release);
                }
            }else _mm_pause();
        }
    }
}

static void k31_small_run(const K31Wave *a,int nw,int mode){
    int nu=nw*a->up,nd=nw*a->dn;
    if(mode==2&&nw<=K31_PIPE_MAX){
        k31_pipeline(a,nw);
    }else if(mode){
        #pragma omp parallel
        {
            #pragma omp for schedule(dynamic,1) nowait
            for(int t=0;t<nu;t++) k31_up_task(a,t/a->up,t%a->up);
            #pragma omp barrier
            #pragma omp for schedule(dynamic,1) nowait
            for(int t=0;t<nd;t++) k31_down_task(a,t/a->dn,t%a->dn,0);
        }
    }else{
        #pragma omp parallel for schedule(dynamic,1)
        for(int t=0;t<nu;t++) k31_up_task(a,t/a->up,t%a->up);
        #pragma omp parallel for schedule(dynamic,1)
        for(int t=0;t<nd;t++) k31_down_task(a,t/a->dn,t%a->dn,0);
    }
}
#endif
