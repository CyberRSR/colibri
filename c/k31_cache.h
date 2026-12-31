/* Kimi K3.1 native, single sequence. Every update is on the forward thread.
 * Transfer an allocation, never the expert bytes. A layer's descriptor array
 * stays at the same address for the lifetime of every outstanding read. */
#ifndef K31_CACHE_H
#define K31_CACHE_H
#include <limits.h>
static int k3_waves_on(void);

typedef struct {
    int *stack, nstack;
    unsigned *last;
    unsigned char *heat;
    int near_hits, samples, reads, delta;
    double stall, value;
    uint64_t lookups, misses, spare;
    double wait;
} K31CacheLayer;

typedef struct K31Cache {
    int balance, policy, stats, decode, use_heat;
    int initial, ceiling, layers;
    unsigned step, moves, passes;
    FILE *trace;
    K31CacheLayer layer[];
} K31Cache;

static int k31_cache_init(Model *m,int cap){
    int mode=k31_option("K3_CACHE_BALANCE",2), policy=k31_option("K3_CACHE_POLICY",2);
    int stats=k31_option("K3_CACHE_STATS",1);
    const char *path=getenv("K3_CACHE_TRACE");
    if(!mode&&!policy&&!stats&&(!path||!*path)) return cap;
    int L=m->c.n_layers,E=m->c.n_experts;
    K31Cache *a=calloc(1,sizeof *a+sizeof(K31CacheLayer)*L);
    if(!a){ fprintf(stderr,"OOM cache controller\n"); exit(1); }
    m->cache_ctl=a;
    a->balance=mode; a->policy=policy; a->stats=stats;
    a->initial=cap;
    a->ceiling=mode?cap+cap/2:cap;
    if(a->ceiling>E) a->ceiling=E;
    for(int i=0;i<L;i++) if(m->L[i].sparse){
        K31CacheLayer *p=&a->layer[i];
        a->layers++;
        if(!mode&&!policy) continue;
        p->last=calloc(E,sizeof *p->last);
        if(mode) p->stack=malloc(E*sizeof *p->stack);
        if(policy) p->heat=calloc(E,sizeof *p->heat);
        if(!p->last||(mode&&!p->stack)||(policy&&!p->heat)){
            fprintf(stderr,"OOM cache history\n"); exit(1);
        }
    }
    return a->ceiling;
}

/* Policy 2 counts actual routed rows, including hits outside the cache.
 * Forget half of the stored score per eight idle verification blocks.
 * The bounded score is only used to choose among replaceable slots. */
static inline unsigned k37_heat(unsigned score,unsigned age){
    return age>=56?0:score>>(age/8);
}

/* Policy 1 grants up to three extra blocks of residence. An unused
 * prefetch never inherits a bonus under either policy. */
static Slot *k31_heat_fit(Model *m,int li,int wide){
    K31Cache *a=m->cache_ctl;
    K31CacheLayer *p=&a->layer[li];
    LCache *lc=&m->ecache[li];
    Slot *v=NULL,*fallback=NULL;
    int best=INT_MIN;
    for(int i=0;i<lc->n;i++){
        Slot *s=&lc->s[i];
        if(s->busy||s->pinned||s->pref||!slot_ready(s)) continue;
        if(wide&&s->large){ fallback=s; continue; }
        if(!s->used||s->eid<0) return s;
        const int e=s->eid;
        unsigned age=s->used==m->clock?0:a->step-p->last[e];
        int cold;
        if(a->policy==2){
            /* A completed slot from this wave can be recycled only
             * when the layer has no older unprotected slots left. */
            cold=!age?-512:4*(int)(age>128?128:age)-3*(int)k37_heat(p->heat[e],age);
        }else cold=(int)(age>32?32:age)-(age<=6?p->heat[e]:0);
        if(!v||cold>best||(cold==best&&s->used<v->used)){ v=s; best=cold; }
    }
    return v?v:fallback;
}
static Slot *k31_heat_victim(Model *m,int li){ return k31_heat_fit(m,li,0); }

static int k31_mobile(Slot *s){
    return !s->pinned&&!s->pref&&!s->busy&&!s->ra&&slot_ready(s);
}

/* The last descriptor fills the donor's hole. Do not move even a completed
 * prefetch or history pin. cap+cut reserves the room for future KV returns. */
static int k31_transfer(Model *m,int src,int dst){
    K31Cache *a=m->cache_ctl;
    LCache *d=&m->ecache[src], *r=&m->ecache[dst];
    if(src==dst||r->cap+r->cut>=a->ceiling||d->n!=d->cap||r->n!=r->cap||
       d->cap-d->gone<=2*m->c.topk||d->cap+d->cut<=a->initial*3/4) return 0;
    Slot *tail=&d->s[d->n-1], *v=NULL;
    if(!k31_mobile(tail)) return 0;
    int pins=0;
    for(int i=0;i<d->n;i++){
        Slot *s=&d->s[i];
        pins+=s->pinned==1;
        if(k31_mobile(s)&&(!v||s->used<v->used)) v=s;
    }
    if(!v||d->cap-d->gone-pins<=2*m->c.topk) return 0;
    Slot *in=&r->s[r->n++];
    r->cap++;
    cache_unindex(m,src,v);
    *in=*v;
    in->eid=-1; in->li=-1; in->buf=NULL; in->used=0;
    if(v!=tail){
        cache_unindex(m,src,tail);
        *v=*tail;
        if(v->eid>=0) cache_index(m,src,v);
    }
    *tail=(Slot){.eid=-1,.pin_ok=1};
    d->n--; d->cap--;
    a->moves++;
    return 1;
}

/* Count reuses just inside and outside the current capacity. The window
 * smooths the marginal value of another slot over groups of experts that
 * are always looked up together. Compare against the previous block's
 * stack before inserting the entire union, including rejected drafts. */
static void k31_cache_history(K31Cache *a,K31CacheLayer *p,int live,int E,int n,const int *ids,const int *count){
    for(int j=0;j<n;j++){
        int id=ids[j];
        unsigned last=p->last[id];
        if(a->policy==2){
            unsigned h=k37_heat(p->heat[id],a->step-last)+(unsigned)count[j];
            p->heat[id]=(unsigned char)(h>127?127:h);
        }else if(p->heat) p->heat[id]=last&&a->step-last<=6?(p->heat[id]<3?p->heat[id]+1:3):0;
        p->last[id]=a->step;
    }
    if(!p->stack) return;
    int radius=live/4+1, limit=a->ceiling+a->ceiling/4+1;
    if(limit>E) limit=E;
    int left=0;
    for(int j=0;j<p->nstack;j++){
        int e=p->stack[j];
        if(p->last[e]!=a->step) p->stack[left++]=e;
        else if(j>=live-radius&&j<live+radius) p->near_hits++;
    }
    p->samples+=2*radius;
    if(n>limit) n=limit;
    if(left>limit-n) left=limit-n;
    memmove(p->stack+n,p->stack,left*sizeof(int));
    memcpy(p->stack,ids,n*sizeof(int));
    p->nstack=n+left;
}

static void k31_rebalance(Model *m){
    K31Cache *a=m->cache_ctl;
    const int L=m->c.n_layers;
    a->passes++;
    for(int i=0;i<L;i++) if(m->L[i].sparse){
        K31CacheLayer *p=&a->layer[i];
        double v=(double)p->near_hits/(p->samples+1);
        /* Bound the effect of a descheduled reader. One unit of weight
         * corresponds to streaming one expert at 75 GB/s. */
        if(a->balance==2)
            v*=1+fmin(3.,p->stall*75e9/(k38_stream_bytes(m)*(double)(p->reads+1)));
        p->value=a->passes==1?v:0.65*p->value+0.35*v;
        p->near_hits=p->samples=p->reads=p->delta=0; p->stall=0;
    }
    /* At most two slots per layer per eight blocks, with hysteresis. */
    for(;;){
        int src=-1,dst=-1;
        for(int i=0;i<L;i++) if(m->L[i].sparse){
            K31CacheLayer *p=&a->layer[i];
            LCache *lc=&m->ecache[i];
            if(p->delta<=0&&p->delta>-2&&lc->cap+lc->cut>a->initial*3/4&&
               lc->cap-lc->gone>2*m->c.topk&&(src<0||p->value<a->layer[src].value)) src=i;
            if(p->delta>=0&&p->delta<2&&lc->n==lc->cap&&lc->cap+lc->cut<a->ceiling&&
               (dst<0||p->value>a->layer[dst].value)) dst=i;
        }
        if(src<0||dst<0||a->layer[dst].value<=1.2*a->layer[src].value+0.001) break;
        if(k31_transfer(m,src,dst)){
            a->layer[src].delta--; a->layer[dst].delta++;
        } else a->layer[src].delta=-2;
    }
}

static void k31_cache_begin(Model *m,const char *path){
    K31Cache *a=m->cache_ctl;
    if(!a||!k3_waves_on()) return;
    a->decode=1; a->step=a->passes=a->moves=0;
    for(int i=0;i<m->c.n_layers;i++){
        K31CacheLayer *p=&a->layer[i];
        if(!m->L[i].sparse) continue;
        p->nstack=p->near_hits=p->samples=p->reads=0; p->value=p->stall=0;
        p->lookups=p->misses=p->spare=0; p->wait=0;
        if(p->last) memset(p->last,0,m->c.n_experts*sizeof *p->last);
        if(p->heat) memset(p->heat,0,m->c.n_experts*sizeof *p->heat);
    }
    if(path&&*path){
        a->trace=fopen(path,"wb");
        if(!a->trace){ perror("K3_CACHE_TRACE"); exit(1); }
        fprintf(a->trace,"K31U1 %d %d %lld %d",m->c.n_experts,m->c.topk,(long long)k38_capacity(m),a->initial);
        for(int i=0;i<m->c.n_layers;i++) if(m->L[i].sparse) fprintf(a->trace," %d",i);
        fputc('\n',a->trace);
    }
}

static void k31_cache_block(Model *m,int pos,int rows){
    K31Cache *a=m->cache_ctl;
    /* A short warm-up lets even a 32-token smoke exercise a real transfer. */
    if(a->balance&&a->step%8==4) k31_rebalance(m);
    a->step++;
    a->use_heat=a->policy;
    if(a->trace) fprintf(a->trace,"B %d %d\n",pos,rows);
}

static void k31_cache_note(Model *m,int li,int n,const int *ids,const int *count,
                           const int *first,const int *pos,int misses,int spare,double wait){
    K31Cache *a=m->cache_ctl;
    K31CacheLayer *p=&a->layer[li];
    const int live=m->ecache[li].cap-m->ecache[li].gone;
    if(p->last) k31_cache_history(a,p,live,m->c.n_experts,n,ids,count);
    if(a->balance){ p->reads+=misses; p->stall+=wait; }
    p->lookups+=n; p->misses+=misses; p->spare+=spare; p->wait+=wait;
    if(a->trace){
        fprintf(a->trace,"L %d %d %d %.9f",li,live,misses,wait);
        for(int j=0;j<n;j++){
            unsigned mask=0;
            for(int q=0;q<count[j];q++){
                int t=pos[first[j]+q];
                if(t<0||t>=8){ fprintf(stderr,"Bad cache trace row\n"); exit(1); }
                mask|=1u<<t;
            }
            fprintf(a->trace," %d:%x",ids[j],mask);
        }
        fputc('\n',a->trace);
    }
}

static void k31_cache_end(Model *m,int pool){
    K31Cache *a=m->cache_ctl;
    if(!a||!a->decode) return;
    a->decode=a->use_heat=0;
    if(a->trace){
        fprintf(a->trace,"END %u\n",a->step);
        if(ferror(a->trace)||fclose(a->trace)){ fprintf(stderr,"Cache trace write failed\n"); exit(1); }
        a->trace=NULL;
    }
    if(!a->stats) return;
    int total=0;
    for(int i=0;i<m->c.n_layers;i++) if(m->L[i].sparse){
        K31CacheLayer *p=&a->layer[i];
        LCache *lc=&m->ecache[i];
        total+=lc->cap+lc->cut;
        fprintf(stderr,"[K31-LAYER] li=%d cap=%d gone=%d cut=%d lookups=%llu miss=%llu spare=%llu wait_s=%.9f value=%.6f\n",
                i,lc->cap,lc->gone,lc->cut,(unsigned long long)p->lookups,(unsigned long long)p->misses,
                (unsigned long long)p->spare,p->wait,p->value);
    }
    fprintf(stderr,"[K31-CACHE] balance=%d policy=%d ra_gb=%.6f reuse=%d pool=%d layers=%d base=%d total=%d "
                   "steps=%u passes=%u moves=%u\n",a->balance,a->policy,k3_ra_gb(),m->spare_cap>0,pool>0?pool:0,
                   a->layers,a->initial,total,a->step,a->passes,a->moves);
}
#endif
