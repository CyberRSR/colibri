/* Kimi K3.1 storage experiments. The queue lock protects samples, cuts,
 * job counters and phase changes. No memory allocations per completion. */
#ifndef K31_IO_H
#define K31_IO_H

/* 32 subdivisions per power of two in microseconds. Report bucket
 * upper bounds (at most 3.125% rounding above 32 us). */
typedef struct { uint64_t bin[32*28], n; } K31Hist;
static void k31_hist_add(K31Hist *h,double seconds){
    uint32_t us=(uint32_t)fmin(4294967295.,ceil(fmax(0.,seconds)*1e6));
    int shift=us<64?0:26-__builtin_clz(us);
    h->bin[shift*32+(us>>shift)]++;
    h->n++;
}
static double k31_pct(const K31Hist *h,int pct){
    if(!h->n) return 0;
    uint64_t left=(h->n*pct+99)/100;
    for(int i=0;i<32*28;i++){
        if(left<=h->bin[i]){
            int s=i<64?0:i/32-1;
            return (((uint64_t)(i-s*32+1)<<s)-1)*0.001;
        }
        left-=h->bin[i];
    }
    return 0;
}
typedef struct {
    K31Hist service[2], arrival[2], last, gap;
    double seconds[2], bytes[2];
    int peak;
    uint64_t aligned, cuts, peak_jobs;
} K31DiskStat;
static struct {
    K31DiskStat disk[K3_IO_DRIVES];
    K31Hist ready[2];
    uint64_t opportunities, choices, routes, groups;
    double wait;
} k31_disks;
static unsigned k31_jobs[K3_IO_DRIVES];

static void k31_disk_begin(Model *m){
    if(!k31_disk_stats) return;
    if(g_io.started) pthread_mutex_lock(&g_io.mx);
    memset(&k31_disks,0,sizeof k31_disks);
    k31_disks.wait=m->t_eload;
    for(int d=0;d<g_io.ndrive;d++) k31_disks.disk[d].peak=g_io.active[d];
    if(g_io.started) pthread_mutex_unlock(&g_io.mx);
}
/* Include block boundaries, layer, row lengths and ordered routed IDs.
 * DSpark cost-based depth can vary even when output hashes agree. */
static void k31_disk_routes(int li,int rows,int stride,const int *count,const int *idx){
    if(!k31_disk_stats) return;
    uint64_t h=k31_disks.routes;
    const uint64_t f=1099511628211ULL;
    h=((h^(unsigned)li)*f^(unsigned)rows)*f;
    for(int t=0;t<rows;t++){
        h=(h^(unsigned)count[t])*f;
        for(int k=0;k<count[t];k++) h=(h^(unsigned)idx[(size_t)t*stride+k])*f;
    }
    k31_disks.routes=h;
    k31_disks.groups++;
}
static void k31_disk_complete(int d,const K3IoJob *j,double dt,double now){
    K31DiskStat *p=&k31_disks.disk[d];
    Slot *s=j->s;
    int w=s->qtotal==1;
    double arrival=now-s->qstart;
    p->seconds[w]+=dt; p->bytes[w]+=j->nb;
    k31_hist_add(&p->service[w],dt);
    k31_hist_add(&p->arrival[w],arrival);
    if(s->qparts==1){
        k31_hist_add(&k31_disks.ready[w],arrival);
        if(!w){
            k31_hist_add(&p->last,arrival);
            k31_hist_add(&p->gap,now-s->qprev);
        }
    }
    s->qprev=now;
}
#define K31_TRIPLE(h) k31_pct(h,50),k31_pct(h,95),k31_pct(h,99)
static void k31_disk_report(Model *m,const char *phase){
    if(!k31_disk_stats) return;
    unsigned long long calls=0,capped=0,large=0;
#ifdef _WIN32
    calls=atomic_exchange(&k31_calls,0);
    capped=atomic_exchange(&k31_capped,0);
    large=atomic_exchange(&k31_over16,0);
#endif
    fprintf(stderr,"[K31-FILE] phase=%s mib=%d calls=%llu capped=%llu over16=%llu\n",
            phase,k31_read_mib,calls,capped,large);
    static const K31Hist empty;
    if(!g_io.nth) return;
    pthread_mutex_lock(&g_io.mx);
    fprintf(stderr,"[K31-DISK] phase=%s rows=%d hybrid=%d balance=%d align64=%d swap=%d "
            "eligible=%llu chosen=%llu wait_s=%.6f groups=%llu route=%016llx "
            "split=%llu split_ms=%.3f,%.3f,%.3f whole=%llu whole_ms=%.3f,%.3f,%.3f\n",
            phase,g_k3_mirror_rows,g_io.hybrid,g_io.balance,g_io.align64,g_io.swap_ranges,
            (unsigned long long)k31_disks.opportunities,(unsigned long long)k31_disks.choices,
            m->t_eload-k31_disks.wait,(unsigned long long)k31_disks.groups,(unsigned long long)k31_disks.routes,
            (unsigned long long)k31_disks.ready[0].n,K31_TRIPLE(&k31_disks.ready[0]),
            (unsigned long long)k31_disks.ready[1].n,K31_TRIPLE(&k31_disks.ready[1]));
    for(int d=0;d<g_io.ndrive;d++){
        K31DiskStat *p=&k31_disks.disk[d];
        for(int w=0;w<2;w++)
            fprintf(stderr,"[K31-DRIVE] phase=%s id=%d drive=%s kind=%s readers=%d depth=%d peak=%d backlog=%llu "
                    "n=%llu gb=%.6f reader_gbs=%.4f service_ms=%.3f,%.3f,%.3f arrival_ms=%.3f,%.3f,%.3f "
                    "last=%llu last_ms=%.3f,%.3f,%.3f gap_ms=%.3f,%.3f,%.3f cuts=%llu aligned=%llu\n",
                    phase,d,g_io.dname[d],w?"whole":"piece",g_io.speed[d].readers,g_io.depth[d],p->peak,
                    (unsigned long long)p->peak_jobs,(unsigned long long)p->service[w].n,p->bytes[w]*1e-9,
                    p->bytes[w]*1e-9/(p->seconds[w]+1e-12),K31_TRIPLE(&p->service[w]),K31_TRIPLE(&p->arrival[w]),
                    (unsigned long long)(w?0:p->last.n),K31_TRIPLE(w?&empty:&p->last),
                    K31_TRIPLE(w?&empty:&p->gap),(unsigned long long)(w?0:p->cuts),(unsigned long long)(w?0:p->aligned));
    }
    pthread_mutex_unlock(&g_io.mx);
}
#undef K31_TRIPLE

/* Native device enumeration order. Explicit lists must cover every
 * detected volume, with no silent truncation on incomplete mirrors. */
static int k31_io_list(const char *s,int *out,int n){
    for(int i=0;i<n;i++){
        if(!s||*s<'1'||*s>'8') return 0;
        out[i]=*s++-'0';
        if(i+1<n&&*s++!=';') return 0;
    }
    return !*s;
}
static int k31_io_workers(Model *m,int per,int total,int *assignment){
    int readers[K3_IO_DRIVES],n=0,nd=g_io.ndrive;
    int custom=m->c.index_hd&&!m->gx&&g_k3_mux_slots==1&&total<0;
    const char *r=custom?getenv("K3_IO_READERS"):NULL,*q=custom?getenv("K3_IO_DEPTH"):NULL;
    if(custom){
        g_io.hybrid=k31_option("K3_IO_HYBRID",1024);
        g_io.balance=k31_option("K3_IO_BALANCE",2);
        g_io.align64=k31_option("K3_IO_ALIGN64",K3_IO_DRIVES);
        g_io.swap_ranges=k31_option("K3_IO_SWAP_RANGES",1);
    }
    if((r&&*r)||(q&&*q)){
        for(int d=0;d<nd;d++) readers[d]=per;
        if(r&&*r&&!k31_io_list(r,readers,nd)){
            fprintf(stderr,"K3_IO_READERS requires %d values in 1..8 separated by ';'\n",nd); exit(2);
        }
        for(int d=0;d<nd;d++) g_io.depth[d]=readers[d];
        if(q&&*q&&!k31_io_list(q,g_io.depth,nd)){
            fprintf(stderr,"K3_IO_DEPTH requires %d values in 1..8 separated by ';'\n",nd); exit(2);
        }
        for(int d=0;d<nd;d++) if(readers[d]>8||g_io.depth[d]>readers[d]||g_io.depth[d]<1){
            fprintf(stderr,"Device %d requires 1 <= depth <= readers <= 8\n",d); exit(2);
        }
        /* Round-robin first, including the first worker on every volume. */
        for(int t=0;t<8;t++) for(int d=0;d<nd;d++) if(t<readers[d]) assignment[n++]=d;
    } else {
        long long count=total>=0?total:(long long)per*nd;
        n=count<0?0:count>64?64:(int)count;
        for(int i=0;i<n;i++){ assignment[i]=i%nd; g_io.depth[i%nd]++; }
    }
    return n;
}

/* EWMAs represent throughput at the permitted depth, not the number
 * of threads created. Short windows react faster to a temporary dip. */
static void k31_rate_sample(K31Drive *v,int64_t nb,double seconds,int depth,int fast){
    if(nb<=0||!(seconds>0)) return;
    v->bytes+=(double)nb; v->seconds+=seconds;
    if(++v->count<(fast?32:128)) return;
    double rate=v->bytes/v->seconds*depth, latency=v->seconds/v->count;
    double alpha=v->rate>0?(fast&&rate<v->rate?0.65:0.25):1.0;
    v->rate+=alpha*(rate-v->rate);
    v->latency+=alpha*(latency-v->latency);
    v->bytes=v->seconds=0; v->count=0;
}
static double k31_split_rate(int d){
    if(g_io.balance==2&&d<2&&g_io.speed[0].rate>0&&g_io.speed[1].rate>0)
        return 0.5*(g_io.speed[0].rate+g_io.speed[1].rate);
    return g_io.speed[d].rate;
}
static double k31_disk_rate(int d,int whole){
    double s=k31_split_rate(d),w=g_io.whole[d].rate;
    return whole&&w>0?w:s>0?s:w;
}
/* Compare the slowest piece with the best whole read. Account for
 * parallel readers and the whole remaining batch: for a deep batch
 * minimize its projected makespan, for a short one minimize latency.
 * Never send predictions down this branch or wait for rate warmup. */
static int k31_hybrid_choice(const int *drv,int n,const int64_t *cut,int left,int64_t bytes){
    if(!g_io.hybrid||left<g_io.hybrid||n<2) return -1;
    double split=0,best=0,sum=0;
    int pick=-1;
    for(int k=0;k<n;k++){
        int d=drv[k];
        double sr=k31_split_rate(d),wr=k31_disk_rate(d,1);
        if(!(sr>0&&wr>0)) return -1;
        double part=(double)(cut[k+1]-cut[k]);
        double t=fmax(g_io.qbytes[d]+part,part*g_io.depth[d])/sr;
        if(t>split) split=t;
        t=fmax(g_io.qbytes[d]+bytes,(double)bytes*g_io.depth[d])/wr;
        /* Break early ties by spreading the first wave across readers. */
        t+=0.01*g_io.qbytes[d]/wr;
        if(pick<0||t<best){ best=t; pick=k; }
        sum+=sr;
    }
    k31_disks.opportunities++;
    double horizon=split+(left-1)*(double)bytes/sum;
    if(best>horizon) return -1;
    k31_disks.choices++;
    return pick;
}
/* Move only the start of the selected piece. Align the absolute file
 * offset, keep both neighbours non-empty and leave the EOF tail intact. */
static void k31_align_start(int64_t a0,int64_t *cut,int n,int k){
    if(k<=0||k>=n) return;
    int64_t c=((a0+cut[k]+32768)&~65535LL)-a0;
    if(c>=cut[k-1]+4096&&c<=cut[k+1]-4096) cut[k]=c;
}
/* Swap file and destination offsets only. Keep replica IDs, queue
 * ownership and lengths unchanged. Never move the final EOF piece. */
static inline int64_t k31_piece_offset(const int64_t *cut,int n,int k,int64_t start){
    if(!g_io.swap_ranges||n<3||k>=2) return start;
    return k==0?cut[2]-cut[1]:0;
}
#endif
