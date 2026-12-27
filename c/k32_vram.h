/* Kimi K3.1 native exact CUDA only. All allocations and decisions happen
 * before k3d_ready and the RAM plan. No transient copies of released weights. */
#ifndef K32_VRAM_H
#define K32_VRAM_H

typedef struct {
    W *w[3];
    int priority;
    int n, ordinal, measured, selected;
    size_t bytes;
    double score;
} K32Group;

static void k32_families(Model *m){
    for(int i=0;i<m->c.n_layers;i++){
        Layer *l=&m->L[i];
        if(l->kda){
            Kda *a=&l->a;
            a->q.family=a->k.family=a->v.family=a->g.family=a->o.family=K32_KDA;
        }else{
            Mla *a=&l->m;
            a->qa.family=a->qb.family=a->kva.family=a->o.family=a->g.family=K32_MLA;
            a->wk.family=a->wq.family=a->wp.family=K32_DSA;
        }
        if(l->sparse){
            Moe *o=&l->moe;
            o->lat_up.family=o->lat_down.family=K32_LATENT;
            o->sh_gate.family=o->sh_up.family=o->sh_down.family=K32_SHARED;
        }
    }
    if(m->has_head) m->lm_head.family=K32_HEAD;
}

static int k32_eligible(const W *w){
    return w->I>0&&w->O>0&&!w->mapped&&w->s&&
        ((w->fmt==1&&w->q8&&w->I%8==0)||
         (w->fmt==4&&w->q4&&w->gs>=16&&w->gs%16==0&&w->I%w->gs==0&&512%w->gs==0));
}

static int k32_same_shape(const K32Group *a,const K32Group *b){
    if(a->n!=b->n||a->w[0]->family!=b->w[0]->family) return 0;
    for(int i=0;i<a->n;i++){
        const W *x=a->w[i], *y=b->w[i];
        if(x->I!=y->I||x->O!=y->O||x->gs!=y->gs||x->fmt!=y->fmt) return 0;
    }
    return 1;
}

static int k32_compare(const void *pa,const void *pb){
    const K32Group *a=pa,*b=pb;
    if(a->priority!=b->priority) return b->priority-a->priority;
    if(a->score!=b->score) return a->score>b->score?-1:1;
    return a->ordinal-b->ordinal;
}

static void k32_free_group(ColiCudaTensor **t,int n){
    for(int k=0;k<n;k++) if(t[k]){ coli_cuda_tensor_free(t[k]); t[k]=NULL; }
}

/* A group is either present in full or remains entirely on the host.
 * Return -1 for a capacity skip and 0 for an actual upload error. Device
 * allocations can consume more than the packed bytes on Windows. */
static int k32_upload(const K32Group *g,ColiCudaTensor **t,double reserve){
    if(k3cu_free_bytes()<reserve+g->bytes) return -1;
    for(int k=0;k<g->n;k++){
        W *w=g->w[k];
        const void *p=w->fmt==4?(const void*)w->q4:(const void*)w->q8;
        if(!coli_cuda_tensor_upload_g(t+k,p,w->s,w->fmt,w->I,w->O,g_k3_cuda_dev,w->fmt==4?w->gs:0)){
            k32_free_group(t,g->n);
            return 0;
        }
    }
    if(k3cu_free_bytes()<reserve){ k32_free_group(t,g->n); return -1; }
    return 1;
}

static inline float situf_(float,float,float,float);

static double k32_median(double *a){
    if(a[0]>a[1]){ double t=a[0]; a[0]=a[1]; a[1]=t; }
    return a[1]<a[2]?a[1]:a[0]>a[2]?a[0]:a[2];
}

/* One real projection of each shape. Include both transfers, submit and
 * finish. No assumed credit for overlapping the shared job. The decode
 * counters below capture actual submit + exposed finish time under load. */
static int k32_probe(Model *m,K32Group *g,double reserve){
    W *w=g->w[0];
    ColiCudaTensor *t[3]={0};
    K3cuShared job={.D=w->I,.I=w->O,.b1=m->c.situ_b1,.b2=m->c.situ_b2};
    if(k32_upload(g,t,reserve)!=1) return 0;
    int ok=1;
    for(int i=0;i<g->n;i++)
        if(coli_cuda_tensor_dev_ptrs(t[i],&job.w[i],&job.s[i],&job.gs[i])!=g->w[i]->fmt) ok=0;
    const int O=g->n==3?w->I:w->O;
    float *x=falloc(8LL*w->I), *y=falloc(8LL*O), *ref=falloc(8LL*O);
    float *gate=g->n==3?falloc(8LL*w->O):NULL,*up=g->n==3?falloc(8LL*w->O):NULL;
    for(int i=0;i<8*w->I;i++) x[i]=(float)((i*37%251)-125)/128.f;
    const int widths[]={1,4,8},weight[]={3,4,3};
    double cpu=0,gpu=0;
    for(int p=0;p<3&&ok;p++){
        int r=job.rows=widths[p];
        double ct[3],gt[3];
        for(int pass=-1;pass<3&&ok;pass++){
            double start=now_s();
            if(g->n==3){
                w_matmul(gate,x,w,r); w_matmul(up,x,g->w[1],r);
                #pragma omp parallel for schedule(static)
                for(int i=0;i<r*w->O;i++) gate[i]=situf_(gate[i],up[i],job.b1,job.b2);
                w_matmul(ref,gate,g->w[2],r);
            }else w_matmul(ref,x,w,r);
            double mid=now_s();
            ok=g->n==3?(k3cu_shared_submit(&job,x)&&k3cu_shared_finish(y)):
                k3cu_matmul_dev(w->fmt,y,x,job.w[0],job.s[0],r,w->I,w->O,job.gs[0]);
            double end=now_s();
            if(pass>=0){ ct[pass]=mid-start; gt[pass]=end-mid; }
            if(ok&&memcmp(ref,y,(size_t)r*O*sizeof(float))){
                fprintf(stderr,"[K32-PROBE] CPU/CUDA mismatch %s %dx%d rows=%d\n",
                        k32_names[w->family],w->I,w->O,r);
                exit(1);
            }
        }
        if(ok){ cpu+=weight[p]*k32_median(ct); gpu+=weight[p]*k32_median(gt); }
    }
    free(x); free(y); free(ref); free(gate); free(up);
    k32_free_group(t,g->n);
    if(!ok) return 0;
    cpu*=100; gpu*=100; /* weighted seconds / 10 -> milliseconds */
    g->score=(cpu-gpu)*1e9/g->bytes;
    fprintf(stderr,"[K32-PROBE] family=%s in=%d out=%d fmt=%d count=%d bytes=%zu cpu_ms=%.6f gpu_ms=%.6f ms_per_gb=%.6f\n",
            k32_names[w->family],w->I,w->O,w->fmt,g->n,g->bytes,cpu,gpu,g->score);
    return 1;
}

static int k32_group(K32Group *g,int ordinal,W *a,W *b,W *c){
    *g=(K32Group){.w={a,b,c},.n=b?3:1,.ordinal=ordinal};
    for(int i=0;i<g->n;i++){
        if(!k32_eligible(g->w[i])) return 0;
        g->bytes+=k3_w_nbytes(g->w[i]);
    }
    return 1;
}

/* One allocation avoids per-tensor rounding in the Windows CUDA driver.
 * Keep the DSpark head as a normal tensor. Each slice uses the identical
 * signed-nibble representation as offset_to_signed_s4 in backend_cuda.cu. */
static size_t k32_align(size_t n){ return (n+255)&~(size_t)255; }
static size_t k32_weight_bytes(const W *w){
    return (size_t)w->I*w->O/(w->fmt==4?2:1);
}
static size_t k32_group_size(const K32Group *g){
    size_t total=0;
    for(int k=0;k<g->n;k++){
        size_t b=k32_weight_bytes(g->w[k]);
        total+=k32_align(b)+k32_align(k3_w_nbytes(g->w[k])-b);
    }
    return total;
}
static size_t k32_pool(Model *m,K32Group *groups,int first,int count,int limit,
                       int automatic,double budget,double reserve){
    const double room=(double)k3cu_free_bytes()-reserve;
    if(budget>room) budget=room;
    /* Leave allocation slack and recheck actual free bytes after cudaMalloc. */
    const size_t slack=8u<<20;
    int triples=0;
    size_t size=0;
    for(int i=first;i<count;i++){
        K32Group *g=groups+i;
        g->selected=0;
        if((automatic&&(!g->measured||g->score<=0))||(g->n==3&&triples>=limit)) continue;
        size_t b=k32_group_size(g);
        if(size+b+slack>budget) continue;
        size+=b; triples+=g->n==3; g->selected=1;
    }
    if(!size) return 0;
    void *p=coli_cuda_pipe_alloc(g_k3_cuda_dev,size);
    if(!p) return 0;
    if(k3cu_free_bytes()<reserve){ coli_cuda_pipe_free(g_k3_cuda_dev,p); return 0; }
    m->dense_pool=p; m->dense_pool_bytes=size;
    return size;
}
static int k32_pack_group(Model *m,K32Group *g,size_t *cursor,uint8_t *scratch,size_t chunk){
    if(!scratch||!chunk||!m->dense_pool||!g->selected||*cursor>m->dense_pool_bytes||
       k32_group_size(g)>m->dense_pool_bytes-*cursor) return 0;
    size_t offset=*cursor;
    uint8_t *q[3]; float *sc[3];
    for(int k=0;k<g->n;k++){
        W *w=g->w[k];
        const size_t b=k32_weight_bytes(w),s=k3_w_nbytes(w)-b;
        q[k]=(uint8_t*)m->dense_pool+offset; offset+=k32_align(b);
        sc[k]=(float*)((uint8_t*)m->dense_pool+offset); offset+=k32_align(s);
        if(w->fmt==4){
            for(size_t start=0;start<b;start+=chunk){
                size_t len=b-start<chunk?b-start:chunk;
                for(size_t j=0;j<len;j++) scratch[j]=w->q4[start+j]^0x88;
                if(!coli_cuda_pipe_upload(g_k3_cuda_dev,q[k]+start,scratch,len)) return 0;
            }
        }else if(!coli_cuda_pipe_upload(g_k3_cuda_dev,q[k],w->q8,b)) return 0;
        if(!coli_cuda_pipe_upload(g_k3_cuda_dev,sc[k],w->s,s)) return 0;
    }
    for(int k=0;k<g->n;k++){ g->w[k]->packed_w=q[k]; g->w[k]->packed_s=sc[k]; }
    *cursor=offset;
    return 1;
}

/* On WDDM the driver may not charge all pages until the last upload.
 * Stage every slice before releasing any host copy. Allow for a late
 * residency charge and foreground changes during host deallocation. */
static int k32_stage(Model *m,K32Group *groups,int first,int count,int limit,
                     int automatic,double budget,double reserve){
    const size_t chunk=8u<<20;
    uint8_t *scratch=malloc(chunk);
    if(!scratch) return 0;
#ifdef _WIN32
    /* A delayed WDDM charge of ~200 MiB was observed even after the
     * upload stream completed. Bound the allocation itself as well. */
    budget-=1024u<<20;
    reserve+=192u<<20;
#endif
    int success=0;
    for(int pass=0;pass<3;pass++){
        size_t size=k32_pool(m,groups,first,count,limit,automatic,budget,reserve);
        if(!size){
            /* The driver can refuse the allocation before a single
             * slice is uploaded. Retry that case as well. */
            if(budget<=(256u<<20)) break;
            budget-=256u<<20;
            continue;
        }
        size_t cursor=0;
        for(int i=first;i<count;i++) if(groups[i].selected&&
           !k32_pack_group(m,groups+i,&cursor,scratch,chunk)) break;
        if(cursor==size&&!coli_cuda_pipe_sync(g_k3_cuda_dev)) cursor=0;
        double avail=(double)k3cu_free_bytes();
        if(cursor==size&&avail>=reserve){ success=1; break; }
        for(int i=first;i<count;i++) for(int k=0;k<groups[i].n;k++){
            W *w=groups[i].w[k];
            w->packed_w=NULL; w->packed_s=NULL;
        }
        coli_cuda_pipe_free(g_k3_cuda_dev,m->dense_pool);
        m->dense_pool=NULL; m->dense_pool_bytes=0;
        if(cursor!=size) break;
        budget=size-(reserve-avail)-(128u<<20);
    }
    free(scratch);
    return success;
}

/* Static mode reserves complete triples, then uses the old size ordering
 * for non-shared projections. Auto ranks shape medians per GB, with a
 * hard upper bound on triples. The LM head always has first claim. */
static int k32_place(Model *m,W **list,int n,int limit,int automatic,int pack,double budget,double reserve,
                     int release,int *placed,double *used,double *freed){
    K32Group *groups=calloc((size_t)n+1,sizeof *groups);
    if(!groups){ fprintf(stderr,"OOM VRAM placement\n"); exit(1); }
    int count=0,samples=0,failures=0;
    if(m->has_head&&k32_group(groups,0,&m->lm_head,NULL,NULL)) count++;
    const int first=count;
    for(int i=0;i<m->c.n_layers&&limit;i++){
        Layer *l=&m->L[i];
        if(!l->sparse) continue;
        Moe *o=&l->moe;
        W *g=&o->sh_gate,*u=&o->sh_up,*d=&o->sh_down;
        if(g->fmt!=4||u->fmt!=4||d->fmt!=4||g->I!=m->c.hidden||g->O!=m->c.moe_inter*m->c.n_shared||
           g->I!=u->I||g->O!=u->O||d->I!=g->O||d->O!=g->I) continue;
        if(k32_group(groups+count,count,g,u,d)) count++;
    }
    for(int i=0;i<n;i++){
        W *w=list[i];
        if(w->family==K32_HEAD||w->family==K32_SHARED) continue;
        if(k32_group(groups+count,count,w,NULL,NULL)) count++;
    }
    if(automatic){
        for(int i=first;i<count;i++){
            K32Group *g=groups+i;
            int k=first;
            while(k<i&&!k32_same_shape(g,groups+k)) k++;
            if(k<i){ g->score=groups[k].score; g->measured=groups[k].measured; }
            else if(g->bytes<=budget&&k32_probe(m,g,reserve)){
                samples++; g->measured=1;
            }else failures++;
        }
        /* Reserve complete attention sets in layer order. Measure the
         * original per-shape scores even for reserved projections. */
        for(int i=0;i<k33.layers;i++){
            W *ws[8]; int nw=k33_matrices(&m->L[i],ws);
            for(int j=first;j<count;j++) for(int k=0;k<nw;k++) if(groups[j].w[0]==ws[k]){
                groups[j].priority=k33.layers-i;
                groups[j].score=1;
            }
        }
        /* In a full-bank run, keep the chains first, then fill complete
         * shared triples before unrelated projections. Short timing noise
         * in the startup probe should not switch off asynchronous overlap. */
        if(k34_full_mode){
            for(int i=first;i<count;i++){
                if(groups[i].priority) groups[i].priority++;
                else if(groups[i].n==3&&groups[i].measured){
                    groups[i].priority=1;
                    groups[i].score=1;
                }
            }
        }
        qsort(groups+first,(size_t)(count-first),sizeof *groups,k32_compare);
    }
    int triples=0,skips=0;
    size_t too_large=SIZE_MAX;
    size_t cursor=0;
    for(int i=0;i<count;i++){
        K32Group *g=groups+i;
        if(i==first&&pack){
            if(!k32_stage(m,groups,first,count,limit,automatic,budget-*used,reserve)){
                fprintf(stderr,"[K32-POOL] unavailable, using individual allocations\n");
                pack=0;
            }
        }
        if(i>=first&&automatic&&(!g->measured||g->score<=0)) continue;
        if(g->n==3&&triples>=limit) continue;
        if(*used+g->bytes>budget||g->bytes>=too_large){ skips++; continue; }
        ColiCudaTensor *t[3]={0};
        int packed=pack&&i>=first;
        if(packed&&!g->selected){ skips++; continue; }
        int rc=packed?1:k32_upload(g,t,reserve);
        if(packed) cursor+=k32_group_size(g);
        if(rc<0){ too_large=g->bytes; skips++; continue; }
        if(!rc){ failures++; continue; }
        for(int k=0;k<g->n;k++){
            W *w=g->w[k];
            if(!packed) w->cuda=t[k];
            if(release){
                free(w->q4); free(w->q8); free(w->s);
                w->q4=NULL; w->q8=NULL; w->s=NULL; w->cuda_gone=1;
            }
        }
        *placed+=g->n; *used+=g->bytes;
        if(release) *freed+=g->bytes;
        triples+=g->n==3;
    }
    fprintf(stderr,"[K32-PLAN] auto=%d limit=%d samples=%d failures=%d triples=%d capacity_skips=%d pool=%zu filled=%zu\n",
            automatic,limit,samples,failures,triples,skips,m->dense_pool_bytes,cursor);
    free(groups);
    return triples;
}

static void k32_layout(Model *m,W **list,int n,double budget,double reserve,double used){
    size_t bytes[K32_TYPES]={0},on[K32_TYPES]={0};
    int placed[K32_TYPES]={0},count[K32_TYPES]={0};
    for(int i=0;i<n;i++){
        W *w=list[i];
        if(!w->I||!w->O) continue;
        int f=w->family;
        count[f]++; bytes[f]+=k3_w_nbytes(w);
        if(k32_on_card(w)){ placed[f]++; on[f]+=k3_w_nbytes(w); }
    }
    fprintf(stderr,"[K32-VRAM] budget=%.0f reserve=%.0f used=%.0f free=%zu head=%d exact=%d\n",
            budget,reserve,used,k3cu_free_bytes(),m->has_head&&m->lm_head.cuda,g_k3_cuda_exact);
    for(int f=0;f<K32_TYPES;f++)
        fprintf(stderr,"[K32-PLACED] family=%s count=%d gpu=%d bytes=%zu resident=%zu\n",
                k32_names[f],count[f],placed[f],bytes[f],on[f]);
}

static void k32_start(void){
    k33_begin();
    if(!k32_stats) return;
    memset(k32_times,0,sizeof k32_times);
    k32_record=1;
}
static void k32_stop(void){
    k33_report();
    if(!k32_record) return;
    k32_record=0;
    for(int f=0;f<K32_TYPES;f++){
        K32Time *a=k32_times+f;
        fprintf(stderr,"[K32-DENSE] family=%s cpu=%llu gpu=%llu cpu_s=%.9f gpu_s=%.9f cpu_gb=%.6f gpu_gb=%.6f\n",
                k32_names[f],(unsigned long long)a->calls[0],(unsigned long long)a->calls[1],
                a->time[0],a->time[1],a->bytes[0]/1e9,a->bytes[1]/1e9);
    }
    fprintf(stderr,"[K32-FREE] decode_end=%zu\n",k3cu_free_bytes());
}
#endif
