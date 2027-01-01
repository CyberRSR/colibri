/* Model-free regression for Kimi K3's expert -> slot index and ws[] promotion.
 * Synthetic pointers prove that swapping a loaded working slot still recycles
 * the victim allocation; no checkpoint or substantial memory is involved. */
#define COLI_CACHE_INDEX_TEST 1
#define main kimi_k3_main_unused
#include "../kimi_k3.c"
#undef main

static int failures;
#define CHECK(cond, ...) do { if (!(cond)) { \
    fprintf(stderr,"FAIL %s:%d: ",__FILE__,__LINE__); \
    fprintf(stderr,__VA_ARGS__); fputc('\n',stderr); failures++; } } while (0)

static void init_cache(Model *m){
    memset(m,0,sizeof(*m));
    m->c.n_layers=1; m->c.n_experts=6;
    m->ecache=calloc(1,sizeof(LCache));
    m->ecache[0].cap=2;
    m->ecache[0].s=calloc(2,sizeof(Slot));
    m->ecache[0].slot_by_expert=malloc(6*sizeof(int));
    for(int i=0;i<2;i++) m->ecache[0].s[i].eid=-1;
    for(int e=0;e<6;e++) m->ecache[0].slot_by_expert[e]=-1;
}

static void check_lookup_scaling(int cap){
    Model m; memset(&m,0,sizeof(m));
    m.c.n_layers=1; m.c.n_experts=cap;
    m.ecache=calloc(1,sizeof(LCache));
    LCache *lc=&m.ecache[0]; lc->cap=lc->n=cap;
    lc->s=calloc((size_t)cap,sizeof(Slot));
    lc->slot_by_expert=malloc((size_t)cap*sizeof(int));
    for(int i=0;i<cap;i++){ lc->s[i].eid=i; lc->slot_by_expert[i]=i; }
    g_slot_index_probes=0;
    CHECK(slot_indexed(&m,0,cap-1)==&lc->s[cap-1],
          "last-slot lookup failed at cap %d",cap);
    CHECK(g_slot_index_probes==1,
          "indexed lookup used %llu probes at cap %d, expected 1",
          (unsigned long long)g_slot_index_probes,cap);
    printf("kimi lookup probes: cap=%d indexed=%llu legacy-worst=%d\n",
           cap,(unsigned long long)g_slot_index_probes,cap);
    free(lc->slot_by_expert); free(lc->s); free(m.ecache);
}

/* No reader threads. Advance the four rings in a chosen order under the
 * same conditions as a slow drive trailing the first three. */
static void check_prefetch_queues(void){
    Model m; init_cache(&m);
    LCache *lc=m.ecache; lc->n=1;
    Slot *s=lc->s; ERef er={.contig=1};
    m.eref=&er; m.e_slot=65536; m.S.sizes[0]=m.e_slot;
    pthread_mutex_init(&g_io.mx,NULL); pthread_cond_init(&g_io.job,NULL);
    g_io.nth=4; g_io.started=1; g_io.ndrive=4;
    g_k3_mnway=4; g_k3_mnrep[0]=3; g_k3_mirror_full=1;
    g_io.min_ways=4;
    Cfg cfg={.index_hd=128,.topk=16,.n_experts=896};
    CHECK(k31_predict_count(&cfg)==8,"four-drive K3.1 default");
    g_io.min_ways=2;
    CHECK(k31_predict_count(&cfg)==12,"uneven mirror default changed");
    g_io.min_ways=4;
    g_k3_pf_explicit=1;
    CHECK(k31_predict_count(&cfg)==12,"explicit top ignored");
    g_k3_pf_explicit=0;
    g_io.ndrive=2;
    CHECK(k31_predict_count(&cfg)==12,"two-drive default changed");
    g_io.ndrive=4;
    cfg.index_hd=0;
    CHECK(k31_predict_count(&cfg)==12,"other checkpoint default changed");
    for(int k=0;k<4;k++){
        g_k3_mfrac[k]=0.25;
        if(k){ g_k3_mdir[k-1][0]=k; g_io.mdrive_of[k-1][0]=k; }
    }
    for(int mode=0;mode<3;mode++){
        g_k3_mirror_on=mode!=0; g_k3_io_whole=mode==1;
        s->eid=0; cache_index(&m,0,s); m.ebytes=m.e_slot;
        k3_io_submit(&m,s,0,0,1);
        CHECK(g_io.waiting==1&&k3_io_cancel(&m,0,s),"mode %d: unread job not cancelled",mode);
        CHECK(slot_ready(s)&&s->eid==-1&&!m.ebytes&&!g_io.waiting,"mode %d: cancellation state",mode);
        s->eid=0; cache_index(&m,0,s);
        k3_io_submit(&m,s,0,0,1);
        for(int d=0;d<4;d++) k3_io_compact(d,1);
        for(int k=0;k<s->qtotal;k++) CHECK(k3_io_queued_k(s,k),"lost piece %d after compaction",k);
        if(mode==2){
            for(int d=0;d<3;d++){
                g_io.head[d][1]++; k3_io_unqueue(s); s->qparts--;
            }
            CHECK(!k3_io_cancel(&m,0,s),"cancelled a partially read expert");
        }
        k3_io_promote(s);
        int last=mode==2?3:0;
        CHECK(!g_io.waiting&&g_io.tail[last][0]==1&&g_io.q[last][0][0].s==s,
              "mode %d: last piece not promoted",mode);
        s->qparts=0;
        CHECK(!k3_io_cancel(&m,0,s),"cancelled a completed read");
        memset(g_io.head,0,sizeof g_io.head); memset(g_io.tail,0,sizeof g_io.tail);
        memset(g_io.qbytes,0,sizeof g_io.qbytes);
    }
    /* A queued expert keeps its original cuts when the rates change.
     * The final job covers the short tail beyond the aligned window. */
    const int drv[]={0,1,2,3}, repeated[]={0,1,1,3};
    int64_t cut[5];
    g_io.adapt=1;
    CHECK(!k31_drive_cuts(0,drv,4,65536,cut),"untrained rates changed the split");
    for(int d=0;d<4;d++){
        K31Drive *v=&g_io.speed[d]; v->readers=1;
        for(int i=0;i<128;i++) k31_drive_sample(v,16384,d==2?0.008:0.002);
        CHECK(v->rate>0&&v->latency>0,"no sample");
    }
    CHECK(!k31_drive_cuts(0,repeated,4,65536,cut),"duplicate drive treated as independent");
    CHECK(k31_drive_cuts(0,drv,4,65536,cut)&&cut[3]-cut[2]<cut[1],"slower drive did not get less");
    CHECK(k31_prefetch_room(10,65536,0.010,0)>0,"idle drives blocked prefetch");
    g_io.qbytes[2]=65536;
    CHECK(k31_prefetch_room(10,65536,0.010,0)==0,"overloaded drive allowed speculative work");
    g_io.qbytes[2]=0;
    CHECK(k31_prefetch_window(&m,0)==0.010,"legacy floor");
    CHECK(k31_prefetch_window(&m,8)>0.010,"missing bandwidth estimate");
    m.pf_seconds_per_expert=0.0005;
    CHECK(fabs(k31_prefetch_window(&m,16)-0.018)<1e-10,"adaptive work window");
    CHECK(k31_prefetch_window(&m,100)==0.032,"prefetch window unbounded");
    /* With 12 ms queued, the 10 ms policy cannot issue the candidate.
     * Refill after demand completions, checking both queue and slot limits. */
    for(int d=0;d<4;d++) g_io.qbytes[d]=0.012*g_io.speed[d].rate;
    CHECK(k31_prefetch_room(10,65536,0.010,0)==0,"legacy queue bound changed");
    CHECK(k31_prefetch_room(10,65536,k31_prefetch_window(&m,16),1)>0,"adaptive room lost");
    for(int d=0;d<4;d++) g_io.qbytes[d]=0.040*g_io.speed[d].rate;
    cache_unindex(&m,0,s); s->eid=-1;
    atomic_store(&s->state,K3S_READY);
    int candidate=0;
    K31Prediction pending={0,&candidate,1,0,1,0};
    k31_prefetch_issue(&m,&pending,1,16,0);
    CHECK(!g_io.waiting&&!pending.next&&pending.room==1,"overloaded queue took a prediction");
    for(int d=0;d<4;d++) g_io.qbytes[d]=0;
    g_k3_pf_limit=0;
    k31_prefetch_issue(&m,&pending,1,4,1);
    CHECK(!pending.next&&!g_io.waiting,"retry ignored prefetch limit");
    g_k3_pf_limit=64;
    k31_prefetch_issue(&m,&pending,1,4,1);
    k31_prefetch_issue(&m,&pending,1,2,1);
    CHECK(pending.next==1&&!pending.room&&g_io.waiting==1&&m.pf_stats_total.refilled==1&&
          m.pf_stats_total.retries==2,"deferred candidate lost or resubmitted");
    Slot *refill=slot_lookup(&m,0,0);
    CHECK(refill&&k3_io_cancel(&m,0,refill)&&!g_io.waiting,"refill not cancellable");
    if(refill) refill->pref=0;
    memset(g_io.head,0,sizeof g_io.head); memset(g_io.tail,0,sizeof g_io.tail);
    g_io.balanced=0;
    m.e_slot=m.S.sizes[0]=65536+127;
    s->eid=0; cache_index(&m,0,s); m.ebytes=m.e_slot;
    k3_io_submit(&m,s,0,0,1);
    g_io.speed[2].rate*=16;
    int64_t at=0;
    for(int k=0;k<4;k++){
        const K3IoJob *job=&g_io.q[k][1][0];
        CHECK(job->lo==at&&job->lo==cut[k]&&job->nb>=0,"gap or overlap in piece %d",k);
        at+=job->nb;
    }
    CHECK(at==m.e_slot&&g_io.balanced==1,"lost final tail");
    CHECK(k3_io_cancel(&m,0,s)&&!g_io.waiting,"could not cancel adjusted read");
    for(int k=0;k<4;k++) CHECK(g_io.qbytes[k]==0,"queue accounting on cancellation");
    g_io.adapt=0;
    g_io.nth=g_io.started=0;
    pthread_cond_destroy(&g_io.job); pthread_mutex_destroy(&g_io.mx);
    free(lc->slot_by_expert); free(lc->s); free(m.ecache);
}

static void check_storage(void){
    int a[4];
    CHECK(k31_io_list("4;5;4;2",a,4)&&a[1]==5&&a[3]==2,"invalid device order");
    CHECK(!k31_io_list("0;4;4;4",a,4)&&!k31_io_list("8;9;4;4",a,4)
          &&!k31_io_list("2;2",a,4)&&!k31_io_list("2;2;3",a,2),"bad device list accepted");
    K31Hist h={0};
    for(int i=1;i<=100;i++) k31_hist_add(&h,0.001*i);
    CHECK(k31_pct(&h,50)>=50&&k31_pct(&h,50)<52&&k31_pct(&h,95)>=95&&k31_pct(&h,95)<98
          &&k31_pct(&h,99)>=99&&k31_pct(&h,99)<103,"disk latency percentiles");
    k31_hist_add(&h,5000);
    CHECK(k31_pct(&h,100)>4200000,"large latency overflow");
    K31Drive v={0};
    for(int j=0;j<32;j++) k31_rate_sample(&v,1000000,0.001,2,1);
    CHECK(fabs(v.rate/2e9-1)<1e-6,"service rate ignored depth");
    for(int j=0;j<32;j++) k31_rate_sample(&v,1000000,0.004,2,1);
    CHECK(v.rate<1.1e9,"no response to slowdown");
    for(int j=0;j<32;j++) k31_rate_sample(&v,1000000,0.001,2,1);
    CHECK(v.rate>1.1e9&&v.rate<1.4e9,"recovery did not smooth");
    const int drv[]={0,1,2,3};
    int64_t cut[5];
    for(int d=0;d<4;d++){
        g_io.speed[d].rate=(d+1)*1e9; g_io.whole[d].rate=4e9;
        g_io.depth[d]=4;
    }
    g_io.balance=2; g_io.hybrid=12;
    CHECK(k31_drive_cuts(0,drv,4,16777216,cut)&&llabs(cut[2]-2*cut[1])<=4096,"E/F unequal");
    g_io.swap_ranges=1;
    int64_t unequal[]={0,4096,16384,32768,65536};
    CHECK(k31_piece_offset(unequal,4,0,0)==12288&&k31_piece_offset(unequal,4,1,4096)==0
          &&k31_piece_offset(unequal,4,2,16384)==16384&&k31_piece_offset(unequal,2,1,4096)==4096,
          "swapped range gap or EOF moved");
    g_io.swap_ranges=0;
    for(int64_t start=0;start<65536;start+=4096){
        k31_align_start(start,cut,4,3);
        CHECK(((start+cut[3])&65535)==0&&cut[3]>cut[2]&&cut[3]<cut[4],"64 KiB start");
    }
    CHECK(k31_hybrid_choice(drv,4,cut,11,16777216)<0,"whole read below threshold");
    g_io.qbytes[0]=100e6;
    CHECK(k31_hybrid_choice(drv,4,cut,32,16777216)>0,"hybrid ignored backlog");
    g_io.qbytes[0]=0;
    for(int d=0;d<4;d++) g_io.whole[d].rate=1e6;
    CHECK(k31_hybrid_choice(drv,4,cut,32,16777216)<0,"accepted slow whole read");
    g_io.balance=g_io.hybrid=0;
#ifdef _WIN32
    k31_read_mib=16;
    CHECK(k31_read_chunk(17<<20)==(16<<20)&&k31_read_chunk(4096)==4096,"ReadFile cap");
    k31_read_mib=0;
    CHECK(k31_read_chunk(17<<20)==(17<<20),"unexpected default cap");
#endif
}

static void check_spare_slots(void){
    Model m; init_cache(&m);
    m.c.topk=1; m.c.index_hd=16; m.e_slot=8192; m.spare_cap=2;
    g_k3ra_gb=2*(m.e_slot+8192)/1e9;
    k31_spare_step(&m,1);
    CHECK(m.spare_on&&g_k3ra_n==2&&g_k3ra_nfree==2,"two spare slots");
    unsigned char bytes[4]={1,2,3,4};
    Slot s={.eid=0,.used=2,.base=bytes,.buf=bytes,.pin_ok=1,.pin_mem=1};
    k31_keep_evicted(&m,0,&s);
    Slot *a=k3_ra_find(0,0,6);
    CHECK(a&&a->base==bytes&&a->ra==2&&a->pin_mem&&!s.base&&!s.pin_mem&&s.pin_ok==2,"spare did not exchange buffers");
    if(!a) return;
    s=(Slot){.eid=1,.used=3,.base=bytes+1,.buf=bytes+1};
    k31_keep_evicted(&m,0,&s);
    Slot *b=k3_ra_find(0,1,6);
    if(!b){ CHECK(0,"second spare missing"); return; }
    a->busy=1; b->busy=1;
    s=(Slot){.eid=2,.used=4,.base=bytes+2,.buf=bytes+2};
    k31_keep_evicted(&m,0,&s);
    CHECK(s.base==bytes+2&&!k3_ra_find(0,2,6),"busy slot moved");
    b->busy=0; b->used=1;
    k31_keep_evicted(&m,0,&s);
    CHECK(s.base==bytes+1&&a->base==bytes&&!k3_ra_find(0,1,6)&&k3_ra_find(0,2,6)==b,
          "clock replacement did not preserve the busy slot");
    a->busy=0;
    k31_spare_step(&m,24);
    CHECK(!m.spare_on&&!g_k31_spares&&g_k3ra_nfree==2&&!k3_ra_find(0,0,6)&&!k3_ra_find(0,2,6),
          "large step did not reclaim the pool");
    CHECK(a->base==bytes&&a->pin_mem,"reclaim lost the pinned buffer");
    k31_spare_step(&m,1);
    s=(Slot){.eid=3,.used=5,.base=bytes+3,.buf=bytes+3};
    k31_keep_evicted(&m,0,&s);
    CHECK(g_k31_spares==1&&g_k3ra_nfree==1&&k3_ra_find(0,3,6),"spare not reusable after prompt");
    free(g_k3ra); free(g_k3ra_of); free(g_k3ra_free);
    g_k3ra=NULL; g_k3ra_of=NULL; g_k3ra_free=NULL; g_k3ra_n=-1;
    free(m.ecache[0].s); free(m.ecache[0].slot_by_expert); free(m.ecache);
}

static void check_cache_balance(void){
    Model m={0};
    Layer layers[2]={{.sparse=1},{.sparse=1}};
    LCache caches[2]={0};
    Slot slots[2][12]={0};
    int lookup[2][16];
    unsigned char bytes[2][8];
    K31Cache *a=calloc(1,sizeof *a+2*sizeof(K31CacheLayer));
    m.c.n_layers=2; m.c.n_experts=16; m.c.topk=2; m.e_slot=8192;
    m.L=layers; m.ecache=caches; m.cache_ctl=a;
    a->initial=8; a->ceiling=12; a->balance=2; a->layers=2;
    for(int i=0;i<2;i++){
        caches[i]=(LCache){.s=slots[i],.n=8,.cap=8,.slot_by_expert=lookup[i]};
        for(int e=0;e<16;e++) lookup[i][e]=-1;
        for(int e=0;e<8;e++){
            slots[i][e]=(Slot){.eid=e,.li=i,.used=e+1,.base=&bytes[i][e]};
            cache_index(&m,i,&slots[i][e]);
        }
    }
    Slot *s=slots[0];
    s[0].pinned=1; s[1].busy=1; s[2].pref=1; s[3].pinned=K3_SLOT_GONE;
    s[4].large=1; caches[0].gone=1;
    atomic_store(&s[7].state,K3S_LOADING);
    CHECK(!k31_transfer(&m,0,1),"moved a loading tail");
    atomic_store(&s[7].state,K3S_READY);
    caches[1].cut=4;
    CHECK(!k31_transfer(&m,0,1),"stole space held for KV returns");
    caches[1].cut=0;
    a->layer[1].near_hits=40; a->layer[1].samples=100;
    k31_rebalance(&m);
    CHECK(a->moves==2&&caches[0].cap==6&&caches[1].cap==10,"incorrect quota transfer");
    CHECK(!k31_transfer(&m,0,1),"transfer past the floor");
    CHECK(s[0].pinned==1&&s[1].busy&&s[2].pref&&s[3].pinned==K3_SLOT_GONE,"protected slot moved");
    CHECK(!slot_lookup(&m,0,4)&&!slot_lookup(&m,0,5)&&slot_lookup(&m,0,7)==&s[4]&&
          slot_lookup(&m,0,6)==&s[5],"broken index after compaction");
    CHECK(slots[1][8].base==&bytes[0][4]&&slots[1][8].large&&slots[1][8].eid==-1&&
          !s[7].base&&!s[6].base,"lost or duplicated allocation");
    CHECK(k3_cache_revive_one(&m,0)&&!caches[0].gone,"lost retired slot");
    int history[16]={0}, ids[]={0,1,2,3}, next[]={2,3,4,5};
    unsigned last[16]={0};
    unsigned char heat[16]={0};
    K31CacheLayer *p=&a->layer[0];
    p->stack=history; p->last=last; p->heat=heat;
    a->step=1; k31_cache_history(a,p,4,16,4,ids,NULL);
    a->step=2; k31_cache_history(a,p,4,16,4,next,NULL);
    CHECK(p->near_hits==2&&p->nstack==6&&heat[2]==1&&!heat[4]&&history[4]==0&&history[5]==1,
          "batch reuse distances or frequency");
    a->policy=2;
    int rows[]={1,8,2,3};
    memset(heat,0,sizeof heat);
    a->step=3; k31_cache_history(a,p,4,16,4,ids,rows);
    CHECK(heat[1]==8&&heat[0]==1,"r37 routed row score");
    heat[2]=126;
    a->step=4; k31_cache_history(a,p,4,16,4,ids,rows);
    CHECK(heat[1]==16&&heat[2]==127,"r37 history saturation");
    a->step=12; k31_cache_history(a,p,4,16,4,ids,rows);
    CHECK(heat[1]==16&&heat[2]==65&&!k37_heat(127,56),"r37 decay");
    Slot pair[2]={{.eid=0,.used=20},{.eid=1,.used=19}};
    LCache test={.s=pair,.n=2,.cap=2};
    Model mock={.ecache=&test,.cache_ctl=a,.clock=21};
    last[1]=11; a->step=13;
    CHECK(k31_heat_victim(&mock,0)==pair,"r37 lost frequent expert");
    pair[0].large=1;
    CHECK(k31_heat_fit(&mock,0,1)==pair+1,"r38 selected short slot for wide record");
    pair[1].busy=1;
    CHECK(k31_heat_fit(&mock,0,1)==pair,"r38 did not allow resize when alternatives busy");
    pair[0].large=pair[1].busy=0;
    pair[0].pref=1;
    CHECK(k31_heat_victim(&mock,0)==pair+1,"r37 touched prefetch");
    pair[1].busy=1;
    CHECK(!k31_heat_victim(&mock,0),"r37 touched busy slot");
    pair[0].pref=pair[1].busy=0;
    pair[1].used=0;
    CHECK(k31_heat_victim(&mock,0)==pair+1,"r37 retained an unused prediction");
    /* No future routes, no disk. Cold demand should use ws[] without
     * disturbing the victim's ownership, until the window fills. */
    unsigned char prompt[16]={0};
    p->prompt=prompt;
    a->seed=1; a->decode=1; a->step=13;
    mock.temp_slots=1;
    int fresh[]={1,2},count[]={32,300};
    k39_prompt_note(p,2,fresh,count);
    CHECK(prompt[1]==32&&prompt[2]==255,"prompt counters wrapped");
    last[0]=12; heat[0]=16; last[2]=0; heat[2]=0;
    pair[0].scale_bits=2;
#if defined(_WIN64) && defined(K31_ZEN4_KERNELS)
    k34.bits[0][2]=4;
#endif
    int n=0;
    mock.ws[0].busy=1;
    CHECK(k39_admit(&mock,0,2,1,pair,&n)==pair&&!n,"claimed busy temporary");
    mock.ws[0].busy=0;
    CHECK(k39_admit(&mock,0,2,1,pair,&n)==mock.ws&&n==1&&pair[0].eid==0,"cold admission");
    CHECK(k39_admit(&mock,0,2,1,pair,&n)==pair&&a->bypass==1,"window overflow");
    n=0;
    CHECK(k39_admit(&mock,0,2,8,pair,&n)==pair&&!n,"high reuse demand bypassed");
    CHECK(k39_value(a,p,2,2,4)>k39_value(a,p,2,2,2),"record size ignored");
    mock.c.n_layers=1; mock.c.n_experts=16;
    k39_prompt_reset(&mock);
    CHECK(!prompt[1]&&!prompt[2],"prompt carried across requests");
    int fed[]={4,2},extend[]={4,2,3},change[]={4,3,3};
    mock.kvp.fed=fed; mock.kvp.len=2; mock.kvp.cap=2;
    a->seed=2; a->carry=1;
    k39_prompt_carry(&mock,change,3);
    CHECK(!a->carry&&!prompt[0],"new request inherited unrelated history");
    a->carry=1;
    k39_prompt_carry(&mock,extend,3);
    CHECK(!a->carry&&prompt[0]==8,"continuation lost bounded heat");
    k39_prompt_reset(&mock);
    mock.kvp.tainted=1; a->carry=1;
    k39_prompt_carry(&mock,extend,3);
    CHECK(!a->carry&&!prompt[0],"tainted prefix reused");
    free(a);
}

int main(void){
    Model m; init_cache(&m); LCache *lc=&m.ecache[0];
    unsigned char a=1,b=2,c=3;

    m.ws[0]=(Slot){.eid=1,.base=&a,.buf=&a};
    Slot *dst=&lc->s[lc->n++]; cache_promote(&m,0,dst,&m.ws[0]);
    m.ws[0]=(Slot){.eid=2,.base=&b,.buf=&b};
    dst=&lc->s[lc->n++]; cache_promote(&m,0,dst,&m.ws[0]);
    CHECK(lc->slot_by_expert[1]==0&&lc->slot_by_expert[2]==1,
          "initial promotions are not indexed");
    uint64_t hits=m.hits;
    CHECK(slot_find(&m,0,1)==&lc->s[0]&&m.hits==hits+1,
          "indexed hit did not preserve Kimi hit accounting");

    /* Replace expert 2. Its allocation must move back to ws[] for reuse. */
    m.ws[0]=(Slot){.eid=3,.base=&c,.buf=&c};
    cache_promote(&m,0,&lc->s[1],&m.ws[0]);
    CHECK(lc->slot_by_expert[2]==-1&&slot_indexed(&m,0,2)==NULL,
          "evicted expert 2 kept a mapping");
    CHECK(slot_indexed(&m,0,1)==&lc->s[0]&&slot_indexed(&m,0,3)==&lc->s[1],
          "promotion damaged a live or new mapping");
    CHECK(m.ws[0].eid==2&&m.ws[0].base==&b&&m.ws[0].buf==&b,
          "promotion failed to recycle the victim working buffer");

    lc->slot_by_expert[4]=0;
    CHECK(slot_indexed(&m,0,4)==NULL,"stale entry served the wrong weights");
    CHECK(slot_indexed(&m,0,-1)==NULL&&slot_indexed(&m,0,6)==NULL,
          "out-of-range lookup was accepted");

    free(lc->slot_by_expert); free(lc->s); free(m.ecache);
    check_lookup_scaling(44);
    check_lookup_scaling(219);
    check_prefetch_queues();
    check_storage();
    check_cache_balance();
    check_spare_slots();
    if(failures){ fprintf(stderr,"kimi cache index: %d failure(s)\n",failures); return 1; }
    puts("kimi cache index: ok");
    return 0;
}
