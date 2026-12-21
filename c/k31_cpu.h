/* Opt-in K3.1 host controls. Configure only the native single-conversation
 * engine. No process affinity changes, and no assumptions about SMT numbering. */
#ifndef K31_CPU_H
#define K31_CPU_H

typedef struct {
    int active, pre, dec, pin, split, block, mode, stats, phase;
    int cores, logical, groups, bound;
    uint64_t cpus[64], l3[64], compute, readers;
    _Atomic int reader_bound, errors;
} K31Cpu;
static K31Cpu k31_cpu;
#ifdef K31_SPIN_TEAM
void coli_spin_prompt_team(int prompt);
#endif

static int k31_option(const char *key,int max){
    const char *s=getenv(key);
    if(!s||!*s) return 0;
    char *end;
    long n=strtol(s,&end,10);
    if(*end||n<0||n>max){
        fprintf(stderr,"%s must be an integer in 0..%d\n",key,max);
        exit(2);
    }
    return (int)n;
}

#ifdef _WIN32
/* One Windows processor group. Interleave L3 domains, using one logical
 * processor of each physical core before taking any siblings. */
static int k31_topology(K31Cpu *c){
    DWORD_PTR allowed=0,system=0;
    if(GetActiveProcessorGroupCount()!=1||
       !GetProcessAffinityMask(GetCurrentProcess(),&allowed,&system)) return 0;
    DWORD size=0;
    GetLogicalProcessorInformationEx(RelationAll,NULL,&size);
    uint8_t *info=size?malloc(size):NULL;
    if(!info||!GetLogicalProcessorInformationEx(RelationAll,(void*)info,&size)){
        free(info); return 0;
    }
    uint64_t cores[64]={0};
    for(DWORD off=0;off<size;){
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *p=(void*)(info+off);
        if(!p->Size||p->Size>size-off){ free(info); return 0; }
        if(p->Relationship==RelationProcessorCore&&c->cores<64){
            uint64_t m=p->Processor.GroupMask[0].Mask&allowed;
            if(m) cores[c->cores++]=m;
        }else if(p->Relationship==RelationCache&&p->Cache.Level==3&&c->groups<64){
            uint64_t m=p->Cache.GroupMask.Mask&allowed;
            if(m) c->l3[c->groups++]=m;
        }
        off+=p->Size;
    }
    free(info);
    if(!c->cores||!c->groups) return 0;
    uint64_t seen=0;
    for(int g=0;g<c->groups;g++){
        if(seen&c->l3[g]) return 0;
        seen|=c->l3[g];
    }
    if(seen!=allowed) return 0;
    seen=0;
    for(int pass=0;pass<64&&seen!=allowed;pass++){
        int next[64]={0}, added;
        do{
            added=0;
            for(int g=0;g<c->groups;g++){
                while(next[g]<c->cores){
                    uint64_t m=cores[next[g]++]&c->l3[g]&~seen;
                    if(!m) continue;
                    uint64_t bit=m&-m;
                    c->cpus[c->logical++]=bit;
                    seen|=bit; added++;
                    break;
                }
            }
        }while(added);
    }
    return seen==allowed;
}
#endif

static void k31_bind_reader(void){
#ifdef _WIN32
    if(k31_cpu.readers){
        if(SetThreadAffinityMask(GetCurrentThread(),(DWORD_PTR)k31_cpu.readers))
            atomic_fetch_add(&k31_cpu.reader_bound,1);
        else atomic_fetch_add(&k31_cpu.errors,1);
    }
#endif
}

/* The spinning team keeps its worker IDs between regions. Bind inside an
 * ordinary region, once per engine. Include the calling thread (ID 0). */
static void k31_cpu_init(void){
    K31Cpu *c=&k31_cpu;
    c->pin=k31_option("K3_CPU_PIN",1);
    c->split=k31_option("K3_IO_SEPARATE",1);
    c->block=k31_option("K3_WAVE_ROWS",256);
    c->mode=k31_option("K3_WAVE_MODE",2);
    c->stats=k31_option("K3_CPU_STATS",1);
    c->pre=k31_option("K3_PREFILL_THREADS",64);
    if(c->block&&c->block!=32&&c->block!=64&&c->block!=128&&c->block!=256){
        fprintf(stderr,"K3_WAVE_ROWS must be 0, 32, 64, 128 or 256\n"); exit(2);
    }
    c->active=c->pin||c->split||c->block||c->mode||c->stats||c->pre||k31_option("K3_LARGE_PAGES_GB",1024);
    if(!c->active) return;
#ifdef _OPENMP
    c->dec=omp_get_max_threads();
#else
    c->dec=1;
#endif
    if(!c->pre) c->pre=c->dec;
    int n=c->dec>c->pre?c->dec:c->pre;
    if(c->split&&!c->pin){ fprintf(stderr,"K3_IO_SEPARATE requires K3_CPU_PIN=1\n"); exit(2); }
    if(n>64){ fprintf(stderr,"K3.1 CPU experiments support up to 64 threads\n"); exit(2); }
#if defined(_WIN32) && defined(_OPENMP) && defined(K31_SPIN_TEAM)
    int ok=k31_topology(c);
    if(c->pin){
        if(!ok||n>c->logical||(c->split&&n==c->logical)||
           (getenv("COLI_OMP_SPIN")&&!atoi(getenv("COLI_OMP_SPIN")))){
            fprintf(stderr,"K3.1 affinity unavailable for this topology or team\n"); exit(2);
        }
        for(int i=0;i<n;i++) c->compute|=c->cpus[i];
        if(c->split) for(int i=n;i<c->logical;i++) c->readers|=c->cpus[i];
        for(int prompt=c->pre!=c->dec;prompt>=0;prompt--){
            int count=prompt?c->pre:c->dec;
            coli_spin_prompt_team(prompt);
            omp_set_num_threads(count);
            int bound=0;
            #pragma omp parallel
            {
                int id=omp_get_thread_num();
                if(id<count&&SetThreadAffinityMask(GetCurrentThread(),(DWORD_PTR)c->cpus[id])){
                    #pragma omp atomic update
                    bound++;
                }
            }
            if(bound!=count){ fprintf(stderr,"K3.1 failed to bind all workers\n"); exit(2); }
            if(bound>c->bound) c->bound=bound;
        }
    }
#else
    if(c->pin){ fprintf(stderr,"K3.1 affinity needs the Windows spinning team\n"); exit(2); }
#endif
    fprintf(stderr,"[K31-TOPO] cores=%d logical=%d l3=%d l3a=%llx l3b=%llx pre=%d dec=%d pin=%d split=%d "
                   "compute=%llx readers=%llx bound=%d block=%d mode=%d\n",
            c->cores,c->logical,c->groups,(unsigned long long)c->l3[0],(unsigned long long)c->l3[1],
            c->pre,c->dec,c->pin,c->split,(unsigned long long)c->compute,(unsigned long long)c->readers,
            c->bound,c->block,c->mode);
}

/* Statistics are sampled to avoid a clock read for every 32-row task.
 * Each worker writes only its own line. The caller collects after join. */
typedef struct {
    double busy;
    uint64_t work[3], tasks, early;
    char pad[16];
} K31Sample;
_Static_assert(sizeof(K31Sample)==64,"worker sample");
static _Alignas(64) K31Sample k31_sample[64];
typedef struct {
    uint64_t waves, fast, experts, bytes, samples, tasks, work[3], early;
    double wall, capacity, busy, faults;
    int min_team,max_team;
} K31Phase;
static K31Phase k31_phase;
static void k31_cpu_phase(int decode){
    K31Cpu *c=&k31_cpu;
    if(!c->active) return;
    c->phase=decode;
#ifdef _OPENMP
    if(c->pre!=c->dec){
#ifdef K31_SPIN_TEAM
        coli_spin_prompt_team(!decode);
#endif
        omp_set_num_threads(decode?c->dec:c->pre);
    }
#endif
    memset(&k31_phase,0,sizeof k31_phase);
    if(c->stats) k31_phase.faults=k3_page_faults();
}

static inline void k31_task_time(double t,uint64_t work,int early){
    int id=0,group=2;
#ifdef _OPENMP
    id=omp_get_thread_num();
    if(!id) {
        int n=omp_get_num_threads();
        if(!k31_phase.min_team||n<k31_phase.min_team) k31_phase.min_team=n;
        if(n>k31_phase.max_team) k31_phase.max_team=n;
    }
#else
    k31_phase.min_team=k31_phase.max_team=1;
#endif
#ifdef _WIN32
    DWORD proc=GetCurrentProcessorNumber();
    uint64_t mask=proc<64?1ULL<<proc:0;
    group=(k31_cpu.l3[0]&mask)?0:(k31_cpu.l3[1]&mask)?1:2;
#endif
    K31Sample *p=k31_sample+id;
    p->work[group]+=work; p->tasks++; p->early+=early;
    p->busy+=now_s()-t;
}
static void k31_wave_end(double start,int n,int nw,int fast,int sample,int64_t slot){
    K31Phase *p=&k31_phase;
    double dt=now_s()-start;
    p->wall+=dt; p->waves++; p->fast+=fast; p->experts+=nw; p->bytes+=nw*slot;
    if(!sample) return;
    p->samples++;
    p->capacity+=dt*n;
    for(int i=0;i<n;i++){
        K31Sample *s=&k31_sample[i];
        p->busy+=s->busy; p->tasks+=s->tasks; p->early+=s->early;
        for(int j=0;j<3;j++) p->work[j]+=s->work[j];
    }
}
static void k31_cpu_report(void){
    if(!k31_cpu.stats) return;
    K31Phase *p=&k31_phase;
    double idle=p->capacity>0?100*(1-p->busy/p->capacity):0;
    fprintf(stderr,"[K31-WAVE] phase=%s min_team=%d max_team=%d waves=%llu fast=%llu experts=%llu "
                   "weight_gb=%.6f wall_s=%.6f samples=%llu tasks=%llu early=%llu "
                   "idle_pct=%.3f work0=%llu work1=%llu other=%llu faults=%.0f io_bound=%d errors=%d\n",
            k31_cpu.phase?"decode":"prefill",p->min_team,p->max_team,
            (unsigned long long)p->waves,(unsigned long long)p->fast,(unsigned long long)p->experts,
            p->bytes/1e9,p->wall,(unsigned long long)p->samples,(unsigned long long)p->tasks,
            (unsigned long long)p->early,idle,(unsigned long long)p->work[0],(unsigned long long)p->work[1],
            (unsigned long long)p->work[2],k3_page_faults()-p->faults,
            atomic_load(&k31_cpu.reader_bound),atomic_load(&k31_cpu.errors));
}
#endif
