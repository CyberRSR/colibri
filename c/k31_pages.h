/* Large pages for ordinary cache slots only. A mapping per slot permits
 * immediate release under KV pressure. Never replace cudaHostAlloc staging.
 * Reserve rounding overhead before the cache size is chosen. */
#ifndef K31_PAGES_H
#define K31_PAGES_H
static struct {
    int gb,early;
    size_t page, stride, limit;
    _Atomic size_t live, peak, released;
    _Atomic int error;
    _Atomic long long alloc_us;
} k31_lp;

static double k31_pages_init(size_t bytes){
    k31_lp.gb=k31_option("K3_LARGE_PAGES_GB",1024);
    /* Acquire the small fixed pool before CUDA pins the first 64 GiB. */
    k31_lp.early=k31_lp.gb>0&&k31_lp.gb<=16&&k31_option("K3_EARLY_PAGES",1);
    if(k31_lp.early) fprintf(stderr,"[K34-PAGES] large pages before GPU staging\n");
    if(!k31_lp.gb) return 0;
#ifdef _WIN32
    size_t page=k31_lp.page=GetLargePageMinimum();
    if(page>=4096&&bytes>=page&&bytes<=SIZE_MAX-page){
        HANDLE token;
        if(OpenProcessToken(GetCurrentProcess(),TOKEN_ADJUST_PRIVILEGES|TOKEN_QUERY,&token)){
            TOKEN_PRIVILEGES tp={0};
            tp.PrivilegeCount=1;
            tp.Privileges[0].Attributes=SE_PRIVILEGE_ENABLED;
            int ok=LookupPrivilegeValueA(NULL,"SeLockMemoryPrivilege",&tp.Privileges[0].Luid)&&
                   AdjustTokenPrivileges(token,FALSE,&tp,0,NULL,NULL);
            DWORD err=GetLastError();
            CloseHandle(token);
            if(ok&&err==ERROR_SUCCESS){
                size_t stride=k31_lp.stride=(bytes+page-1)/page*page;
                /* 1..1023 GiB or 1024 (all eligible cache slots).
                 * Bound the overhead by the RAM plan even in 'all' mode. */
                double ram=getenv("RAM_GB")?atof(getenv("RAM_GB")):0;
                double available=k3_mem_avail()*1e9;
                double ceiling=ram>0&&ram*1e9<available?ram*1e9:available;
                if(ceiling>0){
                    k31_lp.limit=(size_t)fmin(k31_lp.gb*1073741824.0,ceiling)/stride;
                    if(k31_lp.limit) return (double)(stride-bytes)*k31_lp.limit/1e9;
                }
                err=ERROR_NOT_ENOUGH_MEMORY;
            }
            k31_lp.error=err?err:ERROR_PRIVILEGE_NOT_HELD;
        }else k31_lp.error=GetLastError();
    }else k31_lp.error=ERROR_NOT_SUPPORTED;
#else
    (void)bytes;
    k31_lp.error=1;
#endif
    fprintf(stderr,"[K31-PAGES] ordinary allocation fallback, error %d\n",atomic_load(&k31_lp.error));
    return 0;
}

static int k31_large_slot(Slot *s){
#ifdef _WIN32
    if(!k31_lp.limit||s->pin_ok!=1||atomic_load(&k31_lp.error)) return 0;
    if(k38_compact&&s->scale_bits!=2) return 0;
    size_t n=atomic_load(&k31_lp.live);
    do{
        if(n>=k31_lp.limit) return 0;
    }while(!atomic_compare_exchange_weak(&k31_lp.live,&n,n+1));
    double t=now_s();
    MEMORYSTATUSEX mem={.dwLength=sizeof mem};
    if(GlobalMemoryStatusEx(&mem)&&mem.ullAvailPhys>k31_lp.stride+(4ULL<<30))
        s->base=VirtualAlloc(NULL,k31_lp.stride,MEM_COMMIT|MEM_RESERVE|MEM_LARGE_PAGES,PAGE_READWRITE);
    else SetLastError(ERROR_NOT_ENOUGH_MEMORY);
    DWORD err=GetLastError();
    atomic_fetch_add(&k31_lp.alloc_us,(long long)((now_s()-t)*1e6));
    if(!s->base){
        atomic_fetch_sub(&k31_lp.live,1);
        if(!atomic_exchange(&k31_lp.error,(int)(err?err:ERROR_NOT_ENOUGH_MEMORY)))
            fprintf(stderr,"[K31-PAGES] ordinary allocation fallback, error %lu live=%llu free_mib=%llu\n",
                    (unsigned long)err,(unsigned long long)atomic_load(&k31_lp.live),
                    (unsigned long long)(mem.ullAvailPhys>>20));
        return 0;
    }
    s->large=1;
    size_t peak=atomic_load(&k31_lp.peak);
    while(peak<n+1&&!atomic_compare_exchange_weak(&k31_lp.peak,&peak,n+1)){}
    return 1;
#else
    (void)s;
    return 0;
#endif
}
static void k31_slot_free(Slot *s){
    if(!s->base||s->pin_mem) return;
#ifdef _WIN32
    if(s->large){
        if(!VirtualFree(s->base,0,MEM_RELEASE)){
            fprintf(stderr,"[K31-PAGES] failed to release slot: %lu\n",(unsigned long)GetLastError());
            exit(1);
        }
        atomic_fetch_sub(&k31_lp.live,1);
        atomic_fetch_add(&k31_lp.released,1);
        s->large=0;
    }else
#endif
    compat_aligned_free(s->base);
    s->base=s->buf=NULL;
}
static void k31_pages_report(const Model *m){
    if(!k31_cpu.stats&&!k31_lp.gb) return;
    double phys=0,ws=0;
#ifdef _WIN32
    MEMORYSTATUSEX mem={.dwLength=sizeof mem};
    PROCESS_MEMORY_COUNTERS pmc={.cb=sizeof pmc};
    if(GlobalMemoryStatusEx(&mem)) phys=mem.ullAvailPhys/1073741824.0;
    if(GetProcessMemoryInfo(GetCurrentProcess(),&pmc,sizeof pmc)) ws=pmc.WorkingSetSize/1073741824.0;
#endif
    fprintf(stderr,"[K31-MEM] phase=%s requested=%d page=%llu stride=%llu limit=%llu live=%llu peak=%llu "
                   "released=%llu error=%d alloc_ms=%.3f ws_gib=%.3f free_gib=%.3f kv_cap=%d lent=%d\n",
            k31_cpu.phase?"decode":"prefill",k31_lp.gb,(unsigned long long)k31_lp.page,
            (unsigned long long)k31_lp.stride,(unsigned long long)k31_lp.limit,
            (unsigned long long)atomic_load(&k31_lp.live),(unsigned long long)atomic_load(&k31_lp.peak),
            (unsigned long long)atomic_load(&k31_lp.released),atomic_load(&k31_lp.error),
            (double)atomic_load(&k31_lp.alloc_us)*.001,ws,phys,m->kv_cap,g_k3_gone);
}
#endif
