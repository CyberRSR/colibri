/* Native K3.1, one decode conversation. The submitter freezes layout
 * before queueing. All four readers use the same ordinal and the same
 * aligned file window. Never mix a tiled piece with a native one. */
#ifndef K34_SIDECAR_H
#define K34_SIDECAR_H
static struct {
    int enabled,decode,stats;
    int extra;
    unsigned long long narrow,wide;
    int audit;
    uint64_t accepted,row[8],positions;
    unsigned long long focus,packed,focus_rows,waves;
    double seconds;
    unsigned char layer[93];
    unsigned long long native,tiled,one,two,many,direct[2],fused_rows;
    _Atomic unsigned long long checked;
#if defined(_WIN64) && defined(K31_ZEN4_KERNELS)
    HANDLE file[2][4];
    unsigned char bank[93][896];
    int ordinal[93][896];
    unsigned crc[93][896];
    int64_t offsets[93][896];
    unsigned char bits[93][896];
    unsigned wide_count[93];
    _Atomic unsigned char seen[93][896];
#endif
} k34;

#if defined(_WIN64) && defined(K31_ZEN4_KERNELS)
#include "evidence_digest.h"
typedef struct { uint32_t layer,expert,raw_crc,tile_crc; int64_t offset; } K34Entry;
_Static_assert(sizeof(K34Entry)==24,"K34 index entry");

/* Windows 11 FSCTL_MANAGE_BYPASS_IO, per open, read only. MinGW headers
 * may lack the SDK structs. Use the fixed 24-byte input, 352-byte output
 * and check both the Win32 result and the operation status. No system
 * settings change. An unsupported volume retains unbuffered ReadFile. */
static void k36_bypass(HANDLE h,int drive){
    const DWORD ctl=(9u<<16)|(274u<<2);
    uint32_t in[6]={1},out[88]={0};
    OVERLAPPED ov={0};
    ov.hEvent=CreateEventA(NULL,TRUE,FALSE,NULL);
    DWORD got=0,err=0;
    if(!ov.hEvent) err=GetLastError();
    else{
        BOOL ok=DeviceIoControl(h,ctl,in,sizeof in,out,sizeof out,&got,&ov);
        if(!ok&&GetLastError()==ERROR_IO_PENDING) ok=GetOverlappedResult(h,&ov,&got,TRUE);
        if(!ok) err=GetLastError();
        else if(got<sizeof out||out[0]!=1) err=ERROR_INVALID_DATA;
        CloseHandle(ov.hEvent);
    }
    fprintf(stderr,"[K36-IO] drive=%d unbuffered=1 accepted=%d flags=%lu status=%lu error=%lu\n",
            drive,!err&&!out[6],(unsigned long)out[1],(unsigned long)out[6],(unsigned long)err);
}
/* The pinned SHA-256 covers the entire index, including its source
 * model identity, per-record CRCs and the full payload SHA-256. */
_Static_assert(sizeof(K38Record)==40,"K38 index stride");
static int64_t k38_index(Model *m,const uint8_t *buf,size_t bytes,int drive){
    if(bytes!=80+K38_COUNT*sizeof(K38Record)||memcmp(buf,"K38T16V1",8)) return -1;
    uint32_t header[2];
    memcpy(header,buf+8,8);
    if(header[0]!=K38_COUNT||header[1]!=sizeof(K38Record)) return -1;
    char parent[65];
    for(int i=0;i<32;i++) snprintf(parent+2*i,3,"%02x",(unsigned)buf[16+i]);
    if(strcmp(parent,K38_PARENT)) return -1;
    int64_t pos=0;
    for(int i=0;i<K38_COUNT;i++){
        K38Record r;
        memcpy(&r,buf+48+i*sizeof r,sizeof r);
        int l=r.layer,e=r.expert;
        if(l<1||l>92||e<0||e>=896||(r.bits!=2&&r.bits!=4)||r.length!=K38_BYTES(r.bits)||
           r.offset!=(uint64_t)pos||(r.offset|r.length)&4095u) return -1;
        if(!drive){
            ERef *er=&m->eref[l*896+e];
            int fi=er->fi[0];
            if(k34.ordinal[l][e]||!er->contig||fi<0||fi>=ST_MAX_SHARDS||
               r.native_offset!=(uint64_t)er->off[0]||g_k3_mnrep[fi]!=g_k3_mnway-1) return -1;
            for(int j=0;j<g_k3_mnway-1;j++) if(g_k3_mdir[j][fi]!=j+1) return -1;
            k34.ordinal[l][e]=i+1;
            k34.offsets[l][e]=pos;
            k34.bits[l][e]=(unsigned char)r.bits;
            k34.wide_count[l]+=r.bits==4;
            k34.crc[l][e]=r.packed_crc;
        }
        pos+=r.length;
    }
    return pos==1385637765120LL?pos:-1;
}

static void k34_open_bank(Model *m,const char *snap,const char *root,int bank){
    if(strlen(root)!=64||!m->c.index_hd||m->gx||m->c.latent!=3584||m->c.moe_inter!=3072||
       m->c.n_layers!=93||m->c.n_experts!=896||m->e_slot!=17547264||g_k3_mux_slots!=1||
       !g_k3_idot||!g_k31_mx_decode||!g_k3_pipe||!k3_waves_on()||k3_ra_gb()!=0||
       !m->cache_ctl||!g_k3_mirror_on||(g_k3_mnway!=4&&!(k34_full_mode&&g_k3_mnway==3))
#ifdef COLI_K3_CUDA
       ||(g_k3g_on&&g_k3g_min_rows<=8)
#endif
       ){
        fprintf(stderr,"K3_TILE_ROOT needs native K3.1 Pro, four mirrors, CPU decode, one slot and no spare pool\n");
        exit(2);
    }
    char dirs[3][1024],path[2100];
    if(k3m_dirs(getenv("K3_DIRS"),dirs,3)!=3) goto bad;
    for(int r=0;r<g_k3_mnway;r++){
        const char *dir=r?dirs[r-1]:snap;
        /* Short correctness tests can exercise every piece from the one
         * staged copy. Speed runs reject this diagnostic mode. */
        const char *stage=getenv("K3_TILE_TEST_DIR");
        if(stage&&*stage) dir=stage;
        if(strlen(dir)>2000) goto bad;
        const char *folder=k38_compact?K38_FOLDER:k34_full_mode?"r35-full-tile16":bank?"r35-layers8":"r34-tile16";
        snprintf(path,sizeof path,"%s/%s/hot.idx",dir,folder);
        FILE *f=fopen(path,"rb");
        if(!f){ perror(path); exit(2); }
        uint32_t head[4];
        if(fread(head,1,16,f)!=16||head[2]<1||head[2]>82432) goto bad;
        if(!k38_compact&&(memcmp(head,"K34T16V1",8)||head[3]!=m->e_slot)) goto bad;
        int n=(int)head[2];
        if((bank&&n!=6993)||(k34_full_mode&&n!=82432)) goto bad;
        size_t bytes=k38_compact?80+n*sizeof(K38Record):48+n*sizeof(K34Entry);
        uint8_t *buf=malloc(bytes);
        rewind(f);
        if(!buf||fread(buf,1,bytes,f)!=bytes||fgetc(f)!=EOF||ferror(f)) goto bad;
        fclose(f);
        char actual[65]; evidence_sha256_hex(buf,bytes,actual);
        if(strcmp(actual,root)) goto bad;
        int64_t file_size=k38_compact?k38_index(m,buf,bytes,r):n*m->e_slot;
        if(file_size<=0) goto bad;
        if(!r&&!k38_compact) for(int i=0;i<n;i++){
            K34Entry entry;
            memcpy(&entry,buf+16+i*sizeof entry,sizeof entry);
            unsigned l=entry.layer,e=entry.expert;
            if(l<1||l>92||e>=896||k34.ordinal[l][e]) goto bad;
            if(bank&&!k34.layer[l]) goto bad;
            ERef *er=&m->eref[l*896+e];
            int fi=er->fi[0];
            if(!er->contig||fi<0||fi>=ST_MAX_SHARDS||er->off[0]!=entry.offset||g_k3_mnrep[fi]!=g_k3_mnway-1)
                goto bad;
            for(int j=0;j<g_k3_mnway-1;j++) if(g_k3_mdir[j][fi]!=j+1) goto bad;
            k34.ordinal[l][e]=i+1;
            k34.bank[l][e]=(unsigned char)bank;
            k34.crc[l][e]=entry.tile_crc;
            k34.offsets[l][e]=i*m->e_slot;
        }
        free(buf);
        snprintf(path,sizeof path,"%s/%s/hot.bin",dir,folder);
        HANDLE h=CreateFileA(path,GENERIC_READ,FILE_SHARE_READ,NULL,OPEN_EXISTING,
                             FILE_FLAG_OVERLAPPED|FILE_FLAG_NO_BUFFERING,NULL);
        LARGE_INTEGER size;
        if(h==INVALID_HANDLE_VALUE||!GetFileSizeEx(h,&size)||size.QuadPart!=file_size) goto bad;
        if(k34_full_mode&&k31_option("K3_TILE_BYPASS",1)) k36_bypass(h,r);
        k34.file[bank][r]=h;
        if(!r) fprintf(stderr,"%s root=%s records=%d staged=%d\n",
                       bank?"[K35-INDEX]":"[K34-INDEX]",actual,n,!!(stage&&*stage));
    }
    k34.enabled=1;
    return;
bad:
    fprintf(stderr,"[K34] missing or invalid tile file, index, expert offset or mirror order\n");
    exit(2);
}
/* Reserve short mappings before the GPU feeder pins its cache. A lazy
 * allocation on the first eligible layer can come after tens of GiB
 * of cudaHostAlloc, leaving Windows unable to satisfy MEM_LARGE_PAGES.
 * Publish empty, replaceable descriptors inside n, so that a KV loan
 * or layer transfer can neither overwrite nor double-count them. */
static void k38_reserve_pages(Model *m){
    if(!k38_compact||!k31_lp.early||!k31_lp.limit) return;
    double start=now_s();
    for(int round=0;round<48;round++){
        for(int l=1;l<=92;l++){
            LCache *lc=&m->ecache[l];
            if(k34.wide_count[l]>16||lc->n>=lc->cap/2) continue;
            Slot *s=&lc->s[lc->n];
            s->scale_bits=2;
            int ok=k31_large_slot(s);
            s->scale_bits=0;
            if(!ok) goto done;
            lc->n++;
        }
    }
done:
    fprintf(stderr,"[K38-PAGES] reserved=%llu stride=%llu elapsed_s=%.4f\n",
            (unsigned long long)atomic_load(&k31_lp.live),
            (unsigned long long)k31_lp.stride,now_s()-start);
}

static void k34_open(Model *m,const char *snap){
    const char *root=getenv(k34_full_mode?"K3_TILE_FULL":"K3_TILE_ROOT"),*extra=getenv("K3_TILE_EXTRA");
    if(k34_full_mode&&(!root||strcmp(root,k38_compact?K38_ROOT:K38_PARENT))){
        fprintf(stderr,"K3_TILE_FULL does not match the verified K3.1 Pro index\n"); exit(2);
    }
    k37_fast=k31_option("K3_TILE_FAST",63);
    if(k37_fast){
        if(!k34_full_mode){ fprintf(stderr,"K3_TILE_FAST requires the full bank\n"); exit(2); }
#ifndef EXP_F8
        if(k37_fast&49){ fprintf(stderr,"Vector SiTU needs the MinGW msvcrt build\n"); exit(2); }
#endif
        fprintf(stderr,"[K37-TILE] fast=%d\n",k37_fast);
    }
    if(k38_compact){
        k38_bias_cache=k31_option("K3_SCALE_BIAS",1);
        if(k37_fast&16){ fprintf(stderr,"Direct r37 kernel requires r35 tile16 bytes\n"); exit(2); }
        fprintf(stderr,"[K38-BANK] scales=2/4 capacity=%llu limit=%llu\n",
                (unsigned long long)k38_capacity(m),(unsigned long long)k31_lp.limit);
    }
    k35_kernel=k31_option("K3_TILE_KERNEL",3);
    const char *mask=getenv("K3_TILE_MASK");
    if((k35_kernel==3)!=!!(mask&&*mask)){
        fprintf(stderr,"K3_TILE_MASK requires K3_TILE_KERNEL=3 and vice versa\n"); exit(2);
    }
    k36_mask=(unsigned)k31_option("K3_TILE_MASK",255);
    if(k35_kernel==3) fprintf(stderr,"[K36-TILE] mask=%u\n",k36_mask);
    if(!root||!*root){
        if(k35_kernel||(extra&&*extra)){ fprintf(stderr,"r35 requires K3_TILE_ROOT\n"); exit(2); }
        return;
    }
    static const int layers[]={1,2,6,13,24,25,32,36};
    for(unsigned i=0;i<sizeof layers/sizeof *layers;i++) k34.layer[layers[i]]=1;
    k34_open_bank(m,snap,root,0);
    k38_reserve_pages(m);
    if(extra&&*extra){
        k34_open_bank(m,snap,extra,1);
        for(int l=1;l<=92;l++) if(k34.layer[l]) for(int e=0;e<896;e++)
            if(!k34.ordinal[l][e]){ fprintf(stderr,"Incomplete r35 layer %d\n",l); exit(2); }
        k34.extra=1;
    }
}
static void k34_check(Slot *s,int l,int e){
    if(k34.seen[l][e]) return;
    if(k34_crc(s->base,s->scale_bits?K38_BYTES(s->scale_bits):17547264)!=k34.crc[l][e]){
        fprintf(stderr,"[K34] record checksum mismatch L%d E%d\n",l,e);
        fflush(stderr); _exit(2);
    }
    k34.seen[l][e]=1;
    atomic_fetch_add(&k34.checked,1);
}
#else
static void k34_open(Model *m,const char *snap){
    if((getenv("K3_TILE_ROOT")&&*getenv("K3_TILE_ROOT"))||
       (getenv("K3_TILE_EXTRA")&&*getenv("K3_TILE_EXTRA"))||k31_option("K3_TILE_KERNEL",3)||k31_option("K3_TILE_FAST",63)||
       (getenv("K3_TILE_MASK")&&*getenv("K3_TILE_MASK"))){
        fprintf(stderr,"K3_TILE_ROOT requires the Windows Zen 4 build\n"); exit(2);
    }
}
#endif

static void k34_begin(void){
    k34.narrow=k34.wide=k34.accepted=k34.positions=0;
    k34.audit=k31_option("K3_ACCEPTED_ROUTES",1);
    k34.focus=k34.packed=k34.focus_rows=k34.waves=0;
    k34.seconds=0;
    k34.native=k34.tiled=k34.one=k34.two=k34.many=0;
    k34.direct[0]=k34.direct[1]=0;
#if defined(K31_ZEN4_KERNELS) && defined(EXP_F8)
    if(k37_fast&32)
        fprintf(stderr,"[K37-FUSE] rows=%llu scratch_copy_bytes_saved=%llu\n",
                k34.fused_rows,k34.fused_rows*(3072+3584)*4ULL);
    k34.fused_rows=0;
#endif
    k34.stats=k34.enabled||k31_option("K3_TILE_STATS",1);
    k34.decode=1;
}
/* Fold per-row IDs and exact weight bits in layer order. Only rows
 * consumed by the sampler are appended, regardless of block widths. */
static void k38_route_rows(int l,int rows,int stride,const int *count,const int *ids,const float *w){
    if(!k34.audit||rows>8) return;
    const uint64_t f=1099511628211ULL;
    for(int t=0;t<rows;t++){
        uint64_t h=((k34.row[t]^(unsigned)l)*f^(unsigned)count[t])*f;
        for(int i=0;i<count[t];i++){
            int idx=t*stride+i;
            uint32_t bits; memcpy(&bits,w+idx,sizeof bits);
            h=((h^(unsigned)ids[idx])*f^bits)*f;
        }
        k34.row[t]=h;
    }
}
static void k38_accept_row(int t,int token){
    if(!k34.audit) return;
    const uint64_t f=1099511628211ULL;
    k34.accepted=((k34.accepted^k34.row[t])*f^(unsigned)token)*f;
    k34.positions++;
}
static void k34_end(void){
    k34.decode=0;
    if(k34.audit)
        fprintf(stderr,"[K38-ACCEPT] rows=%llu route=%016llx\n",k34.positions,k34.accepted);
    k34.audit=0;
#ifdef K31_ZEN4_KERNELS
    if(k38_compact)
        fprintf(stderr,"[K38-SCALE] narrow=%llu wide=%llu bias=%d\n",k34.narrow,k34.wide,k38_bias_cache);
#endif
#if defined(_WIN64) && defined(K31_ZEN4_KERNELS)
    if(k37_fast&16)
        fprintf(stderr,"[K37-PAIR] s1=%llu s2=%llu input_copy_bytes_saved=%llu\n",
                k34.direct[0],k34.direct[1],(k34.direct[0]+2*k34.direct[1])*4032ULL);
    if(k34.enabled)
        fprintf(stderr,"[K35-LAYERS] extra=%d kernel=%d calls=%llu tiled=%llu rows=%llu waves=%llu cpu_s=%.9f\n",
                k34.extra,k35_kernel,k34.focus,k34.packed,k34.focus_rows,k34.waves,k34.seconds);
#endif
    if(k34.stats)
        fprintf(stderr,"[K34-LAYOUT] native=%llu tiled=%llu one=%llu two=%llu many=%llu checked=%llu\n",
            k34.native,k34.tiled,k34.one,k34.two,k34.many,atomic_load(&k34.checked));
}
#endif
