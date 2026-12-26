/* 16 full experts per wave. Input is a stream of native six-tensor
 * records, deliberately offset like a safetensors payload. */
#if defined(K31_ZEN4_KERNELS) && defined(__x86_64__)
/* The driver provides a sorted list of offsets in checked native shards.
 * stdout goes straight into an exclusively created .partial file. */
static int k34_pack(const char *verify){
    enum { LT=3584,MI=3072,S=LT*MI/32*17*3 };
    uint8_t *raw=malloc(S), *t=malloc(S), *back=malloc(S);
    if(!raw||!t||!back) return 1;
    char line[4096];
    FILE *disk=verify?fopen(verify,"rb"):NULL;
    if(verify&&!disk) return 1;
    coli_serve_binary_mode();
    int n=0;
    while(fgets(line,sizeof line,stdin)){
        char *end;
        long long pos=strtoll(line,&end,10);
        if(end==line||pos<8||*end!=' ') return 1;
        char *path=end+1;
        path[strcspn(path,"\r\n")]=0;
        FILE *f=fopen(path,"rb");
        if(!f||fseeko(f,pos,SEEK_SET)||fread(raw,1,S,f)!=S) return 1;
        fclose(f);
        if(disk){
            if(fread(t,1,S,disk)!=S) return 1;
        }else k34_transform(t,raw,LT,MI,16,0);
        k34_transform(t,back,LT,MI,16,1);
        if(memcmp(raw,back,S)){
            fprintf(stderr,"K34 source mismatch at record %d\n",n+1); return 1;
        }
        if(disk){ n++; continue; }
        if(fwrite(t,1,S,stdout)!=S) return 1;
        fprintf(stderr,"%d %08x %08x\n",++n,k34_crc(raw,S),k34_crc(t,S));
    }
    if(disk){
        if(fgetc(disk)!=EOF||ferror(disk)) return 1;
        fclose(disk);
        fprintf(stderr,"K34 verified %d records against original tensors\n",n);
    }
    free(raw); free(t); free(back);
    return !n||ferror(stdin)||fflush(stdout)!=0;
}

static int k34_sample(const char *file,int waves){
    enum { LT=3584,MI=3072,N=16,S=LT*MI/32*17*3 };
    static Model m;
    FILE *f=fopen(file,"rb");
    if(!f||waves<1) return 1;
    k31_cpu_init(); k31_cpu_phase(1);
    k31_cpu.block=128; k31_cpu.mode=1;
    m.c.latent=LT; m.c.moe_inter=MI; m.c.index_hd=128;
    m.c.situ_b1=4; m.c.situ_b2=25;
    m.e_w1p=m.e_w2p=S/3/17*16;
    m.e_w1s=m.e_w2s=S/3/17;
    m.e_slot=S;
    int wave[N],first[N],cnt[N];
    Slot slots[N]={0}, *sl[N];
    uint8_t *raw[N],*tile[N],*back=malloc(S),*copy[2][N];
    int8_t *xq=malloc(N*8*LT),*gq=malloc(N*8*MI);
    float *xs=falloc(N*8*LT/32),*gs=falloc(N*8*MI/32);
    float *ref=falloc(N*8*LT),*out=falloc(N*8*LT);
    for(int j=0;j<N;j++){
        wave[j]=j; first[j]=8*j;
        sl[j]=slots+j;
        if(posix_memalign((void**)&raw[j],4096,S+4096)||posix_memalign((void**)&tile[j],4096,S)) return 1;
        memset(tile[j],0,S);
        for(int p=0;p<2;p++) if(posix_memalign((void**)&copy[p][j],4096,S+4096)) return 1;
    }
    for(int i=0;i<N*8*LT;i++) xq[i]=(int8_t)((int)(next_bits()%255)-127);
    for(int i=0;i<N*8*LT/32;i++) xs[i]=(next_bits()%1000+1)*1e-5f;
    puts("wave,width,batch,trial,ms");
    for(int w=0;w<waves;w++){
        for(int j=0;j<N;j++){
            if(fread(raw[j]+24,1,S,f)!=S) return 1;
            for(int p=0;p<2;p++) memcpy(copy[p][j]+24,raw[j]+24,S);
        }
        for(int pass=0;pass<3;pass++){
            int width=4<<((pass+w)%3);
            double t=now_s();
            for(int j=0;j<N;j++) k34_transform(tile[j],raw[j]+24,LT,MI,width,0);
            printf("%d,%d,pack,0,%.6f\n",w,width,1e3*(now_s()-t));
            for(int j=0;j<N;j++){
                k34_transform(tile[j],back,LT,MI,width,1);
                if(memcmp(back,raw[j]+24,S)){ fprintf(stderr,"Layout roundtrip failed\n"); return 1; }
            }
            for(int mix=0;mix<=3;mix++){
                for(int j=0;j<N;j++)
                    cnt[j]=!mix?1+j%8:mix<3?mix:(j<11?1:j<14?2:j==14?3:5);
                for(int trial=-1;trial<4;trial++) for(int p=0;p<4;p++){
                    int mode=trial<0?p:(trial+p+w)%4;
                    int packed=mode==3;
                    k31_variant=packed?'I':'I'+mode;
                    for(int j=0;j<N;j++){
                        sl[j]->tile=packed?width:0;
                        /* Separate allocations for all variants. Rotate
                         * which native kernel gets which address range. */
                        int id=(mode+w+pass)%3;
                        sl[j]->buf=packed?tile[j]:(id?copy[id-1][j]:raw[j])+24;
                    }
                    memset(out,0xa5,N*8*LT*sizeof(float));
                    double start=now_s();
                    k3_wave(&m,wave,N,sl,first,cnt,xq,xs,NULL,NULL,gq,gs,out);
                    double ms=1e3*(now_s()-start);
                    if(trial<0&&!p) memcpy(ref,out,N*8*LT*sizeof(float));
                    if(memcmp(ref,out,N*8*LT*sizeof(float))){
                        fprintf(stderr,"Wave differs w=%d width=%d mix=%d\n",w,width,mix); return 1;
                    }
                    if(trial>=0) printf("%d,%d,%d,%d,%.6f\n",w,packed?width:-mode,mix,trial,ms);
                }
            }
            fflush(stdout);
        }
    }
    fclose(f);
    for(int j=0;j<N;j++){ compat_aligned_free(raw[j]); compat_aligned_free(tile[j]); }
    for(int p=0;p<2;p++) for(int j=0;j<N;j++) compat_aligned_free(copy[p][j]);
    free(back); free(xq); free(gq); free(xs); free(gs); free(out); free(ref);
    return 0;
}
#endif
