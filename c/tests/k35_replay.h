/* Replay ordered expert unions from a K31U1 trace. The same quantized
 * synthetic inputs and complete wave outputs are used for each variant.
 * Loading and reversible unpacking are outside the timed region. */
#if defined(K31_ZEN4_KERNELS) && defined(__x86_64__)
static int k35_replay(const char *base,const char *extra,int r37){
    enum { LT=3584,MI=3072,N=128,S=LT*MI/32*17*3 };
    /* r36 uses a single complete bank and explicit policies from stdin.
     * The old two-bank stdin format and mode order remain unchanged. */
    int compact=r37==2;
    int full=extra==NULL,count=5,repeats=5,sweep=0,mask[16]={0},block[16]={0},fast[16]={0};
    if(full){
        if(scanf("%d%d%d",&count,&repeats,&sweep)!=3||count<2||count>16||
           repeats<1||repeats>50||(unsigned)sweep>1) return 1;
        for(int i=0;i<count;i++){
            if(r37&&(scanf("%d",fast+i)!=1||(unsigned)fast[i]>31||(!i&&fast[i]))) return 1;
            if(scanf("%d%d",mask+i,block+i)!=2||mask[i]<-3||mask[i]>255||
               (block[i]!=32&&block[i]!=64&&block[i]!=128&&block[i]!=256)) return 1;
        }
        if(mask[0]!=-3) return 1; /* independent native I reference */
    }
    static Model m;
    FILE *f[2]={fopen(base,"rb"),extra?fopen(extra,"rb"):NULL};
    if(!f[0]||(!full&&!f[1])) return 1;
    k31_cpu_init(); k31_cpu_phase(1);
    k31_cpu.block=128; k31_cpu.mode=1; k31_variant='I';
    m.c.latent=LT; m.c.moe_inter=MI; m.c.index_hd=128;
    m.c.situ_b1=4; m.c.situ_b2=25;
    m.e_w1p=m.e_w2p=S/3/17*16;
    m.e_w1s=m.e_w2s=S/3/17;
    m.e_slot=S;
    int wave[N],first[N],cnt[N],bank[N];
    Slot slots[N]={0}, *sl[N];
    uint8_t *raw[N],*tile[N],*small[N]={0},*four[N]={0};
    int bits[N]={0};
    if(compact){
        if(!full||count!=5) return 1;
        k34.decode=1;
        for(int j=0;j<N;j++)
            if(posix_memalign((void**)&small[j],4096,K38_BYTES(4))||
               posix_memalign((void**)&four[j],4096,K38_BYTES(4))) return 1;
    }
    int8_t *xq=malloc(N*8*LT),*gq=malloc(N*8*MI);
    float *xs=falloc(N*8*LT/32),*gs=falloc(N*8*MI/32);
    float *ref=falloc(N*8*LT),*out=falloc(N*8*LT);
    if(!xq||!gq||!xs||!gs||!ref||!out) return 1;
    for(int j=0;j<N;j++){
        wave[j]=j; first[j]=8*j; sl[j]=slots+j;
        if(posix_memalign((void**)&raw[j],4096,S+4096)||posix_memalign((void**)&tile[j],4096,S)) return 1;
    }
#ifdef K37_SITU8
    int pos[N*8];
    int32_t *bias=malloc(N*8*LT),*down=malloc(N*8*MI);
    if(!bias||!down) return 1;
    for(int i=0;i<N*8;i++) pos[i]=i;
    K37Inputs direct={pos,xq,xs,bias,down};
#endif
    puts(full?"wave,experts,rows,batch,variant,repeat,ms":"wave,experts,rows,variant,repeat,ms");
    int n,w=0;
    while(scanf("%d",&n)==1){
        if(n<1||n>N) return 1;
        int rows=0;
        for(int j=0;j<n;j++){
            int id,pad; unsigned crc,orig;
            if(scanf("%d%d%d%d%x%x",bank+j,&id,cnt+j,&pad,&crc,&orig)!=6||
               (unsigned)bank[j]>(unsigned)!full||(unsigned)id>=82432||(unsigned)pad>4095||
               cnt[j]<1||cnt[j]>8) return 1;
            rows+=cnt[j];
            FILE *src=f[bank[j]];
            if(fseeko(src,(long long)id*S,SEEK_SET)||fread(tile[j],1,S,src)!=S||
               k34_crc(tile[j],S)!=crc) return 2;
            sl[j]->base=raw[j]+pad;
            k34_transform(tile[j],sl[j]->base,LT,MI,16,1);
            if(k34_crc(sl[j]->base,S)!=orig) return 3;
            if(compact){
                bits[j]=k38_encode(small[j],tile[j],0);
                if(!bits[j]||k38_encode(four[j],tile[j],1)!=4) return 3;
            }
        }
        for(int i=0;i<n*8*LT;i++) xq[i]=(int8_t)((int)(next_bits()%255)-127);
        for(int i=0;i<n*8*LT/32;i++) xs[i]=(next_bits()%1000+1)*1e-5f;
        for(int batch=sweep;batch<=(sweep?8:0);batch++){
            if(batch){
                for(int j=0;j<n;j++) cnt[j]=batch;
                rows=n*batch;
            }
            for(int repeat=-1;repeat<repeats;repeat++) for(int p=0;p<count;p++){
                int mode=repeat<0?p:(w+repeat+p)%count;
                if(full){
                    /* -3 native I, -2 r34, -1 r35, 0..255 custom. */
                    k35_kernel=mask[mode]<-1?0:mask[mode]<0?1:3;
                    k36_mask=k35_kernel==3?(unsigned)mask[mode]:0;
                    k37_fast=fast[mode];
                    k31_cpu.block=block[mode];
                }else k35_kernel=mode<3?0:mode-2;
                for(int j=0;j<n;j++){
                    int tiled=full?mask[mode]!=-3:(mode>=2||(mode==1&&!bank[j]));
                    sl[j]->tile=tiled?16:0;
                    sl[j]->buf=sl[j]->tile?tile[j]:sl[j]->base;
                    if(compact){
                        if(fast[mode]&16) return 1;
                        k38_compact=mode>=2;
                        k38_bias_cache=mode==4;
                        sl[j]->scale_bits=mode==2?4:mode>2?bits[j]:0;
                        if(mode>=2) sl[j]->buf=mode==2?four[j]:small[j];
                    }
                }
                size_t bytes=n*8*LT*sizeof(float);
                memset(out,0xa5,bytes);
                if(full){
                    memset(gq,0x55,n*8*MI);
                    memset(gs,0xff,n*8*MI/32*sizeof(float));
                }
                double t=now_s();
#ifdef K37_SITU8
                if(k37_fast&16){
                    for(int j=0;j<n;j++) if(k37_pair_enabled(cnt[j]))
                        k37_correct(bias+first[j]*LT/4,xq+first[j]*LT,cnt[j]*LT/32);
                    k3_wave_inputs(&m,wave,n,sl,first,cnt,xq,xs,NULL,NULL,gq,gs,out,&direct);
                }else
#endif
                    k3_wave(&m,wave,n,sl,first,cnt,xq,xs,NULL,NULL,gq,gs,out);
                double ms=(now_s()-t)*1e3;
                if(repeat<0&&!p) memcpy(ref,out,bytes);
                else if(memcmp(ref,out,bytes)){
                    fprintf(stderr,"K35 output mismatch wave=%d mode=%d\n",w,mode);
                    return 4;
                }
                if(repeat>=0){
                    if(full) printf("%d,%d,%d,%d,%d,%d,%.6f\n",w,n,rows,batch,mode,repeat,ms);
                    else printf("%d,%d,%d,%d,%d,%.6f\n",w,n,rows,mode,repeat,ms);
                }
            }
        }
        w++; fflush(stdout);
    }
    for(int j=0;j<N;j++){ compat_aligned_free(raw[j]); compat_aligned_free(tile[j]); }
#ifdef K37_SITU8
    free(bias); free(down);
#endif
    if(compact) for(int j=0;j<N;j++){
        compat_aligned_free(small[j]); compat_aligned_free(four[j]);
    }
    free(xq); free(gq); free(xs); free(gs); free(out); free(ref);
    fclose(f[0]); if(f[1]) fclose(f[1]);
    return !w||!feof(stdin)||ferror(stdin);
}
static int k36_dispatch_check(void){
    for(int k=0;k<4;k++) for(unsigned m=0;m<256;m++){
        k35_kernel=k;
        k36_mask=m;
        for(int i=0;i<8;i++){
            int want=k==3?(int)((m>>i)&1):k==1||(k==2&&i==0);
            if(k36_bias(i+1)!=want) return 1;
        }
    }
    k35_kernel=k36_mask=0;
    return 0;
}
#endif
