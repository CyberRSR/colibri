/* Optional disposable DSpark input rows beside a disk session. Keep the
 * existing Kimi session format. Any miss leaves the target state alone. */
#ifndef K31_DRAFT_SESSION_H
#define K31_DRAFT_SESSION_H

typedef struct {
    uint64_t magic, fp, id, layers, prefix[2], sum[2];
    int32_t width, pos[2], pad;
} K31TapFile;

static int k31_keep_rows(int pos){ return pos>K31_KEEP?K31_KEEP:pos; }

static double k31_taps_save(const Model *m,double room){
    K3Draft *g=&g_k3d;
    char file[1024], tmp[1024];
    k3_sess_path(file,sizeof file,g_k3_live_id,"k3d");
    k3_sess_path(tmp,sizeof tmp,g_k3_live_id,"k3d.tmp");
    if(!g->tail||!g->on||m->kvp.tainted||m->kvp.len!=g->ph_pos||m->kvp.len!=g->tail_hi) return 0;
    const int len=m->kvp.len, first=len-k31_keep_rows(len);
    const size_t width=(size_t)g->D*g->T, stride=width*sizeof(float);
    K31TapFile h={0};
    h.magic=0x3150415431334b43ull; h.fp=g_k3_sess_fp; h.id=g_k3_live_id;
    h.width=(int)width; h.layers=k3_hash_bytes(g->tap_layer,g->T*sizeof(int));
    if(g->prompt_pos>0&&g->prompt_pos<len){
        h.pos[0]=g->prompt_pos; h.prefix[0]=g->prompt_hash;
    }
    if(g->tail_lo<=first){ h.pos[1]=len; h.prefix[1]=g->ph; }
    const size_t n0=k31_keep_rows(h.pos[0])*stride, n1=k31_keep_rows(h.pos[1])*stride;
    const size_t bytes=sizeof h+n0+n1;
    if((!n0&&!n1)||bytes>room) return 0;
    /* Stream the ring directly. The checksum covers the two ranges in
     * position order, even when the tail wraps. */
    if(n0) h.sum[0]=k3dc_sum((const uint8_t *)g->prompt_rows,n0);
    if(n1) for(int i=first;i<len;i++)
        h.sum[1]^=k3dc_piece_sum((const uint8_t *)(g->tail+i%K31_TAIL*width),stride,i);
    FILE *f=fopen(tmp,"wb");
    if(!f) return 0;
    int ok=fwrite(&h,sizeof h,1,f)==1&&(!n0||fwrite(g->prompt_rows,1,n0,f)==n0);
    if(n1) for(int i=first;i<len&&ok;i++) ok=fwrite(g->tail+i%K31_TAIL*width,1,stride,f)==stride;
    ok=fclose(f)==0&&ok;
    if(!ok||rename(tmp,file)){ remove(tmp); return 0; }
    return (double)bytes;
}

#ifdef COLI_K3_CUDA
static void k31_taps_restore(const int *ids,int n,int remaining){
    K3Draft *g=&g_k3d;
    if(!g->tail||!g->on||!g_k3_live_id||g->sync_kept||n<1||g->ph_pos!=n||
       remaining>=g->minctx||g_k3_img_n||g->dump_ev) return;
    char file[1024];
    k3_sess_path(file,sizeof file,g_k3_live_id,"k3d");
    FILE *f=fopen(file,"rb");
    if(!f) return;
    const double t=now_s();
    const size_t width=(size_t)g->D*g->T, stride=width*sizeof(float);
    K31TapFile h={0};
    int ok=fread(&h,sizeof h,1,f)==1&&h.magic==0x3150415431334b43ull&&h.fp==g_k3_sess_fp&&
           h.id==g_k3_live_id&&h.width==(int)width&&h.layers==k3_hash_bytes(g->tap_layer,g->T*sizeof(int))&&
           h.pos[0]>=0&&h.pos[1]>=0;
    const int slot=h.pos[0]==n?0:1, count=k31_keep_rows(n), first=n-count;
    ok=ok&&h.pos[slot]==n&&h.prefix[slot]==g->ph;
    if(ok&&slot) ok=k3_sess_seek(f,sizeof h+k31_keep_rows(h.pos[0])*stride);
    ok=ok&&fread(g->prompt_rows,stride,(size_t)count,f)==(size_t)count;
    fclose(f);
    if(!ok) return;
    uint64_t sum=0;
    if(slot) for(int i=first;i<n;i++)
        sum^=k3dc_piece_sum((const uint8_t *)(g->prompt_rows+(i-first)*width),stride,i);
    else sum=k3dc_sum((const uint8_t *)g->prompt_rows,count*stride);
    if(sum!=h.sum[slot]){ fprintf(stderr,"[K31-RESTORE] checksum mismatch, cold context\n"); return; }
    /* Rebuild only the draft K/V from the captured target rows. */
    if(!k3cu_draft_rows(g->prompt_rows,count,first)){ k3d_off("context restore failed"); return; }
    uint64_t hash=0;
    for(int i=0;i<n;i++){
        hash=k3d_hmix(hash,ids[i]);
        if(i>=first) g->hash[i%g->ring]=hash;
    }
    k31_tail_push(g,g->prompt_rows,first,count);
    g->lo=first; g->hi=n; g->restored=count;
    fprintf(stderr,"[K31-RESTORE] %d rows through position %d in %.2f ms\n",count,n,1000*(now_s()-t));
}
#endif
#endif
