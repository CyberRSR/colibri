/* Offline converter only. Each tile holds 256*g bytes of MXFP4
 * weights followed by the little-endian bit stream of 16*g scales. */
#ifndef K38_PACK_H
#define K38_PACK_H
#include "../k38_format.h"
static int k38_encode(uint8_t *dst,const uint8_t *src,int uniform4){
    int bits=uniform4?4:2;
    const uint8_t *p=src;
    for(int t=0;t<608;t++){
        int g=t<384?112:96;
        const uint8_t *s=p+256*g;
        uint8_t lo=255,hi=0;
        for(int i=0;i<16*g;i++){ if(s[i]<lo) lo=s[i]; if(s[i]>hi) hi=s[i]; }
        if(lo<109||hi>124) return 0;
        if(lo<119||hi>122) bits=4;
        p+=272*g;
    }
    for(int t=0;t<608;t++){
        int g=t<384?112:96;
        memcpy(dst,src,256*g);
        const uint8_t *s=src+256*g;
        uint8_t *z=dst+256*g;
        if(bits==2) for(int j=0;j<4*g;j++,s+=4)
            z[j]=(s[0]-119)|((s[1]-119)<<2)|((s[2]-119)<<4)|((s[3]-119)<<6);
        else for(int j=0;j<8*g;j++,s+=2) z[j]=(s[0]-109)|((s[1]-109)<<4);
        dst+=K38_TILE(g,bits); src+=272*g;
    }
    return bits;
}
static void k38_restore(uint8_t *dst,const uint8_t *src,int bits){
    for(int t=0;t<608;t++){
        int g=t<384?112:96;
        memcpy(dst,src,256*g);
        const uint8_t *s=src+256*g;
        uint8_t *z=dst+256*g;
        if(bits==2) for(int j=0;j<4*g;j++) for(int k=0;k<4;k++)
            z[4*j+k]=119+((s[j]>>(2*k))&3);
        else for(int j=0;j<8*g;j++){
            z[2*j]=109+(s[j]&15); z[2*j+1]=109+(s[j]>>4);
        }
        dst+=272*g; src+=K38_TILE(g,bits);
    }
}
#if defined(_WIN64) && defined(K31_ZEN4_KERNELS)
/* Input lines are ordinal, expected tile CRC. Use exclusive creation
 * and unbuffered I/O even on a multi-terabyte conversion. */
static int k38_convert(const char *source,const char *target,int uniform4){
    const DWORD n=K38_BYTES(8);
    HANDLE in=CreateFileA(source,GENERIC_READ,FILE_SHARE_READ,NULL,OPEN_EXISTING,FILE_FLAG_NO_BUFFERING,NULL);
    if(in==INVALID_HANDLE_VALUE) return 1;
    HANDLE out=CreateFileA(target,GENERIC_WRITE,0,NULL,CREATE_NEW,FILE_FLAG_NO_BUFFERING,NULL);
    if(out==INVALID_HANDLE_VALUE) return 1;
    enum { BATCH=8 };
    uint8_t *data=VirtualAlloc(NULL,(size_t)BATCH*n*3,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
    if(!data) return 1;
    int count=0;
    for(;;){
        int w=0,bits[BATCH]={0},ordinal[BATCH];
        unsigned expected[BATCH],crc[BATCH];
        DWORD got=0;
        while(w<BATCH){
            int ok=scanf("%d %x",&ordinal[w],&expected[w]);
            if(ok==EOF) break;
            if(ok!=2||ordinal[w]<0||ordinal[w]>=K38_COUNT) return 1;
            LARGE_INTEGER off;
            off.QuadPart=(long long)ordinal[w]*n;
            if(!SetFilePointerEx(in,off,NULL,FILE_BEGIN)||
               !ReadFile(in,data+(size_t)w*n,n,&got,NULL)||got!=n) return 1;
            w++;
        }
        if(!w) break;
        #pragma omp parallel for schedule(static) num_threads(4)
        for(int i=0;i<w;i++){
            const uint8_t *src=data+(size_t)i*n;
            uint8_t *dst=data+(size_t)(BATCH+i)*n,*back=dst+BATCH*n;
            if(k34_crc(src,n)!=expected[i]) continue;
            int b=k38_encode(dst,src,uniform4);
            if(!b) continue;
            k38_restore(back,dst,b);
            if(memcmp(back,src,n)) continue;
            crc[i]=k34_crc(dst,K38_BYTES(b));
            bits[i]=b;
        }
        for(int i=0;i<w;i++){
            DWORD size=K38_BYTES(bits[i]);
            if(!bits[i]||!WriteFile(out,data+(size_t)(BATCH+i)*n,size,&got,NULL)||got!=size){
                fprintf(stderr,"K38 conversion failed at ordinal %d (Win32 %lu)\n",ordinal[i],GetLastError());
                return 1;
            }
            printf("%d %d %08x\n",ordinal[i],bits[i],crc[i]);
            count++;
        }
        if(!(count%512)) fflush(stdout);
    }
    if(!count||ferror(stdin)||fflush(stdout)||!FlushFileBuffers(out)||!CloseHandle(out)) return 1;
    CloseHandle(in);
    VirtualFree(data,0,MEM_RELEASE);
    return 0;
}
#endif
#endif
