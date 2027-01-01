// backend_cuda_k3.cu -- coli_cuda_k3.dll: Kimi K3's prompt-step routed experts on the device,
// in kimi_k3.c's CPU arithmetic to the bit (backend_cuda_k3.h says what that means).
//
// An expert's three MXFP4 matrices (gate w1, up w3: [MI][LT]; down w2: [LT][MI]; e2m1 codes two
// to a byte, one e8m0 scale a group of 32) against the step's rows quantized to int8 per group
// of 32 (mxfp4_qx). matmul_mxfp4_i8_pre computes an output as 8 lanes: lane l of a group holds
// the integer sum of the products of its elements 4l..4l+3 (the e2m1 values doubled: 0..12 and
// their negatives), times the group's scale (e8m0 times 0.5, times the row's scale, two float
// multiplies), fused into the lane's sum, group after group; the output is hsum256 of the 8
// lanes: ((v0+v4)+(v2+v6)) + ((v1+v5)+(v3+v7)). Here a lane is a thread: dp4a gives its
// integer sum, the same two multiplies and fused add follow, and three xor shuffles add the
// lanes in hsum256's pairs. SiTU, the quantization of its outputs for down (mxfp4_qx) and
// down follow in the same way, so every output is the CPU's bytes.
//
// The host drives it from one thread: k3cu_moe_begin sends the step's rows up, k3cu_moe_expert
// copies an expert's bytes into one of K3_SLOTS device slots (on the copy stream; the slot's
// last kernels done first) and queues its kernels on the slot's stream, which write the
// outputs straight into the caller's pinned buffer; k3cu_moe_poll names the experts done.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include "backend_cuda_k3.h"
#include "k3_exact.h"
#include "k3_exact_tables.h"

#define K3_TP 8       // rows a block: one an output's lane
#define K3_TO 32      // outputs a block: a group of 32, so the block quantizes what it computes
#define K3_SLOTS 8
#define K3_RCAP 1024  // rows an expert's piece (its quantized SiTU outputs' room)

static int ready, failed, dev_id = -1;
static int checked(cudaError_t e, const char *what) {
    if (e == cudaSuccess) return 1;
    fprintf(stderr, "[K3-CUDA] experts: %s: %s\n", what, cudaGetErrorString(e));
    failed = 1;
    return 0;
}

// ---- exp_f and tanhf, exact (k3_exact.h; the undecided floats in its tables) -----------------
__device__ uint32_t d_exp_in[K3X_EXP_N], d_exp_out[K3X_EXP_N], d_tanh_in[K3X_TANH_N], d_tanh_out[K3X_TANH_N];
__device__ __forceinline__ float k3d_expf_d(float x) {
    float f;
    if (k3x_expf_fast(x, &f)) return f;
    return k3x_table(d_exp_in, d_exp_out, K3X_EXP_N, x);
}
__device__ __forceinline__ float k3d_tanhf(float x) {
    float f;
    if (k3x_tanhf_fast(x, &f)) return f;
    return k3x_table(d_tanh_in, d_tanh_out, K3X_TANH_N, x);
}
// exp_f's bits at FP32's rate (the card's doubles run at 1/64 of it): e^x = 2^m 2^(j/64) e^r, k =
// 64m + j = rint(x 64/ln2), r = x - k ln2/64 as a float pair (ln2/64 = L1 + L2 + L3; k L1 and
// x - k L1 exact), |r| < 0.0055; 2^(j/64) a pair from the table (within 2^-48), e^r - 1 to r^5/120
// (r^6/720 < 2^-54); then e^x / 2^m within about 2^-46 as f + d, f a float in [0.99, 2.02] and
// |d| at most half its ulp. Where every number within 2^-42 of f + d (e^x and exp_f's own value,
// e^x within 2^-62, among them) rounds to f: f 2^m; elsewhere (2,681 of the 2.24e9 floats in
// [-87, 88]; x past it, where 2^m f leaves the normal floats; NaN) k3d_expf_d. The test runs every
// float through both.
__device__ float2 k3d_e2j[64] = {
    {0x1.000000p+0f, 0x0.0p+0f}, {0x1.02c9a4p+0f, -0x1.887fa0p-28f}, {0x1.059b0ep+0f, -0x1.9d4f52p-25f},
    {0x1.087452p+0f, -0x1.e2990ep-26f}, {0x1.0b5586p+0f, 0x1.9f3122p-25f}, {0x1.0e3ec4p+0f, -0x1.a585ccp-25f},
    {0x1.11301ep+0f, -0x1.fdb496p-25f}, {0x1.1429aap+0f, 0x1.d525bcp-25f}, {0x1.172b84p+0f, -0x1.c15742p-27f},
    {0x1.1a35bep+0f, 0x1.6df96ep-25f}, {0x1.1d4874p+0f, -0x1.d2e8cap-25f}, {0x1.2063b8p+0f, 0x1.0c519ap-25f},
    {0x1.2387a6p+0f, 0x1.ceac48p-25f}, {0x1.26b456p+0f, 0x1.789f38p-26f}, {0x1.29e9e0p+0f, -0x1.5c0424p-25f},
    {0x1.2d285ap+0f, 0x1.b900c2p-26f}, {0x1.306fe0p+0f, 0x1.4636e2p-25f}, {0x1.33c08cp+0f, -0x1.b37d20p-25f},
    {0x1.371a74p+0f, -0x1.18aac6p-25f}, {0x1.3a7db4p+0f, -0x1.634c02p-25f}, {0x1.3dea64p+0f, 0x1.824684p-25f},
    {0x1.4160a2p+0f, 0x1.f72e2ap-28f}, {0x1.44e086p+0f, 0x1.8624b4p-30f}, {0x1.486a2cp+0f, -0x1.47d866p-25f},
    {0x1.4bfdaep+0f, -0x1.593abcp-25f}, {0x1.4f9b28p+0f, -0x1.2c5a6cp-25f}, {0x1.5342b6p+0f, -0x1.2c5610p-25f},
    {0x1.56f474p+0f, -0x1.295b04p-25f}, {0x1.5ab07ep+0f, -0x1.5bd5ecp-27f}, {0x1.5e76f2p+0f, -0x1.4a5bd6p-25f},
    {0x1.6247ecp+0f, -0x1.f8b550p-25f}, {0x1.662388p+0f, 0x1.2a9112p-27f}, {0x1.6a09e6p+0f, 0x1.9fcef4p-26f},
    {0x1.6dfb24p+0f, -0x1.cd72e8p-27f}, {0x1.71f75ep+0f, 0x1.1d8beep-25f}, {0x1.75feb6p+0f, -0x1.37b306p-25f},
    {0x1.7a1148p+0f, -0x1.829fd0p-25f}, {0x1.7e2f34p+0f, -0x1.261634p-25f}, {0x1.82589ap+0f, -0x1.accc7cp-26f},
    {0x1.868d9ap+0f, -0x1.2edb44p-26f}, {0x1.8ace54p+0f, 0x1.15506ep-27f}, {0x1.8f1aeap+0f, -0x1.baa232p-26f},
    {0x1.93737cp+0f, -0x1.e64744p-25f}, {0x1.97d82ap+0f, -0x1.0d8d84p-31f}, {0x1.9c4918p+0f, 0x1.51f848p-27f},
    {0x1.a0c668p+0f, -0x1.2886a6p-26f}, {0x1.a5503cp+0f, -0x1.b83b54p-25f}, {0x1.a9e6b6p+0f, -0x1.50c048p-25f},
    {0x1.ae89fap+0f, -0x1.a94b14p-26f}, {0x1.b33a2cp+0f, -0x1.ec3a82p-26f}, {0x1.b7f770p+0f, -0x1.a09438p-25f},
    {0x1.bcc1eap+0f, -0x1.f687c6p-25f}, {0x1.c199bep+0f, -0x1.3d56b2p-27f}, {0x1.c67f12p+0f, 0x1.cafa2ap-25f},
    {0x1.cb720ep+0f, -0x1.8837ccp-27f}, {0x1.d072d4p+0f, 0x1.40f130p-25f}, {0x1.d5818ep+0f, -0x1.822dbcp-27f},
    {0x1.da9e60p+0f, 0x1.ed9942p-27f}, {0x1.dfc974p+0f, -0x1.908c94p-25f}, {0x1.e502eep+0f, 0x1.e2cffep-26f},
    {0x1.ea4afap+0f, 0x1.52486cp-27f}, {0x1.efa1bep+0f, 0x1.cc2b44p-25f}, {0x1.f50766p+0f, -0x1.246eb0p-26f},
    {0x1.fa7c18p+0f, 0x1.9e90d8p-28f}};
__device__ __forceinline__ float k3d_expf(float x) {
    if (!(x >= -87.0f && x <= 88.0f)) return k3d_expf_d(x);
    const float kf = rintf(__fmul_rn(x, 0x1.715476p+6f));
    const int k = (int)kf, j = k & 63, m = k >> 6;
    const float r1 = __fmaf_rn(-kf, 0x1.63p-7f, x);
    const float ph = __fmul_rn(kf, -0x1.bd0106p-19f), pl = __fmaf_rn(kf, -0x1.bd0106p-19f, -ph);
    const float sh = __fsub_rn(r1, ph), bb = __fsub_rn(sh, r1);
    const float er = __fadd_rn(__fsub_rn(r1, __fsub_rn(sh, bb)), __fsub_rn(-ph, bb));   // r1 - ph - sh, exactly
    const float rl = __fsub_rn(__fsub_rn(er, pl), __fmul_rn(kf, 0x1.cf79acp-46f));
    // e^r - 1 = Eh + El: r + r^2/2 (sh^2 exact, + sh rl) + r^3/6 (+ sh^2 rl / 2) + r^4/24 + r^5/120
    const float qh = __fmul_rn(sh, sh), ql = __fmaf_rn(sh, sh, -qh), hq = __fmul_rn(qh, 0.5f);
    const float tail = __fmul_rn(__fmul_rn(qh, sh), __fmaf_rn(__fmaf_rn(sh, 1.0f / 120.0f, 1.0f / 24.0f), sh, 1.0f / 6.0f));
    const float Eh = __fadd_rn(sh, hq);
    float El = __fadd_rn(__fsub_rn(hq, __fsub_rn(Eh, sh)), rl);
    El = __fadd_rn(El, __fmul_rn(ql, 0.5f));
    El = __fmaf_rn(sh, rl, El);
    El = __fmaf_rn(hq, rl, El);
    El = __fadd_rn(El, tail);
    // 2^(j/64) (1 + E) = f + d
    const float2 T = __ldg(&k3d_e2j[j]);
    const float p2 = __fmul_rn(T.x, Eh), p2l = __fmaf_rn(T.x, Eh, -p2);
    const float yh = __fadd_rn(T.x, p2);
    float yl = __fadd_rn(__fsub_rn(p2, __fsub_rn(yh, T.x)), p2l);
    yl = __fadd_rn(yl, T.y);
    yl = __fmaf_rn(T.x, El, yl);
    yl = __fmaf_rn(T.y, Eh, yl);
    const float f = __fadd_rn(yh, yl), d = __fsub_rn(yl, __fsub_rn(f, yh));
    // the midpoints to f's neighbors: half its ulp above, below half the gap (a quarter ulp at 1 and 2)
    const uint32_t fb = __float_as_uint(f);
    const float hu = __uint_as_float((fb & 0x7f800000u) - (24u << 23)), hb = fb & 0x007fffffu ? hu : __fmul_rn(hu, 0.5f);
    if (d >= 0.0f ? d < __fsub_rn(hu, 0x1p-42f) : -d < __fsub_rn(hb, 0x1p-42f))
        return __fmul_rn(f, __int_as_float((m + 127) << 23));
    return k3d_expf_d(x);
}
// situf_: b1*tanhf(g/b1)*sigmoidf_(g) * b2*tanhf(u/b2), left to right; sigmoidf_ 1/(1+exp_f(-g))
__device__ __forceinline__ float k3d_situ(float g, float u, float b1, float b2) {
    float t1 = k3d_tanhf(__fdiv_rn(g, b1));
    float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, k3d_expf(-g)));
    float t2 = k3d_tanhf(__fdiv_rn(u, b2));
    return __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(b1, t1), s), b2), t2);
}
__global__ void k3_exact_kernel(int kind, uint32_t first, uint32_t count, uint32_t *out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float x = __uint_as_float(first + i);
    out[i] = __float_as_uint(kind == 2 ? k3d_expf_d(x) : kind ? k3d_tanhf(x) : k3d_expf(x));
}

// ---- the expert kernels ------------------------------------------------------------------------
// a byte of two e2m1 codes -> the two doubled values (quant.h's lut2), low code first
__device__ __forceinline__ void k3d_lut_init(uint16_t *lut) {
    const int8_t v[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (int b = threadIdx.x; b < 256; b += blockDim.x)
        lut[b] = (uint16_t)((uint8_t)v[b & 15] | ((uint16_t)(uint8_t)v[b >> 4] << 8));
}
// hsum256's pairs over the 8 lanes of an output (threads 8k .. 8k+7); every lane gets the total
__device__ __forceinline__ float k3d_hsum8(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}
// K3_TP rows of x (int8, n bytes each) and their scales (ng each) into shared memory: row p is
// src row idx(p0 + p), the last of the r rows standing in past r
__device__ __forceinline__ void k3d_load_rows(int8_t *sx, float *sxs, const int8_t *x, const float *xs,
                                              const int *rows, int p0, int r, int n, int ng) {
    const int w = n >> 2;
    for (int i = threadIdx.x; i < K3_TP * w; i += blockDim.x) {
        int p = i / w, c = i - p * w, pr = p0 + p < r ? p0 + p : r - 1;
        size_t src = rows ? (size_t)rows[pr] : (size_t)pr;
        ((int *)sx)[i] = ((const int *)(x + src * n))[c];
    }
    for (int i = threadIdx.x; i < K3_TP * ng; i += blockDim.x) {
        int p = i / ng, g = i - p * ng, pr = p0 + p < r ? p0 + p : r - 1;
        size_t src = rows ? (size_t)rows[pr] : (size_t)pr;
        sxs[i] = xs[src * ng + g];
    }
}
// Compact tile16 holds four words per group per output. Low and high
// nibbles give dot4 lanes k and k+4. Read the packed offsets in place.
template<int Bits>
__device__ __forceinline__ uint8_t k40_exp(const uint8_t *tile,int ng,int g,int j){
    constexpr int per=8/Bits;
    const unsigned e=tile[256*ng+(16*g+j)/per];
    return (Bits==2?119:109)+((e>>((j%per)*Bits))&((1u<<Bits)-1));
}
__device__ __forceinline__ unsigned k40_codes(unsigned x){
    x&=0x0f0f0f0fu;
    x=(x|(x>>4))&0x00ff00ffu;
    return (x|(x>>8))&65535u;
}
template<int Bits>
__device__ __forceinline__ void k40_load(const uint8_t *p,int ng,int g,int j,int l,
                                         const uint16_t *lut,int &word,float &h){
    unsigned x=((const unsigned*)p)[(g*4+(l&3))*16+j];
    unsigned c=k40_codes(x>>(l>=4?4:0));
    word=(int)((unsigned)lut[c&255]|((unsigned)lut[c>>8]<<16));
    h=__fmul_rn(__uint_as_float((unsigned)k40_exp<Bits>(p,ng,g,j)<<23),0.5f);
}
// gate and up of rows p0.. (blockIdx.y) for outputs o0 .. o0+31 (blockIdx.x), SiTU, then the 32
// SiTU outputs of each row quantized as mxfp4_qx does into gq [r][MI], gs [r][MI/32]
template<int Bits>
__global__ void __launch_bounds__(256) k3_gate_up(const uint8_t *__restrict__ w1p, const uint8_t *__restrict__ w1s,
                                                  const uint8_t *__restrict__ w3p, const uint8_t *__restrict__ w3s,
                                                  const int8_t *__restrict__ zq, const float *__restrict__ zs,
                                                  const int *__restrict__ rows, int r, int LT, int MI, float b1, float b2,
                                                  int8_t *__restrict__ gq, float *__restrict__ gs) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int ng = LT >> 5;
    uint16_t *lut = (uint16_t *)smem;
    float *sg = (float *)(smem + 512);                            // [K3_TP][K3_TO]
    float *sxs = sg + K3_TP * K3_TO;                              // [K3_TP][ng]
    int8_t *sx = (int8_t *)(sxs + K3_TP * ng);                    // [K3_TP][LT]
    const int l = threadIdx.x & 7, q = threadIdx.x >> 3;
    const int o = blockIdx.x * K3_TO + q, p0 = blockIdx.y * K3_TP;
    k3d_lut_init(lut);
    k3d_load_rows(sx, sxs, zq, zs, rows, p0, r, LT, ng);
    __syncthreads();
    float a1[K3_TP], a3[K3_TP];
#pragma unroll
    for (int p = 0; p < K3_TP; p++) { a1[p] = 0.0f; a3[p] = 0.0f; }
    for (int g = 0; g < ng; g++) {
        int w1,w3; float h1,h3;
        if constexpr(Bits){
            const int tile=ng*(256+Bits*2);
            const uint8_t *t=w1p+(o/16)*2*tile;
            k40_load<Bits>(t,ng,g,o&15,l,lut,w1,h1);
            k40_load<Bits>(t+tile,ng,g,o&15,l,lut,w3,h3);
        }else{
            const size_t at=(size_t)o*ng+g;
            const unsigned c1=((const uint16_t*)w1p)[at*8+l], c3=((const uint16_t*)w3p)[at*8+l];
            w1=(int)((unsigned)lut[c1&255]|(unsigned)lut[c1>>8]<<16);
            w3=(int)((unsigned)lut[c3&255]|(unsigned)lut[c3>>8]<<16);
            h1=__fmul_rn(__uint_as_float((unsigned)w1s[at]<<23),0.5f);
            h3=__fmul_rn(__uint_as_float((unsigned)w3s[at]<<23),0.5f);
        }
#pragma unroll
        for (int p = 0; p < K3_TP; p++) {
            const int x4 = *(const int *)(sx + p * LT + g * 32 + 4 * l);
            const float xs = sxs[p * ng + g];
            a1[p] = __fmaf_rn(__int2float_rn(__dp4a(w1, x4, 0)), __fmul_rn(h1, xs), a1[p]);
            a3[p] = __fmaf_rn(__int2float_rn(__dp4a(w3, x4, 0)), __fmul_rn(h3, xs), a3[p]);
        }
    }
    float gv = 0.0f, uv = 0.0f;
#pragma unroll
    for (int p = 0; p < K3_TP; p++) {
        const float s1 = k3d_hsum8(a1[p]), s3 = k3d_hsum8(a3[p]);
        if (l == p) { gv = s1; uv = s3; }
    }
    sg[l * K3_TO + q] = k3d_situ(gv, uv, b1, b2);   // lane l: row p0 + l
    __syncthreads();
    // warp w quantizes row p0 + w: lane j its output o0 + j (mxfp4_qx's group)
    const int w = threadIdx.x >> 5, j = threadIdx.x & 31;
    if (p0 + w < r) {
        const float x = sg[w * K3_TO + j];
        float am = fabsf(x);
        am = am > 0.0f ? am : 0.0f;                  // a NaN counts as 0, as `if(a>am)am=a` skips it
#pragma unroll
        for (int s = 16; s; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
        float sc = __fdiv_rn(am, 127.0f);
        if (sc < 1e-20f) sc = 1e-20f;
        const float inv = __fdiv_rn(1.0f, sc), pr = __fmul_rn(x, inv);
        int v = pr != pr ? -127 : __float2int_rn(pr);   // lrintf's NaN: INT_MIN, clamped
        v = v > 127 ? 127 : v < -127 ? -127 : v;
        gq[(size_t)(p0 + w) * MI + blockIdx.x * K3_TO + j] = (int8_t)v;
        if (j == 0) gs[(size_t)(p0 + w) * (MI >> 5) + blockIdx.x] = sc;
    }
}
// down of rows p0.. for outputs o0 .. o0+31: gq/gs [r][MI] -> y rows [r][LT]
template<int Bits>
__global__ void __launch_bounds__(256) k3_down(const uint8_t *__restrict__ w2p, const uint8_t *__restrict__ w2s,
                                               const int8_t *__restrict__ gq, const float *__restrict__ gs,
                                               int r, int MI, int LT, float *__restrict__ y) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int ng = MI >> 5;
    uint16_t *lut = (uint16_t *)smem;
    float *sxs = (float *)(smem + 512);                           // [K3_TP][ng]
    int8_t *sx = (int8_t *)(sxs + K3_TP * ng);                    // [K3_TP][MI]
    const int l = threadIdx.x & 7, q = threadIdx.x >> 3;
    const int o = blockIdx.x * K3_TO + q, p0 = blockIdx.y * K3_TP;
    k3d_lut_init(lut);
    k3d_load_rows(sx, sxs, gq, gs, nullptr, p0, r, MI, ng);
    __syncthreads();
    float a[K3_TP];
#pragma unroll
    for (int p = 0; p < K3_TP; p++) a[p] = 0.0f;
    for (int g = 0; g < ng; g++) {
        int w; float h;
        if constexpr(Bits){
            k40_load<Bits>(w2p+(o/16)*ng*(256+Bits*2),ng,g,o&15,l,lut,w,h);
        }else{
            const size_t at=(size_t)o*ng+g;
            const unsigned c=((const uint16_t*)w2p)[at*8+l];
            w=(int)((unsigned)lut[c&255]|(unsigned)lut[c>>8]<<16);
            h=__fmul_rn(__uint_as_float((unsigned)w2s[at]<<23),0.5f);
        }
#pragma unroll
        for (int p = 0; p < K3_TP; p++) {
            const int x4 = *(const int *)(sx + p * MI + g * 32 + 4 * l);
            a[p] = __fmaf_rn(__int2float_rn(__dp4a(w, x4, 0)), __fmul_rn(h, sxs[p * ng + g]), a[p]);
        }
    }
    float v = 0.0f;
#pragma unroll
    for (int p = 0; p < K3_TP; p++) {
        const float s = k3d_hsum8(a[p]);
        if (l == p) v = s;
    }
    // y is the caller's pinned memory, written over PCIe: a warp writes one row's 32 outputs, 128
    // bytes (8 rows of 4 floats a warp, 16-byte pieces, slowed the expert copies the other way
    // from 26 to 20 GB/s)
    __shared__ float sy[K3_TP][K3_TO];
    sy[l][q] = v;
    __syncthreads();
    const int wr = threadIdx.x >> 5, j = threadIdx.x & 31;
    if (p0 + wr < r) y[(size_t)(p0 + wr) * LT + blockIdx.x * K3_TO + j] = sy[wr][j];
}

// ---- the routed experts in tiles: k3_gate_up's and k3_down's arithmetic, more of it a load -----------------
// k3_gate_up and k3_down give a thread one lane of one output over 8 rows: each dp4a (4 products) costs two
// shared-memory loads (the rows' 4 bytes and their scale) and an int-to-float conversion (16 a clock an SM),
// and the weights are read again for every 8 rows. Here a block takes 32 rows and 64 outputs of gate and up
// (128 of down), its weights decoded once into shared memory a stage of 4 groups (128 columns) at a time, the
// next stage loaded while this one computes; a thread holds all 8 lanes of 4 rows x 2 outputs of both matrices
// (4 x 4 of down), so one 16-byte load of a row's or an output's bytes serves 8 or 16 dp4a. A dp4a's sum
// becomes a float by adding it to 1.5 * 2^23's bits and taking 1.5 * 2^23 off (exact below 2^22; a sum is at
// most 4 * 127 * 12). Every lane's fused adds over the groups are k3_gate_up's, in the same order, and its tree
// is k3d_hsum8's: the same bytes.
#define KE_BR 32                 // rows a block
#define KE_S 4                   // groups of 32 columns a stage
#define KE_LD 144                // a staged row's bytes: KE_S * 32 and 16 of padding (no bank conflicts)
#define KE_XB (KE_BR * KE_LD)
#define KE_WB (128 * KE_LD)
#define KE_SB (KE_S * KE_BR * 4)
#define KE_HB (KE_S * 256 * 4)
#define KE_BUF (KE_XB + KE_WB + KE_SB + KE_HB)
#define KE_SMEM (2 * KE_BUF)
#define KE_MAGIC 0x4B400000      // 1.5 * 2^23

__device__ __forceinline__ float ke_f(int d) { return __fsub_rn(__int_as_float(d), 12582912.0f); }
// 4 e2m1 nibbles (the low 16 bits, the first column lowest) as k3d_lut_init's 4 int8 values
__device__ __forceinline__ uint32_t ke_dec4(uint32_t sel) {
    const uint32_t s = sel & 0x7777u;
    const uint32_t p = __byte_perm(0x03020100u, 0x0C080604u, s), n = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, s);
    const uint32_t m = __byte_perm(0u, 0xFFFFFFFFu, (sel >> 1) & 0x4444u);
    return (p & ~m) | (n & m);
}
// a group's 16 packed bytes as 32 int8 into d (32 bytes, 16-byte aligned)
__device__ __forceinline__ void ke_dec_group(uint4 v, uint8_t *d) {
    uint4 a, b;
    a.x = ke_dec4(v.x); a.y = ke_dec4(v.x >> 16); a.z = ke_dec4(v.y); a.w = ke_dec4(v.y >> 16);
    b.x = ke_dec4(v.z); b.y = ke_dec4(v.z >> 16); b.z = ke_dec4(v.w); b.w = ke_dec4(v.w >> 16);
    *(uint4 *)d = a; *(uint4 *)(d + 16) = b;
}
__device__ __forceinline__ float ke_tree(const float *a) {   // k3d_hsum8's pairs
    return __fadd_rn(__fadd_rn(__fadd_rn(a[0], a[4]), __fadd_rn(a[2], a[6])), __fadd_rn(__fadd_rn(a[1], a[5]), __fadd_rn(a[3], a[7])));
}
__device__ __forceinline__ int ke_w(const int4 &v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }

// The staging a stage: the x rows (32 x 128 bytes, a thread 16), their scales (threads 0..127), the weights
// (128 outputs' rows -- gate's 64 then up's, or down's 128 -- of 4 groups: a thread 32 packed bytes, two groups)
// and their scales as floats (k3_gate_up's h). hidx(o, g): where output o's h goes in the stage's h.
struct KeStage {
    int4 rx; uint4 rw0, rw1; uint8_t e0, e1; float rs;
};
template<int Bits>
__device__ __forceinline__ void k40_stage(KeStage &st,const uint8_t *t,int ng,int group,int j){
    const uint32_t *p=(const uint32_t *)t+64*group+j;
    st.rw0=make_uint4(p[0],p[16],p[32],p[48]);
    st.rw1=make_uint4(p[64],p[80],p[96],p[112]);
    st.e0=k40_exp<Bits>(t,ng,group,j);
    st.e1=k40_exp<Bits>(t,ng,group+1,j);
}
template<int Bits>
__device__ __forceinline__ void k40_decode(uint4 v,uint8_t *d){
    if constexpr(!Bits) ke_dec_group(v,d);
    else {
        uint32_t a[4]={v.x,v.y,v.z,v.w};
        #pragma unroll
        for(int i=0;i<4;i++){
            ((uint32_t*)d)[i]=ke_dec4(k40_codes(a[i]));
            ((uint32_t*)d)[i+4]=ke_dec4(k40_codes(a[i]>>4));
        }
    }
}
// gate and up of rows p0.. (blockIdx.y * 32) for outputs o0 .. o0 + 63 (blockIdx.x), SiTU, mxfp4_qx's
// quantization: k3_gate_up's bytes. LT % 128 == 0, MI % 64 == 0.
template<int Bits>
__global__ void __launch_bounds__(256, 1) k3_gu_t(const uint8_t *__restrict__ w1p, const uint8_t *__restrict__ w1s,
                                                  const uint8_t *__restrict__ w3p, const uint8_t *__restrict__ w3s,
                                                  const int8_t *__restrict__ zq, const float *__restrict__ zs,
                                                  const int *__restrict__ rows, int r, int LT, int MI, float b1, float b2,
                                                  int8_t *__restrict__ gq, float *__restrict__ gs) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x, wp = tid >> 5, ln = tid & 31, rq = ln & 7, opl = ln >> 3;
    const int ng = LT >> 5, ns = ng / KE_S;
    const int o0 = blockIdx.x * 64, p0 = blockIdx.y * KE_BR;
    // staging threads
    const int sxr = tid >> 3, sxc = tid & 7;
    const int sxp = p0 + sxr < r ? p0 + sxr : r - 1;
    const int8_t *xsrc = zq + (size_t)(rows ? rows[sxp] : sxp) * LT + sxc * 16;
    const int ssr = tid & 31, ssg = (tid >> 5) & 3;
    const int ssp = p0 + ssr < r ? p0 + ssr : r - 1;
    const float *ssrc = zs + (size_t)(rows ? rows[ssp] : ssp) * ng + ssg;
    const int sidx = ssg * KE_BR + (ssr & 7) * 4 + (ssr >> 3);   // rows rq + 8 i at rq * 4 + i
    const int wm=tid>>7, wo=Bits?(tid&63):((tid>>1)&63), wh=Bits?((tid>>6)&1):(tid&1);
    // output wo = 8 ow + ol + 4 j: its h at (ow * 4 + ol) * 4 + m * 2 + j of a group's 256
    const int hidx = (((wo >> 3) * 4 + (wo & 3)) * 4) + wm * 2 + ((wo >> 2) & 1);
    KeStage st;
    auto ldg = [&](int s) {
        st.rx = *(const int4 *)(xsrc + s * 128);
        if constexpr(Bits){
            const uint8_t *tile=w1p+((o0+wo)/16*2+wm)*ng*(256+Bits*2);
            k40_stage<Bits>(st,tile,ng,s*KE_S+wh*2,wo&15);
        }else{
            const size_t at=(size_t)(o0+wo)*ng+wh*2+s*KE_S;
            const uint4 *p=(const uint4 *)(wm?w3p:w1p)+at;
            st.rw0=p[0]; st.rw1=p[1];
            st.e0=(wm?w3s:w1s)[at]; st.e1=(wm?w3s:w1s)[at+1];
        }
        if (tid < 128) st.rs = ssrc[s * KE_S];
    };
    auto sts = [&](int b) {
        uint8_t *B = smem + b * KE_BUF;
        *(int4 *)(B + sxr * KE_LD + sxc * 16) = st.rx;
        uint8_t *W = B + KE_XB + (wm * 64 + wo) * KE_LD + wh * 64;
        k40_decode<Bits>(st.rw0,W); k40_decode<Bits>(st.rw1,W+32);
        float *H = (float *)(B + KE_XB + KE_WB + KE_SB);
        H[(2 * wh) * 256 + hidx] = __fmul_rn(__uint_as_float((uint32_t)st.e0 << 23), 0.5f);
        H[(2 * wh + 1) * 256 + hidx] = __fmul_rn(__uint_as_float((uint32_t)st.e1 << 23), 0.5f);
        if (tid < 128) ((float *)(B + KE_XB + KE_WB))[sidx] = st.rs;
    };
    float acc[2][2][4][8];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int l = 0; l < 8; l++) acc[m][j][i][l] = 0.0f;
    ldg(0); sts(0);
    __syncthreads();
    for (int s = 0; s < ns; s++) {
        const int b = s & 1;
        if (s + 1 < ns) ldg(s + 1);
        const uint8_t *X = smem + b * KE_BUF, *W = X + KE_XB;
        const float *S = (const float *)(W + KE_WB), *H = S + KE_S * KE_BR;
#pragma unroll
        for (int g = 0; g < KE_S; g++) {
            const float4 xs4 = *(const float4 *)(S + g * KE_BR + rq * 4);
            const float4 h4 = *(const float4 *)(H + g * 256 + (wp * 4 + opl) * 4);
            const float xs[4] = {xs4.x, xs4.y, xs4.z, xs4.w}, hh[2][2] = {{h4.x, h4.y}, {h4.z, h4.w}};
            float hx[2][2][4];
#pragma unroll
            for (int m = 0; m < 2; m++)
#pragma unroll
                for (int j = 0; j < 2; j++)
#pragma unroll
                    for (int i = 0; i < 4; i++) hx[m][j][i] = __fmul_rn(hh[m][j], xs[i]);
#pragma unroll
            for (int half = 0; half < 2; half++) {
                int4 xv[4], wv[2][2];
#pragma unroll
                for (int i = 0; i < 4; i++) xv[i] = *(const int4 *)(X + (rq + 8 * i) * KE_LD + g * 32 + half * 16);
#pragma unroll
                for (int m = 0; m < 2; m++)
#pragma unroll
                    for (int j = 0; j < 2; j++)
                        wv[m][j] = *(const int4 *)(W + (m * 64 + wp * 8 + opl + 4 * j) * KE_LD + g * 32 + half * 16);
#pragma unroll
                for (int k = 0; k < 4; k++)
#pragma unroll
                    for (int m = 0; m < 2; m++)
#pragma unroll
                        for (int j = 0; j < 2; j++)
#pragma unroll
                            for (int i = 0; i < 4; i++)
                                acc[m][j][i][half * 4 + k] = __fmaf_rn(ke_f(__dp4a(ke_w(wv[m][j], k), ke_w(xv[i], k), KE_MAGIC)),
                                                                       hx[m][j][i], acc[m][j][i][half * 4 + k]);
            }
        }
        if (s + 1 < ns) sts(b ^ 1);
        __syncthreads();
    }
    // SiTU into [32 rows][65], then a warp quantizes 8 (row, group of 32 outputs)
    float *E = (float *)smem;
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int i = 0; i < 4; i++)
            E[(rq + 8 * i) * 65 + wp * 8 + opl + 4 * j] = k3d_situ(ke_tree(acc[0][j][i]), ke_tree(acc[1][j][i]), b1, b2);
    __syncthreads();
    for (int u = 0; u < 8; u++) {
        const int row = wp * 4 + (u >> 1), grp = u & 1;
        if (p0 + row >= r) continue;   // the same for the whole warp
        const float x = E[row * 65 + grp * 32 + ln];
        float am = fabsf(x);
        am = am > 0.0f ? am : 0.0f;
#pragma unroll
        for (int sh = 16; sh; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
        float sc = __fdiv_rn(am, 127.0f);
        if (sc < 1e-20f) sc = 1e-20f;
        const float inv = __fdiv_rn(1.0f, sc), pr = __fmul_rn(x, inv);
        int v = pr != pr ? -127 : __float2int_rn(pr);
        v = v > 127 ? 127 : v < -127 ? -127 : v;
        gq[(size_t)(p0 + row) * MI + o0 + grp * 32 + ln] = (int8_t)v;
        if (ln == 0) gs[(size_t)(p0 + row) * (MI >> 5) + (o0 >> 5) + grp] = sc;
    }
}
// down of rows p0.. for outputs o0 .. o0 + 127: gq/gs [r][MI] -> y [r][LT], k3_down's bytes. MI % 128 == 0,
// LT % 128 == 0. y is the caller's pinned memory: a warp writes whole 128-byte pieces of a row.
template<int Bits>
__global__ void __launch_bounds__(256, 1) k3_dn_t(const uint8_t *__restrict__ w2p, const uint8_t *__restrict__ w2s,
                                                  const int8_t *__restrict__ gq, const float *__restrict__ gs,
                                                  int r, int MI, int LT, float *__restrict__ y) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x, wp = tid >> 5, ln = tid & 31, rq = ln & 7, opl = ln >> 3;
    const int ng = MI >> 5, ns = ng / KE_S;
    const int o0 = blockIdx.x * 128, p0 = blockIdx.y * KE_BR;
    const int sxr = tid >> 3, sxc = tid & 7;
    const int sxp = p0 + sxr < r ? p0 + sxr : r - 1;
    const int8_t *xsrc = gq + (size_t)sxp * MI + sxc * 16;
    const int ssr = tid & 31, ssg = (tid >> 5) & 3;
    const int ssp = p0 + ssr < r ? p0 + ssr : r - 1;
    const float *ssrc = gs + (size_t)ssp * ng + ssg;
    const int sidx = ssg * KE_BR + (ssr & 7) * 4 + (ssr >> 3);
    const int wo=Bits?(tid&127):(tid>>1), wh=Bits?(tid>>7):(tid&1);
    // output wo = 16 ow + ol + 4 j: its h at (ow * 4 + ol) * 4 + j of a group's 128
    const int hidx = ((wo >> 4) * 4 + (wo & 3)) * 4 + ((wo >> 2) & 3);
    KeStage st;
    auto ldg = [&](int s) {
        st.rx = *(const int4 *)(xsrc + s * 128);
        if constexpr(Bits){
            const uint8_t *tile=w2p+(o0+wo)/16*ng*(256+Bits*2);
            k40_stage<Bits>(st,tile,ng,s*KE_S+wh*2,wo&15);
        }else{
            const size_t at=(size_t)(o0+wo)*ng+wh*2+s*KE_S;
            st.rw0=((const uint4*)w2p)[at]; st.rw1=((const uint4*)w2p)[at+1];
            st.e0=w2s[at]; st.e1=w2s[at+1];
        }
        if (tid < 128) st.rs = ssrc[s * KE_S];
    };
    auto sts = [&](int b) {
        uint8_t *B = smem + b * KE_BUF;
        *(int4 *)(B + sxr * KE_LD + sxc * 16) = st.rx;
        uint8_t *W = B + KE_XB + wo * KE_LD + wh * 64;
        k40_decode<Bits>(st.rw0,W); k40_decode<Bits>(st.rw1,W+32);
        float *H = (float *)(B + KE_XB + KE_WB + KE_SB);
        H[(2 * wh) * 128 + hidx] = __fmul_rn(__uint_as_float((uint32_t)st.e0 << 23), 0.5f);
        H[(2 * wh + 1) * 128 + hidx] = __fmul_rn(__uint_as_float((uint32_t)st.e1 << 23), 0.5f);
        if (tid < 128) ((float *)(B + KE_XB + KE_WB))[sidx] = st.rs;
    };
    float acc[4][4][8];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int l = 0; l < 8; l++) acc[j][i][l] = 0.0f;
    ldg(0); sts(0);
    __syncthreads();
    for (int s = 0; s < ns; s++) {
        const int b = s & 1;
        if (s + 1 < ns) ldg(s + 1);
        const uint8_t *X = smem + b * KE_BUF, *W = X + KE_XB;
        const float *S = (const float *)(W + KE_WB), *H = S + KE_S * KE_BR;
#pragma unroll
        for (int g = 0; g < KE_S; g++) {
            const float4 xs4 = *(const float4 *)(S + g * KE_BR + rq * 4);
            const float4 h4 = *(const float4 *)(H + g * 128 + (wp * 4 + opl) * 4);
            const float xs[4] = {xs4.x, xs4.y, xs4.z, xs4.w}, hh[4] = {h4.x, h4.y, h4.z, h4.w};
            float hx[4][4];
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int i = 0; i < 4; i++) hx[j][i] = __fmul_rn(hh[j], xs[i]);
#pragma unroll
            for (int half = 0; half < 2; half++) {
                int4 xv[4], wv[4];
#pragma unroll
                for (int i = 0; i < 4; i++) xv[i] = *(const int4 *)(X + (rq + 8 * i) * KE_LD + g * 32 + half * 16);
#pragma unroll
                for (int j = 0; j < 4; j++) wv[j] = *(const int4 *)(W + (wp * 16 + opl + 4 * j) * KE_LD + g * 32 + half * 16);
#pragma unroll
                for (int k = 0; k < 4; k++)
#pragma unroll
                    for (int j = 0; j < 4; j++)
#pragma unroll
                        for (int i = 0; i < 4; i++)
                            acc[j][i][half * 4 + k] = __fmaf_rn(ke_f(__dp4a(ke_w(wv[j], k), ke_w(xv[i], k), KE_MAGIC)),
                                                                hx[j][i], acc[j][i][half * 4 + k]);
            }
        }
        if (s + 1 < ns) sts(b ^ 1);
        __syncthreads();
    }
    float *E = (float *)smem;   // [32 rows][129]
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) E[(rq + 8 * i) * 129 + wp * 16 + opl + 4 * j] = ke_tree(acc[j][i]);
    __syncthreads();
    for (int u = 0; u < 4; u++) {
        const int row = wp * 4 + u;
        if (p0 + row >= r) break;
#pragma unroll
        for (int k = 0; k < 4; k++) y[(size_t)(p0 + row) * LT + o0 + k * 32 + ln] = E[row * 129 + k * 32 + ln];
    }
}
// K3_GPU_EXPERT_TILES (default 1): an expert's piece of KE_MINROWS rows or more in the tiles (bench_ke.cu at
// K3.1's widths, the old kernels / the tiles: 64 rows 0.25 / 0.15 ms, 300 rows 1.09 / 0.55, 1,000 rows 3.18 /
// 1.58; at 32 rows the same, at 8 the old ones 3x faster); 0: k3_gate_up and k3_down for every piece
#define KE_MINROWS 32
template<int Bits> static int ke_on(int LT, int MI) {
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("K3_GPU_EXPERT_TILES");
        m = (!e || !*e || atoi(e) != 0) &&
            cudaFuncSetAttribute(k3_gu_t<Bits>, cudaFuncAttributeMaxDynamicSharedMemorySize, KE_SMEM) == cudaSuccess &&
            cudaFuncSetAttribute(k3_dn_t<Bits>, cudaFuncAttributeMaxDynamicSharedMemorySize, KE_SMEM) == cudaSuccess;
        cudaGetLastError();
    }
    return m && LT % 128 == 0 && MI % 128 == 0;
}
static unsigned long long n_ke;   // pieces the tiles took

// ---- the dense matrices the device does not hold, in the CPU's arithmetic ------------------------
// matmul_i4_grouped (fmt 4): a row's output is, group by group, 8 lanes summing x[i+l] times the
// weight (its nibble less 8) and then x[i+8+l] times its weight, for each 16 columns, fused; the
// group's hsum256 times its scale fused into the total (fmaf). matmul_q (fmt 1): 8 lanes summing
// x[i+l] times the int8 weight, fused, over the whole row; hsum256 times the row's scale. Lane l
// is thread l of the output's 8, as for the experts; x comes in chunks of K3_KC columns. fl 0x88:
// int4 bytes as coli_cuda.dll's upload leaves them (each nibble's top bit flipped, two's complement).
#define K3_KC 512
__global__ void __launch_bounds__(256) k3_dense(int fmt, const uint8_t *__restrict__ w, const float *__restrict__ scale,
                                                const float *__restrict__ x, int S, int I, int O, int gs,
                                                float *__restrict__ y, int fl) {
    __shared__ float sx[K3_TP * K3_KC];
    const int l = threadIdx.x & 7, q = threadIdx.x >> 3;
    const int o = blockIdx.x * K3_TO + q, p0 = blockIdx.y * K3_TP, oc = o < O ? o : O - 1;
    float tot[K3_TP], acc[K3_TP];
#pragma unroll
    for (int p = 0; p < K3_TP; p++) { tot[p] = 0.0f; acc[p] = 0.0f; }
    const uint8_t *w4 = w + (size_t)oc * (I >> 1);
    const int8_t *w8 = (const int8_t *)w + (size_t)oc * I;
    const float *sc = scale + (size_t)oc * (fmt == 4 ? I / gs : 1);
    for (int k0 = 0; k0 < I; k0 += K3_KC) {
        const int kn = I - k0 < K3_KC ? I - k0 : K3_KC;
        __syncthreads();
        for (int t = threadIdx.x; t < K3_TP * kn; t += blockDim.x) {
            const int p = t / kn, c = t - p * kn, pr = p0 + p < S ? p0 + p : S - 1;
            sx[p * K3_KC + c] = x[(size_t)pr * I + k0 + c];
        }
        __syncthreads();
        if (fmt == 4) {
            for (int base = 0; base < kn; base += gs) {
#pragma unroll
                for (int p = 0; p < K3_TP; p++) acc[p] = 0.0f;
                for (int i = base; i < base + gs; i += 16) {
                    const int e0 = k0 + i + l, e1 = e0 + 8;
                    const uint8_t b0 = w4[e0 >> 1] ^ fl, b1 = w4[e1 >> 1] ^ fl;
                    const float v0 = (float)((int)((e0 & 1) ? b0 >> 4 : b0 & 15) - 8);
                    const float v1 = (float)((int)((e1 & 1) ? b1 >> 4 : b1 & 15) - 8);
#pragma unroll
                    for (int p = 0; p < K3_TP; p++) {
                        acc[p] = __fmaf_rn(sx[p * K3_KC + i + l], v0, acc[p]);
                        acc[p] = __fmaf_rn(sx[p * K3_KC + i + 8 + l], v1, acc[p]);
                    }
                }
                const float g = sc[(k0 + base) / gs];
#pragma unroll
                for (int p = 0; p < K3_TP; p++) tot[p] = __fmaf_rn(k3d_hsum8(acc[p]), g, tot[p]);
            }
        } else {
            for (int i = 0; i < kn; i += 8) {
                const float v = (float)w8[k0 + i + l];
#pragma unroll
                for (int p = 0; p < K3_TP; p++) acc[p] = __fmaf_rn(sx[p * K3_KC + i + l], v, acc[p]);
            }
        }
    }
    float v = 0.0f;
#pragma unroll
    for (int p = 0; p < K3_TP; p++) {
        const float t = fmt == 4 ? tot[p] : __fmul_rn(k3d_hsum8(acc[p]), sc[0]);
        if (l == p) v = t;
    }
    if (o < O && p0 + l < S) y[(size_t)(p0 + l) * O + o] = v;
}

// The weights as floats, exactly. matmul_i4_grouped's lane l of a group's word m is nibble l of the
// word: (w & 15 << 4p) | 2^23 read as a float, one fused add takes the place p and the 8 out.
// matmul_q's byte b: (b ^ 0x80) under 2^23's exponent, less 2^23 + 128.
template <int P>
__device__ __forceinline__ float kb_nib(uint32_t w) {   // the offset nibble at place P (0..4) of w, less 8
    const float mul = P == 0 ? 1.0f : P == 1 ? 0.0625f : P == 2 ? 0.00390625f : P == 3 ? 0.000244140625f : 1.52587890625e-05f;
    const float add = P == 0 ? -8388616.0f : P == 1 ? -524296.0f : P == 2 ? -32776.0f : P == 3 ? -2056.0f : -136.0f;
    return __fmaf_rn(__uint_as_float((w & (15u << (4 * P))) | 0x4B000000u), mul, add);
}
template <int L>
__device__ __forceinline__ float kb_lane_w(uint32_t w) {   // lane L's nibble of a word
    if constexpr (L <= 4) return kb_nib<L>(w);
    else return kb_nib<L - 3>(w >> 12);
}
__device__ __forceinline__ float kb_lane_v(uint32_t w, int l) {   // nibble l of w less 8 (l known once unrolled)
    switch (l) {
    case 0: return kb_lane_w<0>(w);
    case 1: return kb_lane_w<1>(w);
    case 2: return kb_lane_w<2>(w);
    case 3: return kb_lane_w<3>(w);
    case 4: return kb_lane_w<4>(w);
    case 5: return kb_lane_w<5>(w);
    case 6: return kb_lane_w<6>(w);
    default: return kb_lane_w<7>(w);
    }
}
__device__ __forceinline__ float k8_val(uint32_t w, int b) {   // byte b of w (^ 0x80 already) as the int8 it was
    return __fadd_rn(__uint_as_float(__byte_perm(w, 0x4B000000u, 0x7440u | (unsigned)b)), -8388736.0f);
}

// The tile kernels, from KT_MINROWS rows. A block decodes a stage's 64 columns of weights once into shared
// memory as floats, and brings its rows of x there by column; the next stage's go up while this one's
// products run (two buffers, a barrier a stage). The card's shared-memory pipe takes a load of any width
// in 2 of its cycles (one of 512 distinct bytes in 4), so a thread's tile is as large as its registers
// allow and its operands are 16-byte loads that 4 or 8 threads share. Row quad q of column c sits at
// q ^ (c & 7), and k3_dense_o8's output quad f at f ^ (c & 7): a step's loads and a staging store's
// spread over the banks. Their predecessors k3_dense_b and k3_dense_b8 decoded each thread's own weights
// from global memory (two instructions a weight for 4 rows): 13-15 and 11-14 T multiply-adds a second
// against 16-21 and 17-23 at Kimi K3's shapes on an RTX 4090 from 256 rows (bench_tiles.cu), the same bytes.
#define KT_SC 64                    // columns a stage (int4: a group)
#define KT_MINROWS 64               // fewer rows: k3_dense (too few blocks)
// matmul_i4_grouped's arithmetic for groups of 64 (k3_dense_s4): thread (rg, og) takes rows 4 rg .. +3 of
// the block's 64 by outputs 8 og .. +7 of its 128, all 8 lanes of each in its own registers. In a group
// lane l's chain is columns l, l+8, .., l+56, fused in that order from +0; the lanes go 0, 4, 2, 6, 1, 5,
// 3, 7, so each finished one joins hsum256's tree at once, ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7)), three
// partial sums kept; then the group's fmaf into the total. A lane's step: one load of x (4 rows), two of
// weights (8 outputs), 32 fused adds. F: coli_cuda.dll's copy (its nibbles flipped back as they come in).
#define K4_BR 64                    // rows a block
#define K4_BO 128                   // outputs a block
#define K4_SMEM ((2 * KT_SC * K4_BR + 2 * KT_SC * K4_BO + 2 * K4_BO) * 4)
template <int L>
__device__ __forceinline__ void k4_lane(const float *bx, const float *bw, int rg, int og, float (&a)[4][8]) {
    const float *xp = bx + L * K4_BR + 4 * (rg ^ L), *wp = bw + L * K4_BO + 8 * og;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) a[i][j] = 0.0f;
#pragma unroll
    for (int m = 0; m < 8; m++) {   // column 8m + L
        const float4 xv = *reinterpret_cast<const float4 *>(xp + m * 8 * K4_BR);
        const float4 w0 = *reinterpret_cast<const float4 *>(wp + m * 8 * K4_BO);
        const float4 w1 = *reinterpret_cast<const float4 *>(wp + m * 8 * K4_BO + 4);
        const float xr[4] = {xv.x, xv.y, xv.z, xv.w}, wr[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 8; j++) a[i][j] = __fmaf_rn(xr[i], wr[j], a[i][j]);
    }
}
template <int F>
__global__ void __launch_bounds__(256, 1) k3_dense_s4(const uint8_t *__restrict__ w, const float *__restrict__ scale,
                                                     const float *__restrict__ x, int S, int I, int O, float *__restrict__ y) {
    extern __shared__ __align__(16) float k4_sm[];
    float *const sx = k4_sm;                          // [2][KT_SC][K4_BR]: a column's rows
    float *const sw = sx + 2 * KT_SC * K4_BR;         // [2][KT_SC][K4_BO]: a column's outputs
    float *const ss = sw + 2 * KT_SC * K4_BO;         // [2][K4_BO]: the group's scales
    const int t = threadIdx.x, wp = t >> 5, ln = t & 31;
    const int rg = 8 * (wp >> 2) + (ln & 7), og = 4 * (wp & 3) + (ln >> 3);
    const int s0 = blockIdx.x * K4_BR, o0 = blockIdx.y * K4_BO, nst = I / KT_SC, ng = I / 64;
    // the staging: x column xc of rows 16 xq .. +15; word m of outputs 4u .. 4u+3; thread t < 128 output t's
    // scale. Rows past S read row S - 1, outputs past O output O - 1 (not stored).
    const int xc = t & 63, xq = t >> 6, xl = xc & 7, xr0 = s0 + 16 * xq, xlast = S - 1 - xr0;
    const int u = 8 * (wp & 3) + (ln & 7), m = 4 * (wp >> 2) + (ln >> 3), wlast = O - 1 - (o0 + 4 * u);
    const float *xb = x + (size_t)xr0 * I + xc;
    const uint8_t *wb = w + (size_t)(o0 + 4 * u) * (I / 2) + 4 * m;
    const float *sb = scale + (size_t)(o0 + t < O ? o0 + t : O - 1) * ng;
    float xv[16], sv = 0.0f;
    uint32_t wv[4];
    auto load = [&](int st) {
#pragma unroll
        for (int i = 0; i < 16; i++) xv[i] = __ldg(xb + (size_t)(i < xlast ? i : xlast) * I + st * KT_SC);
#pragma unroll
        for (int k = 0; k < 4; k++)
            wv[k] = __ldg(reinterpret_cast<const uint32_t *>(wb + (size_t)(k < wlast ? k : wlast) * (I / 2) + st * 32));
        if (t < K4_BO) sv = __ldg(sb + st);
    };
    auto store = [&](int b) {
        float *bx = sx + b * KT_SC * K4_BR, *bw = sw + b * KT_SC * K4_BO;
#pragma unroll
        for (int h = 0; h < 4; h++)
            *reinterpret_cast<float4 *>(bx + xc * K4_BR + 4 * ((4 * xq + h) ^ xl)) = make_float4(xv[4 * h], xv[4 * h + 1], xv[4 * h + 2], xv[4 * h + 3]);
#pragma unroll
        for (int l = 0; l < 8; l++) {
            float v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) v[k] = kb_lane_v(F ? wv[k] ^ 0x88888888u : wv[k], l);
            *reinterpret_cast<float4 *>(bw + (8 * m + l) * K4_BO + 4 * u) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (t < K4_BO) ss[b * K4_BO + t] = sv;
    };
    float tot[4][8], s0v[4][8], s1v[4][8], s2v[4][8], a[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) tot[i][j] = 0.0f;
    load(0); store(0); load(nst > 1 ? 1 : 0);
    __syncthreads();
#pragma unroll 1
    for (int st = 0; st < nst; st++) {
        const int b = st & 1;
        const float *bx = sx + b * KT_SC * K4_BR, *bw = sw + b * KT_SC * K4_BO;
        k4_lane<0>(bx, bw, rg, og, s0v);
        k4_lane<4>(bx, bw, rg, og, a);
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 8; j++) s0v[i][j] = __fadd_rn(s0v[i][j], a[i][j]);
        k4_lane<2>(bx, bw, rg, og, s1v);
        k4_lane<6>(bx, bw, rg, og, a);
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 8; j++) s0v[i][j] = __fadd_rn(s0v[i][j], __fadd_rn(s1v[i][j], a[i][j]));
        // the next stage into the other buffer (its bytes loaded a stage ago), the one after into registers
        // (past the last: the last again, not used)
        store(b ^ 1);
        load(st + 2 < nst ? st + 2 : nst - 1);
        k4_lane<1>(bx, bw, rg, og, s1v);
        k4_lane<5>(bx, bw, rg, og, a);
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 8; j++) s1v[i][j] = __fadd_rn(s1v[i][j], a[i][j]);
        k4_lane<3>(bx, bw, rg, og, s2v);
        k4_lane<7>(bx, bw, rg, og, a);
        const float4 g0 = *reinterpret_cast<const float4 *>(ss + b * K4_BO + 8 * og), g1 = *reinterpret_cast<const float4 *>(ss + b * K4_BO + 8 * og + 4);
        const float g[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 8; j++)
                tot[i][j] = __fmaf_rn(__fadd_rn(s0v[i][j], __fadd_rn(s1v[i][j], __fadd_rn(s2v[i][j], a[i][j]))), g[j], tot[i][j]);
        __syncthreads();
    }
    const int oo = o0 + 8 * og;   // O a multiple of 4: each quad of outputs whole or past O
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int row = s0 + 4 * rg + i;
        if (row >= S) continue;
        if (oo < O) *reinterpret_cast<float4 *>(y + (size_t)row * O + oo) = make_float4(tot[i][0], tot[i][1], tot[i][2], tot[i][3]);
        if (oo + 4 < O) *reinterpret_cast<float4 *>(y + (size_t)row * O + oo + 4) = make_float4(tot[i][4], tot[i][5], tot[i][6], tot[i][7]);
    }
}
// matmul_q's arithmetic (k3_dense_o8): 8 threads a tile of 8 rows by 16 outputs, thread l of them lane l
// (columns l, l+8, .. of the whole row, fused in that order from +0) for all 128 in its registers; at the
// end hsum256's tree by xor shuffles 4, 2, 1, each keeping half of what is left (the rows, then the
// outputs twice), times the row's scale. A lane's step: two loads of x (8 rows), four of weights (16
// outputs), 128 fused adds. A warp's 4 tiles: 2 of rows by 2 of outputs; the block's 32 rows by 128.
#define K8_BR 32                    // rows a block
#define K8_BO 128                   // outputs a block
#define K8_SMEM ((2 * KT_SC * K8_BR + 2 * KT_SC * K8_BO) * 4)
__global__ void __launch_bounds__(256, 1) k3_dense_o8(const int8_t *__restrict__ w, const float *__restrict__ scale,
                                                     const float *__restrict__ x, int S, int I, int O, float *__restrict__ y) {
    extern __shared__ __align__(16) float k8_sm[];
    float *const sx = k8_sm;                          // [2][KT_SC][K8_BR]: a column's rows
    float *const sw = sx + 2 * KT_SC * K8_BR;         // [2][KT_SC][K8_BO]: a column's outputs
    const int t = threadIdx.x, wp = t >> 5, ln = t & 31;
    const int L = ln & 7, tl = ln >> 3;
    const int r8 = 16 * (wp >> 2) + 8 * (tl >> 1), o16 = 32 * (wp & 3) + 16 * (tl & 1);   // the tile's rows, outputs
    const int s0 = blockIdx.x * K8_BR, o0 = blockIdx.y * K8_BO, nst = I / KT_SC;
    const int xa0 = 4 * ((r8 / 4) ^ L), xa1 = 4 * ((r8 / 4 + 1) ^ L);
    int wa[4];
#pragma unroll
    for (int j = 0; j < 4; j++) wa[j] = 4 * ((o16 / 4 + j) ^ L);
    // the staging: x column xc of rows 8 xq .. +7; bytes 8m .. 8m+7 of outputs 4u .. 4u+3
    const int xc = t & 63, xq = t >> 6, xl = xc & 7;
    int xo[8];
#pragma unroll
    for (int i = 0; i < 8; i++) { int r = s0 + 8 * xq + i; r = r < S ? r : S - 1; xo[i] = r * I + xc; }
    const int u = 8 * (wp & 3) + (ln & 7), m = 4 * (wp >> 2) + (ln >> 3);
    const int8_t *wq[4];
#pragma unroll
    for (int k = 0; k < 4; k++) { int o = o0 + 4 * u + k; o = o < O ? o : O - 1; wq[k] = w + (size_t)o * I + 8 * m; }
    float xv[8];
    uint32_t wv[8];
    auto load = [&](int st) {
#pragma unroll
        for (int i = 0; i < 8; i++) xv[i] = __ldg(x + xo[i] + st * KT_SC);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint2 q = __ldg(reinterpret_cast<const uint2 *>(wq[k] + (size_t)st * KT_SC));
            wv[2 * k] = q.x ^ 0x80808080u; wv[2 * k + 1] = q.y ^ 0x80808080u;
        }
    };
    auto store = [&](int b) {
        float *bx = sx + b * KT_SC * K8_BR, *bw = sw + b * KT_SC * K8_BO;
        *reinterpret_cast<float4 *>(bx + xc * K8_BR + 4 * ((2 * xq) ^ xl)) = make_float4(xv[0], xv[1], xv[2], xv[3]);
        *reinterpret_cast<float4 *>(bx + xc * K8_BR + 4 * ((2 * xq + 1) ^ xl)) = make_float4(xv[4], xv[5], xv[6], xv[7]);
#pragma unroll
        for (int l = 0; l < 8; l++) {
            float v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) v[k] = k8_val(wv[2 * k + (l >> 2)], l & 3);
            *reinterpret_cast<float4 *>(bw + (8 * m + l) * K8_BO + 4 * (u ^ l)) = make_float4(v[0], v[1], v[2], v[3]);
        }
    };
    float a[8][16];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 16; j++) a[i][j] = 0.0f;
    load(0); store(0); load(nst > 1 ? 1 : 0);
    __syncthreads();
#pragma unroll 1
    for (int st = 0; st < nst; st++) {
        const int b = st & 1;
        const float *bx = sx + b * KT_SC * K8_BR + L * K8_BR, *bw = sw + b * KT_SC * K8_BO + L * K8_BO;
#pragma unroll
        for (int mm = 0; mm < 8; mm++) {   // column 8 mm + L
            const float4 x0 = *reinterpret_cast<const float4 *>(bx + mm * 8 * K8_BR + xa0);
            const float4 x1 = *reinterpret_cast<const float4 *>(bx + mm * 8 * K8_BR + xa1);
            float wr[16];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float4 w4 = *reinterpret_cast<const float4 *>(bw + mm * 8 * K8_BO + wa[j]);
                wr[4 * j] = w4.x; wr[4 * j + 1] = w4.y; wr[4 * j + 2] = w4.z; wr[4 * j + 3] = w4.w;
            }
            const float xr[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 16; j++) a[i][j] = __fmaf_rn(xr[i], wr[j], a[i][j]);
            if (mm == 3) {   // the next stage into the other buffer, the one after into registers
                store(b ^ 1);
                load(st + 2 < nst ? st + 2 : nst - 1);
            }
        }
        __syncthreads();
    }
    // hsum256: xor 4 pairs lanes l and l ^ 4 (each keeps 4 of the 8 rows), xor 2 then 1 (8 of the 16
    // outputs, then 4); lane l ends with rows r8 + 4 k4 + i, outputs o16 + 8 k2 + 4 k1 + j
    const int k4 = (L >> 2) & 1, k2 = (L >> 1) & 1, k1 = L & 1;
    float h1[4][16];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 16; j++)
            h1[i][j] = __fadd_rn(k4 ? a[i + 4][j] : a[i][j], __shfl_xor_sync(0xffffffffu, k4 ? a[i][j] : a[i + 4][j], 4));
    float h2[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
            h2[i][j] = __fadd_rn(k2 ? h1[i][j + 8] : h1[i][j], __shfl_xor_sync(0xffffffffu, k2 ? h1[i][j] : h1[i][j + 8], 2));
    float h3[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            h3[i][j] = __fadd_rn(k1 ? h2[i][j + 4] : h2[i][j], __shfl_xor_sync(0xffffffffu, k1 ? h2[i][j] : h2[i][j + 4], 1));
    const int oo = o0 + o16 + 8 * k2 + 4 * k1;
    if (oo < O) {
        float sc[4];
#pragma unroll
        for (int j = 0; j < 4; j++) sc[j] = __ldg(scale + oo + j);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int row = s0 + r8 + 4 * k4 + i;
            if (row < S)
                *reinterpret_cast<float4 *>(y + (size_t)row * O + oo) =
                    make_float4(__fmul_rn(h3[i][0], sc[0]), __fmul_rn(h3[i][1], sc[1]), __fmul_rn(h3[i][2], sc[2]), __fmul_rn(h3[i][3], sc[3]));
        }
    }
}

// A decode step's matrices (1 to 4 rows).
// int4 in groups of 64 (matmul_i4_grouped), a row at a time: thread t of a block takes the groups t, t + 256,
// .. of its MV_OB outputs four outputs a task (a warp 32 groups side by side, 1 KB of weights a load per
// output; the group's 64 inputs loaded once for the four: a load an output made L1 the limit), their weights
// and scales first; a group's 8 lanes in its registers (lane l: columns 8m + l, fused from +0; kb_lane_w's
// decode), hsum256's tree into shared memory beside the group's scale; then a thread an output adds the
// groups into the total in their order, each fused with its scale.
#define MV_OB 8                     // outputs a block
template <int F>
__global__ void __launch_bounds__(256) k3_mv4(const uint8_t *__restrict__ w, const float *__restrict__ scale,
                                                const float *__restrict__ x, int I, int O, float *__restrict__ y) {
    extern __shared__ float mv_gs[];   // [MV_OB][ng | 1] the groups' sums, then their scales
    const int ng = I >> 6, ld = ng | 1, o0 = blockIdx.x * MV_OB, nt = (MV_OB / 4) * ng;
    float *gsum = mv_gs, *gsc = mv_gs + MV_OB * ld;
    for (int k = threadIdx.x; k < nt; k += blockDim.x) {
        const int jq = k / ng, g = k - jq * ng;
        uint4 u[4][2];
        float s4[4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int o = o0 + 4 * jq + q < O ? o0 + 4 * jq + q : O - 1;
            const uint4 *wp = reinterpret_cast<const uint4 *>(w + (size_t)o * (I >> 1)) + 2 * g;
            u[q][0] = __ldg(wp); u[q][1] = __ldg(wp + 1);
            s4[q] = __ldg(scale + (size_t)o * ng + g);
        }
        float xv[64];
        const float4 *xp = reinterpret_cast<const float4 *>(x + 64 * g);
#pragma unroll
        for (int c = 0; c < 16; c++) {
            const float4 p = __ldg(xp + c);
            xv[4 * c] = p.x; xv[4 * c + 1] = p.y; xv[4 * c + 2] = p.z; xv[4 * c + 3] = p.w;
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint32_t W[8] = {u[q][0].x, u[q][0].y, u[q][0].z, u[q][0].w, u[q][1].x, u[q][1].y, u[q][1].z, u[q][1].w};
            float a[8];
#pragma unroll
            for (int l = 0; l < 8; l++) a[l] = 0.0f;
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const uint32_t wm = F ? W[m] ^ 0x88888888u : W[m];
#pragma unroll
                for (int l = 0; l < 8; l++) a[l] = __fmaf_rn(xv[8 * m + l], kb_lane_v(wm, l), a[l]);
            }
            const int j = 4 * jq + q;
            gsum[j * ld + g] = __fadd_rn(__fadd_rn(__fadd_rn(a[0], a[4]), __fadd_rn(a[2], a[6])),
                                         __fadd_rn(__fadd_rn(a[1], a[5]), __fadd_rn(a[3], a[7])));
            gsc[j * ld + g] = s4[q];
        }
    }
    __syncthreads();
    if (threadIdx.x < MV_OB) {
        const int j = threadIdx.x, o = o0 + j;
        if (o < O) {
            const float *gp = gsum + j * ld, *sp = gsc + j * ld;
            float tot = 0.0f;
#pragma unroll 8
            for (int g = 0; g < ng; g++) tot = __fmaf_rn(gp[g], sp[g], tot);
            y[o] = tot;
        }
    }
}
// int8 rows (matmul_q): an output's 8 lanes on 8 threads (its chains run the whole row: no other split),
// 4 outputs a warp. The warp brings 128 bytes of each of its rows at a time into its own shared memory, a
// thread 16 bytes of its row (512 distinct bytes a load; the next chunk's in flight meanwhile), and lane l
// reads its columns 128c + 8k + l from there in order; then the tree by shuffles, times the row's scale.
#define MV8_LD 36                   // a row's 32 words and 4 spare: 16-byte stores, the 4 rows in other banks
template <int R>
__global__ void __launch_bounds__(256) k3_mv8(const int8_t *__restrict__ w, const float *__restrict__ scale,
                                              const float *__restrict__ x, int I, int O, float *__restrict__ y) {
    __shared__ __align__(16) uint32_t ws[8][2][4][MV8_LD];   // [warp][buffer][its row][word]
    const int l = threadIdx.x & 7, q = (threadIdx.x >> 3) & 3, wi = threadIdx.x >> 5, hi = l >> 2, b = l & 3;
    const int o = blockIdx.x * 32 + (threadIdx.x >> 3), oc = o < O ? o : O - 1, nc = I >> 7;
    const uint4 *wr = reinterpret_cast<const uint4 *>(w + (size_t)oc * I) + l;
    const float *xl = x + l;
    float a[R];
#pragma unroll
    for (int r = 0; r < R; r++) a[r] = 0.0f;
    uint4 u = __ldg(wr);
    for (int c = 0; c < nc; c++) {
        uint32_t *buf = ws[wi][c & 1][q];
        *reinterpret_cast<uint4 *>(buf + 4 * l) = u;
        if (c + 1 < nc) u = __ldg(wr + 8 * (c + 1));
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 16; k++) {   // column 128c + 8k + l: word 2k + hi, byte b
            const float v = k8_val(buf[2 * k + hi] ^ 0x80808080u, b);
#pragma unroll
            for (int r = 0; r < R; r++) a[r] = __fmaf_rn(__ldg(xl + (size_t)r * I + 128 * c + 8 * k), v, a[r]);
        }
    }
    const float sc = __ldg(scale + oc);
    float v = 0.0f;
#pragma unroll
    for (int r = 0; r < R; r++) { const float s = __fmul_rn(k3d_hsum8(a[r]), sc); if (l == r) v = s; }
    if (o < O && l < R) y[(size_t)l * O + o] = v;
}
static int kb_mode(void) {
    static int m = -1;
    if (m < 0) { const char *e = getenv("K3_GPU_DENSE_B"); m = !e || !*e || atoi(e) != 0; }
    return m;
}
template <int R>
static void k3_mv_launch(int fmt, const uint8_t *w, const float *s, const float *x, int I, int O, float *y, int flip,
                         cudaStream_t st) {
    if (fmt == 1) { k3_mv8<R><<<(unsigned)((O + 31) / 32), 256, 0, st>>>(reinterpret_cast<const int8_t *>(w), s, x, I, O, y); return; }
    const unsigned g = (unsigned)((O + MV_OB - 1) / MV_OB);
    const size_t sm = (size_t)2 * MV_OB * ((I >> 6) | 1) * sizeof(float);
    for (int r = 0; r < R; r++)   // a row at a time: the weights read again, still sooner than more rows a thread
        if (flip) k3_mv4<1><<<g, 256, sm, st>>>(w, s, x + (size_t)r * I, I, O, y + (size_t)r * O);
        else k3_mv4<0><<<g, 256, sm, st>>>(w, s, x + (size_t)r * I, I, O, y + (size_t)r * O);
}
// the tile kernels' shared memory past 48 KB, asked for once (0: refused, k3_dense instead)
static int kt_attr(void) {
    static int ok = -1;
    if (ok < 0) {
        ok = cudaFuncSetAttribute(k3_dense_s4<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, K4_SMEM) == cudaSuccess &&
             cudaFuncSetAttribute(k3_dense_s4<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, K4_SMEM) == cudaSuccess &&
             cudaFuncSetAttribute(k3_dense_o8, cudaFuncAttributeMaxDynamicSharedMemorySize, K8_SMEM) == cudaSuccess;
        if (!ok) cudaGetLastError();
    }
    return ok;
}
// y [r][O] = x [r][I] . W^T in the CPU's arithmetic on stream st: k3_dense_s4 (int4 in groups of 64) and
// k3_dense_o8 (int8 rows) from 64 rows, k3_mv4 and k3_mv8 up to 4, k3_dense else. flip: coli_cuda.dll's
// copy of the matrix (its int4 nibbles flipped).
static void k3_dense_launch(int fmt, const uint8_t *w, const float *s, const float *x, int r, int I, int O, int gs,
                            float *y, cudaStream_t st, int flip = 0) {
    const int mv = fmt == 1 ? I % 128 == 0 : gs == 64 && I % 64 == 0 && (size_t)2 * MV_OB * ((I >> 6) | 1) * 4 <= 48 * 1024;
    if ((fmt == 1 || gs == 64) && I % KT_SC == 0 && O % 4 == 0 && r >= KT_MINROWS && kb_mode() && kt_attr()) {
        if (fmt == 1)
            k3_dense_o8<<<dim3((unsigned)((r + K8_BR - 1) / K8_BR), (unsigned)((O + K8_BO - 1) / K8_BO)), 256, K8_SMEM, st>>>(
                reinterpret_cast<const int8_t *>(w), s, x, r, I, O, y);
        else {
            const dim3 g((unsigned)((r + K4_BR - 1) / K4_BR), (unsigned)((O + K4_BO - 1) / K4_BO));
            if (flip) k3_dense_s4<1><<<g, 256, K4_SMEM, st>>>(w, s, x, r, I, O, y);
            else k3_dense_s4<0><<<g, 256, K4_SMEM, st>>>(w, s, x, r, I, O, y);
        }
    } else if (r <= 4 && mv && kb_mode()) {
        if (r == 1) k3_mv_launch<1>(fmt, w, s, x, I, O, y, flip, st);
        else if (r == 2) k3_mv_launch<2>(fmt, w, s, x, I, O, y, flip, st);
        else if (r == 3) k3_mv_launch<3>(fmt, w, s, x, I, O, y, flip, st);
        else k3_mv_launch<4>(fmt, w, s, x, I, O, y, flip, st);
    } else {
        const dim3 g((unsigned)((O + K3_TO - 1) / K3_TO), (unsigned)((r + K3_TP - 1) / K3_TP));
        k3_dense<<<g, 256, 0, st>>>(fmt, w, s, x, r, I, O, gs, y, fmt == 4 && flip ? 0x88 : 0);
    }
}

// ---- a prompt step's gated MLA attention, mla_forward's loop -----------------------------------
// For row tt (position pos0 + tt, nt = pos0 + tt + 1 positions) and head h, as the CPU does it:
//   qabs[i] = sum over d < qk_nope, in order, fused: (kv_b scale of row rbase+d times q[d]) times
//             kv_b[rbase+d][i]                                          (w_addrow, fmt 1)
//   s[t]    = (qabs . Lc[t] then + q_rope . Rc[t]: products rounded, added in order from zero)
//             times the scale                                           (k3_mla_scores_g)
//   p[t]    = exp_f(s[t] - max) / (their sum, in t's order)             (softmax_)
//   clat[i] = sum over t < nt, in order, fused: p[t] times Lc[t][i]
//   ctx[d]  = (kv_b[rbase+qk_nope+d] . clat: products rounded, added in order) times the row's
//             scale, times sigmoidf_(gate[d])                           (k3_rowdot8_i8)
// Rows are (row tt of the chunk, head h) = tt H + h. q_abs, the scores, clat and ctx are matrix
// products whose every output sums its k in order, fused or not: tiles of MG_T by MG_T outputs, 8
// by 8 a thread, k MG_K at a time through two shared buffers (the next step's loads in flight
// while this one's products run). A row's positions past its nt add p = 0 to clat, which adds
// nothing; a block whose positions all lie past its rows' nt does not run.
#define MG_T 128
#define MG_K 8
#define MG_P (MG_T + 4)   // a shared row: the transposed stores' two k halves 16 banks apart
// output i of a thread's 8 rows (ty) or columns (tx): 4 at 4 ty, 4 at 64 + 4 ty
__device__ __forceinline__ int mg_at(int t, int i) { return (i & 4) * 16 + t * 4 + (i & 3); }
template <int FUSED>
__device__ __forceinline__ void mg_step(const float (*As)[MG_P], const float (*Bs)[MG_P], int ty, int tx,
                                        float (&acc)[8][8]) {
#pragma unroll
    for (int k = 0; k < MG_K; k++) {
        const float4 a0 = *(const float4 *)&As[k][ty * 4], a1 = *(const float4 *)&As[k][64 + ty * 4];
        const float4 b0 = *(const float4 *)&Bs[k][tx * 4], b1 = *(const float4 *)&Bs[k][64 + tx * 4];
        const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int j = 0; j < 8; j++)
                acc[i][j] = FUSED ? __fmaf_rn(a[i], b[j], acc[i][j]) : __fadd_rn(acc[i][j], __fmul_rn(a[i], b[j]));
    }
}
// a thread's share of a step: 4 k of row tid/2 of a k-contiguous source (stored transposed), or
// 4 columns of k row tid/32 of a row-contiguous one
__device__ __forceinline__ void mg_put_t(float (*s)[MG_P], float4 v) {
    const int r = threadIdx.x >> 1, k = (threadIdx.x & 1) * 4;
    s[k][r] = v.x; s[k + 1][r] = v.y; s[k + 2][r] = v.z; s[k + 3][r] = v.w;
}
__device__ __forceinline__ void mg_put_n(float (*s)[MG_P], float4 v) {
    *(float4 *)&s[threadIdx.x >> 5][(threadIdx.x & 31) * 4] = v;
}
__device__ __forceinline__ float4 mg_i8(const int8_t *p) {
    const char4 c = *(const char4 *)p;
    return make_float4((float)c.x, (float)c.y, (float)c.z, (float)c.w);
}
// the product's steps: ld.get(kt, a, b) loads step kt's shares, ld.put stores them
template <int FUSED, class L>
__device__ __forceinline__ void mg_run(const L &ld, int nk, float (&acc)[8][8]) {
    __shared__ __align__(16) float As[2][MG_K][MG_P], Bs[2][MG_K][MG_P];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
    float4 a, b;
    ld.get(0, a, b);
    ld.put(As[0], Bs[0], a, b);
    __syncthreads();
    for (int kt = 0; kt < nk; kt++) {
        if (kt + 1 < nk) ld.get(kt + 1, a, b);
        mg_step<FUSED>(As[kt & 1], Bs[kt & 1], ty, tx, acc);
        if (kt + 1 < nk) ld.put(As[(kt + 1) & 1], Bs[(kt + 1) & 1], a, b);
        __syncthreads();
    }
}
// q_abs: Q[row][i] = sum over d < qn, fused, of (kv_b's scale of rb+d times q[d]) times kv_b[rb+d][i]
// (rb = h (qn + vh)); grid (i tiles, tt tiles, h); the i-tile 0 blocks copy the rope part beside it
struct MgQ {
    const float *qv, *kvbs; const int8_t *kvb; int rows, H, qh, kvl, h, rb, m0, n0;
    __device__ void get(int kt, float4 &a, float4 &b) const {
        const int r = m0 + (threadIdx.x >> 1), d = kt * MG_K + (threadIdx.x & 1) * 4;
        a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < rows) {
            const float4 v = *(const float4 *)&qv[((size_t)r * H + h) * qh + d];
            a = make_float4(__fmul_rn(kvbs[rb + d], v.x), __fmul_rn(kvbs[rb + d + 1], v.y),
                            __fmul_rn(kvbs[rb + d + 2], v.z), __fmul_rn(kvbs[rb + d + 3], v.w));
        }
        const int k = kt * MG_K + (threadIdx.x >> 5), i = n0 + (threadIdx.x & 31) * 4;
        b = i < kvl ? mg_i8(kvb + (size_t)(rb + k) * kvl + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __device__ void put(float (*As)[MG_P], float (*Bs)[MG_P], float4 a, float4 b) const { mg_put_t(As, a); mg_put_n(Bs, b); }
};
__global__ void __launch_bounds__(256, 2) k3_mla_q(const float *__restrict__ qv, int rows, int H, int qn, int qr, int vh,
                                                   int kvl, const int8_t *__restrict__ kvb, const float *__restrict__ kvbs,
                                                   float *__restrict__ Q) {
    const int h = blockIdx.z, KD = kvl + qr;
    const MgQ ld = {qv, kvbs, kvb, rows, H, qn + qr, kvl, h, h * (qn + vh), (int)blockIdx.y * MG_T, (int)blockIdx.x * MG_T};
    float acc[8][8];
    mg_run<1>(ld, qn / MG_K, acc);
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int r = ld.m0 + mg_at(ty, i);
        if (r < rows)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int n = ld.n0 + mg_at(tx, j);
                if (n < kvl) Q[((size_t)r * H + h) * KD + n] = acc[i][j];
            }
    }
    if (blockIdx.x == 0)
        for (int e = threadIdx.x; e < MG_T * qr; e += blockDim.x) {
            const int r = ld.m0 + e / qr, j = e % qr;
            if (r < rows) Q[((size_t)r * H + h) * KD + kvl + j] = qv[((size_t)r * H + h) * (qn + qr) + qn + j];
        }
}
// the scores: S[row][t] = (Q[row] . LR[t], products rounded, added in order) times the scale, for t
// below the row's nt; pm[row][blockIdx.x] the largest of them in the block's columns (NaN never).
// msk (Kimi K3.1's selection, k3cu_mla_mask): bit t of the query row's mw words set for a position
// it attends; one it does not gets -inf (weight exactly 0 below) and takes no part in the maximum
struct MgS {
    const float *Q, *LR; int M, N, KD, m0, n0;
    __device__ void get(int kt, float4 &a, float4 &b) const {
        const int r = threadIdx.x >> 1, k = kt * MG_K + (threadIdx.x & 1) * 4;
        a = m0 + r < M ? *(const float4 *)&Q[(size_t)(m0 + r) * KD + k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        b = n0 + r < N ? *(const float4 *)&LR[(size_t)(n0 + r) * KD + k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __device__ void put(float (*As)[MG_P], float (*Bs)[MG_P], float4 a, float4 b) const { mg_put_t(As, a); mg_put_t(Bs, b); }
};
__global__ void __launch_bounds__(256, 2) k3_mla_scores(const float *__restrict__ Q, const float *__restrict__ LR, int M,
                                                        int N, int KD, int H, int first, float scale, float *__restrict__ S,
                                                        int ldS, float *__restrict__ pm, int ldp,
                                                        const uint32_t *__restrict__ msk, int mw) {
    const MgS ld = {Q, LR, M, N, KD, (int)blockIdx.y * MG_T, (int)blockIdx.x * MG_T};
    if (ld.n0 >= first + min(ld.m0 + MG_T - 1, M - 1) / H + 1) return;   // past every row's nt
    float acc[8][8];
    mg_run<0>(ld, KD / MG_K, acc);
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int m = ld.m0 + mg_at(ty, i), nt = first + m / H + 1;
        const uint32_t *mrow = msk && m < M ? msk + (size_t)(m / H) * mw : nullptr;
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int n = ld.n0 + mg_at(tx, j);
            if (m < M && n < nt) {
                if (!mrow || (mrow[n >> 5] >> (n & 31) & 1u)) {
                    const float v = __fmul_rn(acc[i][j], scale);
                    S[(size_t)m * ldS + n] = v; mx = v > mx ? v : mx;
                } else S[(size_t)m * ldS + n] = -INFINITY;
            }
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) { const float v = __shfl_xor_sync(0xffffffffu, mx, o); mx = v > mx ? v : mx; }
        if (tx == 0 && m < M) pm[(size_t)m * ldp + blockIdx.x] = mx;
    }
}
// softmax_ but for its division, in place: e[t] = exp_f(s[t] - max) for t < nt, sm[row] = their
// sum in t's order (clat's product divides); a position the scores masked (-inf) gets e = 0, which
// changes neither the sum nor clat's: the bytes of the loop over the selected positions alone. max: softmax_'s, s[0] if NaN, else the largest of the
// row's blocks' pm. A block 32 rows, 128 positions a step: a thread the exps of one position in 16
// rows (rows read and written whole), into shared memory; then warp 0, a lane a row, adds the
// step's in order while the others load the next step's.
#define MS_R 32
#define MS_W 128
// nfix > 0: every row has nfix entries (k3cu_mla_sel's lists; an entry past a row's own count holds -inf)
__global__ void __launch_bounds__(256) k3_mla_soft(float *__restrict__ S, int ldS, const float *__restrict__ pm, int ldp,
                                                   int M, int H, int first, int nfix, float *__restrict__ sm) {
    __shared__ float es[2][MS_R][MS_W + 1];
    __shared__ float mxs[MS_R];
    __shared__ int nts[MS_R];
    const int m0 = blockIdx.x * MS_R, c = threadIdx.x & (MS_W - 1), r0 = (threadIdx.x >> 7) * (MS_R / 2);
    if (threadIdx.x < MS_R) {
        const int m = m0 + threadIdx.x, nt = m < M ? (nfix > 0 ? nfix : first + m / H + 1) : 0;
        float mx = -INFINITY;
        if (m < M) {
            const float x0 = S[(size_t)m * ldS];
            if (x0 != x0) mx = x0;
            else
                for (int b = 0; b * MG_T < nt; b++) { const float v = pm[(size_t)m * ldp + b]; mx = v > mx ? v : mx; }
        }
        mxs[threadIdx.x] = mx; nts[threadIdx.x] = nt;
    }
    __syncthreads();
    const int ntb = nfix > 0 ? nfix : first + min(m0 + MS_R - 1, M - 1) / H + 1;   // the block's longest row
    float x[MS_R / 2], s = 0.0f;
#pragma unroll
    for (int r = 0; r < MS_R / 2; r++) x[r] = c < nts[r0 + r] ? S[(size_t)(m0 + r0 + r) * ldS + c] : 0.0f;
    for (int t0 = 0, b = 0; t0 < ntb; t0 += MS_W, b ^= 1) {
        const int t = t0 + c;
#pragma unroll
        for (int r = 0; r < MS_R / 2; r++)
            if (t < nts[r0 + r]) {
                const float e = x[r] == -INFINITY ? 0.0f : k3d_expf(__fsub_rn(x[r], mxs[r0 + r]));
                es[b][r0 + r][c] = e;
                S[(size_t)(m0 + r0 + r) * ldS + t] = e;
            }
        __syncthreads();
        if (t0 + MS_W < ntb)
#pragma unroll
            for (int r = 0; r < MS_R / 2; r++) x[r] = t + MS_W < nts[r0 + r] ? S[(size_t)(m0 + r0 + r) * ldS + t + MS_W] : 0.0f;
        if (threadIdx.x < MS_R) {
            const int n = min(nts[threadIdx.x] - t0, MS_W);
            for (int q = 0; q < n; q++) s = __fadd_rn(s, es[b][threadIdx.x][q]);
        }
    }
    if (threadIdx.x < MS_R && m0 + (int)threadIdx.x < M) sm[m0 + threadIdx.x] = s;
}
// clat: cl[row][i] = sum over t < nt, in order, fused, of (e[t] / sm[row]) times LR[t][i]; the
// steps up to the block's last row's nt
struct MgC {
    const float *S, *sm, *LR; int M, N, KD, kvl, H, first, ldS, m0, n0;
    __device__ void get(int kt, float4 &a, float4 &b) const {
        const int r = m0 + (threadIdx.x >> 1), t = kt * MG_K + (threadIdx.x & 1) * 4;
        a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < M) {
            const int nt = first + r / H + 1;
            const float4 v = *(const float4 *)&S[(size_t)r * ldS + t];
            const float s = sm[r];
            a = make_float4(t < nt ? __fdiv_rn(v.x, s) : 0.0f, t + 1 < nt ? __fdiv_rn(v.y, s) : 0.0f,
                            t + 2 < nt ? __fdiv_rn(v.z, s) : 0.0f, t + 3 < nt ? __fdiv_rn(v.w, s) : 0.0f);
        }
        const int k = kt * MG_K + (threadIdx.x >> 5), i = n0 + (threadIdx.x & 31) * 4;
        b = k < N && i < kvl ? *(const float4 *)&LR[(size_t)k * KD + i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __device__ void put(float (*As)[MG_P], float (*Bs)[MG_P], float4 a, float4 b) const { mg_put_t(As, a); mg_put_n(Bs, b); }
};
__global__ void __launch_bounds__(256, 2) k3_mla_clat(const float *__restrict__ S, int ldS, const float *__restrict__ sm,
                                                      const float *__restrict__ LR, int M, int N, int KD, int kvl, int H,
                                                      int first, float *__restrict__ cl) {
    const MgC ld = {S, sm, LR, M, N, KD, kvl, H, first, ldS, (int)blockIdx.y * MG_T, (int)blockIdx.x * MG_T};
    const int K = min(N, first + min(ld.m0 + MG_T - 1, M - 1) / H + 1);
    float acc[8][8];
    mg_run<1>(ld, (K + MG_K - 1) / MG_K, acc);
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int m = ld.m0 + mg_at(ty, i);
        if (m < M)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int n = ld.n0 + mg_at(tx, j);
                if (n < kvl) cl[(size_t)m * kvl + n] = acc[i][j];
            }
    }
}
// ---- Kimi K3.1's selecting rows over their lists (k3cu_mla_sel) ---------------------------------
// A row past K positions attends K of them. k3_mla_scores with a mask computes such a row against
// every position and gives the others a weight of exactly 0: the work grows with the context (a
// row at position 16,000 pays for 16,000 positions to use 2,048), a long prompt's with its square.
// Here a row's set bits become a list, ascending, and the three position-wide kernels run over the
// list: the scores against the listed rows of the cache, the exps and their in-order sum over the
// list, clat's fused sum over the list. Each is the masked kernel's arithmetic with its zero terms
// left out -- adding e = 0 to the sum and 0 x L to clat changes neither -- so the bytes are
// k3cu_mla_mask's, the CPU loop's over the list. A block's rows are the H heads of ONE query row,
// which share its list (H <= MG_T; the rows past H idle).
// idx[row][j]: the j-th set bit of the row's mask below its nt; cnt[row]: how many, at most K
__global__ void k3_sel_list(const uint32_t *__restrict__ msk, int mw, int rows, int first, int K, int ldK,
                            int *__restrict__ idx, int *__restrict__ cnt) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int nt = first + r + 1, nw = (nt + 31) / 32;
    const uint32_t *m = msk + (size_t)r * mw;
    int *o = idx + (size_t)r * ldK, n = 0;
    for (int i = 0; i < nw && n < K; i++) {
        uint32_t w = m[i];
        if (i == nw - 1 && (nt & 31)) w &= (1u << (nt & 31)) - 1u;
        while (w && n < K) { o[n++] = i * 32 + (__ffs((int)w) - 1); w &= w - 1u; }
    }
    cnt[r] = n;
    for (; n < ldK; n++) o[n] = 0;
}
struct MgSs {
    const float *Q, *LR; int H, KD, m0, pos;   // pos: this thread's listed position, -1 past the list
    __device__ void get(int kt, float4 &a, float4 &b) const {
        const int r = threadIdx.x >> 1, k = kt * MG_K + (threadIdx.x & 1) * 4;
        a = r < H ? *(const float4 *)&Q[(size_t)(m0 + r) * KD + k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        b = pos >= 0 ? *(const float4 *)&LR[(size_t)pos * KD + k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __device__ void put(float (*As)[MG_P], float (*Bs)[MG_P], float4 a, float4 b) const { mg_put_t(As, a); mg_put_t(Bs, b); }
};
// S[row H + h][j] = k3_mla_scores's score of head h against the row's j-th listed position; grid
// (list blocks, query rows)
__global__ void __launch_bounds__(256, 2) k3_mla_scores_sel(const float *__restrict__ Q, const float *__restrict__ LR,
                                                            const int *__restrict__ idx, const int *__restrict__ cnt,
                                                            int ldK, int H, int KD, float scale, float *__restrict__ S,
                                                            int ldS, float *__restrict__ pm, int ldp) {
    const int row = blockIdx.y, c = cnt[row], n0 = (int)blockIdx.x * MG_T, m0 = row * H;
    const int jl = n0 + (int)(threadIdx.x >> 1);
    const MgSs ld = {Q, LR, H, KD, m0, jl < c ? idx[(size_t)row * ldK + jl] : -1};
    float acc[8][8];
    mg_run<0>(ld, KD / MG_K, acc);
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int ml = mg_at(ty, i);
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int n = n0 + mg_at(tx, j);
            if (ml < H && n < ldS) {
                if (n < c) {
                    const float v = __fmul_rn(acc[i][j], scale);
                    S[(size_t)(m0 + ml) * ldS + n] = v; mx = v > mx ? v : mx;
                } else S[(size_t)(m0 + ml) * ldS + n] = -INFINITY;
            }
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) { const float v = __shfl_xor_sync(0xffffffffu, mx, o); mx = v > mx ? v : mx; }
        if (tx == 0 && ml < H) pm[(size_t)(m0 + ml) * ldp + blockIdx.x] = mx;
    }
}
// cl[row H + h][i] = sum over the list, in order, fused, of (e[j] / sm) times LR[idx[j]][i]
struct MgCs {
    const float *S, *sm, *LR; const int *idx; int H, KD, kvl, ldS, m0, n0, cnt;
    __device__ void get(int kt, float4 &a, float4 &b) const {
        const int r = threadIdx.x >> 1, t = kt * MG_K + (threadIdx.x & 1) * 4;
        a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < H) {
            const float4 v = *(const float4 *)&S[(size_t)(m0 + r) * ldS + t];
            const float s = sm[m0 + r];
            a = make_float4(t < cnt ? __fdiv_rn(v.x, s) : 0.0f, t + 1 < cnt ? __fdiv_rn(v.y, s) : 0.0f,
                            t + 2 < cnt ? __fdiv_rn(v.z, s) : 0.0f, t + 3 < cnt ? __fdiv_rn(v.w, s) : 0.0f);
        }
        const int k = kt * MG_K + (threadIdx.x >> 5), i = n0 + (threadIdx.x & 31) * 4;
        b = k < cnt && i < kvl ? *(const float4 *)&LR[(size_t)idx[k] * KD + i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __device__ void put(float (*As)[MG_P], float (*Bs)[MG_P], float4 a, float4 b) const { mg_put_t(As, a); mg_put_n(Bs, b); }
};
__global__ void __launch_bounds__(256, 2) k3_mla_clat_sel(const float *__restrict__ S, int ldS, const float *__restrict__ sm,
                                                          const float *__restrict__ LR, const int *__restrict__ idx,
                                                          const int *__restrict__ cnt, int ldK, int H, int KD, int kvl,
                                                          float *__restrict__ cl) {
    const int row = blockIdx.y, c = cnt[row];
    const MgCs ld = {S, sm, LR, idx + (size_t)row * ldK, H, KD, kvl, ldS, row * H, (int)blockIdx.x * MG_T, c};
    float acc[8][8];
    mg_run<1>(ld, (c + MG_K - 1) / MG_K, acc);
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int ml = mg_at(ty, i);
        if (ml < H)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int n = ld.n0 + mg_at(tx, j);
                if (n < kvl) cl[(size_t)(ld.m0 + ml) * kvl + n] = acc[i][j];
            }
    }
}
// ctx[row][d] = (sum over i, products rounded, added in order, of kv_b[rb+qn+d][i] times cl[row][i])
// times kv_b's scale of the row, times sigmoidf_(gate[d]); grid (d tiles, tt tiles, h)
struct MgO {
    const float *cl; const int8_t *kvb; int rows, H, kvl, vh, h, rv, m0, n0;
    __device__ void get(int kt, float4 &a, float4 &b) const {
        const int r = threadIdx.x >> 1, k = kt * MG_K + (threadIdx.x & 1) * 4;
        a = m0 + r < rows ? *(const float4 *)&cl[((size_t)(m0 + r) * H + h) * kvl + k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        b = n0 + r < vh ? mg_i8(kvb + (size_t)(rv + n0 + r) * kvl + k) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __device__ void put(float (*As)[MG_P], float (*Bs)[MG_P], float4 a, float4 b) const { mg_put_t(As, a); mg_put_t(Bs, b); }
};
__global__ void __launch_bounds__(256, 2) k3_mla_out(const float *__restrict__ cl, const float *__restrict__ gv, int rows,
                                                     int H, int qn, int vh, int kvl, const int8_t *__restrict__ kvb,
                                                     const float *__restrict__ kvbs, float *__restrict__ ctx) {
    const int h = blockIdx.z, rv = h * (qn + vh) + qn;
    const MgO ld = {cl, kvb, rows, H, kvl, vh, h, rv, (int)blockIdx.y * MG_T, (int)blockIdx.x * MG_T};
    float acc[8][8];
    mg_run<0>(ld, kvl / MG_K, acc);
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int r = ld.m0 + mg_at(ty, i);
        if (r < rows)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int d = ld.n0 + mg_at(tx, j);
                if (d < vh) {
                    const size_t o = ((size_t)r * H + h) * vh + d;
                    const float sg = __fdiv_rn(1.0f, __fadd_rn(1.0f, k3d_expf(-gv[o])));
                    ctx[o] = __fmul_rn(__fmul_rn(acc[i][j], kvbs[rv + d]), sg);
                }
            }
    }
}

// ---- the router (k3_router_scores, router16) and the f32 matrices (matmul_f32.h's matmul) -------
// An output is 32 lanes, lane j fusing x[i+j] times the weight (bf16 widened, or f32) for i = 0, 32,
// ..., then halved: a[j] += a[j+16], += a[j+8], ... += a[j+1] (MATMUL_F32_LANES, matmul_f32.h); a
// lane past the last column adds nothing, as in dot_f32_lanes' last round. Lane j is a warp's lane
// j; the halving is shfl_down's. A block: 8 outputs (a warp each) over K3R_RT rows, their x in
// shared memory K3R_KC columns at a time.
#define K3R_RT 32
#define K3R_KC 256
__device__ __forceinline__ float k3d_wval(uint16_t w) { return __uint_as_float((uint32_t)w << 16); }
__device__ __forceinline__ float k3d_wval(float w) { return w; }
template <typename WT>
__global__ void __launch_bounds__(256) k3_lanes32(const WT *__restrict__ w, const float *__restrict__ x,
                                                  int C, int D, int E, float *__restrict__ sco) {
    __shared__ float xs[K3R_RT * K3R_KC];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int e = blockIdx.x * 8 + wp, ec = e < E ? e : E - 1, p0 = blockIdx.y * K3R_RT;
    const WT *wr = w + (size_t)ec * D;
    float acc[K3R_RT];
#pragma unroll
    for (int r = 0; r < K3R_RT; r++) acc[r] = 0.0f;
    for (int k0 = 0; k0 < D; k0 += K3R_KC) {
        const int kn = D - k0 < K3R_KC ? D - k0 : K3R_KC;
        __syncthreads();
        for (int t = threadIdx.x; t < K3R_RT * kn; t += blockDim.x) {
            const int r = t / kn, c = t - r * kn, pr = p0 + r < C ? p0 + r : C - 1;
            xs[r * K3R_KC + c] = x[(size_t)pr * D + k0 + c];
        }
        __syncthreads();
        for (int i = 0; i < kn; i += 32) {
            if (i + lane >= kn) break;
            const float wv = k3d_wval(wr[k0 + i + lane]);
#pragma unroll
            for (int r = 0; r < K3R_RT; r++) acc[r] = __fmaf_rn(xs[r * K3R_KC + i + lane], wv, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < K3R_RT; r++) {
        float v = acc[r];
        for (int h = 16; h; h >>= 1) v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, h));
        if (lane == 0 && e < E && p0 + r < C) sco[(size_t)(p0 + r) * E + e] = v;
    }
}

// ---- the host side ---------------------------------------------------------------------------
struct K3Slot {
    uint8_t *w; int *rows; int8_t *gq; float *gs;
    cudaStream_t s; cudaEvent_t done, copied;
    int *host_rows;
    int busy, tag;
};
static K3Slot S[K3_SLOTS];
static cudaStream_t s_copy;
static cudaEvent_t e_copied;
static size_t slot_bytes;                // the expert bytes a slot holds
static int8_t *d_zq; static float *d_zs; static size_t zq_cap, zs_cap;
static int m_on, m_LT, m_MI, m_n, m_next, m_npairs;
static float m_b1, m_b2, *m_Ydev;
static size_t m_ebytes, m_off[6];
static int m_late[K3_SLOTS], m_nlate;    // tags found done while expert() waited for their slot
static unsigned long long n_steps, n_experts, n_rows;
static double t_copy, t_wait;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// every entry point runs on the device k3cu_init chose, from whichever thread calls it
static int on_device() {
    static thread_local int set = -1;
    if (set == dev_id) return 1;
    if (!checked(cudaSetDevice(dev_id), "device")) return 0;
    set = dev_id;
    return 1;
}

extern "C" int k3cu_init(int device) {
    if (ready) return device == dev_id;
    if (failed) return 0;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || device < 0 || device >= n) { cudaGetLastError(); return 0; }
    if (!checked(cudaSetDevice(device), "device") ||
        !checked(cudaMemcpyToSymbol(d_exp_in, k3x_EXP_in, sizeof k3x_EXP_in), "tables") ||
        !checked(cudaMemcpyToSymbol(d_exp_out, k3x_EXP_out, sizeof k3x_EXP_out), "tables") ||
        !checked(cudaMemcpyToSymbol(d_tanh_in, k3x_TANH_in, sizeof k3x_TANH_in), "tables") ||
        !checked(cudaMemcpyToSymbol(d_tanh_out, k3x_TANH_out, sizeof k3x_TANH_out), "tables") ||
        !checked(cudaStreamCreateWithFlags(&s_copy, cudaStreamNonBlocking), "streams") ||
        !checked(cudaEventCreateWithFlags(&e_copied, cudaEventDisableTiming), "events")) return 0;
    for (int b = 0; b < K3_SLOTS; b++)
        if (!checked(cudaStreamCreateWithFlags(&S[b].s, cudaStreamNonBlocking), "streams") ||
            !checked(cudaEventCreateWithFlags(&S[b].done, cudaEventDisableTiming), "events") ||
            !checked(cudaEventCreateWithFlags(&S[b].copied, cudaEventDisableTiming), "events")) return 0;
    dev_id = device; ready = 1;
    return on_device();
}
extern "C" size_t k3cu_free_bytes(void) {
    size_t fr = 0, tot = 0;
    if (!ready || cudaMemGetInfo(&fr, &tot) != cudaSuccess) { cudaGetLastError(); return 0; }
    return fr;
}
extern "C" void *k3cu_host_alloc(size_t bytes) {
    void *p = nullptr;
    if (!ready) return nullptr;
    const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (e != cudaSuccess) {
        static int told;
        if (!told++) fprintf(stderr, "[K3-CUDA] pinned memory: %.2f GB more refused (%s)\n", bytes / 1e9, cudaGetErrorString(e));
        cudaGetLastError();
        return nullptr;
    }
    return p;
}
extern "C" void k3cu_host_free(void *p) { if (p) cudaFreeHost(p); }
// Host memory the card reaches directly: the engine's step buffers while a prompt step runs on the card
// (kimi_k3.c, K3_PIN_STEP). Registering 473 MB took 2.4 ms on the 4090 machine, unregistering 5.7.
extern "C" int k3cu_host_register(void *p, size_t bytes) {
    if (!ready || failed || !p || !bytes || !on_device()) return 0;
    if (cudaHostRegister(p, bytes, cudaHostRegisterDefault) != cudaSuccess) { cudaGetLastError(); return 0; }
    return 1;
}
extern "C" void k3cu_host_unregister(void *p) {
    if (!ready || !p || !on_device()) return;
    if (cudaHostUnregister(p) != cudaSuccess) cudaGetLastError();
}
// p in registered or cudaHostAlloc'd memory: copies from and to it need no staging and need not hold the host
static int host_pinned(const void *p) {
    cudaPointerAttributes at;
    if (!p || cudaPointerGetAttributes(&at, p) != cudaSuccess) { cudaGetLastError(); return 0; }
    return at.type == cudaMemoryTypeHost;
}

extern "C" int k3cu_exact_eval(int kind, uint32_t first, uint32_t count, uint32_t *out) {
    if (!ready || failed || !out || !count) return 0;
    uint32_t *d = nullptr;
    if (!checked(cudaMalloc(&d, (size_t)count * 4), "exact eval")) return 0;
    k3_exact_kernel<<<(count + 255) / 256, 256>>>(kind, first, count, d);
    int ok = checked(cudaGetLastError(), "exact eval") && checked(cudaMemcpy(out, d, (size_t)count * 4, cudaMemcpyDeviceToHost), "exact eval");
    cudaFree(d);
    return ok;
}

// The synchronous ABI retains its own input. For async submissions
// the single feeder owns both lanes. Each wait captures the previous
// recording before that event can be re-recorded for a new generation.
static uint8_t *tile16_input;
struct K40Lane {
    uint8_t *input, *host;
    cudaEvent_t consumed;
    int used;
};
static K40Lane lane40[2];
static unsigned long long submitted40, bytes40, direct40, staged40;
static double stage_time40;
template<int bits>
__global__ static void unpack_tile16(const uint8_t *src, uint8_t *dst) {
    constexpr int LT=3584, MI=3072, groups=LT*MI/32;
    const int tile=blockIdx.x, down=tile>=2*MI/16;
    const int mat=down?1:2*(tile&1), row=down?tile*16-2*MI:tile/2*16;
    const int ng=(down?MI:LT)/32;
    const uint8_t *t=src+(down?2*groups+row*ng:tile*16*ng)*(128+bits)/8;
    uint8_t *base=dst+mat*groups*17;
    for(int i=threadIdx.x;i<ng*16;i+=blockDim.x){
        const int group=i/16, j=i%16, at=(row+j)*ng+group;
        constexpr int per=8/bits, scale_base=bits==2?119:bits==4?109:0;
        const int packed=t[ng*256+i/per];
        base[groups*16+at]=scale_base+((packed>>((i%per)*bits))&((1<<bits)-1));
        uint32_t lo=0, hi=0;
        #pragma unroll
        for(int k=0;k<4;k++){
            uint32_t q=reinterpret_cast<const uint32_t*>(t)[(group*4+k)*16+j];
            uint32_t a=(q&0x0f0f0f0fu), b=(q>>4)&0x0f0f0f0fu;
            a=(a|(a>>4))&0x00ff00ffu;
            b=(b|(b>>4))&0x00ff00ffu;
            uint32_t x=(a|(a>>8))&65535u, y=(b|(b>>8))&65535u;
            lo|=x<<((k&1)*16); hi|=y<<((k&1)*16);
            if(k&1){
                auto p=reinterpret_cast<uint32_t*>(base)+at*4+k/2;
                p[0]=lo; p[2]=hi; lo=hi=0;
            }
        }
    }
}
static void slots_free() {
    cudaFree(tile16_input); tile16_input=nullptr;
    for(auto &a:lane40){
        if(a.input) cudaFree(a.input);
        if(a.host) cudaFreeHost(a.host);
        if(a.consumed) cudaEventDestroy(a.consumed);
        a={};
    }
    for (int b = 0; b < K3_SLOTS; b++) {
        if(S[b].host_rows) cudaFreeHost(S[b].host_rows);
        S[b].host_rows=nullptr;
        cudaFree(S[b].w); cudaFree(S[b].rows); cudaFree(S[b].gq); cudaFree(S[b].gs);
        S[b].w = nullptr; S[b].rows = nullptr; S[b].gq = nullptr; S[b].gs = nullptr;
    }
    slot_bytes = 0;
}
static size_t smem_gate_up(int LT) { return 512 + (size_t)K3_TP * K3_TO * 4 + (size_t)K3_TP * (LT / 32) * 4 + (size_t)K3_TP * LT; }
static size_t smem_down(int MI) { return 512 + (size_t)K3_TP * (MI / 32) * 4 + (size_t)K3_TP * MI; }

extern "C" int k3cu_moe_begin(const int8_t *zq, const float *zs, int n, int LT, int MI, float b1, float b2,
                              size_t ebytes, const size_t *off, float *Y, int npairs) {
    if (ready && !on_device()) return 0;
    if (!ready || failed || m_on || !zq || !zs || !off || !Y || n < 1 || npairs < 1 ||
        LT < 32 || MI < 32 || LT % 32 || MI % 32 || !ebytes) return 0;
    if (smem_gate_up(LT) > 48 * 1024 || smem_down(MI) > 48 * 1024) return 0;   // K3: 33.8 and 28.2 KiB
    if (ebytes != slot_bytes) {
        slots_free();
        for (int b = 0; b < K3_SLOTS; b++)
            if (!checked(cudaMalloc(&S[b].w, ebytes), "expert slots") ||
                !checked(cudaMalloc(&S[b].rows, (size_t)K3_RCAP * sizeof(int)), "expert slots") ||
                !checked(cudaMalloc(&S[b].gq, (size_t)K3_RCAP * MI), "expert slots") ||
                !checked(cudaMalloc(&S[b].gs, (size_t)K3_RCAP * (MI / 32) * sizeof(float)), "expert slots")) { slots_free(); return 0; }
        slot_bytes = ebytes;
    }
    const size_t zb = (size_t)n * LT, sb = (size_t)n * (LT / 32) * sizeof(float);
    if (zb > zq_cap) { cudaFree(d_zq); d_zq = nullptr; zq_cap = 0; if (!checked(cudaMalloc(&d_zq, zb), "rows")) return 0; zq_cap = zb; }
    if (sb > zs_cap) { cudaFree(d_zs); d_zs = nullptr; zs_cap = 0; if (!checked(cudaMalloc(&d_zs, sb), "rows")) return 0; zs_cap = sb; }
    void *yd = nullptr;
    if (!checked(cudaHostGetDevicePointer(&yd, Y, 0), "outputs (not k3cu_host_alloc's?)") ||
        !checked(cudaMemcpyAsync(d_zq, zq, zb, cudaMemcpyHostToDevice, s_copy), "rows") ||
        !checked(cudaMemcpyAsync(d_zs, zs, sb, cudaMemcpyHostToDevice, s_copy), "rows") ||
        !checked(cudaStreamSynchronize(s_copy), "rows")){
        cudaStreamSynchronize(s_copy);
        return 0;
    }
    m_LT = LT; m_MI = MI; m_n = n; m_b1 = b1; m_b2 = b2; m_ebytes = ebytes;
    memcpy(m_off, off, sizeof m_off);
    m_Ydev = (float *)yd; m_npairs = npairs;
    for (int b = 0; b < K3_SLOTS; b++) S[b].busy = 0;
    m_next = 0; m_nlate = 0; m_on = 1;
    n_steps++;
    return 1;
}

template<int Bits> static int launch40(K3Slot *s,int pr,int pair0){
    const uint8_t *w=s->w;
    const uint8_t *w1p=w+m_off[0], *w1s=w+m_off[1], *w2p=w+(Bits?m_ebytes/136*(128+Bits)/3*2:m_off[2]),
                  *w2s=w+m_off[3], *w3p=w+m_off[4], *w3s=w+m_off[5];
    float *out=m_Ydev+(size_t)pair0*m_LT;
    if (pr >= KE_MINROWS && ke_on<Bits>(m_LT, m_MI)) {
        dim3 t1(m_MI/64,(pr+KE_BR-1)/KE_BR), t2(m_LT/128,(pr+KE_BR-1)/KE_BR);
        k3_gu_t<Bits><<<t1,256,KE_SMEM,s->s>>>(w1p,w1s,w3p,w3s,d_zq,d_zs,s->rows,pr,m_LT,m_MI,m_b1,m_b2,s->gq,s->gs);
        k3_dn_t<Bits><<<t2,256,KE_SMEM,s->s>>>(w2p,w2s,s->gq,s->gs,pr,m_MI,m_LT,out);
        n_ke++;
    }else{
        dim3 g1(m_MI/K3_TO,(pr+K3_TP-1)/K3_TP),g2(m_LT/K3_TO,(pr+K3_TP-1)/K3_TP);
        k3_gate_up<Bits><<<g1,256,smem_gate_up(m_LT),s->s>>>(w1p,w1s,w3p,w3s,d_zq,d_zs,s->rows,pr,m_LT,m_MI,m_b1,m_b2,s->gq,s->gs);
        k3_down<Bits><<<g2,256,smem_down(m_MI),s->s>>>(w2p,w2s,s->gq,s->gs,pr,m_MI,m_LT,out);
    }
    return checked(cudaGetLastError(),"expert kernels");
}

static int reserve40(K3Slot *s){
    if(!s->busy) return 1;
    if(m_nlate>=K3_SLOTS) return 0; // the caller must poll
    double t0=now_s();
    if(!checked(cudaEventSynchronize(s->done),"experts")) return 0;
    t_wait+=now_s()-t0;
    s->busy=0;
    m_late[m_nlate++]=s->tag;
    return 1;
}
// Only the feeder owns m_next. Keep the reservation until the complete
// record is submitted, or until end drains and discards a partial upload.
static struct {
    const uint8_t *source;
    int bits,tag,count;
    size_t lo[5],hi[5],total;
} partial40;
extern "C" int k3cu_moe_piece40(const uint8_t *bytes,size_t off,size_t len,int tag,int bits){
    if(!ready||!on_device()||!m_on||failed||!bytes||(bits!=2&&bits!=4)||
       m_LT!=3584||m_MI!=3072||m_ebytes!=3584*3072/32*51) return 0;
    const size_t size=m_ebytes/136*(128+bits);
    auto &p=partial40;
    if(!len||((off|len)&4095)||off>=size||len>size-off||p.count>=5) return 0;
    if(p.count&&(p.source!=bytes||p.bits!=bits||p.tag!=tag)) return 0;
    for(int i=0;i<p.count;i++) if(p.lo[i]<off+len&&p.hi[i]>off) return 0;
    K3Slot *s=&S[m_next];
    if(!reserve40(s)) return 0;
    double t0=now_s();
    if(!checked(cudaMemcpyAsync(s->w+off,bytes+off,len,cudaMemcpyHostToDevice,s->s),"r40 piece")) return 0;
    t_copy+=now_s()-t0;
    p.source=bytes; p.bits=bits; p.tag=tag; p.total+=len;
    p.lo[p.count]=off; p.hi[p.count++]=off+len;
    return 1;
}
static int submit_expert(const uint8_t *bytes, const int *rows, int r, int pair0, int tag, int tile, int mode=0) {
    if (ready && !on_device()) return 0;
    if (!m_on || failed || !bytes || !rows || r < 1 || pair0 < 0 || r > m_npairs-pair0) return 0;
    for (int i = 0; i < r; i++) if (rows[i] < 0 || rows[i] >= m_n) return 0;
    if(tile){
        constexpr size_t groups=3584*3072/32;
        if(m_LT!=3584 || m_MI!=3072 || m_ebytes!=groups*51) return 0;
        for(int i=0;i<6;i++) if(m_off[i]!=groups*((i/2)*17+(i%2)*16)) return 0;
        if(!mode&&!tile16_input && !checked(cudaMalloc(&tile16_input,m_ebytes),"tile16 input")) return 0;
    }
    const int b = m_next;
    K3Slot *s = &S[b];
    if(!reserve40(s)) return 0;
    double t0 = now_s();
    const size_t h2d=tile ? (m_ebytes/136)*(128+tile) : m_ebytes;
    if(partial40.count&&(mode!=4||partial40.source!=bytes||partial40.tag!=tag||
                         partial40.bits!=tile||partial40.total!=h2d)) return 0;
    if(mode){
        K40Lane &a=lane40[submitted40&1];
        if(!s->host_rows&&!checked(cudaMallocHost(&s->host_rows,K3_RCAP*sizeof(int)),"r40 rows")) return 0;
        if(mode==1&&!a.input&&!checked(cudaMalloc(&a.input,m_ebytes),"r40 lane")) return 0;
        if(mode==3&&!a.host&&!checked(cudaMallocHost(&a.host,m_ebytes),"r40 staging")) return 0;
        if(!a.consumed&&!checked(cudaEventCreateWithFlags(&a.consumed,cudaEventDisableTiming),"r40 consumed")) return 0;
        if(mode==3){
            if(a.used&&!checked(cudaEventSynchronize(a.consumed),"r40 staged input")) return 0;
            const double start=now_s();
            memcpy(a.host,bytes,h2d);
            stage_time40+=now_s()-start; staged40+=h2d;
        }else if(mode==1&&a.used&&!checked(cudaStreamWaitEvent(s_copy,a.consumed,0),"r40 reuse")) return 0;
        cudaStream_t stream=mode==4?s->s:s_copy;
        if(!partial40.count&&!checked(cudaMemcpyAsync(mode==1?a.input:s->w,mode==3?a.host:bytes,h2d,cudaMemcpyHostToDevice,stream),"r40 bytes")) return 0;
        if(mode!=4&&!checked(cudaEventRecord(s->copied,stream),"r40 copied")) return 0;
        if(mode==3&&!checked(cudaEventRecord(a.consumed,stream),"r40 staging free")) return 0;
        if(mode!=4&&!checked(cudaStreamWaitEvent(s->s,s->copied,0),"r40 ready")) return 0;
        if(mode==1){
            constexpr int tiles=(2*3072+3584)/16;
            if(tile==2) unpack_tile16<2><<<tiles,256,0,s->s>>>(a.input,s->w);
            else unpack_tile16<4><<<tiles,256,0,s->s>>>(a.input,s->w);
            if(!checked(cudaGetLastError(),"r40 unpack")||
               !checked(cudaEventRecord(a.consumed,s->s),"r40 lane free")) return 0;
        }else direct40++;
        if(mode==1||mode==3) a.used=1;
        submitted40++; bytes40+=h2d;
    }else{
    if (!checked(cudaMemcpyAsync(tile?tile16_input:s->w, bytes, h2d, cudaMemcpyHostToDevice, s_copy), "expert bytes")) return 0;
    if(tile){
        constexpr int tiles=(2*3072+3584)/16;
        if(tile==2) unpack_tile16<2><<<tiles,256,0,s_copy>>>(tile16_input,s->w);
        else if(tile==4) unpack_tile16<4><<<tiles,256,0,s_copy>>>(tile16_input,s->w);
        else unpack_tile16<8><<<tiles,256,0,s_copy>>>(tile16_input,s->w);
        if(!checked(cudaGetLastError(),"unpack tile16")) return 0;
    }
    if (!checked(cudaEventRecord(e_copied, s_copy), "expert bytes") ||
        !checked(cudaEventSynchronize(e_copied), "expert bytes")) return 0;   // the caller's bytes are free again
    }
    t_copy += now_s() - t0;
    for (int p = 0; p < r; p += K3_RCAP) {
        const int pr = r - p < K3_RCAP ? r - p : K3_RCAP;
        if(mode) memcpy(s->host_rows,rows+p,(size_t)pr*sizeof(int));
        if (!checked(cudaMemcpyAsync(s->rows,mode?s->host_rows:rows+p,(size_t)pr*sizeof(int),cudaMemcpyHostToDevice,s->s),"expert rows")) return 0;
        if(!(mode<2?launch40<0>(s,pr,pair0+p):
             tile==2?launch40<2>(s,pr,pair0+p):launch40<4>(s,pr,pair0+p))) return 0;
        if (p + K3_RCAP < r && !checked(cudaStreamSynchronize(s->s), "expert pieces")) return 0;   // rows' room reused
    }
    if (!checked(cudaEventRecord(s->done, s->s), "experts")) return 0;
    s->busy = 1; s->tag = tag;
    if(partial40.count) partial40={};
    m_next = (b + 1) % K3_SLOTS;
    n_experts++; n_rows += (unsigned long long)r;
    return 1;
}

extern "C" int k3cu_moe_expert(const uint8_t *bytes, const int *rows, int r, int pair0, int tag) {
    return submit_expert(bytes,rows,r,pair0,tag,0);
}
extern "C" int k3cu_moe_tile16(const uint8_t *bytes, const int *rows, int r, int pair0, int tag) {
    return submit_expert(bytes,rows,r,pair0,tag,8);
}
extern "C" int k3cu_moe_scale24(const uint8_t *bytes, const int *rows, int r, int pair0, int tag, int bits) {
    if(bits!=2 && bits!=4) return 0;
    return submit_expert(bytes,rows,r,pair0,tag,bits);
}
extern "C" int k3cu_moe_submit40(const uint8_t *bytes,const int *rows,int r,int pair0,int tag,int bits,int mode){
    if((bits!=2&&bits!=4)||mode<1||mode>4) return 0;
    return submit_expert(bytes,rows,r,pair0,tag,bits,mode);
}
extern "C" int k3cu_moe_poll(int *tags, int cap) {
    if (ready && !on_device()) return -1;
    if (!m_on || failed || !tags) return -1;
    int n = 0;
    while (m_nlate && n < cap) tags[n++] = m_late[--m_nlate];
    for (int b = 0; b < K3_SLOTS && n < cap; b++) {
        if (!S[b].busy) continue;
        cudaError_t e = cudaEventQuery(S[b].done);
        if (e == cudaErrorNotReady) continue;
        if (!checked(e, "experts")) return -1;
        S[b].busy = 0; tags[n++] = S[b].tag;
    }
    return n;
}

// the oldest expert in flight, waited for: 1 (the next poll names it), 0 when none is, -1 on error
extern "C" int k3cu_moe_wait(void) {
    if (ready && !on_device()) return -1;
    if (!m_on || failed) return -1;
    if(m_nlate) return 1;
    for (int k = 0; k < K3_SLOTS; k++) {
        const int b = (m_next + k) % K3_SLOTS;
        if (!S[b].busy) continue;
        return checked(cudaEventSynchronize(S[b].done), "experts") ? 1 : -1;
    }
    return 0;
}

extern "C" int k3cu_moe_end(void) {
    if (ready && !on_device()) return -1;
    if (!m_on) return 0;
    m_on = 0;
    int ok = !failed;
    if(partial40.count){
        if(!checked(cudaStreamSynchronize(S[m_next].s),"r40 discard")) ok=0;
        partial40={};
    }
    // A failed launch may have issued copies or kernels before recording
    // its done event. Drain these too before the CPU fallback reuses Y.
    if(failed){
        cudaStreamSynchronize(s_copy);
        for(auto &s:S) cudaStreamSynchronize(s.s);
    }
    for (int b = 0; b < K3_SLOTS; b++) {
        if (S[b].busy && !checked(cudaEventSynchronize(S[b].done), "experts")) ok = 0;
        S[b].busy = 0;
    }
    m_nlate = 0;
    return ok;
}

// y [S][O] = x [S][I] . W^T in the CPU's arithmetic (fmt 4: int4 groups of gs, scales [O][I/gs];
// fmt 1: int8 rows, a scale each), from host memory to host memory, rows K3_MMROWS at a time.
#define K3_MMROWS 1024
static cudaStream_t s_mm;
static uint8_t *mm_w; static float *mm_s, *mm_x, *mm_y; static size_t mm_wcap, mm_scap, mm_xcap, mm_ycap;
static unsigned long long n_mm, n_mm_rows; static double t_mm;
static int mm_room(void **p, size_t *cap, size_t need) {
    if (need <= *cap) return 1;
    cudaFree(*p); *p = nullptr; *cap = 0;
    if (!checked(cudaMalloc(p, need), "dense buffers")) return 0;
    *cap = need;
    return 1;
}

// ---- a call's rows through the card, the copies beside the kernels ------------------------------------
// From pageable host memory the driver stages every copy and the host waits for each: a prompt step's rows
// went up at 9-11 GB/s and nothing ran beside them (a 5,847-token prompt: 31 s of one stream's 113, of which
// 11 computing). When a call's host rows are registered (k3cu_host_register), they go up and down on a copy
// stream of the call's own while its kernels run on the compute stream: chunk c+1's rows up while chunk c
// computes, chunk c's outputs down after it, each into one of two device buffers. One copy stream for both
// directions: the two at once were slower on the 4090 machine than one after the other (17.5 GB/s together
// against 26.8 one way). The kernels, their inputs and their order are the pageable path's: the same bytes.
// Under WDDM (the 4090 machine, driver 621.14) the copies of every stream run in one queue in the order they
// were queued: a copy waiting for an event, or for kernels before it on its stream, holds up the copies of
// every other stream queued after it until that work is done (docs/experiments/kimi-k31-4090-2026-11-10/
// qblock.cu: 90-104 ms behind a 100 ms kernel instead of 2). So a copy is queued here only once what it needs
// is done, and the host does the waiting; otherwise the shared experts' copies, queued beside the routed
// experts', held theirs.
struct K3Pipe { cudaStream_t cp; cudaEvent_t up[2], comp[2], dn[2]; };
static int pipe_init(K3Pipe *p) {
    if (p->cp) return 1;
    if (!checked(cudaStreamCreateWithFlags(&p->cp, cudaStreamNonBlocking), "copy stream")) return 0;
    for (int i = 0; i < 2; i++)
        if (!checked(cudaEventCreateWithFlags(&p->up[i], cudaEventDisableTiming), "copy events") ||
            !checked(cudaEventCreateWithFlags(&p->comp[i], cudaEventDisableTiming), "copy events") ||
            !checked(cudaEventCreateWithFlags(&p->dn[i], cudaEventDisableTiming), "copy events")) return 0;
    return 1;
}
static unsigned long long n_pipe;   // calls that took the pipe
// n chunks on compute stream st: up(c, cp) copies chunk c's rows into input buffer c & 1; comp(c, b, st) queues
// its kernels from input buffer b into output buffer b; down(c, b, cp) copies its outputs back. Chunks 0 and 1
// go up at once (both buffers free); chunk c+1's kernels are queued (waiting for its rows and, from chunk 2 on,
// for the outputs of chunk c-1, which shared its output buffer, to be down) before the host waits for chunk c's;
// then chunk c's outputs go down and chunk c+2's rows up into the buffer chunk c read. Every copy up() and
// down() make is queued when nothing it waits for is left, so none holds up another stream's (a comp() that
// copies on its compute stream -- the KDA layer's projections the host computed -- queues those behind the
// kernels before them; nothing else copies while the KDA layers run).
template <class Up, class Comp, class Down>
static int pipe_rows(K3Pipe *p, cudaStream_t st, int n, Up up, Comp comp, Down down) {
    auto upq = [&](int c) { return up(c, p->cp) && checked(cudaEventRecord(p->up[c & 1], p->cp), "copies"); };
    auto compq = [&](int c) {
        const int b = c & 1;
        return checked(cudaStreamWaitEvent(st, p->up[b], 0), "copies") &&
               (c < 2 || checked(cudaStreamWaitEvent(st, p->dn[b], 0), "copies")) &&
               comp(c, b, st) && checked(cudaGetLastError(), "kernels") && checked(cudaEventRecord(p->comp[b], st), "copies");
    };
    if (!upq(0) || (n > 1 && !upq(1)) || !compq(0)) return 0;
    for (int c = 0; c < n; c++) {
        const int b = c & 1;
        if (c + 1 < n && !compq(c + 1)) return 0;
        if (!checked(cudaEventSynchronize(p->comp[b]), "copies") ||   // chunk c computed: its buffers are free
            !down(c, b, p->cp) || !checked(cudaEventRecord(p->dn[b], p->cp), "copies") ||
            (c + 2 < n && !upq(c + 2))) return 0;
    }
    n_pipe++;
    return checked(cudaStreamSynchronize(p->cp), "copies");
}
#define K3_PIPE_BYTES (96ll << 20)   // a chunk's rows and outputs, one of the two buffer pairs
extern "C" int k3cu_matmul(int fmt, float *y, const float *x, const void *w, const float *scale,
                           int S, int I, int O, int gs) {
    if (!ready || failed || !y || !x || !w || !scale || S < 1 || I < 8 || O < 1 || !on_device()) return 0;
    if (fmt == 4 ? (gs < 16 || gs % 16 || I % gs || K3_KC % gs) : fmt != 1 || I % 8) return 0;
    double t0 = now_s();
    if (!s_mm && !checked(cudaStreamCreateWithFlags(&s_mm, cudaStreamNonBlocking), "dense stream")) return 0;
    const size_t wb = fmt == 4 ? (size_t)O * (I / 2) : (size_t)O * I, sb = (size_t)O * (fmt == 4 ? I / gs : 1) * sizeof(float);
    if (host_pinned(x) && host_pinned(y)) {   // registered rows: the pipe (mm_x and mm_y the first buffer pair)
        static K3Pipe pm; static float *x1, *y1; static size_t x1c, y1c;
        long long Rl = K3_PIPE_BYTES / (((long long)I + O) * 4);
        if (Rl > K3_MMROWS) Rl = K3_MMROWS;
        if (Rl > S) Rl = S;
        if (Rl < 1) Rl = 1;
        const int R = (int)Rl, n = (S + R - 1) / R;
        float *xb[2], *yb[2];
        if (!pipe_init(&pm) || !mm_room((void **)&mm_w, &mm_wcap, wb) || !mm_room((void **)&mm_s, &mm_scap, sb) ||
            !mm_room((void **)&mm_x, &mm_xcap, (size_t)R * I * 4) || !mm_room((void **)&mm_y, &mm_ycap, (size_t)R * O * 4) ||
            !mm_room((void **)&x1, &x1c, (size_t)R * I * 4) || !mm_room((void **)&y1, &y1c, (size_t)R * O * 4)) return 0;
        xb[0] = mm_x; xb[1] = x1; yb[0] = mm_y; yb[1] = y1;
        if (!checked(cudaMemcpyAsync(mm_w, w, wb, cudaMemcpyHostToDevice, pm.cp), "dense weights") ||
            !checked(cudaMemcpyAsync(mm_s, scale, sb, cudaMemcpyHostToDevice, pm.cp), "dense scales")) return 0;
        auto rows = [&](int c) { return S - c * R < R ? S - c * R : R; };
        if (!pipe_rows(&pm, s_mm, n,
                [&](int c, cudaStream_t cs) {
                    return checked(cudaMemcpyAsync(xb[c & 1], x + (size_t)c * R * I, (size_t)rows(c) * I * 4, cudaMemcpyHostToDevice, cs), "dense rows"); },
                [&](int c, int b, cudaStream_t ks) { k3_dense_launch(fmt, mm_w, mm_s, xb[b], rows(c), I, O, gs, yb[b], ks); return 1; },
                [&](int c, int b, cudaStream_t cs) {
                    return checked(cudaMemcpyAsync(y + (size_t)c * R * O, yb[b], (size_t)rows(c) * O * 4, cudaMemcpyDeviceToHost, cs), "dense outputs"); }))
            return 0;
        n_mm++; n_mm_rows += (unsigned long long)S; t_mm += now_s() - t0;
        return 1;
    }
    const int R = S < K3_MMROWS ? S : K3_MMROWS;
    if (!mm_room((void **)&mm_w, &mm_wcap, wb) || !mm_room((void **)&mm_s, &mm_scap, sb) ||
        !mm_room((void **)&mm_x, &mm_xcap, (size_t)R * I * sizeof(float)) ||
        !mm_room((void **)&mm_y, &mm_ycap, (size_t)R * O * sizeof(float))) return 0;
    if (!checked(cudaMemcpyAsync(mm_w, w, wb, cudaMemcpyHostToDevice, s_mm), "dense weights") ||
        !checked(cudaMemcpyAsync(mm_s, scale, sb, cudaMemcpyHostToDevice, s_mm), "dense scales")) return 0;
    for (int s0 = 0; s0 < S; s0 += R) {
        const int r = S - s0 < R ? S - s0 : R;
        if (!checked(cudaMemcpyAsync(mm_x, x + (size_t)s0 * I, (size_t)r * I * sizeof(float), cudaMemcpyHostToDevice, s_mm), "dense rows")) return 0;
        k3_dense_launch(fmt, mm_w, mm_s, mm_x, r, I, O, gs, mm_y, s_mm);
        if (!checked(cudaGetLastError(), "dense kernel") ||
            !checked(cudaMemcpyAsync(y + (size_t)s0 * O, mm_y, (size_t)r * O * sizeof(float), cudaMemcpyDeviceToHost, s_mm), "dense outputs")) return 0;
    }
    if (!checked(cudaStreamSynchronize(s_mm), "dense")) return 0;
    n_mm++; n_mm_rows += (unsigned long long)S; t_mm += now_s() - t0;
    return 1;
}

// The buffers of the layer calls that never run at once (the MLA core, the KDA layer: the engine's
// one thread, each call done when it returns): one device allocation carved per call, as large as
// the largest call has needed, so the KDA layer's pieces take no memory past what the MLA core
// already held (about 460 MB; the card has 2-2.5 GiB beside the resident matrices).
static char *ar_mem; static size_t ar_cap;
extern "C" size_t k3cu_trim40(void){
    if(!ready||failed||m_on||!on_device()||!ar_mem||ar_cap<(128u<<20)) return 0;
    // At most 512 MiB of KV mirrors plus the existing 512 MiB reserve.
    // This arena holds only temporaries, carved anew on each call.
    const size_t available=k3cu_free_bytes();
    if(!available||available>=(1024u<<20)) return 0;
    size_t bytes=ar_cap;
    if(!checked(cudaFree(ar_mem),"release prompt scratch")) return 0;
    ar_mem=nullptr; ar_cap=0;
    return bytes;
}
static int ar_carve(void **const *ptr, const size_t *bytes, int n) {
    size_t tot = 0;
    for (int i = 0; i < n; i++) tot += (bytes[i] + 255) & ~(size_t)255;
    if (tot > ar_cap) {
        cudaFree(ar_mem); ar_mem = nullptr; ar_cap = 0;
        if (!checked(cudaMalloc(&ar_mem, tot), "layer buffers")) return 0;
        ar_cap = tot;
    }
    size_t at = 0;
    for (int i = 0; i < n; i++) { *ptr[i] = ar_mem + at; at += (bytes[i] + 255) & ~(size_t)255; }
    return 1;
}

// k3cu_matmul's arithmetic on coli_cuda.dll's copy of a matrix (backend_cuda_k3.h), host memory in and
// out, through the layer calls' buffers: rows K3_MMROWS at a time, fewer where a piece's rows and
// outputs would pass K3_MMBYTES (the head's 163,840 outputs).
#define K3_MMBYTES (256ll << 20)
static unsigned long long n_mmd, n_mmd_rows; static double t_mmd;
extern "C" int k3cu_matmul_dev(int fmt, float *y, const float *x, const void *w, const float *scale,
                               int S, int I, int O, int gs) {
    if (!ready || failed || !y || !x || !w || !scale || S < 1 || I < 8 || O < 1 || !on_device()) return 0;
    if (fmt == 4 ? (gs < 16 || gs % 16 || I % gs || K3_KC % gs) : fmt != 1 || I % 8) return 0;
    double t0 = now_s();
    if (!s_mm && !checked(cudaStreamCreateWithFlags(&s_mm, cudaStreamNonBlocking), "dense stream")) return 0;
    if (host_pinned(x) && host_pinned(y)) {   // registered rows: the pipe, two buffer pairs in K3_MMBYTES
        static K3Pipe pmd;
        long long Rl = K3_MMBYTES / 2 / (((long long)I + O) * 4);
        if (Rl > K3_MMROWS) Rl = K3_MMROWS;
        if (Rl > S) Rl = S;
        if (Rl < 1) Rl = 1;
        const int R = (int)Rl, n = (S + R - 1) / R;
        float *xb[2], *yb[2];
        void **const kp[4] = {(void **)&xb[0], (void **)&xb[1], (void **)&yb[0], (void **)&yb[1]};
        const size_t kb[4] = {(size_t)R * I * 4, (size_t)R * I * 4, (size_t)R * O * 4, (size_t)R * O * 4};
        if (!pipe_init(&pmd) || !ar_carve(kp, kb, 4)) return 0;
        auto rows = [&](int c) { return S - c * R < R ? S - c * R : R; };
        if (!pipe_rows(&pmd, s_mm, n,
                [&](int c, cudaStream_t cs) {
                    return checked(cudaMemcpyAsync(xb[c & 1], x + (size_t)c * R * I, (size_t)rows(c) * I * 4, cudaMemcpyHostToDevice, cs), "dense rows"); },
                [&](int c, int b, cudaStream_t ks) {
                    k3_dense_launch(fmt, static_cast<const uint8_t *>(w), scale, xb[b], rows(c), I, O, gs, yb[b], ks, 1); return 1; },
                [&](int c, int b, cudaStream_t cs) {
                    return checked(cudaMemcpyAsync(y + (size_t)c * R * O, yb[b], (size_t)rows(c) * O * 4, cudaMemcpyDeviceToHost, cs), "dense outputs"); }))
            return 0;
        n_mmd++; n_mmd_rows += (unsigned long long)S; t_mmd += now_s() - t0;
        return 1;
    }
    long long R = K3_MMBYTES / (((long long)I + O) * 4);
    if (R > K3_MMROWS) R = K3_MMROWS;
    if (R > S) R = S;
    if (R < 1) R = 1;
    float *dx, *dy;
    void **const kp[2] = {(void **)&dx, (void **)&dy};
    const size_t kb[2] = {(size_t)R * I * 4, (size_t)R * O * 4};
    if (!ar_carve(kp, kb, 2)) return 0;
    for (int s0 = 0; s0 < S; s0 += (int)R) {
        const int r = S - s0 < R ? S - s0 : (int)R;
        if (!checked(cudaMemcpyAsync(dx, x + (size_t)s0 * I, (size_t)r * I * 4, cudaMemcpyHostToDevice, s_mm), "dense rows")) return 0;
        k3_dense_launch(fmt, static_cast<const uint8_t *>(w), scale, dx, r, I, O, gs, dy, s_mm, 1);
        if (!checked(cudaGetLastError(), "dense kernel") ||
            !checked(cudaMemcpyAsync(y + (size_t)s0 * O, dy, (size_t)r * O * 4, cudaMemcpyDeviceToHost, s_mm), "dense outputs")) return 0;
    }
    if (!checked(cudaStreamSynchronize(s_mm), "dense")) return 0;
    n_mmd++; n_mmd_rows += (unsigned long long)S; t_mmd += now_s() - t0;
    return 1;
}

// A prompt step's MLA attention core (k3cu_mla, backend_cuda_k3.h): the step's rows in chunks of
// at most ML_ROWS whose scores fit in ML_SCORES bytes (the card has 2-2.5 GiB beside the resident
// matrices), each chunk's positions up to its own last row's. A chunk's q and gate rows go up on
// the copy stream into one of two buffers while the chunk before computes, and its outputs come
// down while the next one does.
#define ML_ROWS 256
#define ML_SCORES (128ll << 20)
static cudaStream_t s_mla, s_mlc; static cudaEvent_t ml_up[2], ml_done[2];
static float *ml_LR, *ml_s, *ml_Q, *ml_S, *ml_pm, *ml_sm, *ml_cl, *ml_qv[2], *ml_gv[2], *ml_ctx[2]; static int8_t *ml_w;
static unsigned long long n_mla, n_mla_rows; static double t_mla;
static int ml_ld(long long n) { return (int)((n + MG_K - 1) / MG_K * MG_K); }   // a chunk's score rows' stride
static int ml_chunk(long long first, int n, int H) {   // the rows of the chunk from position first on, at most n
    int r = n < ML_ROWS ? n : ML_ROWS;
    while (r > 1 && (long long)r * H * ml_ld(first + r) * 4 > ML_SCORES) r = r * 7 / 8;
    return r;
}
// K > 0 (k3cu_mla_sel): the rows past K positions go over their lists of K, the rows before them as
// k3cu_mla's. ml_next: the rows of the chunk at row c0 and whether it is a list chunk.
static int ml_sel_rows(int n, int H, int K) {
    int r = n < ML_ROWS ? n : ML_ROWS;
    while (r > 1 && (long long)r * H * ml_ld(K) * 4 > ML_SCORES) r = r * 7 / 8;
    return r;
}
static int ml_next(int pos0, int c0, int C, int H, int K, int *sel) {
    *sel = K > 0 && pos0 + c0 + 1 > K;
    if (*sel) return ml_sel_rows(C - c0, H, K);
    int r = ml_chunk(pos0 + c0, C - c0, H);
    if (K > 0 && pos0 + c0 + r > K) r = K - (pos0 + c0);   // up to the first row that selects
    return r;
}
// the largest chunk's rows, scores and score blocks' maxima over a step of C rows from pos0
static void ml_plan(int pos0, int C, int H, int K, size_t *rmax, size_t *smax, size_t *pmax) {
    *rmax = *smax = *pmax = 1;
    for (int c0 = 0, r, sel; c0 < C; c0 += r) {
        r = ml_next(pos0, c0, C, H, K, &sel);
        const long long n = sel ? K : pos0 + c0 + r;
        const size_t s = (size_t)r * H * ml_ld(n), p = (size_t)r * H * ((n + MG_T - 1) / MG_T);
        if ((size_t)r > *rmax) *rmax = (size_t)r;
        if (s > *smax) *smax = s;
        if (p > *pmax) *pmax = p;
    }
}
static int ml_streams(void) {
    if (!s_mla && (!checked(cudaStreamCreateWithFlags(&s_mla, cudaStreamNonBlocking), "attention stream") ||
                   !checked(cudaStreamCreateWithFlags(&s_mlc, cudaStreamNonBlocking), "attention stream"))) return 0;
    for (int b = 0; b < 2; b++)
        if (!ml_up[b] && (!checked(cudaEventCreateWithFlags(&ml_up[b], cudaEventDisableTiming), "attention events") ||
                          !checked(cudaEventCreateWithFlags(&ml_done[b], cudaEventDisableTiming), "attention events"))) return 0;
    return 1;
}
// a chunk's core on st: rows of q [rows][H][qn+qr] and gate [rows][H][vh] at positions first.., the
// cache LR [first+rows][kvl+qr] -> ctx [rows][H][vh]
static void ml_core(const float *LR, const int8_t *w, const float *s, float *Q, float *S, float *pm, float *sm, float *cl,
                    const float *qv, const float *gv, float *ctx, int rows, int first, int H, int qn, int qr, int vh, int kvl,
                    float scale, cudaStream_t st, const uint32_t *msk = nullptr, int mw = 0) {
    const int M = rows * H, Nc = first + rows, KD = kvl + qr, ldS = ml_ld(Nc), ldp = (Nc + MG_T - 1) / MG_T;
    const unsigned rt = (unsigned)((rows + MG_T - 1) / MG_T), mt = (unsigned)((M + MG_T - 1) / MG_T);
    const unsigned it = (unsigned)((kvl + MG_T - 1) / MG_T), dt = (unsigned)((vh + MG_T - 1) / MG_T);
    k3_mla_q<<<dim3(it, rt, (unsigned)H), 256, 0, st>>>(qv, rows, H, qn, qr, vh, kvl, w, s, Q);
    k3_mla_scores<<<dim3((unsigned)ldp, mt), 256, 0, st>>>(Q, LR, M, Nc, KD, H, first, scale, S, ldS, pm, ldp, msk, mw);
    k3_mla_soft<<<(unsigned)((M + MS_R - 1) / MS_R), 256, 0, st>>>(S, ldS, pm, ldp, M, H, first, 0, sm);
    k3_mla_clat<<<dim3(it, mt), 256, 0, st>>>(S, ldS, sm, LR, M, Nc, KD, kvl, H, first, cl);
    k3_mla_out<<<dim3(dt, rt, (unsigned)H), 256, 0, st>>>(cl, gv, rows, H, qn, vh, kvl, w, s, ctx);
}
// a list chunk's core on st: the rows' masks [rows][mw] -> their lists, then the kernels over the lists
static void ml_core_sel(const float *LR, const int8_t *w, const float *s, float *Q, float *S, float *pm, float *sm, float *cl,
                        const float *qv, const float *gv, float *ctx, int rows, int first, int H, int qn, int qr, int vh,
                        int kvl, float scale, cudaStream_t st, const uint32_t *msk, int mw, int K, int *idx, int *cnt) {
    const int M = rows * H, KD = kvl + qr, ldK = ml_ld(K), ldp = (K + MG_T - 1) / MG_T;
    const unsigned rt = (unsigned)((rows + MG_T - 1) / MG_T);
    const unsigned it = (unsigned)((kvl + MG_T - 1) / MG_T), dt = (unsigned)((vh + MG_T - 1) / MG_T);
    k3_sel_list<<<(unsigned)((rows + 255) / 256), 256, 0, st>>>(msk, mw, rows, first, K, ldK, idx, cnt);
    k3_mla_q<<<dim3(it, rt, (unsigned)H), 256, 0, st>>>(qv, rows, H, qn, qr, vh, kvl, w, s, Q);
    k3_mla_scores_sel<<<dim3((unsigned)ldp, (unsigned)rows), 256, 0, st>>>(Q, LR, idx, cnt, ldK, H, KD, scale, S, ldK, pm, ldp);
    k3_mla_soft<<<(unsigned)((M + MS_R - 1) / MS_R), 256, 0, st>>>(S, ldK, pm, ldp, M, H, first, K, sm);
    k3_mla_clat_sel<<<dim3(it, (unsigned)rows), 256, 0, st>>>(S, ldK, sm, LR, idx, cnt, ldK, H, KD, kvl, cl);
    k3_mla_out<<<dim3(dt, rt, (unsigned)H), 256, 0, st>>>(cl, gv, rows, H, qn, vh, kvl, w, s, ctx);
}
static uint32_t *ml_mk[2]; static unsigned long long n_mlm; // the masks' chunks; steps masked (K3.1)
static int *ml_idx, *ml_cnt; static unsigned long long n_mls, n_mls_rows;   // a list chunk's lists; steps and rows over lists
static int ml_attn(const float *Lc, const float *Rc, int N, int pos0, int C, const float *qv, const float *gv,
                   const int8_t *kvb, const float *kvbs, int H, int qn, int qr, int vh, int kvl, float scale,
                   const uint32_t *mask, int mw, int K, float *ctx) {
    if (!ready || failed || !Lc || !qv || !gv || !kvb || !kvbs || !ctx || C < 1 || N != pos0 + C || H < 1 ||
        kvl < 8 || kvl % MG_K || qn < MG_K || qn % MG_K || qr % MG_K || vh < 1 || (qr && !Rc) ||
        (mask && mw < (N + 31) / 32) || (K > 0 && (!mask || H > MG_T)) || !on_device()) return 0;
    double t0 = now_s();
    const int qh = qn + qr, KD = kvl + qr, O = H * (qn + vh);
    if (!ml_streams()) return 0;
    size_t rmax, smax, pmax;
    ml_plan(pos0, C, H, K, &rmax, &smax, &pmax);
    void **const mp[17] = {(void **)&ml_LR, (void **)&ml_w, (void **)&ml_s, (void **)&ml_Q, (void **)&ml_S, (void **)&ml_pm,
                           (void **)&ml_sm, (void **)&ml_cl, (void **)&ml_qv[0], (void **)&ml_qv[1], (void **)&ml_gv[0],
                           (void **)&ml_gv[1], (void **)&ml_ctx[0], (void **)&ml_mk[0], (void **)&ml_mk[1],
                           (void **)&ml_idx, (void **)&ml_cnt};
    const size_t mkb = mask ? rmax * (size_t)mw * 4 : 0;
    const size_t mb[17] = {(size_t)N * KD * 4, (size_t)O * kvl, (size_t)O * 4, rmax * H * KD * 4, smax * 4, pmax * 4, rmax * H * 4,
                           rmax * H * kvl * 4, rmax * H * qh * 4, rmax * H * qh * 4, rmax * H * vh * 4, rmax * H * vh * 4,
                           2 * rmax * H * vh * 4, mkb, mkb, K > 0 ? rmax * (size_t)ml_ld(K) * 4 : 0, K > 0 ? rmax * 4 : 0};
    if (!ar_carve(mp, mb, 17)) return 0;
    ml_ctx[1] = ml_ctx[0] + rmax * H * vh;
    cudaStream_t st = s_mla, sc = s_mlc;
    if (!checked(cudaMemcpy2DAsync(ml_LR, (size_t)KD * 4, Lc, (size_t)kvl * 4, (size_t)kvl * 4, (size_t)N, cudaMemcpyHostToDevice, st), "attention cache") ||
        (qr && !checked(cudaMemcpy2DAsync(ml_LR + kvl, (size_t)KD * 4, Rc, (size_t)qr * 4, (size_t)qr * 4, (size_t)N, cudaMemcpyHostToDevice, st), "attention cache")) ||
        !checked(cudaMemcpyAsync(ml_w, kvb, (size_t)O * kvl, cudaMemcpyHostToDevice, st), "kv_b") ||
        !checked(cudaMemcpyAsync(ml_s, kvbs, (size_t)O * 4, cudaMemcpyHostToDevice, st), "kv_b")) return 0;
    int pc0 = 0, prows = 0, b = 0;   // the chunk before, its outputs still on the card
    unsigned long long lrows = 0;
    for (int c0 = 0, rows, sel; c0 < C; c0 += rows, b ^= 1) {
        rows = ml_next(pos0, c0, C, H, K, &sel);
        const int M = rows * H;
        const int masked = mask && (K <= 0 || sel);   // the chunk reads its rows' masks (k3cu_mla_sel's rows before K: none)
        // buffer b's last chunk is done and its outputs down: the host waited for them
        if (!checked(cudaMemcpyAsync(ml_qv[b], qv + (size_t)c0 * H * qh, (size_t)M * qh * 4, cudaMemcpyHostToDevice, sc), "attention rows") ||
            !checked(cudaMemcpyAsync(ml_gv[b], gv + (size_t)c0 * H * vh, (size_t)M * vh * 4, cudaMemcpyHostToDevice, sc), "attention rows") ||
            (masked && !checked(cudaMemcpyAsync(ml_mk[b], mask + (size_t)c0 * mw, (size_t)rows * mw * 4, cudaMemcpyHostToDevice, sc),
                                "attention mask")) ||
            !checked(cudaEventRecord(ml_up[b], sc), "attention rows") || !checked(cudaStreamWaitEvent(st, ml_up[b], 0), "attention rows"))
            return 0;
        if (sel) {
            ml_core_sel(ml_LR, ml_w, ml_s, ml_Q, ml_S, ml_pm, ml_sm, ml_cl, ml_qv[b], ml_gv[b], ml_ctx[b], rows, pos0 + c0, H, qn,
                        qr, vh, kvl, scale, st, ml_mk[b], mw, K, ml_idx, ml_cnt);
            lrows += (unsigned long long)rows;
        } else
        ml_core(ml_LR, ml_w, ml_s, ml_Q, ml_S, ml_pm, ml_sm, ml_cl, ml_qv[b], ml_gv[b], ml_ctx[b], rows, pos0 + c0, H, qn, qr, vh,
                kvl, scale, st, masked ? ml_mk[b] : nullptr, mw);
        if (!checked(cudaGetLastError(), "attention kernels") || !checked(cudaEventRecord(ml_done[b], st), "attention kernels")) return 0;
        if (prows && (!checked(cudaStreamWaitEvent(sc, ml_done[b ^ 1], 0), "attention outputs") ||
                      !checked(cudaMemcpyAsync(ctx + (size_t)pc0 * H * vh, ml_ctx[b ^ 1], (size_t)prows * H * vh * 4,
                                               cudaMemcpyDeviceToHost, sc), "attention outputs"))) return 0;
        pc0 = c0; prows = rows;
    }
    if (!checked(cudaStreamWaitEvent(sc, ml_done[b ^ 1], 0), "attention outputs") ||
        !checked(cudaMemcpyAsync(ctx + (size_t)pc0 * H * vh, ml_ctx[b ^ 1], (size_t)prows * H * vh * 4, cudaMemcpyDeviceToHost, sc),
                 "attention outputs") ||
        !checked(cudaStreamSynchronize(sc), "attention") || !checked(cudaStreamSynchronize(st), "attention")) return 0;
    n_mla++; n_mla_rows += (unsigned long long)C; t_mla += now_s() - t0;
    if (mask) n_mlm++;
    if (lrows) { n_mls++; n_mls_rows += lrows; }
    return 1;
}
extern "C" int k3cu_mla(const float *Lc, const float *Rc, int N, int pos0, int C, const float *qv, const float *gv,
                        const int8_t *kvb, const float *kvbs, int H, int qn, int qr, int vh, int kvl, float scale,
                        float *ctx) {
    return ml_attn(Lc, Rc, N, pos0, C, qv, gv, kvb, kvbs, H, qn, qr, vh, kvl, scale, nullptr, 0, 0, ctx);
}
extern "C" int k3cu_mla_mask(const float *Lc, const float *Rc, int N, int pos0, int C, const float *qv, const float *gv,
                             const int8_t *kvb, const float *kvbs, int H, int qn, int qr, int vh, int kvl, float scale,
                             const uint32_t *mask, int mw, float *ctx) {
    if (!mask) return 0;
    return ml_attn(Lc, Rc, N, pos0, C, qv, gv, kvb, kvbs, H, qn, qr, vh, kvl, scale, mask, mw, 0, ctx);
}
extern "C" int k3cu_mla_sel(const float *Lc, const float *Rc, int N, int pos0, int C, const float *qv, const float *gv,
                            const int8_t *kvb, const float *kvbs, int H, int qn, int qr, int vh, int kvl, float scale,
                            const uint32_t *mask, int mw, int K, float *ctx) {
    if (!mask || K < 1) return 0;
    return ml_attn(Lc, Rc, N, pos0, C, qv, gv, kvb, kvbs, H, qn, qr, vh, kvl, scale, mask, mw, K, ctx);
}

// ---- Kimi K3.1's lightning indexer for a prompt step (k3cu_dsa_mask, backend_cuda_k3.h) ------------
// The kernels are in backend_cuda_k3_dsa.cuh, which tools/check_k3_dsa_kernels.cpp also runs on the
// CPU (a thread a CUDA thread) against kimi_k3.c's k3_dsa_scores and k3_dsa_pick.
#include "backend_cuda_k3_dsa.cuh"
static unsigned long long n_dsa, n_dsa_rows; static double t_dsa;
extern "C" int k3cu_dsa_mask(const float *Ic, int N, int pos0, int C, const float *q, const float *w, int nh, int hd,
                             int K, uint32_t *mask, int mw) {
    if (!ready || failed || !Ic || !q || !w || !mask || C < 1 || N != pos0 + C || nh < 1 || hd < 1 || hd > DS_HD || K < 1 ||
        mw < (N + 31) / 32 || !on_device()) return 0;
    const int r0 = K > pos0 ? K - pos0 : 0;   // the first row past K positions; q and w hold rows r0..C-1
    if (r0 >= C) return 1;
    double t0 = now_s();
    if (!ml_streams()) return 0;
    const int R = C - r0;
    const long long ldS = ((long long)N + 3) / 4 * 4;
    int rmax = R < 1024 ? R : 1024;
    while (rmax > 32 && (long long)rmax * ldS * 4 > (256ll << 20)) rmax /= 2;
    float *dK, *dq, *dw, *dS; uint32_t *dM;
    void **mp[5] = {(void **)&dK, (void **)&dq, (void **)&dw, (void **)&dS, (void **)&dM};
    const size_t mb[5] = {(size_t)N * hd * 4, (size_t)rmax * nh * hd * 4, (size_t)rmax * nh * 4, (size_t)rmax * ldS * 4,
                          (size_t)rmax * mw * 4};
    if (!ar_carve(mp, mb, 5)) return 0;
    cudaStream_t st = s_mla;
    if (!checked(cudaMemcpyAsync(dK, Ic, (size_t)N * hd * 4, cudaMemcpyHostToDevice, st), "index keys")) return 0;
    for (int c0 = 0; c0 < R; c0 += rmax) {
        const int rows = R - c0 < rmax ? R - c0 : rmax, first = pos0 + r0 + c0, Nc = first + rows;
        if (!checked(cudaMemcpyAsync(dq, q + (size_t)c0 * nh * hd, (size_t)rows * nh * hd * 4, cudaMemcpyHostToDevice, st), "index queries") ||
            !checked(cudaMemcpyAsync(dw, w + (size_t)c0 * nh, (size_t)rows * nh * 4, cudaMemcpyHostToDevice, st), "index weights")) return 0;
        k3_dsa_scores<<<dim3((unsigned)((Nc + DS_T - 1) / DS_T), (unsigned)((rows + DS_R - 1) / DS_R)), 256, 0, st>>>(
            dK, dq, dw, rows, first, nh, hd, dS, (int)ldS);
        k3_dsa_pick<<<(unsigned)rows, 256, 0, st>>>(dS, (int)ldS, first, K, dM, mw);
        if (!checked(cudaGetLastError(), "index kernels") ||
            !checked(cudaMemcpyAsync(mask + (size_t)(r0 + c0) * mw, dM, (size_t)rows * mw * 4, cudaMemcpyDeviceToHost, st), "index mask") ||
            !checked(cudaStreamSynchronize(st), "index")) return 0;
    }
    n_dsa++; n_dsa_rows += (unsigned long long)R; t_dsa += now_s() - t0;
    return 1;
}

// sco [C][E] = the rows x [C][D] against the bf16 router w [E][D], k3_router_scores's bytes
static float *rt_x, *rt_s; static uint16_t *rt_w; static size_t rt_xc, rt_sc, rt_wc;
static unsigned long long n_rt; static double t_rt;
extern "C" int k3cu_router(float *sco, const float *x, const uint16_t *w, int C, int D, int E) {
    if (!ready || failed || !sco || !x || !w || C < 1 || E < 1 || D < 32 || D % 32 || !on_device()) return 0;
    double t0 = now_s();
    if (!s_mm && !checked(cudaStreamCreateWithFlags(&s_mm, cudaStreamNonBlocking), "dense stream")) return 0;
    if (host_pinned(x) && host_pinned(sco)) {   // registered rows: the pipe, 2,048 rows a chunk
        static K3Pipe prt; static float *x1, *s1; static size_t x1c, s1c;
        const int R = C < 2048 ? C : 2048, n = (C + R - 1) / R;
        float *xb[2], *sb2[2];
        if (!pipe_init(&prt) || !mm_room((void **)&rt_x, &rt_xc, (size_t)R * D * 4) || !mm_room((void **)&rt_s, &rt_sc, (size_t)R * E * 4) ||
            !mm_room((void **)&x1, &x1c, (size_t)R * D * 4) || !mm_room((void **)&s1, &s1c, (size_t)R * E * 4) ||
            !mm_room((void **)&rt_w, &rt_wc, (size_t)E * D * 2) ||
            !checked(cudaMemcpyAsync(rt_w, w, (size_t)E * D * 2, cudaMemcpyHostToDevice, prt.cp), "router")) return 0;
        xb[0] = rt_x; xb[1] = x1; sb2[0] = rt_s; sb2[1] = s1;
        auto rows = [&](int c) { return C - c * R < R ? C - c * R : R; };
        if (!pipe_rows(&prt, s_mm, n,
                [&](int c, cudaStream_t cs) {
                    return checked(cudaMemcpyAsync(xb[c & 1], x + (size_t)c * R * D, (size_t)rows(c) * D * 4, cudaMemcpyHostToDevice, cs), "router rows"); },
                [&](int c, int b, cudaStream_t ks) {
                    k3_lanes32<uint16_t><<<dim3((unsigned)((E + 7) / 8), (unsigned)((rows(c) + K3R_RT - 1) / K3R_RT)), 256, 0, ks>>>(rt_w, xb[b], rows(c), D, E, sb2[b]);
                    return 1; },
                [&](int c, int b, cudaStream_t cs) {
                    return checked(cudaMemcpyAsync(sco + (size_t)c * R * E, sb2[b], (size_t)rows(c) * E * 4, cudaMemcpyDeviceToHost, cs), "router scores"); }))
            return 0;
        n_rt++; t_rt += now_s() - t0;
        return 1;
    }
    if (!mm_room((void **)&rt_x, &rt_xc, (size_t)C * D * 4) || !mm_room((void **)&rt_s, &rt_sc, (size_t)C * E * 4) ||
        !mm_room((void **)&rt_w, &rt_wc, (size_t)E * D * 2)) return 0;
    dim3 g((unsigned)((E + 7) / 8), (unsigned)((C + K3R_RT - 1) / K3R_RT));
    if (!checked(cudaMemcpyAsync(rt_w, w, (size_t)E * D * 2, cudaMemcpyHostToDevice, s_mm), "router") ||
        !checked(cudaMemcpyAsync(rt_x, x, (size_t)C * D * 4, cudaMemcpyHostToDevice, s_mm), "router rows")) return 0;
    k3_lanes32<uint16_t><<<g, 256, 0, s_mm>>>(rt_w, rt_x, C, D, E, rt_s);
    if (!checked(cudaGetLastError(), "router kernel") ||
        !checked(cudaMemcpyAsync(sco, rt_s, (size_t)C * E * 4, cudaMemcpyDeviceToHost, s_mm), "router scores") ||
        !checked(cudaStreamSynchronize(s_mm), "router")) return 0;
    n_rt++; t_rt += now_s() - t0;
    return 1;
}

// The shared experts of a prompt step: sd [S][D] = down(situ(gate x, up x)), every matrix int4
// groups (matmul_i4_grouped's arithmetic), SiTU situf_'s; rows K3_MMROWS at a time.
__global__ void k3_situ_rows(float *__restrict__ g, const float *__restrict__ u, size_t n, float b1, float b2) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = k3d_situ(g[i], u[i], b1, b2);
}
// A decode block has at most eight rows (one token and seven drafts).
// Use a private stream and pinned staging. Neither the input nor the
// caller's result buffer is touched by DMA after the caller returns.
static struct {
    cudaStream_t stream;
    float *host, *mem;
    size_t host_cap, mem_cap, bytes;
    int busy, disabled;
} dec_sh;
extern "C" int k3cu_shared_available(void) {
    return ready && !failed && !dec_sh.disabled;
}
static int dec_sh_disable(cudaError_t e) {
    if (dec_sh.stream) cudaStreamSynchronize(dec_sh.stream);
    dec_sh.busy = 0;
    dec_sh.disabled = 1;
    fprintf(stderr, "[K3-CUDA] shared decode disabled: %s\n", cudaGetErrorString(e));
    cudaGetLastError();
    return 0;
}
extern "C" int k3cu_shared_submit(const K3cuShared *j, const float *x) {
    if (!k3cu_shared_available() || dec_sh.busy || !j || !x || !on_device()) return 0;
    const int r = j->rows, D = j->D, I = j->I;
    if (r < 1 || r > 8 || D < 16 || I < 16 || D > 65536 || I > 65536) return 0;
    for (int k = 0; k < 3; k++) {
        int gs = j->gs[k];
        if (!j->w[k] || !j->s[k] || gs < 16 || gs % 16 || K3_KC % gs || (k == 2 ? I : D) % gs) return 0;
    }
    const size_t nd = (size_t)r * D, ni = (size_t)r * I;
    const size_t bytes = nd * sizeof(float), total = (nd + 2 * ni) * sizeof(float);
    cudaError_t e;
    if (!dec_sh.stream && (e = cudaStreamCreateWithFlags(&dec_sh.stream, cudaStreamNonBlocking)) != cudaSuccess)
        return dec_sh_disable(e);
    if (bytes > dec_sh.host_cap) {
        if (dec_sh.host) cudaFreeHost(dec_sh.host);
        dec_sh.host = nullptr;
        if ((e = cudaMallocHost(&dec_sh.host, bytes)) != cudaSuccess) return dec_sh_disable(e);
        dec_sh.host_cap = bytes;
    }
    if (total > dec_sh.mem_cap) {
        if (dec_sh.mem) cudaFree(dec_sh.mem);
        dec_sh.mem = nullptr;
        if ((e = cudaMalloc(&dec_sh.mem, total)) != cudaSuccess) return dec_sh_disable(e);
        dec_sh.mem_cap = total;
    }
    const cudaStream_t st = dec_sh.stream;
    float *in = dec_sh.mem, *g = in + nd, *u = g + ni;
    memcpy(dec_sh.host, x, bytes);
    if ((e = cudaMemcpyAsync(in, dec_sh.host, bytes, cudaMemcpyHostToDevice, st)) != cudaSuccess)
        return dec_sh_disable(e);
    for (int k = 0; k < 2; k++)
        k3_dense_launch(4, static_cast<const uint8_t *>(j->w[k]), j->s[k], in, r, D, I, j->gs[k], k ? u : g, st, 1);
    k3_situ_rows<<<(unsigned)((ni + 255) / 256), 256, 0, st>>>(g, u, ni, j->b1, j->b2);
    k3_dense_launch(4, static_cast<const uint8_t *>(j->w[2]), j->s[2], g, r, I, D, j->gs[2], in, st, 1);
    if ((e = cudaGetLastError()) != cudaSuccess ||
        (e = cudaMemcpyAsync(dec_sh.host, in, bytes, cudaMemcpyDeviceToHost, st)) != cudaSuccess)
        return dec_sh_disable(e);
    // Flush WDDM's command batch so the GPU starts while the CPU is busy.
    e = cudaStreamQuery(st);
    if (e != cudaSuccess && e != cudaErrorNotReady) return dec_sh_disable(e);
    dec_sh.bytes = bytes;
    dec_sh.busy = 1;
    return 1;
}
extern "C" int k3cu_shared_finish(float *sd) {
    if (!dec_sh.busy) return 0;
    cudaError_t e = cudaStreamSynchronize(dec_sh.stream);
    if (e != cudaSuccess) return dec_sh_disable(e);
    dec_sh.busy = 0;
    if (!sd) return 0;
    memcpy(sd, dec_sh.host, dec_sh.bytes);
    return 1;
}
static uint8_t *sh_w[3]; static float *sh_s[3], *sh_x, *sh_g, *sh_u, *sh_y;
static size_t sh_wc[3], sh_sc[3], sh_xc, sh_gc, sh_uc, sh_yc;
static unsigned long long n_sh; static double t_sh;
static int shared_prompt(float *sd, const float *x, int S, int D, int I, const uint8_t *gq, const float *gs,
                           const uint8_t *uq, const float *us, int ggs, const uint8_t *dq, const float *ds, int dgs,
                           float b1, float b2, int resident) {
    if (!ready || failed || !sd || !x || !gq || !uq || !dq || !gs || !us || !ds || S < 1 || !on_device()) return 0;
    if (ggs < 16 || ggs % 16 || D % ggs || K3_KC % ggs || dgs < 16 || dgs % 16 || I % dgs || K3_KC % dgs) return 0;
    double t0 = now_s();
    if (!s_mm && !checked(cudaStreamCreateWithFlags(&s_mm, cudaStreamNonBlocking), "dense stream")) return 0;
    const int R = S < K3_MMROWS ? S : K3_MMROWS;
    const size_t wb[3] = {(size_t)I * (D / 2), (size_t)I * (D / 2), (size_t)D * (I / 2)};
    const size_t sb[3] = {(size_t)I * (D / ggs) * 4, (size_t)I * (D / ggs) * 4, (size_t)D * (I / dgs) * 4};
    const uint8_t *wq[3] = {gq, uq, dq}; const float *ws[3] = {gs, us, ds};
    const int piped = host_pinned(x) && host_pinned(sd);
    static K3Pipe psh; static cudaStream_t s_sh;
    if (piped && ((!s_sh && !checked(cudaStreamCreateWithFlags(&s_sh, cudaStreamNonBlocking), "shared stream")) || !pipe_init(&psh))) return 0;
    // the weights up on the stream the rows take: the pipe's copy stream (its chunks' kernels wait for their
    // rows, queued behind the weights), s_mm otherwise
    cudaStream_t ws_st = piped ? psh.cp : s_mm;
    if(!resident) for (int k = 0; k < 3; k++){
        if (!mm_room((void **)&sh_w[k], &sh_wc[k], wb[k]) || !mm_room((void **)&sh_s[k], &sh_sc[k], sb[k]) ||
            !checked(cudaMemcpyAsync(sh_w[k], wq[k], wb[k], cudaMemcpyHostToDevice, ws_st), "shared weights") ||
            !checked(cudaMemcpyAsync(sh_s[k], ws[k], sb[k], cudaMemcpyHostToDevice, ws_st), "shared scales")) return 0;
        wq[k]=sh_w[k]; ws[k]=sh_s[k];
    }
    if (!mm_room((void **)&sh_x, &sh_xc, (size_t)R * D * 4) || !mm_room((void **)&sh_g, &sh_gc, (size_t)R * I * 4) ||
        !mm_room((void **)&sh_u, &sh_uc, (size_t)R * I * 4) || !mm_room((void **)&sh_y, &sh_yc, (size_t)R * D * 4)) return 0;
    if (piped) {
        // registered rows: the pipe, on a compute stream of its own (the engine runs this beside its own calls)
        static float *x1, *y1; static size_t x1c, y1c;
        if (!mm_room((void **)&x1, &x1c, (size_t)R * D * 4) || !mm_room((void **)&y1, &y1c, (size_t)R * D * 4)) return 0;
        float *xb[2] = {sh_x, x1}, *yb[2] = {sh_y, y1};
        const int n = (S + R - 1) / R;
        auto rows = [&](int c) { return S - c * R < R ? S - c * R : R; };
        if (!pipe_rows(&psh, s_sh, n,
                [&](int c, cudaStream_t cs) {
                    return checked(cudaMemcpyAsync(xb[c & 1], x + (size_t)c * R * D, (size_t)rows(c) * D * 4, cudaMemcpyHostToDevice, cs), "shared rows"); },
                [&](int c, int b, cudaStream_t ks) {
                    const int r = rows(c); const size_t nn = (size_t)r * I;
                    k3_dense_launch(4, wq[0], ws[0], xb[b], r, D, I, ggs, sh_g, ks, resident);
                    k3_dense_launch(4, wq[1], ws[1], xb[b], r, D, I, ggs, sh_u, ks, resident);
                    k3_situ_rows<<<(unsigned)((nn + 255) / 256), 256, 0, ks>>>(sh_g, sh_u, nn, b1, b2);
                    k3_dense_launch(4, wq[2], ws[2], sh_g, r, I, D, dgs, yb[b], ks, resident);
                    return 1; },
                [&](int c, int b, cudaStream_t cs) {
                    return checked(cudaMemcpyAsync(sd + (size_t)c * R * D, yb[b], (size_t)rows(c) * D * 4, cudaMemcpyDeviceToHost, cs), "shared outputs"); }))
            return 0;
        n_sh++; t_sh += now_s() - t0;
        return 1;
    }
    for (int s0 = 0; s0 < S; s0 += R) {
        const int r = S - s0 < R ? S - s0 : R;
        const size_t n = (size_t)r * I;
        if (!checked(cudaMemcpyAsync(sh_x, x + (size_t)s0 * D, (size_t)r * D * 4, cudaMemcpyHostToDevice, s_mm), "shared rows")) return 0;
        k3_dense_launch(4, wq[0], ws[0], sh_x, r, D, I, ggs, sh_g, s_mm, resident);
        k3_dense_launch(4, wq[1], ws[1], sh_x, r, D, I, ggs, sh_u, s_mm, resident);
        k3_situ_rows<<<(unsigned)((n + 255) / 256), 256, 0, s_mm>>>(sh_g, sh_u, n, b1, b2);
        k3_dense_launch(4, wq[2], ws[2], sh_g, r, I, D, dgs, sh_y, s_mm, resident);
        // the kernels done before the outputs' copy is queued: queued behind them, it would hold up the
        // copies the engine's other threads queue meanwhile (the routed experts', beside these)
        if (!checked(cudaGetLastError(), "shared kernels") || !checked(cudaStreamSynchronize(s_mm), "shared") ||
            !checked(cudaMemcpyAsync(sd + (size_t)s0 * D, sh_y, (size_t)r * D * 4, cudaMemcpyDeviceToHost, s_mm), "shared outputs")) return 0;
    }
    if (!checked(cudaStreamSynchronize(s_mm), "shared")) return 0;
    n_sh++; t_sh += now_s() - t0;
    return 1;
}

extern "C" int k3cu_shared(float *sd,const float *x,int S,int D,int I,const uint8_t *gq,const float *gs,
                           const uint8_t *uq,const float *us,int ggs,const uint8_t *dq,const float *ds,int dgs,float b1,float b2){
    return shared_prompt(sd,x,S,D,I,gq,gs,uq,us,ggs,dq,ds,dgs,b1,b2,0);
}
extern "C" int k3cu_shared_prompt40(const K3cuShared *j,const float *x,float *sd){
    if(!j||j->D!=7168||j->I!=6144||j->gs[0]!=j->gs[1]||j->rows<32||j->rows>1048576) return 0;
    return shared_prompt(sd,x,j->rows,j->D,j->I,(const uint8_t*)j->w[0],j->s[0],(const uint8_t*)j->w[1],
                         j->s[1],j->gs[0],(const uint8_t*)j->w[2],j->s[2],j->gs[2],j->b1,j->b2,1);
}

// ---- a prompt step's KDA layer (k3cu_kda): kda_forward's by-step path to the bit ---------------
// The conv: channel d of q, k or v (c = which P + d) keeps the window of its K latest inputs (the
// step's before it in win, [3][P][K]); a row shifts it and takes the row's input, its K taps fused
// into +0 in order, then SiLU as exp_f8's path computes it, x / (1 + exp_f(-x)). In place; the
// window goes back to win.
template <int K>
__global__ void __launch_bounds__(256) k3_kda_conv(float *__restrict__ q, float *__restrict__ k, float *__restrict__ v,
                                                   float *__restrict__ win, const float *__restrict__ taps, int R, int P) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 3 * P) return;
    const int which = c / P, d = c - which * P;
    float *val = (which == 0 ? q : which == 1 ? k : v) + d;
    float w[K], tp[K];
#pragma unroll
    for (int j = 0; j < K; j++) { w[j] = win[(size_t)c * K + j]; tp[j] = taps[(size_t)c * K + j]; }
    for (int t = 0; t < R; t++) {
#pragma unroll
        for (int j = 0; j < K - 1; j++) w[j] = w[j + 1];
        w[K - 1] = val[(size_t)t * P];
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < K; j++) acc = __fmaf_rn(tp[j], w[j], acc);
        val[(size_t)t * P] = __fdiv_rn(acc, __fadd_rn(1.0f, k3d_expf(-acc)));
    }
#pragma unroll
    for (int j = 0; j < K; j++) win[(size_t)c * K + j] = w[j];
}
// A head's row (i = t H + h): the squares of q and of k rounded and added in order from 0 (GCC's
// in-order reduction of k3_kda_head's loop), 1 / sqrt(sum + 1e-6); beta = sigmoidf_(b).
__global__ void k3_kda_norms(const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ b,
                             int n, int hd, float *__restrict__ rq, float *__restrict__ rk, float *__restrict__ beta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float *qh = q + (size_t)i * hd, *kh = k + (size_t)i * hd;
    float sq = 0.0f, sk = 0.0f;
    for (int e = 0; e < hd; e++) {
        sq = __fadd_rn(sq, __fmul_rn(qh[e], qh[e]));
        sk = __fadd_rn(sk, __fmul_rn(kh[e], kh[e]));
    }
    rq[i] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(sq, 1e-6f)));
    rk[i] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(sk, 1e-6f)));
    beta[i] = __fdiv_rn(1.0f, __fadd_rn(1.0f, k3d_expf(-b[i])));
}
// In place: q (q r_q) qscale, k r_k, and the decay alpha = exp_f(lb / (1 + exp_f(-(A_h (graw + dt)))))
// in g (k3_kda_head's exp_f8 loop)
__global__ void k3_kda_prep(float *__restrict__ q, float *__restrict__ k, float *__restrict__ g,
                            const float *__restrict__ rq, const float *__restrict__ rk, const float *__restrict__ A,
                            const float *__restrict__ dt, size_t n, int H, int hd, float qscale, float lb) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t th = i / hd;
    const int h = (int)(th % H), p = (int)(i % ((size_t)H * hd));
    q[i] = __fmul_rn(__fmul_rn(q[i], rq[th]), qscale);
    k[i] = __fmul_rn(k[i], rk[th]);
    const float z = __fadd_rn(g[i], dt[p]);
    const float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, k3d_expf(-__fmul_rn(A[h], z))));
    g[i] = k3d_expf(__fmul_rn(lb, s));
}
// The recurrence: block h, thread j owns column j of the head's state S [HD][HD] in registers. A row:
// row kk times alpha[kk], kS fusing k[kk] times it in kk's order from 0; vt = (v - kS) beta; row kk
// plus k[kk] vt fused, oh fusing q[kk] times it in kk's order from 0 (k3_kda_head's two sweeps).
// oh replaces v. The rows' q, k and alpha come KR_T at a time through shared memory.
#define KR_T 8
template <int HD, bool LOG = false>
__global__ void __launch_bounds__(HD) k3_kda_rec(float *__restrict__ state, const float *__restrict__ qn,
                                                 const float *__restrict__ kn, const float *__restrict__ al,
                                                 float *__restrict__ v, const float *__restrict__ beta, int R, int H,
                                                 float *history = nullptr, float *next = nullptr) {
    __shared__ __align__(16) float sq[KR_T][HD], sk[KR_T][HD], sa[KR_T][HD];
    __shared__ float sb[KR_T];
    const int h = blockIdx.x, j = threadIdx.x, P = H * HD;
    float *S = state + (size_t)h * HD * HD + j;
    float s[HD];
#pragma unroll
    for (int kk = 0; kk < HD; kk++) s[kk] = S[(size_t)kk * HD];
    for (int t0 = 0; t0 < R; t0 += KR_T) {
        const int n = R - t0 < KR_T ? R - t0 : KR_T;
        __syncthreads();
        for (int tt = 0; tt < n; tt++) {
            const size_t src = (size_t)(t0 + tt) * P + (size_t)h * HD + j;
            sq[tt][j] = qn[src]; sk[tt][j] = kn[src]; sa[tt][j] = al[src];
        }
        if (j < n) sb[j] = beta[(size_t)(t0 + j) * H + h];
        __syncthreads();
        for (int tt = 0; tt < n; tt++) {
            float kS = 0.0f;
#pragma unroll
            for (int kk = 0; kk < HD; kk++) { s[kk] = __fmul_rn(s[kk], sa[tt][kk]); kS = __fmaf_rn(sk[tt][kk], s[kk], kS); }
            const size_t iv = (size_t)(t0 + tt) * P + (size_t)h * HD + j;
            const float vt = __fmul_rn(__fsub_rn(v[iv], kS), sb[tt]);
            if (LOG) {
                history[iv] = sa[tt][j];
                history[iv + R * P] = sk[tt][j];
                history[iv + 2 * R * P] = vt;
            }
            float oh = 0.0f;
#pragma unroll
            for (int kk = 0; kk < HD; kk++) { s[kk] = __fmaf_rn(sk[tt][kk], vt, s[kk]); oh = __fmaf_rn(sq[tt][kk], s[kk], oh); }
            v[iv] = oh;
        }
    }
#pragma unroll
    for (int kk = 0; kk < HD; kk++) {
        if (LOG) next[((size_t)h * HD + kk) * HD + j] = s[kk];
        else S[(size_t)kk * HD] = s[kk];
    }
}
// A head's row: 1 / sqrtf((float)(sum of oh^2 in double, in order) / hd) + eps) (the per-head RMSNorm)
__global__ void k3_kda_rms(const float *__restrict__ oh, int n, int hd, float eps, float *__restrict__ rr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float *o = oh + (size_t)i * hd;
    double ms = 0.0;
    for (int e = 0; e < hd; e++) { const double d = (double)o[e]; ms = __dadd_rn(ms, __dmul_rn(d, d)); }
    rr[i] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__double2float_rn(__ddiv_rn(ms, (double)hd)), eps)));
}
// In place in g: ((oh r) onw) sigmoidf_(g), the gated heads o_proj takes
__global__ void k3_kda_gate(const float *__restrict__ oh, float *__restrict__ g, const float *__restrict__ rr,
                            const float *__restrict__ onw, size_t n, int hd) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sg = __fdiv_rn(1.0f, __fadd_rn(1.0f, k3d_expf(-g[i])));
    g[i] = __fmul_rn(__fmul_rn(__fmul_rn(oh[i], rr[i / hd]), onw[i % hd]), sg);
}

#define KD_ROWS 512   // rows a piece (K3_GPU_KDA_ROWS)
static cudaStream_t s_kda;
static unsigned long long n_kda, n_kda_rows; static double t_kda;
static int kd_rows(void) {
    static int r = -1;
    if (r < 0) { const char *e = getenv("K3_GPU_KDA_ROWS"); r = e && atoi(e) > 0 ? atoi(e) : KD_ROWS; r = (r + 7) / 8 * 8; }
    return r;
}
// the shapes k3_dense_launch takes: int4 in groups of 16 to K3_KC, int8 rows of a multiple of 8
static int kd_shape_ok(int fmt, int I, int gs) {
    return fmt == 4 ? gs >= 16 && !(gs % 16) && !(I % gs) && !(K3_KC % gs) : fmt == 1 && I >= 8 && !(I % 8);
}
// a projection on coli_cuda.dll's copy, in the CPU's arithmetic (its int4 nibbles flipped back)
static int kd_dev_ok(const K3cuProj *p, int I, int O) { return p->w && p->s && O > 0 && kd_shape_ok(p->fmt, I, p->gs); }
static void kd_mm(const K3cuProj *p, float *y, const float *x, int r, int I, int O, cudaStream_t st) {
    k3_dense_launch(p->fmt, static_cast<const uint8_t *>(p->w), p->s, x, r, I, O, p->gs, y, st, 1);
}
template <int HD>
static void kd_rec(float *st8, const float *q, const float *k, const float *a, float *v, const float *b, int r, int H, cudaStream_t s) {
    k3_kda_rec<HD><<<H, HD, 0, s>>>(st8, q, k, a, v, b, r, H);
}
static int kd_conv(int K, float *q, float *k, float *v, float *win, const float *taps, int r, int P, cudaStream_t st) {
    const unsigned g = (unsigned)((3 * P + 255) / 256);
    switch (K) {
    case 1: k3_kda_conv<1><<<g, 256, 0, st>>>(q, k, v, win, taps, r, P); return 1;
    case 2: k3_kda_conv<2><<<g, 256, 0, st>>>(q, k, v, win, taps, r, P); return 1;
    case 3: k3_kda_conv<3><<<g, 256, 0, st>>>(q, k, v, win, taps, r, P); return 1;
    case 4: k3_kda_conv<4><<<g, 256, 0, st>>>(q, k, v, win, taps, r, P); return 1;
    case 5: k3_kda_conv<5><<<g, 256, 0, st>>>(q, k, v, win, taps, r, P); return 1;
    case 6: k3_kda_conv<6><<<g, 256, 0, st>>>(q, k, v, win, taps, r, P); return 1;
    case 7: k3_kda_conv<7><<<g, 256, 0, st>>>(q, k, v, win, taps, r, P); return 1;
    }
    return 0;
}
extern "C" int k3cu_kda(const K3cuKda *a, const float *x, float *out) {
    if (!ready || failed || !a || !x || !on_device()) return 0;
    const int C = a->C, D = a->D, H = a->H, hd = a->hd, K = a->K, P = H * hd;
    if (C < 1 || D < 1 || H < 1 || K < 1 || K > 7 || !(hd == 16 || hd == 32 || hd == 64 || hd == 128) ||
        !a->fa || !a->fb || !a->bp || !a->A || !a->dt || !a->onw || !a->state) return 0;
    const K3cuProj *pr[4] = {&a->q, &a->k, &a->v, &a->g};
    for (int i = 0; i < 4; i++)
        if (pr[i]->w ? !kd_dev_ok(pr[i], D, P) : !pr[i]->y) return 0;
    if (a->o.w ? !kd_dev_ok(&a->o, P, D) || !out : !a->o.y) return 0;
    for (int w = 0; w < 3; w++) if (!a->taps[w] || !a->win[w]) return 0;
    double t0 = now_s();
    if (!s_kda && !checked(cudaStreamCreateWithFlags(&s_kda, cudaStreamNonBlocking), "KDA stream")) return 0;
    cudaStream_t st = s_kda;
    const int R = C < kd_rows() ? C : kd_rows();
    const size_t PK = (size_t)P * K;
    // the layer's constants: fa, fb, bp, A, dt, onw, the q, k, v taps; its state: S, the q, k, v windows
    const size_t nfa = (size_t)hd * D, nfb = (size_t)P * hd, nbp = (size_t)H * D;
    const size_t ncon = nfa + nfb + nbp + H + P + hd + 3 * PK, nst = (size_t)H * hd * hd + 3 * PK;
    float *dx, *dq, *dk, *dv, *da, *dc, *ds, *dsm, *dx1 = nullptr;
    // registered rows with the output on the card: the rows up and the output down on the pipe (dx and dx1)
    const int piped = a->o.w && out && host_pinned(x) && host_pinned(out);
    void **const kp[9] = {(void **)&dx, (void **)&dq, (void **)&dk, (void **)&dv, (void **)&da, (void **)&dc, (void **)&ds,
                          (void **)&dsm, (void **)&dx1};
    const size_t kb[9] = {(size_t)R * D * 4, (size_t)R * P * 4, (size_t)R * P * 4, (size_t)R * P * 4, (size_t)R * P * 4,
                          ncon * 4, nst * 4, ((size_t)R * hd + 4 * (size_t)R * H) * 4, (size_t)R * D * 4};
    if (!ar_carve(kp, kb, piped ? 9 : 8)) return 0;
    float *cfa = dc, *cfb = cfa + nfa, *cbp = cfb + nfb, *cA = cbp + nbp, *cdt = cA + H, *conw = cdt + P, *ctap = conw + hd;
    float *sS = ds, *swin = ds + (size_t)H * hd * hd;
    float *t1 = dsm, *br = t1 + (size_t)R * hd, *rq = br + (size_t)R * H, *rk = rq + (size_t)R * H, *be = rk + (size_t)R * H;
    const struct { float *d; const float *h; size_t n; } up[10] = {
        {cfa, a->fa, nfa}, {cfb, a->fb, nfb}, {cbp, a->bp, nbp}, {cA, a->A, (size_t)H}, {cdt, a->dt, (size_t)P},
        {conw, a->onw, (size_t)hd}, {ctap, a->taps[0], PK}, {ctap + PK, a->taps[1], PK}, {ctap + 2 * PK, a->taps[2], PK},
        {sS, a->state, (size_t)H * hd * hd}};
    for (int i = 0; i < 10; i++)
        if (!checked(cudaMemcpyAsync(up[i].d, up[i].h, up[i].n * 4, cudaMemcpyHostToDevice, st), "KDA constants")) return 0;
    for (int w = 0; w < 3; w++)
        if (!checked(cudaMemcpyAsync(swin + w * PK, a->win[w], PK * 4, cudaMemcpyHostToDevice, st), "KDA windows")) return 0;
    float *dqkv[3] = {dq, dk, dv};
    if (piped) {
        static K3Pipe pkd;
        if (!pipe_init(&pkd)) return 0;
        float *xb[2] = {dx, dx1};
        const int n = (C + R - 1) / R;
        auto rows = [&](int c) { return C - c * R < R ? C - c * R : R; };
        if (!pipe_rows(&pkd, st, n,
                [&](int c, cudaStream_t cs) {
                    return checked(cudaMemcpyAsync(xb[c & 1], x + (size_t)c * R * D, (size_t)rows(c) * D * 4, cudaMemcpyHostToDevice, cs), "KDA rows"); },
                [&](int c, int b, cudaStream_t ks) {
                    const int s0 = c * R, r = rows(c);
                    float *dxb = xb[b];
                    const size_t rp = (size_t)r * P;
                    const unsigned grh = (unsigned)((r * H + 255) / 256), grp = (unsigned)((rp + 255) / 256);
                    for (int i = 0; i < 3; i++) {
                        if (pr[i]->w) kd_mm(pr[i], dqkv[i], dxb, r, D, P, ks);
                        else if (!checked(cudaMemcpyAsync(dqkv[i], pr[i]->y + (size_t)s0 * P, rp * 4, cudaMemcpyHostToDevice, ks), "KDA projections")) return 0;
                    }
                    kd_conv(K, dq, dk, dv, swin, ctap, r, P, ks);
                    k3_lanes32<float><<<dim3((unsigned)((hd + 7) / 8), (unsigned)((r + K3R_RT - 1) / K3R_RT)), 256, 0, ks>>>(cfa, dxb, r, D, hd, t1);
                    k3_lanes32<float><<<dim3((unsigned)((P + 7) / 8), (unsigned)((r + K3R_RT - 1) / K3R_RT)), 256, 0, ks>>>(cfb, t1, r, hd, P, da);
                    k3_lanes32<float><<<dim3((unsigned)((H + 7) / 8), (unsigned)((r + K3R_RT - 1) / K3R_RT)), 256, 0, ks>>>(cbp, dxb, r, D, H, br);
                    k3_kda_norms<<<grh, 256, 0, ks>>>(dq, dk, br, r * H, hd, rq, rk, be);
                    k3_kda_prep<<<grp, 256, 0, ks>>>(dq, dk, da, rq, rk, cA, cdt, rp, H, hd, a->qscale, a->gate_lb);
                    if (hd == 128) kd_rec<128>(sS, dq, dk, da, dv, be, r, H, ks);
                    else if (hd == 64) kd_rec<64>(sS, dq, dk, da, dv, be, r, H, ks);
                    else if (hd == 32) kd_rec<32>(sS, dq, dk, da, dv, be, r, H, ks);
                    else kd_rec<16>(sS, dq, dk, da, dv, be, r, H, ks);
                    k3_kda_rms<<<grh, 256, 0, ks>>>(dv, r * H, hd, a->eps, rq);
                    if (a->g.w) kd_mm(&a->g, dk, dxb, r, D, P, ks);
                    else if (!checked(cudaMemcpyAsync(dk, a->g.y + (size_t)s0 * P, rp * 4, cudaMemcpyHostToDevice, ks), "KDA gate")) return 0;
                    k3_kda_gate<<<grp, 256, 0, ks>>>(dv, dk, rq, conw, rp, hd);
                    kd_mm(&a->o, dxb, dk, r, P, D, ks);   // the output over the rows it came from
                    return 1; },
                [&](int c, int b, cudaStream_t cs) {
                    return checked(cudaMemcpyAsync(out + (size_t)c * R * D, xb[b], (size_t)rows(c) * D * 4, cudaMemcpyDeviceToHost, cs), "KDA output"); }))
            return 0;
    }
    for (int s0 = 0; s0 < C && !piped; s0 += R) {
        const int r = C - s0 < R ? C - s0 : R;
        const size_t rp = (size_t)r * P;
        const unsigned grh = (unsigned)((r * H + 255) / 256), grp = (unsigned)((rp + 255) / 256);
        if (!checked(cudaMemcpyAsync(dx, x + (size_t)s0 * D, (size_t)r * D * 4, cudaMemcpyHostToDevice, st), "KDA rows")) return 0;
        for (int i = 0; i < 3; i++) {
            if (pr[i]->w) kd_mm(pr[i], dqkv[i], dx, r, D, P, st);
            else if (!checked(cudaMemcpyAsync(dqkv[i], pr[i]->y + (size_t)s0 * P, rp * 4, cudaMemcpyHostToDevice, st), "KDA projections")) return 0;
        }
        kd_conv(K, dq, dk, dv, swin, ctap, r, P, st);
        k3_lanes32<float><<<dim3((unsigned)((hd + 7) / 8), (unsigned)((r + K3R_RT - 1) / K3R_RT)), 256, 0, st>>>(cfa, dx, r, D, hd, t1);
        k3_lanes32<float><<<dim3((unsigned)((P + 7) / 8), (unsigned)((r + K3R_RT - 1) / K3R_RT)), 256, 0, st>>>(cfb, t1, r, hd, P, da);
        k3_lanes32<float><<<dim3((unsigned)((H + 7) / 8), (unsigned)((r + K3R_RT - 1) / K3R_RT)), 256, 0, st>>>(cbp, dx, r, D, H, br);
        k3_kda_norms<<<grh, 256, 0, st>>>(dq, dk, br, r * H, hd, rq, rk, be);
        k3_kda_prep<<<grp, 256, 0, st>>>(dq, dk, da, rq, rk, cA, cdt, rp, H, hd, a->qscale, a->gate_lb);
        if (hd == 128) kd_rec<128>(sS, dq, dk, da, dv, be, r, H, st);
        else if (hd == 64) kd_rec<64>(sS, dq, dk, da, dv, be, r, H, st);
        else if (hd == 32) kd_rec<32>(sS, dq, dk, da, dv, be, r, H, st);
        else kd_rec<16>(sS, dq, dk, da, dv, be, r, H, st);
        k3_kda_rms<<<grh, 256, 0, st>>>(dv, r * H, hd, a->eps, rq);
        if (a->g.w) kd_mm(&a->g, dk, dx, r, D, P, st);
        else if (!checked(cudaMemcpyAsync(dk, a->g.y + (size_t)s0 * P, rp * 4, cudaMemcpyHostToDevice, st), "KDA gate")) return 0;
        k3_kda_gate<<<grp, 256, 0, st>>>(dv, dk, rq, conw, rp, hd);
        if (!checked(cudaGetLastError(), "KDA kernels")) return 0;
        if (a->o.w) {
            kd_mm(&a->o, dx, dk, r, P, D, st);
            if (!checked(cudaGetLastError(), "KDA output") ||
                !checked(cudaMemcpyAsync(out + (size_t)s0 * D, dx, (size_t)r * D * 4, cudaMemcpyDeviceToHost, st), "KDA output")) return 0;
        } else if (!checked(cudaMemcpyAsync(a->o.y + (size_t)s0 * P, dk, rp * 4, cudaMemcpyDeviceToHost, st), "KDA heads")) return 0;
    }
    if (!checked(cudaStreamSynchronize(st), "KDA")) return 0;   // every piece done: the host state may change now
    if (!checked(cudaMemcpyAsync(a->state, sS, (size_t)H * hd * hd * 4, cudaMemcpyDeviceToHost, st), "KDA state")) return 0;
    for (int w = 0; w < 3; w++)
        if (!checked(cudaMemcpyAsync(a->win[w], swin + w * PK, PK * 4, cudaMemcpyDeviceToHost, st), "KDA windows")) return 0;
    if (!checked(cudaStreamSynchronize(st), "KDA")) return 0;
    n_kda++; n_kda_rows += (unsigned long long)C; t_kda += now_s() - t0;
    return 1;
}

// ---- a prompt step's gated MLA layer whole (k3cu_mla_layer, backend_cuda_k3.h) -----------------------
// rmsnorm_ of every row (n columns, rows ld apart) into y (ldy apart; in place allowed): the squares
// summed in double in order (each product exact), 1 / sqrtf((float)(sum / n) + eps), then (x r) w
__global__ void k3_rms_rows(const float *x, int n, int ld, const float *__restrict__ w, float eps, float *y, int ldy) {
    __shared__ float rs;
    const float *xr = x + (size_t)blockIdx.x * ld;
    if (threadIdx.x == 0) {
        double ms = 0.0;
        for (int i = 0; i < n; i++) { const double d = (double)xr[i]; ms = __dadd_rn(ms, __dmul_rn(d, d)); }
        rs = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__double2float_rn(__ddiv_rn(ms, (double)n)), eps)));
    }
    __syncthreads();
    const float r = rs;
    float *yr = y + (size_t)blockIdx.x * ldy;
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = __fmul_rn(__fmul_rn(xr[i], r), w[i]);
}
// a layer's matrix, in the CPU's arithmetic (k3cu_matmul's kernels): coli_cuda.dll's copy or the host's
// weights, uploaded once a step
static int ml_mat_ok(const K3cuMat *m, int I, int O) {
    return (m->w ? m->s != nullptr : m->hw && m->hs) && O > 0 && kd_shape_ok(m->fmt, I, m->gs);
}
static size_t ml_wbytes(const K3cuMat *m, int I, int O) { return m->w ? 0 : m->fmt == 4 ? (size_t)O * (I / 2) : (size_t)O * I; }
static size_t ml_sbytes(const K3cuMat *m, int I, int O) { return m->w ? 0 : (size_t)O * (m->fmt == 4 ? I / m->gs : 1) * 4; }
static void ml_mm(const K3cuMat *m, const uint8_t *dw, const float *ds, float *y, const float *x, int r, int I, int O,
                  cudaStream_t st) {
    if (m->w) k3_dense_launch(m->fmt, static_cast<const uint8_t *>(m->w), m->s, x, r, I, O, m->gs, y, st, 1);
    else k3_dense_launch(m->fmt, dw, ds, x, r, I, O, m->gs, y, st);
}
// a chunk's outputs and cache rows down to the host once its kernels are done (the host waits: pageable memory)
static int ml_down(const K3cuMlaLayer *a, float *out, const float *LR, const float *dout, cudaEvent_t done, int c0, int rows) {
    const int D = a->D, kvl = a->kvl, qr = a->qr, KD = kvl + qr, first = a->pos0 + c0;
    cudaStream_t sc = s_mlc;
    return checked(cudaStreamWaitEvent(sc, done, 0), "MLA outputs") &&
           checked(cudaMemcpyAsync(out + (size_t)c0 * D, dout, (size_t)rows * D * 4, cudaMemcpyDeviceToHost, sc), "MLA outputs") &&
           checked(cudaMemcpy2DAsync(a->Lc + (size_t)first * kvl, (size_t)kvl * 4, LR + (size_t)first * KD, (size_t)KD * 4,
                                     (size_t)kvl * 4, (size_t)rows, cudaMemcpyDeviceToHost, sc), "MLA cache") &&
           (!qr || checked(cudaMemcpy2DAsync(a->Rc + (size_t)first * qr, (size_t)qr * 4, LR + (size_t)first * KD + kvl,
                                             (size_t)KD * 4, (size_t)qr * 4, (size_t)rows, cudaMemcpyDeviceToHost, sc), "MLA cache"));
}
static unsigned long long n_mll, n_mll_rows; static double t_mll;
extern "C" int k3cu_mla_layer(const K3cuMlaLayer *a, const float *x, float *out) {
    if (!ready || failed || !a || !x || !out || !on_device()) return 0;
    const int C = a->C, D = a->D, H = a->H, qn = a->qn, qr = a->qr, vh = a->vh, kvl = a->kvl, ql = a->ql, pos0 = a->pos0;
    const int qh = qn + qr, KD = kvl + qr, OQ = H * qh, P = H * vh, OK = H * (qn + vh), N = pos0 + C;
    const K3cuMat *mats[5] = {&a->qa, &a->qb, &a->kva, &a->g, &a->o};
    const int mI[5] = {D, ql, D, D, P}, mO[5] = {ql, OQ, KD, P, D};
    if (C < 1 || D < 8 || H < 1 || pos0 < 0 || kvl < 8 || kvl % MG_K || qn < MG_K || qn % MG_K || qr % MG_K || vh < 1 ||
        ql < 8 || !a->qa_ln || !a->kva_ln || !a->kvb || !a->kvbs || !a->Lc || (qr && !a->Rc)) return 0;
    for (int i = 0; i < 5; i++) if (!ml_mat_ok(mats[i], mI[i], mO[i])) return 0;
    double t0 = now_s();
    if (!ml_streams()) return 0;
    size_t rmax, smax, pmax;
    ml_plan(pos0, C, H, 0, &rmax, &smax, &pmax);
    uint8_t *dw[5]; float *dsc[5];
    float *LR, *ks, *ln, *dx[2], *dqa, *dqv, *dckv, *dgv, *dctx, *dout[2], *Q, *S, *pm, *sm, *cl;
    int8_t *kw;
    void **mp[32]; size_t mb[32]; int nb = 0;
#define ML_BUF(p, b) (mp[nb] = (void **)&(p), mb[nb++] = (b))
    ML_BUF(LR, (size_t)N * KD * 4); ML_BUF(kw, (size_t)OK * kvl); ML_BUF(ks, (size_t)OK * 4); ML_BUF(ln, (size_t)(ql + kvl) * 4);
    for (int i = 0; i < 5; i++) { ML_BUF(dw[i], ml_wbytes(mats[i], mI[i], mO[i])); ML_BUF(dsc[i], ml_sbytes(mats[i], mI[i], mO[i])); }
    ML_BUF(dx[0], rmax * D * 4); ML_BUF(dx[1], rmax * D * 4); ML_BUF(dqa, rmax * ql * 4);
    ML_BUF(dqv, rmax * OQ * 4); ML_BUF(dckv, rmax * KD * 4); ML_BUF(dgv, rmax * P * 4); ML_BUF(dctx, rmax * P * 4);
    ML_BUF(dout[0], rmax * D * 4); ML_BUF(dout[1], rmax * D * 4);
    ML_BUF(Q, rmax * H * KD * 4); ML_BUF(S, smax * 4); ML_BUF(pm, pmax * 4); ML_BUF(sm, rmax * H * 4); ML_BUF(cl, rmax * H * kvl * 4);
#undef ML_BUF
    if (!ar_carve(mp, mb, nb)) return 0;
    cudaStream_t st = s_mla, sc = s_mlc;
    float *lnq = ln, *lnk = ln + ql;
    int ok = checked(cudaMemcpyAsync(kw, a->kvb, (size_t)OK * kvl, cudaMemcpyHostToDevice, st), "kv_b") &&
             checked(cudaMemcpyAsync(ks, a->kvbs, (size_t)OK * 4, cudaMemcpyHostToDevice, st), "kv_b") &&
             checked(cudaMemcpyAsync(lnq, a->qa_ln, (size_t)ql * 4, cudaMemcpyHostToDevice, st), "MLA norms") &&
             checked(cudaMemcpyAsync(lnk, a->kva_ln, (size_t)kvl * 4, cudaMemcpyHostToDevice, st), "MLA norms");
    for (int i = 0; i < 5 && ok; i++)
        if (!mats[i]->w)
            ok = checked(cudaMemcpyAsync(dw[i], mats[i]->hw, ml_wbytes(mats[i], mI[i], mO[i]), cudaMemcpyHostToDevice, st), "MLA weights") &&
                 checked(cudaMemcpyAsync(dsc[i], mats[i]->hs, ml_sbytes(mats[i], mI[i], mO[i]), cudaMemcpyHostToDevice, st), "MLA weights");
    if (ok && pos0 > 0)   // the cache rows of the steps before
        ok = checked(cudaMemcpy2DAsync(LR, (size_t)KD * 4, a->Lc, (size_t)kvl * 4, (size_t)kvl * 4, (size_t)pos0, cudaMemcpyHostToDevice, st),
                     "MLA cache") &&
             (!qr || checked(cudaMemcpy2DAsync(LR + kvl, (size_t)KD * 4, a->Rc, (size_t)qr * 4, (size_t)qr * 4, (size_t)pos0,
                                               cudaMemcpyHostToDevice, st), "MLA cache"));
    if (!ok) return 0;
    int pc0 = 0, prows = 0, b = 0;   // the chunk before, its outputs still on the card
    for (int c0 = 0, rows; c0 < C; c0 += rows, b ^= 1) {
        rows = ml_chunk(pos0 + c0, C - c0, H);
        const int first = pos0 + c0;
        // buffer b's last chunk is done and its outputs down: the host waited for them
        if (!checked(cudaMemcpyAsync(dx[b], x + (size_t)c0 * D, (size_t)rows * D * 4, cudaMemcpyHostToDevice, sc), "MLA rows") ||
            !checked(cudaEventRecord(ml_up[b], sc), "MLA rows") || !checked(cudaStreamWaitEvent(st, ml_up[b], 0), "MLA rows")) return 0;
        ml_mm(&a->qa, dw[0], dsc[0], dqa, dx[b], rows, D, ql, st);
        k3_rms_rows<<<rows, 256, 0, st>>>(dqa, ql, ql, lnq, a->eps, dqa, ql);
        ml_mm(&a->qb, dw[1], dsc[1], dqv, dqa, rows, ql, OQ, st);
        ml_mm(&a->kva, dw[2], dsc[2], dckv, dx[b], rows, D, KD, st);
        k3_rms_rows<<<rows, 256, 0, st>>>(dckv, kvl, KD, lnk, a->eps, LR + (size_t)first * KD, KD);
        if (qr && !checked(cudaMemcpy2DAsync(LR + (size_t)first * KD + kvl, (size_t)KD * 4, dckv + kvl, (size_t)KD * 4, (size_t)qr * 4,
                                             (size_t)rows, cudaMemcpyDeviceToDevice, st), "MLA cache")) return 0;
        ml_mm(&a->g, dw[3], dsc[3], dgv, dx[b], rows, D, P, st);
        ml_core(LR, kw, ks, Q, S, pm, sm, cl, dqv, dgv, dctx, rows, first, H, qn, qr, vh, kvl, a->scale, st);
        ml_mm(&a->o, dw[4], dsc[4], dout[b], dctx, rows, P, D, st);
        if (!checked(cudaGetLastError(), "MLA kernels") || !checked(cudaEventRecord(ml_done[b], st), "MLA kernels")) return 0;
        if (prows && !ml_down(a, out, LR, dout[b ^ 1], ml_done[b ^ 1], pc0, prows)) return 0;
        pc0 = c0; prows = rows;
    }
    if (!ml_down(a, out, LR, dout[b ^ 1], ml_done[b ^ 1], pc0, prows) || !checked(cudaStreamSynchronize(sc), "MLA layer") ||
        !checked(cudaStreamSynchronize(st), "MLA layer")) return 0;
    n_mll++; n_mll_rows += (unsigned long long)C; t_mll += now_s() - t0;
    return 1;
}

// ---- Kimi K3.1's vision tower (k3_vision.h, k3cu_vision) ----------------------------------------
// f32 throughout, as kimi_k3.c's CPU tower, in this file's own order of the sums: the tower is not
// one of the engine's exact paths (its rows are held against Moonshot's code, tools/k3_vision_ref.py).
// The matrices are a tiled GEMM, C = A . B^T with A [M][K] f32 and B [N][K] bf16 or f32 (both K
// inner, the checkpoint's [out][in] and the attention's keys and values alike); 128 x 128 outputs
// a block of 256 threads, 8 x 8 each (rows ty + 16 i, columns tx + 16 j), K 16 at a time through
// shared memory. gridDim.z batches the heads of the attention (sA, sB, sC: a z's offsets).
#define KV_BM 128
#define KV_BN 128
#define KV_BK 16
__device__ __forceinline__ float kv_val(float v) { return v; }
__device__ __forceinline__ float kv_val(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
template <typename BT>
__global__ void __launch_bounds__(256) kv_gemm(const float *__restrict__ A, int lda, size_t sA,
                                               const BT *__restrict__ B, int ldb, size_t sB,
                                               float *__restrict__ C, int ldc, size_t sC,
                                               int M, int N, int K, int acc) {
    __shared__ float As[KV_BK][KV_BM + 4], Bs[KV_BK][KV_BN + 4];
    A += blockIdx.z * sA; B += blockIdx.z * sB; C += blockIdx.z * sC;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.y * KV_BM, n0 = blockIdx.x * KV_BN;
    const int lr = tid >> 1, lk = (tid & 1) * 8;           // the row and the 8 k a thread loads
    float c[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) c[i][j] = 0.0f;
    const int ra = m0 + lr, rb = n0 + lr;
    const float *ap = A + (size_t)(ra < M ? ra : 0) * lda;
    const BT *bp = B + (size_t)(rb < N ? rb : 0) * ldb;
    for (int k0 = 0; k0 < K; k0 += KV_BK) {
        const int k = k0 + lk;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            As[lk + q][lr] = (ra < M && k + q < K) ? ap[k + q] : 0.0f;
            Bs[lk + q][lr] = (rb < N && k + q < K) ? kv_val(bp[k + q]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < KV_BK; kk++) {
            float a[8], b[8];
#pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[kk][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 8; j++) b[j] = Bs[kk][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) c[i][j] = fmaf(a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int r = m0 + ty + 16 * i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int col = n0 + tx + 16 * j;
            if (col < N) { float *o = C + (size_t)r * ldc + col; *o = acc ? *o + c[i][j] : c[i][j]; }
        }
    }
}
// patches: (channel, row, column) of each 14 x 14, x/255 to f32, minus 0.5, times 2 (media_utils.normalize)
__global__ void kv_patches(const uint8_t *rgb, int gw, int P, int pin, int pinp, int N, float *X) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * pinp) return;
    const int n = (int)(i / pinp), k = (int)(i % pinp);
    if (k >= pin) { X[i] = 0.0f; return; }
    const int c = k / (P * P), rr = (k / P) % P, cc = k % P, py = n / gw, px = n % gw;
    const uint8_t u = rgb[((size_t)(py * P + rr) * (gw * P) + px * P + cc) * 3 + c];
    const float f = (float)((double)u / 255.0);
    X[i] = (f - 0.5f) * 2.0f;
}
// x += the [ph][pw][D] bf16 table resized bilinearly to gh x gw (F.interpolate, align_corners False)
__global__ void kv_pos(const uint16_t *pos, int ph, int pw, int gh, int gw, int D, float *x) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)gh * gw * D) return;
    const int d = (int)(i % D), n = (int)(i / D), y = n / gw, xx = n % gw;
    int y0 = y, y1 = y, x0 = xx, x1 = xx;
    float ly0 = 1.0f, ly1 = 0.0f, lx0 = 1.0f, lx1 = 0.0f;
    if (gh != ph) {
        float fy = (float)ph / gh * (y + 0.5f) - 0.5f;
        if (fy < 0) fy = 0;
        y0 = (int)fy; y1 = y0 + (y0 < ph - 1); ly1 = fy - y0; ly0 = 1.0f - ly1;
    }
    if (gw != pw) {
        float fx = (float)pw / gw * (xx + 0.5f) - 0.5f;
        if (fx < 0) fx = 0;
        x0 = (int)fx; x1 = x0 + (x0 < pw - 1); lx1 = fx - x0; lx0 = 1.0f - lx1;
    }
    const float a = kv_val(pos[((size_t)y0 * pw + x0) * D + d]), b = kv_val(pos[((size_t)y0 * pw + x1) * D + d]);
    const float c = kv_val(pos[((size_t)y1 * pw + x0) * D + d]), e = kv_val(pos[((size_t)y1 * pw + x1) * D + d]);
    x[i] += ly0 * (lx0 * a + lx1 * b) + ly1 * (lx0 * c + lx1 * e);
}
// a block a row: y = x / sqrt(mean(x^2) + eps) * w
__global__ void __launch_bounds__(256) kv_rms(const float *x, const float *w, float *y, int D, float eps) {
    __shared__ float red[256];
    const float *r = x + (size_t)blockIdx.x * D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) s = fmaf(r[i], r[i], s);
    red[threadIdx.x] = s;
    __syncthreads();
    for (int h = 128; h; h >>= 1) { if (threadIdx.x < h) red[threadIdx.x] += red[threadIdx.x + h]; __syncthreads(); }
    const float inv = 1.0f / sqrtf(red[0] / D + eps);
    float *o = y + (size_t)blockIdx.x * D;
    for (int i = threadIdx.x; i < D; i += 256) o[i] = r[i] * inv * w[i];
}
// RoPE on q and k of every head: pair j, j = 2i the column's angle i, 2i+1 the row's; cs [gw + gh][nf] cos then sin
__global__ void kv_rope(float *qkv, int N, int gw, int H, int hd, int qd, int R3, const float *cs, int ncs) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const int half = hd / 2, nf = hd / 4;
    if (i >= (size_t)N * 2 * H * half) return;
    const int j = (int)(i % half), hh = (int)(i / half % H), part = (int)(i / half / H % 2), n = (int)(i / half / H / 2);
    const int fi = j >> 1, p = (j & 1) ? gw + n / gw : n % gw;
    const float c = cs[p * nf + fi], s = cs[ncs + p * nf + fi];
    float *q = qkv + (size_t)n * R3 + part * qd + hh * hd + 2 * j;
    const float a = q[0], b = q[1];
    q[0] = a * c - b * s;
    q[1] = a * s + b * c;
}
// The attention of a head over every patch, 64 queries a block (blockIdx.y the head): key tiles of
// 32 through shared memory, the scores times scale, an online softmax (the running max and sum of
// each query, its outputs rescaled when the max grows), the probabilities against the tile's
// values. Thread (tq, tk) holds queries tq + 16 i and, for the scores, keys tk + 16 j, for the
// outputs dimensions tk + 16 j; a query's 16 threads are a half warp (its max and sum by xor
// shuffles of width 16). q, k, v of row n at qkv + n R3 (+ qd, + 2 qd) + head hd, hd = 128.
#define KF_Q 64
#define KF_K 32
#define KF_D 128
#define KF_SMEM ((KF_Q * (KF_D + 1) + KF_K * (KF_D + 1) + KF_K * KF_D + KF_Q * (KF_K + 1)) * 4)
__global__ void __launch_bounds__(256) kv_flash(const float *__restrict__ qkv, int N, int R3, int qd, float scale,
                                                float *__restrict__ ctx) {
    extern __shared__ float sm[];
    float *Qs = sm, *Ks = Qs + KF_Q * (KF_D + 1), *Vs = Ks + KF_K * (KF_D + 1), *Ps = Vs + KF_K * KF_D;
    const int h = blockIdx.y, q0 = blockIdx.x * KF_Q, tid = threadIdx.x, tq = tid >> 4, tk = tid & 15;
    for (int i = tid; i < KF_Q * KF_D; i += 256) {
        const int r = i / KF_D, e = i % KF_D, q = q0 + r;
        Qs[r * (KF_D + 1) + e] = q < N ? qkv[(size_t)q * R3 + h * KF_D + e] : 0.0f;
    }
    float o[4][8], m[4], l[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        m[i] = -INFINITY; l[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) o[i][j] = 0.0f;
    }
    for (int k0 = 0; k0 < N; k0 += KF_K) {
        __syncthreads();
        for (int i = tid; i < KF_K * KF_D; i += 256) {
            const int r = i / KF_D, e = i % KF_D, k = k0 + r;
            const float *row = qkv + (size_t)(k < N ? k : 0) * R3 + h * KF_D + e;
            Ks[r * (KF_D + 1) + e] = k < N ? row[qd] : 0.0f;
            Vs[r * KF_D + e] = k < N ? row[2 * qd] : 0.0f;
        }
        __syncthreads();
        float sc[4][2];
#pragma unroll
        for (int i = 0; i < 4; i++) sc[i][0] = sc[i][1] = 0.0f;
#pragma unroll 8
        for (int e = 0; e < KF_D; e++) {
            float a[4];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = Qs[(tq + 16 * i) * (KF_D + 1) + e];
            const float b0 = Ks[tk * (KF_D + 1) + e], b1 = Ks[(tk + 16) * (KF_D + 1) + e];
#pragma unroll
            for (int i = 0; i < 4; i++) { sc[i][0] = fmaf(a[i], b0, sc[i][0]); sc[i][1] = fmaf(a[i], b1, sc[i][1]); }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float v0 = k0 + tk < N ? sc[i][0] * scale : -INFINITY;
            const float v1 = k0 + tk + 16 < N ? sc[i][1] * scale : -INFINITY;
            float mx = fmaxf(v0, v1);
#pragma unroll
            for (int w = 8; w; w >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w, 16));
            const float mn = fmaxf(m[i], mx), corr = expf(m[i] - mn);
            const float p0 = expf(v0 - mn), p1 = expf(v1 - mn);
            float rs = p0 + p1;
#pragma unroll
            for (int w = 8; w; w >>= 1) rs += __shfl_xor_sync(0xffffffffu, rs, w, 16);
            l[i] = l[i] * corr + rs;
            m[i] = mn;
#pragma unroll
            for (int j = 0; j < 8; j++) o[i][j] *= corr;
            Ps[(tq + 16 * i) * (KF_K + 1) + tk] = p0;
            Ps[(tq + 16 * i) * (KF_K + 1) + tk + 16] = p1;
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < KF_K; k++) {
            float pp[4], vv[8];
#pragma unroll
            for (int i = 0; i < 4; i++) pp[i] = Ps[(tq + 16 * i) * (KF_K + 1) + k];
#pragma unroll
            for (int j = 0; j < 8; j++) vv[j] = Vs[k * KF_D + tk + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) o[i][j] = fmaf(pp[i], vv[j], o[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int q = q0 + tq + 16 * i;
        if (q >= N) continue;
        const float inv = 1.0f / l[i];
#pragma unroll
        for (int j = 0; j < 8; j++) ctx[(size_t)q * qd + h * KF_D + tk + 16 * j] = o[i][j] * inv;
    }
}
__global__ void kv_gelu_tanh(float *x, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * (v * v * v))));
}
__global__ void kv_gelu_erf(float *x, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118654752f));
}
// merged row (i, j): patches (2i, 2j), (2i, 2j+1), (2i+1, 2j), (2i+1, 2j+1) side by side
__global__ void kv_merge(const float *x, int gw, int D, int T, float *mg) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * 4 * D) return;
    const int d = (int)(i % D), k = (int)(i / D % 4), t = (int)(i / D / 4);
    const int r = t / (gw / 2), c = t % (gw / 2), n = (2 * r + (k >> 1)) * gw + 2 * c + (k & 1);
    mg[i] = x[(size_t)n * D + d];
}

static unsigned long long n_vis; static double t_vis;
static cudaStream_t s_vis;
static int kv_ok(cudaError_t e, const char *what) {   // not `checked`: a failed picture is the CPU's, the rest goes on
    if (e == cudaSuccess) return 1;
    fprintf(stderr, "[K3-CUDA] vision: %s: %s (the CPU computes the picture)\n", what, cudaGetErrorString(e));
    cudaGetLastError();
    return 0;
}
static unsigned kv_blocks(size_t n) { return (unsigned)((n + 255) / 256); }
template <typename BT>
static void kv_mm(const float *A, int lda, size_t sA, const BT *B, int ldb, size_t sB, float *C, int ldc, size_t sC,
                  int M, int N, int K, int acc, int Z) {
    dim3 g((N + KV_BN - 1) / KV_BN, (M + KV_BM - 1) / KV_BM, Z);
    kv_gemm<BT><<<g, 256, 0, s_vis>>>(A, lda, sA, B, ldb, sB, C, ldc, sC, M, N, K, acc);
}

extern "C" int k3cu_vision(const K3cuVision *v, const uint8_t *rgb, int gh, int gw, float *rows) {
    if (!ready || failed || !on_device() || !v || gh < 2 || gw < 2 || gh % 2 || gw % 2 || v->hd != KF_D) return 0;
    const double t0 = now_s();
    const int N = gh * gw, D = v->d, P = v->patch, H = v->heads, hd = v->hd, qd = v->qd, R3 = 3 * qd;
    const int pin = 3 * P * P, pinp = (pin + 31) / 32 * 32, T = (gh / 2) * (gw / 2), M4 = 4 * D, I = v->inter;
    const int nf = hd / 4;
    size_t fr = 0, tot = 0;
    if (!kv_ok(cudaMemGetInfo(&fr, &tot), "memory")) return 0;
    float *x, *xn, *qkv, *ctx, *h, *out, *cs, *nv;
    uint16_t *wq, *wo, *f0, *f1, *p0, *p2, *pos, *pw;
    uint8_t *px;
    auto plan = [&](char *at) {   // the buffers from `at` on; their end
        auto take = [&](size_t bytes) { char *p = at; at += (bytes + 4095) / 4096 * 4096; return p; };
        x = (float *)take((size_t)N * D * 4); xn = (float *)take((size_t)N * (D > pinp ? D : pinp) * 4);
        qkv = (float *)take((size_t)N * R3 * 4); ctx = (float *)take((size_t)N * qd * 4);
        h = (float *)take((size_t)N * (I > M4 ? I : M4) * 4); out = (float *)take((size_t)T * v->out * 4);
        cs = (float *)take(2 * (size_t)(gw + gh) * nf * 4);
        nv = (float *)take((size_t)(2 * v->depth + 1) * D * 4 + (size_t)v->out * 4);
        wq = (uint16_t *)take((size_t)R3 * D * 2); wo = (uint16_t *)take((size_t)D * qd * 2);
        f0 = (uint16_t *)take((size_t)I * D * 2); f1 = (uint16_t *)take((size_t)D * I * 2);
        p0 = (uint16_t *)take((size_t)M4 * M4 * 2); p2 = (uint16_t *)take((size_t)v->out * M4 * 2);
        pos = (uint16_t *)take((size_t)v->ph * v->pw * D * 2); pw = (uint16_t *)take((size_t)D * pin * 2);
        px = (uint8_t *)take((size_t)N * P * P * 3);
        return at;
    };
    const size_t need = (size_t)plan(nullptr);
    if (need + ((size_t)256 << 20) > fr) {
        fprintf(stderr, "[K3-CUDA] vision: a %dx%d picture needs %.2f GB on the device, %.2f GB free: the CPU computes it\n",
                gh, gw, need / 1e9, fr / 1e9);
        return 0;
    }
    if (!s_vis && (!kv_ok(cudaStreamCreateWithFlags(&s_vis, cudaStreamNonBlocking), "stream") ||
                   !kv_ok(cudaFuncSetAttribute(kv_flash, cudaFuncAttributeMaxDynamicSharedMemorySize, KF_SMEM), "attention")))
        return 0;
    char *mem = nullptr;
    if (!kv_ok(cudaMalloc(&mem, need), "memory")) return 0;
    plan(mem);
    // the host's cos and sin, k3_vision.h's
    float *hcs = (float *)malloc(2 * (size_t)(gw + gh) * nf * 4);
    float *hnv = (float *)malloc((size_t)(2 * v->depth + 1) * D * 4 + (size_t)v->out * 4);
    int ok = hcs && hnv;
    if (ok) {
        for (int i = 0; i < nf; i++) {
            const float fq = 1.0f / powf(10000.0f, (float)(4 * i) / (float)hd);
            for (int p = 0; p < gw + gh; p++) {
                const float ang = (float)(p < gw ? p : p - gw) * fq;
                hcs[p * nf + i] = (float)cos((double)ang);
                hcs[(gw + gh) * nf + p * nf + i] = (float)sin((double)ang);
            }
        }
        for (int l = 0; l < v->depth; l++) {
            memcpy(hnv + (size_t)(2 * l) * D, v->n0[l], (size_t)D * 4);
            memcpy(hnv + (size_t)(2 * l + 1) * D, v->n1[l], (size_t)D * 4);
        }
        memcpy(hnv + (size_t)2 * v->depth * D, v->fnorm, (size_t)D * 4);
        memcpy(hnv + (size_t)(2 * v->depth + 1) * D, v->pnorm, (size_t)v->out * 4);
    }
    const float scale = 1.0f / sqrtf((float)hd);
    ok = ok && kv_ok(cudaMemcpyAsync(px, rgb, (size_t)N * P * P * 3, cudaMemcpyHostToDevice, s_vis), "pixels") &&
         kv_ok(cudaMemcpyAsync(cs, hcs, 2 * (size_t)(gw + gh) * nf * 4, cudaMemcpyHostToDevice, s_vis), "rope") &&
         kv_ok(cudaMemcpyAsync(nv, hnv, (size_t)(2 * v->depth + 1) * D * 4 + (size_t)v->out * 4, cudaMemcpyHostToDevice, s_vis), "norms") &&
         kv_ok(cudaMemcpyAsync(pw, v->patch_w, (size_t)D * pin * 2, cudaMemcpyHostToDevice, s_vis), "patch weights") &&
         kv_ok(cudaMemcpyAsync(pos, v->pos, (size_t)v->ph * v->pw * D * 2, cudaMemcpyHostToDevice, s_vis), "positions");
    if (ok) {
        kv_patches<<<kv_blocks((size_t)N * pinp), 256, 0, s_vis>>>(px, gw, P, pin, pinp, N, xn);
        kv_mm<uint16_t>(xn, pinp, 0, pw, pin, 0, x, D, 0, N, D, pin, 0, 1);
        kv_pos<<<kv_blocks((size_t)N * D), 256, 0, s_vis>>>(pos, v->ph, v->pw, gh, gw, D, x);
        ok = kv_ok(cudaGetLastError(), "kernels");
    }
    for (int l = 0; l < v->depth && ok; l++) {
        ok = kv_ok(cudaMemcpyAsync(wq, v->qkv[l], (size_t)R3 * D * 2, cudaMemcpyHostToDevice, s_vis), "weights") &&
             kv_ok(cudaMemcpyAsync(wo, v->wo[l], (size_t)D * qd * 2, cudaMemcpyHostToDevice, s_vis), "weights") &&
             kv_ok(cudaMemcpyAsync(f0, v->fc0[l], (size_t)I * D * 2, cudaMemcpyHostToDevice, s_vis), "weights") &&
             kv_ok(cudaMemcpyAsync(f1, v->fc1[l], (size_t)D * I * 2, cudaMemcpyHostToDevice, s_vis), "weights");
        if (!ok) break;
        kv_rms<<<N, 256, 0, s_vis>>>(x, nv + (size_t)(2 * l) * D, xn, D, v->eps);
        kv_mm<uint16_t>(xn, D, 0, wq, D, 0, qkv, R3, 0, N, R3, D, 0, 1);
        kv_rope<<<kv_blocks((size_t)N * 2 * H * (hd / 2)), 256, 0, s_vis>>>(qkv, N, gw, H, hd, qd, R3, cs, (gw + gh) * nf);
        kv_flash<<<dim3((N + KF_Q - 1) / KF_Q, H), 256, KF_SMEM, s_vis>>>(qkv, N, R3, qd, scale, ctx);
        kv_mm<uint16_t>(ctx, qd, 0, wo, qd, 0, x, D, 0, N, D, qd, 1, 1);
        kv_rms<<<N, 256, 0, s_vis>>>(x, nv + (size_t)(2 * l + 1) * D, xn, D, v->eps);
        kv_mm<uint16_t>(xn, D, 0, f0, D, 0, h, I, 0, N, I, D, 0, 1);
        kv_gelu_tanh<<<kv_blocks((size_t)N * I), 256, 0, s_vis>>>(h, (size_t)N * I);
        kv_mm<uint16_t>(h, I, 0, f1, I, 0, x, D, 0, N, D, I, 1, 1);
        ok = kv_ok(cudaGetLastError(), "kernels") && kv_ok(cudaStreamSynchronize(s_vis), "layer");
    }
    if (ok) {
        kv_rms<<<N, 256, 0, s_vis>>>(x, nv + (size_t)2 * v->depth * D, xn, D, v->eps);
        kv_merge<<<kv_blocks((size_t)T * M4), 256, 0, s_vis>>>(xn, gw, D, T, h);
        ok = kv_ok(cudaMemcpyAsync(p0, v->p0, (size_t)M4 * M4 * 2, cudaMemcpyHostToDevice, s_vis), "projector") &&
             kv_ok(cudaMemcpyAsync(p2, v->p2, (size_t)v->out * M4 * 2, cudaMemcpyHostToDevice, s_vis), "projector");
    }
    if (ok) {
        kv_mm<uint16_t>(h, M4, 0, p0, M4, 0, qkv, M4, 0, T, M4, M4, 0, 1);
        kv_gelu_erf<<<kv_blocks((size_t)T * M4), 256, 0, s_vis>>>(qkv, (size_t)T * M4);
        kv_mm<uint16_t>(qkv, M4, 0, p2, M4, 0, out, v->out, 0, T, v->out, M4, 0, 1);
        kv_rms<<<T, 256, 0, s_vis>>>(out, nv + (size_t)(2 * v->depth + 1) * D, out, v->out, v->peps);
        ok = kv_ok(cudaGetLastError(), "kernels") &&
             kv_ok(cudaMemcpyAsync(rows, out, (size_t)T * v->out * 4, cudaMemcpyDeviceToHost, s_vis), "rows") &&
             kv_ok(cudaStreamSynchronize(s_vis), "picture");
    }
    cudaStreamSynchronize(s_vis);
    cudaFree(mem);
    free(hcs); free(hnv);
    if (ok) { n_vis++; t_vis += now_s() - t0; }
    return ok;
}

#include "backend_cuda_k3_chain.cuh"
#include "backend_cuda_k3_draft.cuh"

extern "C" void k3cu_report(void) {
    if (!ready) return;
    kd_report();
    if(submitted40) fprintf(stderr,"[K40-CUDA] submitted=%llu direct=%llu bytes=%llu staged=%llu stage_s=%.6f submit_s=%.6f wait_s=%.6f\n",
        submitted40,direct40,bytes40,staged40,stage_time40,t_copy,t_wait);
    if (n_steps)
        fprintf(stderr, "[K3-CUDA] experts: %llu steps, %llu experts, %llu rows on the GPU; copying their bytes %.1fs, waiting for slots %.1fs%s\n",
                n_steps, n_experts, n_rows, t_copy, t_wait, failed ? "; the device failed" : "");
    if (n_pipe) fprintf(stderr, "[K3-CUDA] %llu calls moved their rows from registered memory beside their kernels\n", n_pipe);
    if (n_ke) fprintf(stderr, "[K3-CUDA] %llu experts' pieces of %d rows or more in the tiles (k3_gu_t, k3_dn_t)\n", n_ke, KE_MINROWS);
    if (n_mm) fprintf(stderr, "[K3-CUDA] the dense matrices the GPU does not hold: %llu matmuls, %llu rows, %.1fs\n", n_mm, n_mm_rows, t_mm);
    if (n_mmd) fprintf(stderr, "[K3-CUDA] the dense matrices the GPU holds, one by one: %llu matmuls, %llu rows, %.1fs\n", n_mmd, n_mmd_rows, t_mmd);
    if (n_mla) fprintf(stderr, "[K3-CUDA] the gated MLA's attention: %llu layer steps (%llu of them K3.1's selections, %llu rows of "
                       "%llu steps over their lists), %llu rows, %.1fs\n", n_mla, n_mlm, n_mls_rows, n_mls, n_mla_rows, t_mla);
    if (n_mll) fprintf(stderr, "[K3-CUDA] the gated MLA layers: %llu layer steps, %llu rows, %.1fs\n", n_mll, n_mll_rows, t_mll);
    if (n_dsa) fprintf(stderr, "[K3-CUDA] K3.1's indexer: %llu layer steps, %llu rows picked, %.1fs\n", n_dsa, n_dsa_rows, t_dsa);
    if (n_rt) fprintf(stderr, "[K3-CUDA] the routers: %llu steps, %.1fs\n", n_rt, t_rt);
    if (n_sh) fprintf(stderr, "[K3-CUDA] the shared experts: %llu steps, %.1fs\n", n_sh, t_sh);
    if (n_kda) fprintf(stderr, "[K3-CUDA] the KDA layers: %llu layer steps, %llu rows, %.1fs\n", n_kda, n_kda_rows, t_kda);
    if (n_vis) fprintf(stderr, "[K3-CUDA] the vision tower: %llu pictures, %.1fs\n", n_vis, t_vis);
}

extern "C" void k3cu_shutdown(void) {
    if (!ready) return;
    if (dec_sh.busy) k3cu_shared_finish(nullptr);
    if (dec_sh.stream) cudaStreamDestroy(dec_sh.stream);
    if (dec_sh.host) cudaFreeHost(dec_sh.host);
    if (dec_sh.mem) cudaFree(dec_sh.mem);
    dec_sh = {};
    if (m_on) k3cu_moe_end();
    if (kd.D) kd_free_all();
    slots_free();
    cudaFree(d_zq); cudaFree(d_zs); d_zq = nullptr; d_zs = nullptr; zq_cap = zs_cap = 0;
    cudaFree(mm_w); cudaFree(mm_s); cudaFree(mm_x); cudaFree(mm_y); mm_w = nullptr; mm_s = mm_x = mm_y = nullptr;
    mm_wcap = mm_scap = mm_xcap = mm_ycap = 0;
    cudaFree(ar_mem); ar_mem = nullptr; ar_cap = 0;
    if (s_mm) { cudaStreamDestroy(s_mm); s_mm = nullptr; }
    if (s_kda) { cudaStreamDestroy(s_kda); s_kda = nullptr; }
    if (s_vis) { cudaStreamDestroy(s_vis); s_vis = nullptr; }
    for (auto &s:S) { cudaStreamDestroy(s.s); cudaEventDestroy(s.done); cudaEventDestroy(s.copied); }
    cudaStreamDestroy(s_copy); cudaEventDestroy(e_copied);
    ready = 0;
}
