/* Kimi K3 on a CUDA device, beside coli_cuda.dll's dense matrices: a prompt step's routed
 * experts (K3_GPU_EXPERTS), in the CPU's arithmetic to the bit -- the same integer sums of
 * four products a lane (dp4a), the same scale and fused add a group, the same lane sums,
 * SiTU through k3_exact.h's exp_f and tanhf, the same int8 quantization for down -- so an
 * expert computed here gives the bytes kimi_k3.c's k3_wave gives, and a step may split its
 * experts between the two in any way.
 *
 * One host thread drives the device (the engine's feeder); k3cu_host_alloc may come from any.
 * Every call returns 1 (or a count) on success, 0 or -1 on failure. */
#ifndef COLIBRI_BACKEND_CUDA_K3_H
#define COLIBRI_BACKEND_CUDA_K3_H
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32) && defined(K3CU_BUILDING_DLL)
#define K3CU_API __declspec(dllexport)
#else
#define K3CU_API
#endif
#ifdef __cplusplus
extern "C" {
#endif
K3CU_API int k3cu_init(int device);
K3CU_API size_t k3cu_free_bytes(void);
/* At the prompt/decode boundary after all owners have joined. Keep the
 * weights and state. Drop oversized scratch if KV needs the headroom. */
K3CU_API size_t k3cu_trim40(void);
/* Pinned host memory the device writes to directly; NULL when there is none. */
K3CU_API void *k3cu_host_alloc(size_t bytes);
/* Host memory the card reaches directly (cudaHostRegister): 1 when registered. A call whose host rows are
 * there moves them beside its kernels; unregister before the memory is freed. */
K3CU_API int k3cu_host_register(void *p, size_t bytes);
K3CU_API void k3cu_host_unregister(void *p);
K3CU_API void k3cu_host_free(void *p);
/* Tests: the device's exp_f (kind 0) or tanhf (kind 1) of the floats whose bits are
 * first .. first+count-1, their bits into out. */
K3CU_API int k3cu_exact_eval(int kind, uint32_t first, uint32_t count, uint32_t *out);
/* A prompt step's routed experts.
 * begin: the step's n rows quantized as mxfp4_qx does (zq [n][LT], zs [n][LT/32]), copied
 *   up before it returns; LT and MI (multiples of 32), SiTU's b1 and b2; an expert's bytes
 *   (ebytes) laid out as the engine's slots hold them: off[] = w1p, w1s, w2p, w2s, w3p, w3s;
 *   Y [npairs][LT], pinned (k3cu_host_alloc): the experts' outputs land there.
 * expert: an expert's bytes (any host memory, free again once it returns), its r rows
 *   (indices into begin's rows), its outputs into Y's rows pair0 .. pair0+r-1; tag names it
 *   to poll. Waits while every device slot is busy.
 * poll: the tags of the experts whose outputs are complete since the last poll, up to cap;
 *   their count, -1 on a device error.
 * end: waits for every expert of the step; 1 when all of them completed. */
K3CU_API int k3cu_moe_begin(const int8_t *zq, const float *zs, int n, int LT, int MI, float b1, float b2,
                            size_t ebytes, const size_t *off, float *Y, int npairs);
K3CU_API int k3cu_moe_expert(const uint8_t *bytes, const int *rows, int r, int pair0, int tag);
/* Kimi K3.1 Pro only. Invert K34T16V1 on device before the normal prompt kernels. */
K3CU_API int k3cu_moe_tile16(const uint8_t *bytes, const int *rows, int r, int pair0, int tag);
K3CU_API int k3cu_moe_scale24(const uint8_t *bytes, const int *rows, int r, int pair0, int tag, int bits);
/* r40, compact only. The caller leases bytes AND row IDs until poll
 * returns this tag or end drains all work, including failed submissions.
 * 1 alternates two unpack inputs, 2 reads compact tiles directly,
 * 3 adds two pinned host upload buffers to mode 2, 4 copies on
 * the slot stream. */
K3CU_API int k3cu_moe_submit40(const uint8_t *bytes, const int *rows, int r, int pair0, int tag, int bits, int mode);
/* Optional prefix to mode 4. Up to five unordered, nonoverlapping 4 KiB
 * aligned spans of one record. Same source lifetime as submit40. Submit
 * requires complete coverage. Call end to discard an unfinished record. */
K3CU_API int k3cu_moe_piece40(const uint8_t *bytes, size_t offset, size_t length, int tag, int bits);
K3CU_API int k3cu_moe_poll(int *tags, int cap);
/* wait: until the oldest expert in flight is complete; 1, or 0 when none is in flight. */
K3CU_API int k3cu_moe_wait(void);
K3CU_API int k3cu_moe_end(void);
/* y [S][O] = x [S][I] . W^T for a dense matrix the device does not hold, in the CPU's
 * arithmetic: fmt 4 int4 groups of gs (quant.h's matmul_i4_grouped; scale [O][I/gs]), fmt 1
 * int8 rows (matmul_q; a scale a row). Host memory in and out; 0 when it cannot (the CPU's). */
K3CU_API int k3cu_matmul(int fmt, float *y, const float *x, const void *w, const float *scale,
                         int S, int I, int O, int gs);
/* The same for a matrix coli_cuda.dll holds: w and scale its device copy's
 * (coli_cuda_tensor_dev_ptrs), the int4 nibbles flipped as its upload leaves them; k3cu_matmul's
 * bytes for every S, a decode step's 1 row too. Host memory in and out; 0 when it cannot. */
K3CU_API int k3cu_matmul_dev(int fmt, float *y, const float *x, const void *w, const float *scale,
                             int S, int I, int O, int gs);
/* A prompt step's gated MLA attention core, mla_forward's loop to the bit: rows pos0..pos0+C-1
 * of a layer whose cache holds N = pos0 + C positions (Lc [N][kvl], Rc [N][qr]); qv [C][H][qn+qr]
 * (qb's output), gv [C][H][vh] (the gate's, before its sigmoid), kv_b int8 rows
 * [H*(qn+vh)][kvl] and their scales; ctx [C][H][vh]. kvl, qn and qr multiples of 8; any C (the
 * rows go up and the outputs down a chunk at a time). 0 when it cannot (the CPU's). */
K3CU_API int k3cu_mla(const float *Lc, const float *Rc, int N, int pos0, int C, const float *qv, const float *gv,
                      const int8_t *kvb, const float *kvbs, int H, int qn, int qr, int vh, int kvl, float scale,
                      float *ctx);
/* k3cu_mla for Kimi K3.1's sparse rows: mask [C][mw] (mw >= (N+31)/32 words a row), bit t of
 * row r set for a position t the row attends (its index_topk selection, or all its positions);
 * the others weigh exactly 0, so a row's bytes are mla_forward's loop over its selected rows in
 * their order. 0 when it cannot, or when coli_cuda_k3.dll is older than K3.1 (the loader). */
K3CU_API int k3cu_mla_mask(const float *Lc, const float *Rc, int N, int pos0, int C, const float *qv, const float *gv,
                           const int8_t *kvb, const float *kvbs, int H, int qn, int qr, int vh, int kvl, float scale,
                           const uint32_t *mask, int mw, float *ctx);
/* k3cu_mla_mask's bytes with the rows past K positions computed over their lists: such a row's
 * mask has K bits set and the kernels run over those K positions alone, where k3cu_mla_mask runs
 * over all of the row's and weighs the rest 0 -- the same sums without their zero terms, at a
 * cost that no longer grows with the context. The rows up to K positions attend all of theirs
 * (their mask rows are not read). H at most 128. 0 when it cannot, or when coli_cuda_k3.dll is
 * older than this call (the loader): k3cu_mla_mask then. */
K3CU_API int k3cu_mla_sel(const float *Lc, const float *Rc, int N, int pos0, int C, const float *qv, const float *gv,
                          const int8_t *kvb, const float *kvbs, int H, int qn, int qr, int vh, int kvl, float scale,
                          const uint32_t *mask, int mw, int K, float *ctx);
/* Kimi K3.1's lightning indexer for a prompt step: the mask [C][mw] k3cu_mla_mask takes, for the
 * rows past K positions (rows r0 = max(0, K-pos0) .. C-1; the rows before are left as they are):
 * the K positions of the highest scores, ties to the lower position, kimi_k3.c's k3_dsa_scores and
 * k3_dsa_pick to the bit. Ic [N][hd] the layer's index keys (N = pos0 + C, hd <= 128), q [C-r0][nh][hd]
 * and w [C-r0][nh] the selecting rows' index queries and head weights. 0 when it cannot (the CPU's). */
K3CU_API int k3cu_dsa_mask(const float *Ic, int N, int pos0, int C, const float *q, const float *w, int nh, int hd,
                           int K, uint32_t *mask, int mw);
/* sco [C][E] = x [C][D] against the bf16 router w [E][D], k3_router_scores's bytes (its 32
 * lanes and halving tree); 0 when it cannot. */
K3CU_API int k3cu_router(float *sco, const float *x, const uint16_t *w, int C, int D, int E);
/* A prompt step's shared experts, sd [S][D] = down(situ(gate x, up x)) with x [S][D] and
 * gate/up [I][D], down [D][I] int4 groups (scales [rows][cols/gs]), k3_shared's bytes (its
 * matmul_i4_grouped and situf_); 0 when it cannot. */
K3CU_API int k3cu_shared(float *sd, const float *x, int S, int D, int I, const uint8_t *gq, const float *gs,
                         const uint8_t *uq, const float *us, int ggs, const uint8_t *dq, const float *ds, int dgs,
                         float b1, float b2);
/* K3.1 shared experts resident in coli_cuda.dll's int4 layout. One submit
 * at a time, followed by finish on the same thread. Submit copies the
 * input before returning. Device weights must live until finish. */
typedef struct {
    const void *w[3]; const float *s[3];        /* gate, up, down */
    int rows, D, I, gs[3];
    float b1, b2;
} K3cuShared;
/* One prompt on resident weights. Same owner and buffers as k3cu_shared,
 * separate from the small decode submit/finish pair. */
K3CU_API int k3cu_shared_prompt40(const K3cuShared *job, const float *x, float *sd);
K3CU_API int k3cu_shared_available(void);
K3CU_API int k3cu_shared_submit(const K3cuShared *job, const float *x);
K3CU_API int k3cu_shared_finish(float *sd);
/* A prompt step's KDA layer, kda_forward's by-step path to the bit, rows in pieces on the device:
 * the projections q, k, v and g of x [C][D], the conv (taps [P][K], windows [P][K] updated), the
 * f32 projections fa [hd][D], fb [P][hd], bp [H][D] (matmul_f32.h's lanes), k3_kda_head's norms,
 * decay (A [H], dt [P]), recurrence (state [H][hd][hd] updated) and gated RMSNorm (onw [hd]),
 * then o_proj into out [C][D]; P = H hd. A projection whose w is set runs on coli_cuda.dll's copy
 * of the matrix (coli_cuda_tensor_dev_ptrs) in the CPU's arithmetic, k3cu_matmul_dev's bytes;
 * one without it is the caller's: q, k, v and g hand their outputs [C][P] in y, and o takes the
 * gated heads [C][P] into its y (then out is untouched). 0 when it cannot (the CPU's; the state
 * and windows untouched). */
typedef struct {
    const void *w;         /* the device copy's weights, or NULL */
    const float *s;        /* its scales */
    int fmt, gs;           /* 1 int8 rows, 4 int4 in groups of gs */
    float *y;              /* w NULL: the caller's outputs (q, k, v, g) or the gated heads (o) */
} K3cuProj;
typedef struct {
    int C, D, H, hd, K;
    float qscale, gate_lb, eps;
    K3cuProj q, k, v, g, o;
    const float *fa, *fb, *bp, *A, *dt, *onw, *taps[3];
    float *state, *win[3];
} K3cuKda;
K3CU_API int k3cu_kda(const K3cuKda *a, const float *x, float *out);
/* A prompt step's gated MLA layer whole, mla_forward's bytes: x [C][D] up a chunk at a time, then
 * qa, its RMSNorm (qa_ln) and qb, kva into the cache rows pos0.. (RMSNorm by kva_ln on the
 * latent, the rope part as it is), the gate, k3cu_mla's core over the rows before (Lc/Rc rows
 * 0..pos0-1 read, pos0..pos0+C-1 written back) and o_proj into out [C][D]. A matrix whose w is
 * set runs on coli_cuda.dll's copy, one with hw from the host's weights, both in the CPU's
 * arithmetic (k3cu_matmul_dev's and k3cu_matmul's bytes). 0 when it cannot (the caller's
 * call-by-call path, which writes the cache rows again). */
typedef struct {
    const void *w; const float *s;     /* the device copy's weights and scales, or NULL */
    const void *hw; const float *hs;   /* else the host's */
    int fmt, gs;                       /* 1 int8 rows, 4 int4 in groups of gs */
} K3cuMat;
typedef struct {
    int C, D, H, qn, qr, vh, kvl, ql, pos0;   /* ql: qa's width (q_lora) */
    float scale, eps;
    K3cuMat qa, qb, kva, g, o;
    const float *qa_ln, *kva_ln;
    const int8_t *kvb; const float *kvbs;     /* kv_b's int8 rows [H*(qn+vh)][kvl] and their scales */
    float *Lc, *Rc;                           /* the layer's cache, [pos0+C][kvl] and [pos0+C][qr] */
} K3cuMlaLayer;
K3CU_API int k3cu_mla_layer(const K3cuMlaLayer *a, const float *x, float *out);
/* Exact K3.1 decode operations. Device pointers are borrowed from the
 * engine's placement pool. No change to the ABI of the prompt kernels. */
typedef struct {
    K3cuKda a;                 /* weights, taps and state on device */
    float *next, *history;     /* scratch state and [raw QKV, decay, key, delta] */
    const float *input;
    float *output;
    int commit;                /* 0: forward, otherwise replay that many rows */
} K33Kda;
typedef struct {
    K3cuMlaLayer a;            /* resident weights, host Lc/Rc */
    const float *input;
    float *output;
    float *lr;                 /* interleaved device cache */
    int from;
    int nh, hd, topk;
    const float *keys;         /* device key mirror */
    K3cuProj query, weights;
} K33Mla;
typedef struct {
    int C, pos, nh, hd, topk, serial;
    const float *keys, *q, *w;
    uint32_t *mask;
} K33Pick;
typedef struct {
    int C, D, E, L;
    const uint16_t *router;
    K3cuProj down;
    const float *input;
    float *scores, *latent;
} K33Route;
K3CU_API int k3cu_chain_kda(const K33Kda *job);
K3CU_API int k3cu_chain_mla(const K33Mla *job);
K3CU_API int k3cu_chain_pick(const K33Pick *job);
K3CU_API int k3cu_chain_route(const K33Route *job);
K3CU_API int k3cu_chain_ready(void);
/* Kimi K3.1's vision tower (k3_vision.h) for one picture: rgb [gh*patch][gw*patch][3] uint8 to
 * rows [(gh/2)*(gw/2)][out], f32 throughout as the CPU's, its own order of the sums (not the CPU's
 * bytes: the tower's are not kimi_k3.c's to keep). The weights are the host's bf16, a layer's
 * sent up before the layer; nothing stays on the device. 0 when it cannot (too little free VRAM,
 * or an older DLL: the loader) -- the CPU's then. */
typedef struct {
    int depth, d, heads, hd, qd, inter, out, patch, ph, pw;
    float eps, peps;
    const uint16_t *patch_w, *pos, *p0, *p2;    /* [d][3*patch*patch], [ph][pw][d], [4d][4d], [out][4d] */
    const float *fnorm, *pnorm;
    const float *const *n0, *const *n1;         /* [depth] each */
    const uint16_t *const *qkv, *const *wo, *const *fc0, *const *fc1;
} K3cuVision;
K3CU_API int k3cu_vision(const K3cuVision *v, const uint8_t *rgb, int gh, int gw, float *rows);
/* Kimi K3.1 Pro's draft model (k3_draft.h; Inferact/Kimi-K3.1-Pro-DSpark): L decoder layers of
 * width D that read the target's hidden rows and propose the next `block` tokens in one pass.
 * f32 in this file's own order of the sums, the matrices int8 rows with a scale each quantized
 * on the device from the checkpoint's bf16 -- a draft is a guess the target checks, not one of
 * the engine's exact paths. Every call 1, or 0 when it cannot (drafting then stops; an older
 * DLL has none of them: the loader).
 * begin: the shapes (H query heads over G key heads of hd = 64, MLP width I, vocabulary V,
 *   Markov rank R, T tapped rows a position, a window of win positions, a ring of `ring` slots
 *   >= win + block); frees a draft model held before.
 * matrix: one of the checkpoint's, bf16 rows [O][I]. vector: f32 (the norms' weights; MASK: the
 *   mask token's embedding).
 * ready: every matrix and vector given; the target's head as coli_cuda.dll holds it (int8 rows
 *   [V][D] and their scales, coli_cuda_tensor_dev_ptrs), which stays that DLL's.
 * rows: context positions pos0 .. pos0+n-1, taps [n][T D] (a position's tapped rows side by
 *   side); their keys and values of every layer into the ring's slots (position mod ring).
 * block: the rows at positions a .. a+block-1, the first `first` [D] (the embedding of the token
 *   at a), the others the mask's, over the ring's positions lo .. a-1. The rows' logits stay on
 *   the device.
 * pick: row `slot` of them plus the Markov bias w2 . me (me [R]); its first maximum and that
 *   token's probability. */
typedef struct {
    int D, H, G, hd, I, V, R, L, T, block, win, ring;
    float eps, theta;
} K3cuDraftCfg;
enum { K3CU_DM_FC, K3CU_DM_Q, K3CU_DM_K, K3CU_DM_V, K3CU_DM_O, K3CU_DM_GATE, K3CU_DM_UP, K3CU_DM_DOWN, K3CU_DM_W2 };
enum { K3CU_DV_HNORM, K3CU_DV_NORM, K3CU_DV_IN, K3CU_DV_POST, K3CU_DV_QN, K3CU_DV_KN, K3CU_DV_MASK };
K3CU_API int k3cu_draft_begin(const K3cuDraftCfg *c);
K3CU_API int k3cu_draft_matrix(int kind, int layer, const uint16_t *w, int O, int I);
K3CU_API int k3cu_draft_vector(int kind, int layer, const float *v, int n);
K3CU_API int k3cu_draft_ready(const void *head_w, const float *head_s);
K3CU_API size_t k3cu_draft_bytes(void);
K3CU_API int k3cu_draft_rows(const float *taps, int n, int pos0);
K3CU_API int k3cu_draft_block(int a, int lo, const float *first);
K3CU_API int k3cu_draft_pick(int slot, const float *me, int *id, float *prob);
/* Optional. Normalized rows of the last DSpark block for its confidence head. */
K3CU_API int k3cu_draft_hidden(float *rows, int count, int width);
K3CU_API void k3cu_draft_free(void);
K3CU_API void k3cu_report(void);
K3CU_API void k3cu_shutdown(void);
#ifdef __cplusplus
}
#endif
#endif
