/* K3.1 only. A DSpark block proposes all its guesses together. Compare every
 * prefix, including the empty one, after that pass. Timings and calibration
 * belong to this reply. Nothing here samples or changes a target logit. */
#ifndef K31_DRAFT_COST_H
#define K31_DRAFT_COST_H
#include "spec_draft.h"
#include <math.h>

#define K31_LOOKBACK 8192
typedef struct {
    unsigned long long steps, kept, rejected, experts, context, queue, samples;
    double propose, verify, rollback, read, wait;
} K31Depth;

typedef struct {
    SpecGate gate;
    K31Depth depth[8];
    double back, back_w, head, head_w;
    double brier_p, brier_h, lookup_time;
    int scored, lookups, matches, chosen, cold, probes;
    int src,curve;
    float p[7], conf[7], estimate[7];
} K31Cost;

static inline void k31_cost_init(K31Cost *a){
    memset(a,0,sizeof *a);
    spec_gate_init(&a->gate,0);
    a->gate.rho=0.65;
    /* Kimi's coding probabilities are concentrated close to one. The
     * transformed bins keep 0.90, 0.98 and 0.999 separate. */
    for(int s=0;s<SPEC_NSRC;s++) for(int b=0;b<SPEC_PBINS;b++){
        double x=1.0-(b+0.5)/SPEC_PBINS;
        a->gate.pb[s][b]=1.0-x*x;
        a->gate.pb_w[s][b]=8.0;
    }
}

static inline float k31_bin_input(float p){
    return p>=1 ? 1 : p>0 ? 1-sqrtf(1-p) : 0;
}

/* Preserve the raw estimate within a bin. Use only judged positions for
 * the conditional correction. A truncated block supplies no negative tail. */
static inline double k31_probability(const K31Cost *a,int src,int j,float p){
    const SpecGate *g=&a->gate;
    int b=spec_gate_pbin(k31_bin_input(p));
    double w=g->pb_w[src][b]-8.0;
    double r=(12*p+w*g->pb[src][b])/(12+w);
    double n=g->acc_w[src][j]-2.0;
    if(n>0) r+=(g->acc[src][j]-r)*n/(96+n);
    return r;
}

/* T(1) may not yet be observed. Bootstrap it from the first measured
 * block. Shrink noisy timings for rare depths toward the measured slope.
 * The first target head is part of T, later heads run only on acceptance. */
static inline double k31_forward_cost(const SpecGate *g,int k){
    double base=g->t[1];
    if(!(base>0)){
        for(int i=2;i<=8;i++) if(g->t_w[i]>0){ base=g->t[i]/(1+(i-1)*g->rho); break; }
        if(!(base>0)) base=1.0;
    }
    double w=g->t_w[k+1];
    return (w*g->t[k+1]+3*base*(1+k*g->rho))/(w+3);
}

/* Fixed cost curve in seconds, fit on the r34 control + tile16 runs.
 * The estimator is independent of CPU and SSD timing. The target still
 * verifies every token. Mode 2 discounts the marginal cost by 8%. */
static inline double k35_forward(const K31Cost *a,int k){
    if(!a->curve) return k31_forward_cost(&a->gate,k);
    static const double sec[8]={.955,1.397,1.865,2.296,2.815,3.406,3.772,4.163};
    return a->curve==2?sec[0]+.92*(sec[k]-sec[0]):sec[k];
}
static inline int k31_best(const K31Cost *a,int src,const float *p,int n,
                           double proposal,double *best_rate){
    double product=1, tokens=1;
    int best=0;
    if(a->curve) proposal=.018;
    *best_rate=1.0/(proposal+k35_forward(a,0));
    for(int k=1;k<=n;k++){
        product*=k31_probability(a,src,k-1,p[k-1]);
        tokens+=product;
        double cost=proposal+k35_forward(a,k)+(1-product)*(a->curve?.002:a->back)
                    +(tokens-1)*(a->curve?.002:a->head);
        double rate=tokens/cost;
        if(rate>*best_rate){ best=k; *best_rate=rate; }
    }
    return best;
}

/* Append the current sampled token to a bounded copy of the committed
 * prefix. No stale KV slots or guessed suffixes are visible to the search. */
static inline int k31_lookup(const int *fed,int pos,int tk,int room,int *out){
    if(!fed||pos<5||room<1) return 0;
    int history[K31_LOOKBACK+1], n=pos<K31_LOOKBACK?pos:K31_LOOKBACK;
    memcpy(history,fed+(pos-n),(size_t)n*sizeof *fed);
    history[n]=tk;
    return spec_lookup(history,n+1,5,12,room,out);
}

static inline void k31_cost_result(K31Cost *a,int n,int kept,int mismatch,double seconds){
    int judged=kept+(mismatch&&kept<n);
    float bins[7];
    for(int i=0;i<judged;i++){
        bins[i]=k31_bin_input(a->estimate[i]);
        if(a->src==SPEC_SRC_MTP&&a->conf[i]>=0){
            double dp=a->p[i]-(i<kept), dh=a->conf[i]-(i<kept);
            a->brier_p+=dp*dp; a->brier_h+=dh*dh; a->scored++;
        }
    }
    spec_gate_result_p(&a->gate,a->src,judged,kept,bins);
    a->depth[n].kept+=kept;
    if(kept<n){
        a->depth[n].rollback+=seconds;
        a->depth[n].rejected+=mismatch!=0;
        spec_ema(&a->back,&a->back_w,seconds,SPEC_T_W);
    }
}
#endif
