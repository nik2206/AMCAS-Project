// AMCAS NVBit tool, device side: warp entry / exit marks and memory accesses,
// each stamped with %globaltimer and %smid (B7b, plan step 2b).
#include <stdint.h>
#include <stdio.h>

#include "utils/utils.h"
#include "utils/channel.hpp"
#include "common.h"

static __device__ __forceinline__ uint64_t gtimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static __device__ __forceinline__ int smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return (int)s;
}

extern "C" __device__ __noinline__ void amcas_mark(int pred, int kind, uint64_t launch, uint64_t pchannel_dev) {
    if (!pred) return;
    int mask = __ballot_sync(__activemask(), 1);
    if (get_laneid() != __ffs(mask) - 1) return;
    rec_t r;
    r.launch = launch;
    r.t = gtimer();
    int4 cta = get_ctaid();
    r.cta_x = cta.x; r.cta_y = cta.y; r.cta_z = cta.z;
    r.warp = get_warpid();
    r.sm = smid();
    r.kind = kind;
    r.op = 0;
    r.mask = (uint32_t)mask;
    for (int i = 0; i < 32; i++) r.addrs[i] = 0;
    ((ChannelDev*)pchannel_dev)->push(&r, sizeof(rec_t));
}

extern "C" __device__ __noinline__ void amcas_mem(int pred, int op, uint64_t addr, uint64_t launch,
                                                  uint64_t pchannel_dev) {
    int act = __activemask();
    int mask = __ballot_sync(act, pred);
    rec_t r;
    for (int i = 0; i < 32; i++) {  // every active lane joins the shuffles
        uint64_t a = __shfl_sync(act, addr, i);
        r.addrs[i] = ((mask >> i) & 1) ? a : 0;
    }
    if (!pred || get_laneid() != __ffs(mask) - 1) return;
    r.launch = launch;
    r.t = gtimer();
    int4 cta = get_ctaid();
    r.cta_x = cta.x; r.cta_y = cta.y; r.cta_z = cta.z;
    r.warp = get_warpid();
    r.sm = smid();
    r.kind = 0;
    r.op = op;
    r.mask = (uint32_t)mask;
    ((ChannelDev*)pchannel_dev)->push(&r, sizeof(rec_t));
}
