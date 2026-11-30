// AMCAS NVBit tool record (B7b, plan step 2b). One per warp event.
#include <stdint.h>

typedef struct {
    uint64_t launch;     // grid launch id
    uint64_t t;          // %globaltimer (ns)
    int cta_x, cta_y, cta_z;
    int warp;            // warp id within the SM
    int sm;              // %smid
    int kind;            // 0 = memory access, 1 = warp entry, 2 = warp exit
    int op;              // opcode id (memory) / 0
    uint32_t mask;       // active lanes
    uint64_t addrs[32];  // per-lane address (memory events; 0 for inactive lanes)
} rec_t;
