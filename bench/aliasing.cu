// B7a: does lock-step aliasing happen on real hardware (GB10, LPDDR5X)?
//
// N concurrent CTAs ("streams") each read their own buffer of L bytes from
// start to end, step bytes per iteration (blockDim * 16 B * UNROLL, contiguous).
// Same bytes, same work, only the placement / timing of the buffers changes:
//
//   aligned     base_i = i * P                    (P = pitch, a power of two >= 2L)
//               every stream at the same offset mod P: the lock-step aliasing case
//   shifted     base_i = i * P + r_i              r_i random multiple of 256 B in [0, P - L]
//               same pool, same per-stream work, offsets decorrelated
//   rotated     aligned bases, but stream i starts at a random step of its buffer
//               and wraps around: same addresses as aligned, positions decorrelated
//   gridstride  reference: one contiguous region of N*L bytes, CTA b reads chunk
//               it*N + b at iteration it (concurrent CTAs on neighbouring chunks)
//
// If aligned is clearly slower than shifted / rotated at equal N, aliasing
// happens on this memory system. Caveat: cudaMalloc gives 2 MB pages, so
// pitches >= 2 MB are only aligned mod 2 MB physically; pitches < 2 MB keep
// several bases inside one physical page (true alignment). The hardware's own
// address hash may hide aliasing entirely, which is also a reportable result.
//
// Every launch also records %globaltimer per CTA at NCHK checkpoints, to measure
// how in-step concurrent CTAs really are (B4a knobs: start skew in bytes,
// speed drift d, as in traces/gen_trace.py --skew-bytes / --drift).
//
// Timing stats are quantised to the %globaltimer tick (printed to stderr).
//
// Output: CSV to stdout, one row per launch (header first). Build: make -C bench
//   bench/aliasing --streams 48,96,192,384,576 --buf 256K,1M,4M --unroll 1,4 --reps 7
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                \
    do {                                                                                     \
        cudaError_t e_ = (x);                                                                \
        if (e_ != cudaSuccess) {                                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            exit(1);                                                                         \
        }                                                                                    \
    } while (0)

static constexpr int NCHK = 32;  // timestamps per CTA: NCHK checkpoints + end

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

template <int U>
__global__ void stream_read(const char* __restrict__ pool, const unsigned long long* __restrict__ base,
                            const unsigned long long* __restrict__ start_step, unsigned long long len,
                            int gridstride, unsigned long long* __restrict__ ts, unsigned int* __restrict__ sink) {
    const unsigned long long step = (unsigned long long)blockDim.x * 16ull * U;
    const unsigned long long niter = len / step;
    const unsigned long long per_chk = niter / NCHK;
    const unsigned long long s0 = start_step[blockIdx.x];
    unsigned long long* my_ts = ts + (unsigned long long)blockIdx.x * (NCHK + 1);
    int4 acc = make_int4(0, 0, 0, 0);
    for (unsigned long long it = 0; it < niter; ++it) {
        if (threadIdx.x == 0 && it % per_chk == 0 && it / per_chk < NCHK) my_ts[it / per_chk] = gtimer();
        unsigned long long j = it + s0;
        if (j >= niter) j -= niter;
        const unsigned long long off =
            gridstride ? (j * gridDim.x + blockIdx.x) * step : base[blockIdx.x] + j * step;
        const int4* p = reinterpret_cast<const int4*>(pool + off) + threadIdx.x;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            int4 v = __ldcs(p + u * blockDim.x);  // streaming load, evict-first
            acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
        }
    }
    if (threadIdx.x == 0) my_ts[NCHK] = gtimer();
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x7f3a5c1d) sink[0] = 1;  // keeps the loads alive
}

// Smallest non-zero step of %globaltimer seen by one thread: the resolution of
// the CTA timing stats (skews below one tick are not resolvable).
__global__ void timer_res(unsigned long long* out) {
    unsigned long long prev = gtimer(), best = ~0ull;
    for (int i = 0; i < 200000; ++i) {
        unsigned long long t = gtimer();
        if (t != prev) {
            best = min(best, t - prev);
            prev = t;
        }
    }
    *out = best;
}

__global__ void flush_l2(const int4* __restrict__ p, unsigned long long n, unsigned int* sink) {
    int4 acc = make_int4(0, 0, 0, 0);
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        int4 v = p[i];
        acc.x ^= v.x;
    }
    if (acc.x == 0x7f3a5c1d) sink[0] = 2;
}

static unsigned long long parse_size(std::string s) {
    unsigned long long m = 1;
    char c = s.empty() ? 0 : s.back();
    if (c == 'K' || c == 'k') m = 1ull << 10;
    if (c == 'M' || c == 'm') m = 1ull << 20;
    if (c == 'G' || c == 'g') m = 1ull << 30;
    if (m != 1) s.pop_back();
    return std::stoull(s) * m;
}

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        if (b > a) out.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return out;
}

static unsigned long long next_pow2(unsigned long long x) {
    unsigned long long p = 1;
    while (p < x) p <<= 1;
    return p;
}

static double pct(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    double k = q * (v.size() - 1);
    size_t lo = (size_t)k, hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (k - lo) * (v[hi] - v[lo]);
}

struct Timing {  // how in-step the CTAs of one launch were
    double start_skew_p50, start_skew_p90, start_skew_max;  // bytes of progress a CTA starts late by
    double drift_d;     // speed spread as the d of a uniform [1-d, 1+d] (= sqrt(3) * cv)
    double pos_spread;  // median over checkpoints of the p10-p90 progress range across CTAs, bytes
};

static Timing timing_stats(const std::vector<unsigned long long>& ts, int n, unsigned long long len) {
    std::vector<double> t0(n), rate(n);
    for (int i = 0; i < n; ++i) {
        const unsigned long long* t = &ts[(size_t)i * (NCHK + 1)];
        t0[i] = (double)t[0];
        double dur = (double)(t[NCHK] - t[0]);
        rate[i] = dur > 0 ? len / dur : 0;  // bytes per ns
    }
    double mean_rate = 0;
    for (double r : rate) mean_rate += r;
    mean_rate /= n;
    double var = 0;
    for (double r : rate) var += (r - mean_rate) * (r - mean_rate);
    double cv = std::sqrt(var / n) / mean_rate;
    double tmin = *std::min_element(t0.begin(), t0.end());
    std::vector<double> skew(n);
    for (int i = 0; i < n; ++i) skew[i] = (t0[i] - tmin) * mean_rate;
    std::vector<double> spreads;
    for (int c = 1; c < NCHK; ++c) {
        std::vector<double> tc(n), pos(n);
        for (int i = 0; i < n; ++i) tc[i] = (double)ts[(size_t)i * (NCHK + 1) + c];
        double tmed = pct(tc, 0.5);
        for (int i = 0; i < n; ++i) pos[i] = (double)c * len / NCHK + (tmed - tc[i]) * rate[i];
        spreads.push_back(pct(pos, 0.9) - pct(pos, 0.1));
    }
    return {pct(skew, 0.5), pct(skew, 0.9), *std::max_element(skew.begin(), skew.end()), std::sqrt(3.0) * cv,
            pct(spreads, 0.5)};
}

int main(int argc, char** argv) {
    std::string streams_s = "48,96,192,384,576", buf_s = "256K,1M,4M", unroll_s = "1,4",
                modes_s = "aligned,shifted,rotated,gridstride";
    int threads = 128, reps = 7;
    unsigned long long min_total = 64ull << 20;  // skip configs that read less than this per launch
    unsigned seed = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--streams") streams_s = next();
        else if (a == "--buf") buf_s = next();
        else if (a == "--unroll") unroll_s = next();
        else if (a == "--modes") modes_s = next();
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--min-total") min_total = parse_size(next());
        else if (a == "--seed") seed = (unsigned)std::stoul(next());
        else {
            fprintf(stderr, "usage: %s [--streams 48,96] [--buf 256K,1M] [--unroll 1,4] [--threads 128]\n"
                            "          [--modes aligned,shifted,rotated,gridstride] [--reps 7] [--min-total 64M] [--seed 1]\n", argv[0]);
            return 1;
        }
    }
    std::vector<int> streams;
    for (auto& s : split(streams_s)) streams.push_back(std::stoi(s));
    std::vector<unsigned long long> bufs;
    for (auto& s : split(buf_s)) bufs.push_back(parse_size(s));
    std::vector<int> unrolls;
    for (auto& s : split(unroll_s)) unrolls.push_back(std::stoi(s));
    std::vector<std::string> modes = split(modes_s);

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    int resident = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, stream_read<4>, threads, 0));
    resident *= prop.multiProcessorCount;
    fprintf(stderr, "# %s, %d SMs, L2 %d KB, %d threads/CTA -> %d resident CTAs\n", prop.name,
            prop.multiProcessorCount, prop.l2CacheSize >> 10, threads, resident);

    int nmax = *std::max_element(streams.begin(), streams.end());
    unsigned long long pmax = 2 * next_pow2(*std::max_element(bufs.begin(), bufs.end()));
    unsigned long long pool_bytes = (unsigned long long)nmax * pmax;
    char* pool;
    CK(cudaMalloc(&pool, pool_bytes));
    CK(cudaMemset(pool, 1, pool_bytes));
    const unsigned long long flush_bytes = 4ull * prop.l2CacheSize;
    int4* flushbuf;
    CK(cudaMalloc(&flushbuf, flush_bytes));
    CK(cudaMemset(flushbuf, 0, flush_bytes));
    unsigned long long *d_base, *d_start, *d_ts;
    unsigned int* d_sink;
    CK(cudaMalloc(&d_base, nmax * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_start, nmax * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_ts, (size_t)nmax * (NCHK + 1) * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_sink, sizeof(unsigned int)));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::mt19937_64 rng(seed);
    timer_res<<<1, 1>>>(d_ts);
    unsigned long long tick;
    CK(cudaMemcpy(&tick, d_ts, sizeof(tick), cudaMemcpyDeviceToHost));
    fprintf(stderr, "# globaltimer resolution: %llu ns (timing stats are quantised to this)\n", tick);

    printf("mode,streams,buf_bytes,pitch_bytes,threads,unroll,step_bytes,rep,ms,GBps,"
           "start_skew_p50_B,start_skew_p90_B,start_skew_max_B,drift_d,pos_spread_p10_p90_B\n");
    for (int u : unrolls) {
        for (unsigned long long len : bufs) {
            const unsigned long long step = (unsigned long long)threads * 16 * u;
            const unsigned long long pitch = 2 * next_pow2(len);
            if (len % step || len / step < NCHK) {
                fprintf(stderr, "# skip buf %llu unroll %d: needs a multiple of %llu B and >= %d steps\n", len, u,
                        step, NCHK);
                continue;
            }
            for (int n : streams) {
                if (n > resident) {
                    fprintf(stderr, "# skip %d streams: more than %d resident CTAs (would run in waves)\n", n,
                            resident);
                    continue;
                }
                if ((unsigned long long)n * len < min_total) {
                    fprintf(stderr, "# skip %d x %llu B: below --min-total\n", n, len);
                    continue;
                }
                for (int rep = 0; rep < reps; ++rep) {
                    for (const std::string& mode : modes) {  // modes interleaved within a rep
                        std::vector<unsigned long long> base(n), start(n, 0);
                        for (int i = 0; i < n; ++i) {
                            base[i] = (unsigned long long)i * pitch;
                            if (mode == "shifted") base[i] += 256ull * (rng() % ((pitch - len) / 256 + 1));
                            if (mode == "rotated") start[i] = rng() % (len / step);
                        }
                        if (mode != "aligned" && mode != "shifted" && mode != "rotated" && mode != "gridstride") {
                            fprintf(stderr, "unknown mode %s\n", mode.c_str());
                            return 1;
                        }
                        CK(cudaMemcpy(d_base, base.data(), n * sizeof(unsigned long long), cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(d_start, start.data(), n * sizeof(unsigned long long), cudaMemcpyHostToDevice));
                        flush_l2<<<prop.multiProcessorCount * 4, 256>>>(flushbuf, flush_bytes / 16, d_sink);
                        CK(cudaEventRecord(e0));
                        const int gs = mode == "gridstride";
                        switch (u) {
                            case 1: stream_read<1><<<n, threads>>>(pool, d_base, d_start, len, gs, d_ts, d_sink); break;
                            case 2: stream_read<2><<<n, threads>>>(pool, d_base, d_start, len, gs, d_ts, d_sink); break;
                            case 4: stream_read<4><<<n, threads>>>(pool, d_base, d_start, len, gs, d_ts, d_sink); break;
                            case 8: stream_read<8><<<n, threads>>>(pool, d_base, d_start, len, gs, d_ts, d_sink); break;
                            default: fprintf(stderr, "unroll must be 1, 2, 4 or 8\n"); return 1;
                        }
                        CK(cudaEventRecord(e1));
                        CK(cudaEventSynchronize(e1));
                        CK(cudaGetLastError());
                        float ms;
                        CK(cudaEventElapsedTime(&ms, e0, e1));
                        std::vector<unsigned long long> ts((size_t)n * (NCHK + 1));
                        CK(cudaMemcpy(ts.data(), d_ts, ts.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                        Timing tm = timing_stats(ts, n, len);
                        double gbps = (double)n * len / (ms * 1e6);
                        printf("%s,%d,%llu,%llu,%d,%d,%llu,%d,%.4f,%.2f,%.0f,%.0f,%.0f,%.4f,%.0f\n", mode.c_str(), n,
                               len, gs ? 0ull : pitch, threads, u, step, rep, ms, gbps, tm.start_skew_p50,
                               tm.start_skew_p90, tm.start_skew_max, tm.drift_d, tm.pos_spread);
                        fflush(stdout);
                    }
                }
            }
        }
    }
    return 0;
}
