// Metal compute kernels for transformer inference on MLX-format weights.
// Compiled at runtime from source so the package needs no metallib build step.

enum KernelSource {
    static let source = #"""
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Parameter blocks (must match the Swift structs in GPU.swift)
// ---------------------------------------------------------------------------
struct MMParams   { int K; int O; int T; int gs; int xStride; int yStride; int o1; int o2; int hasBias; int act; };
struct NormParams { int dim; int headsPerRow; int rowStride; float eps; };
struct AttnParams { int D; int nH; int nKV; int qStride; int maxSeq; int offset; float scale; int outStride; int T; int window; float softcap; };
// Sliding window (window > 0): the query at position i sees keys i - window < j <= i.
inline int attn_first_key(constant AttnParams& p, int pos) { return p.window > 0 ? max(0, pos - p.window + 1) : 0; }
// K/V cache row of position j: caches hold `len` rows (AttnParams / QKVPostParams.maxSeq) and
// a sliding-window layer keeps only the last ones, position j living at row j mod len.
inline int kv_slot(int j, int len) { return j < len ? j : j % len; }
// Gemma 2 attention-score soft-capping: s = tanh(s / cap) * cap. A template parameter of the
// attention kernels (`_cap` instantiations) so the other models' inner loops do not carry it.
template <bool CAP>
inline float attn_cap(float s, float cap) { return CAP ? precise::tanh(s / cap) * cap : s; }
struct EWParams   { int n; int stride; int cols; int pad; };

#define QROWS 4
#define QNSG 2
#define QVNSG 2
#define UNROLL _Pragma("clang loop unroll(full)")

// ---------------------------------------------------------------------------
// MLX affine quantization: 8 values are packed little-endian into BITS bytes.
// w = scale * q + bias, one (scale, bias) per group of `gs` input values.
// ---------------------------------------------------------------------------
template <int BITS>
inline void unpack8(device const uchar* p, thread float4& a, thread float4& b) {
    if (BITS == 4) {
        const uint w = *(device const uint*)p;
        a = float4(float(w & 0xF), float((w >> 4) & 0xF), float((w >> 8) & 0xF), float((w >> 12) & 0xF));
        b = float4(float((w >> 16) & 0xF), float((w >> 20) & 0xF), float((w >> 24) & 0xF), float(w >> 28));
    } else if (BITS == 8) {
        const uchar4 lo = *(device const uchar4*)p;
        const uchar4 hi = *(device const uchar4*)(p + 4);
        a = float4(lo); b = float4(hi);
    } else if (BITS == 2) {
        const uint w = uint(*(device const ushort*)p);
        a = float4(float(w & 3), float((w >> 2) & 3), float((w >> 4) & 3), float((w >> 6) & 3));
        b = float4(float((w >> 8) & 3), float((w >> 10) & 3), float((w >> 12) & 3), float((w >> 14) & 3));
    } else {
        ulong v = 0;
        for (int i = 0; i < BITS; i++) v |= ulong(p[i]) << (8 * i);
        const ulong m = (1ul << BITS) - 1ul;
        a = float4(float(v & m), float((v >> BITS) & m), float((v >> (2*BITS)) & m), float((v >> (3*BITS)) & m));
        b = float4(float((v >> (4*BITS)) & m), float((v >> (5*BITS)) & m), float((v >> (6*BITS)) & m), float((v >> (7*BITS)) & m));
    }
}

// Quantized matmul: y[t, o] = sum_k x[t, k] * W[o, k].
// Each simdgroup computes QROWS output rows for TT tokens, so every weight byte
// is read once per TT tokens (TT = 1 for decode, larger for prefill).
template <int BITS, typename T, int TT>
kernel void qmm(device const uchar* w      [[buffer(0)]],
                device const T*     scales [[buffer(1)]],
                device const T*     biases [[buffer(2)]],
                device const float* x      [[buffer(3)]],
                device float*       y      [[buffer(4)]],
                constant MMParams&  p      [[buffer(5)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint  sgid [[simdgroup_index_in_threadgroup]],
                uint  lane [[thread_index_in_simdgroup]]) {
    const int rowBase = (int(tgid.x) * QNSG + int(sgid)) * QROWS;
    const int tBase = int(tgid.y) * TT;
    if (rowBase >= p.O) return;
    const int nt = min(TT, p.T - tBase);
    const int chunks = p.K / 8;
    const ulong rowBytes = ulong(p.K) * BITS / 8;
    const int gpr = p.K / p.gs;
    const int nr = min(QROWS, p.O - rowBase);

    float acc[QROWS][TT];
    for (int r = 0; r < QROWS; r++) for (int t = 0; t < TT; t++) acc[r][t] = 0.0f;

    device const uchar* wbase = w + ulong(rowBase) * rowBytes;
    device const T* sbase = scales + rowBase * gpr;
    device const T* bbase = biases + rowBase * gpr;

    for (int c = int(lane); c < chunks; c += 32) {
        const int k = c * 8;
        const int g = k / p.gs;
        float4 xa[TT], xb[TT];
        float xs[TT];
        for (int t = 0; t < TT; t++) {
            if (t < nt) {
                device const float4* xp = (device const float4*)(x + (tBase + t) * p.xStride + k);
                xa[t] = xp[0]; xb[t] = xp[1];
                xs[t] = dot(xa[t] + xb[t], float4(1.0f));
            } else { xa[t] = float4(0); xb[t] = float4(0); xs[t] = 0; }
        }
        for (int r = 0; r < nr; r++) {
            float4 qa, qb;
            unpack8<BITS>(wbase + ulong(r) * rowBytes + ulong(c) * BITS, qa, qb);
            const float s = float(sbase[r * gpr + g]);
            const float b = float(bbase[r * gpr + g]);
            for (int t = 0; t < TT; t++)
                acc[r][t] += s * (dot(qa, xa[t]) + dot(qb, xb[t])) + b * xs[t];
        }
    }
    for (int r = 0; r < nr; r++) {
        for (int t = 0; t < TT; t++) {
            const float v = simd_sum(acc[r][t]);
            if (lane == 0 && t < nt) y[(tBase + t) * p.yStride + rowBase + r] = v;
        }
    }
}

// erf with |error| < 1.2e-7 (Numerical Recipes erfc, Chebyshev fit); Metal has no erf.
inline float erf_nr(float x) {
    const float z = fabs(x), t = 1.0f / (1.0f + 0.5f * z);
    const float r = t * precise::exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
                    t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
                    t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? 1.0f - r : r - 1.0f;
}

// Gated activations (0 SiLU, 1 tanh GELU, 2 exact GELU): act(g) * u. One definition for the
// elementwise kernels and the fused matvec epilogue, so both produce the same values.
inline float act_mul(int act, float g, float u) {
    if (act == 0) return (g / (1.0f + exp(-g))) * u;
    if (act == 1) return 0.5f * g * (1.0f + precise::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    return 0.5f * g * (1.0f + erf_nr(g * 0.7071067811865476f)) * u;
}

// ---------------------------------------------------------------------------
// Decode path: quantized matrix-vector product (T == 1).
// Each lane consumes 16 weights per row per step (one contiguous 2*BITS-byte
// load), x is loaded once per step and reused across QROWS rows.
// ---------------------------------------------------------------------------
template <int BITS>
inline void unpack16(device const uchar* p, thread float4* q) {
    if (BITS == 4) {
        const uint2 w = *(device const uint2*)p;
        q[0] = float4(float(w.x & 0xF), float((w.x >> 4) & 0xF), float((w.x >> 8) & 0xF), float((w.x >> 12) & 0xF));
        q[1] = float4(float((w.x >> 16) & 0xF), float((w.x >> 20) & 0xF), float((w.x >> 24) & 0xF), float(w.x >> 28));
        q[2] = float4(float(w.y & 0xF), float((w.y >> 4) & 0xF), float((w.y >> 8) & 0xF), float((w.y >> 12) & 0xF));
        q[3] = float4(float((w.y >> 16) & 0xF), float((w.y >> 20) & 0xF), float((w.y >> 24) & 0xF), float(w.y >> 28));
    } else if (BITS == 8) {
        const uchar4 a = *(device const uchar4*)p, b = *(device const uchar4*)(p + 4);
        const uchar4 c = *(device const uchar4*)(p + 8), d = *(device const uchar4*)(p + 12);
        q[0] = float4(a); q[1] = float4(b); q[2] = float4(c); q[3] = float4(d);
    } else {
        unpack8<BITS>(p, q[0], q[1]);
        unpack8<BITS>(p + BITS, q[2], q[3]);
    }
}

// Remainder pass of the 4-bit decode matvec: CW (4 or 8) values per lane starting at
// k0 + lane * CW, every lane active. CW divides the group size, so a lane stays in one group.
// Trip counts are constants: the x registers must not spill to private memory.
template <int CW, typename T>
inline void qmv4_tail(device const uchar* wb, ulong rowBytes, device const T* sb, device const T* bb, int gpr,
                      device const float* x, int k0, int nr, int gs, thread float* acc, uint lane) {
    const float4 sLo = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
    const float4 sHi = sLo * (1.0f / 65536.0f);
    const uint4 mLo = uint4(0xFu, 0xF0u, 0xF00u, 0xF000u);
    const uint4 mHi = mLo << 16;
    const int k = k0 + int(lane) * CW;
    const int g = k / gs;
    const ulong off = ulong(k) >> 1;
    device const float4* xp = (device const float4*)(x + k);
    float4 xv[CW / 4];
    float xs = 0.0f;
    for (int i = 0; i < CW / 4; i++) {
        const float4 v = xp[i];
        xs += v.x + v.y + v.z + v.w;
        xv[i] = v * ((i & 1) ? sHi : sLo);
    }
    for (int r = 0; r < nr; r++) {
        device const uchar* wp = wb + ulong(r) * rowBytes + off;
        float d = 0.0f;
        if (CW == 4) {
            d = dot(float4(uint4(uint(*(device const ushort*)wp)) & mLo), xv[0]);
        } else {
            for (int i = 0; i < CW / 8; i++) {
                const uint4 wi = uint4(((device const uint*)wp)[i]);
                d += dot(float4(wi & mLo), xv[2 * i]) + dot(float4(wi & mHi), xv[(2 * i + 1) % (CW / 4)]);
            }
        }
        acc[r] += float(sb[r * gpr + g]) * d + float(bb[r * gpr + g]) * xs;
    }
}

// Pre-scaled x for the mask-only nibble extraction (qmv): 32 values from x + k and their sum.
inline void qmv4_loadx(device const float* x, int k, thread float4* xv, thread float& xs) {
    const float4 sLo = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
    const float4 sHi = sLo * (1.0f / 65536.0f);
    device const float4* xp = (device const float4*)(x + k);
    xs = 0.0f;
    for (int i = 0; i < 8; i++) {
        const float4 v = xp[i];
        xs += v.x + v.y + v.z + v.w;
        xv[i] = v * ((i & 1) ? sHi : sLo);
    }
}

// 32 weights (one 16-byte load) against pre-scaled x: qmv's per-lane arithmetic.
inline float qmv4_dot32(uint4 wq, thread const float4* xv) {
    const uint4 mLo = uint4(0xFu, 0xF0u, 0xF00u, 0xF000u);
    const uint4 mHi = mLo << 16;
    float d = 0.0f;
    for (int i = 0; i < 4; i++) {
        const uint4 wi = uint4(wq[i]);
        d += dot(float4(wi & mLo), xv[2 * i]) + dot(float4(wi & mHi), xv[2 * i + 1]);
    }
    return d;
}

// acc + s · d + b · xs as the compiler contracts it in qmv; written out so surrounding loops keep rounding consistent.
inline float qmv4_acc(float acc, float s, float d, float b, float xs) { return fma(s, d, fma(b, xs, acc)); }

// Fused decode matvec over up to three matrices that share K and quantization
// (q/k/v or gate/up). Output rows are concatenated: [A rows | B rows | C rows].
// p.o1, p.o2 = row counts of A and B (multiples of 8); optional per-row bias.
// MODE 1 (gated output): y[row] = act(y[row]) · e[row] (Gemma 4 per-layer input gate).
// TAIL (4-bit only; the host picks it from K % 1024): the remainder after the 1024-wide
// passes is 128 (TAIL 4: 4 values per lane), 256 (TAIL 8) or 512 (TAIL 16: 16-byte loads,
// lanes 0-15 on one row and 16-31 on the next). A separate instantiation per tail keeps the
// plain kernel's code (and occupancy) unchanged: tail code inside one kernel cost every
// model 2-11%.
template <int BITS, typename T, int MODE, int TAIL>
kernel void qmv(device const uchar* wA [[buffer(0)]],
                device const T*     sA [[buffer(1)]],
                device const T*     bA [[buffer(2)]],
                device const float* x  [[buffer(3)]],
                device float*       y  [[buffer(4)]],
                constant MMParams&  p  [[buffer(5)]],
                device const uchar* wB [[buffer(6)]],
                device const T*     sB [[buffer(7)]],
                device const T*     bB [[buffer(8)]],
                device const uchar* wC [[buffer(9)]],
                device const T*     sC [[buffer(10)]],
                device const T*     bC [[buffer(11)]],
                device const T*     biasA [[buffer(12)]],
                device const T*     biasB [[buffer(13)]],
                device const T*     biasC [[buffer(14)]],
                device const float* e     [[buffer(15)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint  sgid [[simdgroup_index_in_threadgroup]],
                uint  lane [[thread_index_in_simdgroup]]) {
    const int gRow = (int(tgid.x) * QVNSG + int(sgid)) * QROWS;
    if (gRow >= p.O) return;
    device const uchar* w; device const T* sc; device const T* bi; device const T* rb;
    int rowBase;
    if (gRow < p.o1) { w = wA; sc = sA; bi = bA; rb = biasA; rowBase = gRow; }
    else if (gRow < p.o1 + p.o2) { w = wB; sc = sB; bi = bB; rb = biasB; rowBase = gRow - p.o1; }
    else { w = wC; sc = sC; bi = bC; rb = biasC; rowBase = gRow - p.o1 - p.o2; }
    const int nr = min(QROWS, p.O - gRow);
    const ulong rowBytes = ulong(p.K) * BITS / 8;
    const int gpr = p.K / p.gs;
    float acc[QROWS] = {0, 0, 0, 0};
    device const uchar* wb = w + ulong(rowBase) * rowBytes;
    device const T* sb = sc + ulong(rowBase) * ulong(gpr);
    device const T* bb = bi + ulong(rowBase) * ulong(gpr);
    if (BITS == 4) {
        const float4 sLo = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
        const float4 sHi = sLo * (1.0f / 65536.0f);
        const uint4 mLo = uint4(0xFu, 0xF0u, 0xF00u, 0xF000u);
        const uint4 mHi = mLo << 16;
        const int full = TAIL == 0 ? p.K : (p.K & ~1023);
        for (int k = int(lane) * 32; k < full; k += 1024) {
            device const float4* xp = (device const float4*)(x + k);
            float4 xv[8];
            float xs = 0.0f;
            for (int i = 0; i < 8; i++) {
                const float4 v = xp[i];
                xs += v.x + v.y + v.z + v.w;
                xv[i] = v * ((i & 1) ? sHi : sLo);
            }
            const int g = k / p.gs;
            const ulong off = ulong(k) >> 1;
            for (int r = 0; r < nr; r++) {
                const uint4 wq = *(device const uint4*)(wb + ulong(r) * rowBytes + off);
                float d = 0.0f;
                for (int i = 0; i < 4; i++) {
                    const uint4 wi = uint4(wq[i]);
                    d += dot(float4(wi & mLo), xv[2 * i]) + dot(float4(wi & mHi), xv[2 * i + 1]);
                }
                acc[r] += float(sb[r * gpr + g]) * d + float(bb[r * gpr + g]) * xs;
            }
        }
        if (TAIL == 16) {
            const int k = full + int(lane % 16) * 32;
            float4 xv[8];
            float xs;
            qmv4_loadx(x, k, xv, xs);
            const int gt = k / p.gs;
            const ulong off = ulong(k) >> 1;
            for (int r = int(lane) / 16; r < nr; r += 2) {   // the other half's lanes add nothing to this row
                const uint4 wq = *(device const uint4*)(wb + ulong(r) * rowBytes + off);
                acc[r] = qmv4_acc(acc[r], float(sb[r * gpr + gt]), qmv4_dot32(wq, xv), float(bb[r * gpr + gt]), xs);
            }
        } else if (TAIL == 8) {
            qmv4_tail<8>(wb, rowBytes, sb, bb, gpr, x, full, nr, p.gs, acc, lane);
        } else if (TAIL == 4) {
            qmv4_tail<4>(wb, rowBytes, sb, bb, gpr, x, full, nr, p.gs, acc, lane);
        }
    } else {
        for (int k = int(lane) * 16; k < p.K; k += 512) {
            device const float4* xp = (device const float4*)(x + k);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float xs = dot(x0 + x1 + x2 + x3, float4(1.0f));
            const int g = k / p.gs;
            const ulong off = ulong(k) * BITS / 8;
            for (int r = 0; r < nr; r++) {
                float4 q[4];
                unpack16<BITS>(wb + ulong(r) * rowBytes + off, q);
                const float d = dot(q[0], x0) + dot(q[1], x1) + dot(q[2], x2) + dot(q[3], x3);
                acc[r] += float(sb[r * gpr + g]) * d + float(bb[r * gpr + g]) * xs;
            }
        }
    }
    for (int r = 0; r < nr; r++) {
        float v = simd_sum(acc[r]);
        if (lane == 0) {
            if (p.hasBias) v += float(rb[rowBase + r]);
            y[gRow + r] = MODE == 1 ? act_mul(p.act, v, e[gRow + r]) : v;
        }
    }
}

// Decode matvec (4-bit, T = 1, K % 1024 == 0) over repacked quantization data: each row's (scale,
// bias) pairs interleaved in one [O][K/gs][2] array (built at load, `Linear.pairs`).
// Same fused [A|B|C] arguments as qmv, pairs in the scale slots; no bias.
template <typename T, bool K1>
kernel void qmvp(device const uchar* wA [[buffer(0)]],
                 device const T*     pA [[buffer(1)]],
                 device const float* x  [[buffer(3)]],
                 device float*       y  [[buffer(4)]],
                 constant MMParams&  p  [[buffer(5)]],
                 device const uchar* wB [[buffer(6)]],
                 device const T*     pB [[buffer(7)]],
                 device const uchar* wC [[buffer(9)]],
                 device const T*     pC [[buffer(10)]],
                 uint2 tgid [[threadgroup_position_in_grid]],
                 uint2 ntg  [[threadgroups_per_grid]],
                 uint  sgid [[simdgroup_index_in_threadgroup]],
                 uint  lane [[thread_index_in_simdgroup]]) {
    const ulong rowBytes = ulong(p.K) / 2;
    const int gpr = p.K / p.gs;
    const int gStep = 1024 / p.gs;
    const int g0 = (int(lane) * 32) / p.gs;
    float4 xv[8];
    float xs = 0.0f;
    if (K1) qmv4_loadx(x, int(lane) * 32, xv, xs);
    const int stride = int(ntg.x) * QVNSG * QROWS;
    for (int gRow = (int(tgid.x) * QVNSG + int(sgid)) * QROWS; gRow < p.O; gRow += stride) {
        device const uchar* w; device const T* pq; int rowBase;
        if (gRow < p.o1) { w = wA; pq = pA; rowBase = gRow; }
        else if (gRow < p.o1 + p.o2) { w = wB; pq = pB; rowBase = gRow - p.o1; }
        else { w = wC; pq = pC; rowBase = gRow - p.o1 - p.o2; }
        const int nr = min(QROWS, p.O - gRow);
        device const uchar* wb = w + ulong(rowBase) * rowBytes;
        device const T* pb = pq + ulong(rowBase) * ulong(gpr) * 2;
        float acc[QROWS] = {0, 0, 0, 0};
        int g = g0;
        for (int k = int(lane) * 32; k < p.K; k += 1024, g += gStep) {
            if (!K1) qmv4_loadx(x, k, xv, xs);
            const ulong off = ulong(k) >> 1;
            for (int r = 0; r < nr; r++) {
                const uint4 wq = *(device const uint4*)(wb + ulong(r) * rowBytes + off);
                device const T* pRow = pb + (ulong(r) * ulong(gpr) + ulong(g)) * 2;
                acc[r] = qmv4_acc(acc[r], float(pRow[0]), qmv4_dot32(wq, xv), float(pRow[1]), xs);
            }
        }
        for (int r = 0; r < nr; r++) {
            const float v = simd_sum(acc[r]);
            if (lane == 0) y[gRow + r] = v;
        }
    }
}

// Low-register 4-bit decode matvec: 16 weights (uint2 = 8 bytes) per lane per K-step (512 wide),
// holding only 4 float4s of x (16 regs instead of 32) for higher GPU occupancy on large-K matrices.
template <typename T>
kernel void qmv16(device const uchar* wA [[buffer(0)]],
                  device const T*     sA [[buffer(1)]],
                  device const T*     bA [[buffer(2)]],
                  device const float* x  [[buffer(3)]],
                  device float*       y  [[buffer(4)]],
                  constant MMParams&  p  [[buffer(5)]],
                  device const uchar* wB [[buffer(6)]],
                  device const T*     sB [[buffer(7)]],
                  device const T*     bB [[buffer(8)]],
                  device const uchar* wC [[buffer(9)]],
                  device const T*     sC [[buffer(10)]],
                  device const T*     bC [[buffer(11)]],
                  device const T*     biasA [[buffer(12)]],
                  device const T*     biasB [[buffer(13)]],
                  device const T*     biasC [[buffer(14)]],
                  uint2 tgid [[threadgroup_position_in_grid]],
                  uint  sgid [[simdgroup_index_in_threadgroup]],
                  uint  lane [[thread_index_in_simdgroup]]) {
    const int gRow = (int(tgid.x) * QVNSG + int(sgid)) * QROWS;
    if (gRow >= p.O) return;
    device const uchar* w; device const T* sc; device const T* bi; device const T* rb;
    int rowBase;
    if (gRow < p.o1) { w = wA; sc = sA; bi = bA; rb = biasA; rowBase = gRow; }
    else if (gRow < p.o1 + p.o2) { w = wB; sc = sB; bi = bB; rb = biasB; rowBase = gRow - p.o1; }
    else { w = wC; sc = sC; bi = bC; rb = biasC; rowBase = gRow - p.o1 - p.o2; }
    const int nr = min(QROWS, p.O - gRow);
    const ulong rowBytes = ulong(p.K) / 2;
    const int gpr = p.K / p.gs;
    const int gStep = 512 / p.gs;
    int g = (int(lane) * 16) / p.gs;
    device const uchar* wb = w + ulong(rowBase) * rowBytes;
    device const T* sb = sc + ulong(rowBase) * ulong(gpr);
    device const T* bb = bi + ulong(rowBase) * ulong(gpr);
    const float4 sLo = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
    const float4 sHi = sLo * (1.0f / 65536.0f);
    const uint4 mLo = uint4(0xFu, 0xF0u, 0xF00u, 0xF000u);
    const uint4 mHi = mLo << 16;
    float acc[QROWS] = {0, 0, 0, 0};
    for (int k = int(lane) * 16; k < p.K; k += 512, g += gStep) {
        device const float4* xp = (device const float4*)(x + k);
        const float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
        const float4 xsum = (v0 + v1) + (v2 + v3);
        const float xs = (xsum.x + xsum.y) + (xsum.z + xsum.w);
        const float4 xv0 = v0 * sLo, xv1 = v1 * sHi, xv2 = v2 * sLo, xv3 = v3 * sHi;
        const ulong off = ulong(k) >> 1;
        if (nr == QROWS) {
            UNROLL for (int r = 0; r < QROWS; r++) {
                const uint2 wq = *(device const uint2*)(wb + ulong(r) * rowBytes + off);
                const uint4 w0 = uint4(wq.x), w1 = uint4(wq.y);
                const float d = dot(float4(w0 & mLo), xv0) + dot(float4(w0 & mHi), xv1)
                              + dot(float4(w1 & mLo), xv2) + dot(float4(w1 & mHi), xv3);
                acc[r] = qmv4_acc(acc[r], float(sb[r * gpr + g]), d, float(bb[r * gpr + g]), xs);
            }
        } else {
            for (int r = 0; r < nr; r++) {
                const uint2 wq = *(device const uint2*)(wb + ulong(r) * rowBytes + off);
                const uint4 w0 = uint4(wq.x), w1 = uint4(wq.y);
                const float d = dot(float4(w0 & mLo), xv0) + dot(float4(w0 & mHi), xv1)
                              + dot(float4(w1 & mLo), xv2) + dot(float4(w1 & mHi), xv3);
                acc[r] = qmv4_acc(acc[r], float(sb[r * gpr + g]), d, float(bb[r * gpr + g]), xs);
            }
        }
    }
    for (int r = 0; r < nr; r++) {
        float v = simd_sum(acc[r]);
        if (lane == 0) {
            if (p.hasBias) v += float(rb[rowBase + r]);
            y[gRow + r] = v;
        }
    }
}

// This lane's weight and pair pointers for the block at `row` of the fused [A|B|C] matrix.
template <typename T>
inline void qmvq1_locate(int row, constant MMParams& p, device const uchar* wA, device const T* pA,
                         device const uchar* wB, device const T* pB, device const uchar* wC, device const T* pC,
                         ulong off, int gpr, int g, thread device const uchar*& wb, thread device const T*& pb) {
    int rowBase;
    device const uchar* w; device const T* pq;
    if (row < p.o1) { w = wA; pq = pA; rowBase = row; }
    else if (row < p.o1 + p.o2) { w = wB; pq = pB; rowBase = row - p.o1; }
    else { w = wC; pq = pC; rowBase = row - p.o1 - p.o2; }
    wb = w + ulong(rowBase) * 512 + off;
    pb = pq + (ulong(rowBase) * ulong(gpr) + ulong(g)) * 2;
}

// Decode matvec over interleaved pairs for K == 1024 with x held in registers: each simdgroup walks
// 4-row blocks (gRow, gRow + stride, ...) and loads the next block's weights and pairs before it
// computes the current one, so a block's memory latency overlaps the previous block's arithmetic.
template <typename T>
kernel void qmvq1(device const uchar* wA [[buffer(0)]],
                  device const T*     pA [[buffer(1)]],
                  device const float* x  [[buffer(3)]],
                  device float*       y  [[buffer(4)]],
                  constant MMParams&  p  [[buffer(5)]],
                  device const uchar* wB [[buffer(6)]],
                  device const T*     pB [[buffer(7)]],
                  device const uchar* wC [[buffer(9)]],
                  device const T*     pC [[buffer(10)]],
                  uint2 tgid [[threadgroup_position_in_grid]],
                  uint2 ntg  [[threadgroups_per_grid]],
                  uint  sgid [[simdgroup_index_in_threadgroup]],
                  uint  lane [[thread_index_in_simdgroup]]) {
    const int gpr = 1024 / p.gs;
    const int g = int(lane) * 32 / p.gs;
    int gRow = (int(tgid.x) * QVNSG + int(sgid)) * QROWS;
    if (gRow >= p.O) return;
    float4 xv[8];
    float xs;
    qmv4_loadx(x, int(lane) * 32, xv, xs);
    const int stride = int(ntg.x) * QVNSG * QROWS;
    const ulong off = ulong(lane) * 16;
    device const uchar* wb; device const T* pb;
    qmvq1_locate(gRow, p, wA, pA, wB, pB, wC, pC, off, gpr, g, wb, pb);
    uint4 wq[QROWS];
    float2 pr[QROWS];
    for (int r = 0; r < QROWS; r++) {
        wq[r] = *(device const uint4*)(wb + ulong(r) * 512);
        pr[r] = float2(pb[ulong(r) * ulong(gpr) * 2], pb[ulong(r) * ulong(gpr) * 2 + 1]);
    }
    while (true) {
        const int gNext = gRow + stride;
        uint4 wn[QROWS];
        float2 pn[QROWS];
        if (gNext < p.O) {
            qmvq1_locate(gNext, p, wA, pA, wB, pB, wC, pC, off, gpr, g, wb, pb);
            for (int r = 0; r < QROWS; r++) {
                wn[r] = *(device const uint4*)(wb + ulong(r) * 512);
                pn[r] = float2(pb[ulong(r) * ulong(gpr) * 2], pb[ulong(r) * ulong(gpr) * 2 + 1]);
            }
        }
        float acc[QROWS] = {0, 0, 0, 0};
        for (int r = 0; r < QROWS; r++) acc[r] = qmv4_acc(acc[r], pr[r].x, qmv4_dot32(wq[r], xv), pr[r].y, xs);
        for (int r = 0; r < QROWS; r++) {
            const float v = simd_sum(acc[r]);
            if (lane == 0) y[gRow + r] = v;
        }
        if (gNext >= p.O) break;
        gRow = gNext;
        for (int r = 0; r < QROWS; r++) { wq[r] = wn[r]; pr[r] = pn[r]; }
    }
}

// Small-batch 4-bit matmul (T = 3..8 tokens: speculative verification, short prompts) on
// simdgroup matrices. Each weight is loaded and dequantized once, independent of T; the
// per-token work is one 8×8×8 multiply-accumulate per 64 weights, the tokens padded to 8.
// An 8-row fragment: C[row][token] += W[row][k] · X[token][k], fp32 throughout.
// On an M2 Pro it is ALU-bound at about 3x the T = 1 matvec (with the weight loads replaced by
// constants it costs the same; half-precision fragments are no faster), so it gains over the
// per-token kernels only from 3 tokens on (see qmvt4 for 2).
// No threadgroup strip for the weights: every lane dequantizes exactly the two elements of
// the W fragment it holds (thread_elements: lane → row fm, columns fn, fn + 1). The sum
// over k is order-free, so fragment column c of step kk in a 128-wide block stands for
// k = 32 (c / 2) + 2 kk + c % 2: a lane's 16 steps then read one contiguous 16-byte load
// (row fm, bytes 16 (fn / 2) ..+16 of the block). x is staged once per threadgroup in that
// order, 8 tokens × QXK values, so a lane's X fragment elements are one float2 per step.
// Same fused [A|B|C] layout and arguments as `qmv`; K % 32 == 0 and gs % 32 == 0
// (a 32-value lane run stays in one group), K need not be a multiple of 128.
#define QXNSG 4     // simdgroups per threadgroup
#define QXRF 2      // 8-row fragments per simdgroup
#define QXK 256     // x values staged per chunk
#define QXACC 2     // independent accumulator chains per fragment

template <typename T>
kernel void qmvx4(device const uchar* wA [[buffer(0)]],
                  device const T*     sA [[buffer(1)]],
                  device const T*     bA [[buffer(2)]],
                  device const float* x  [[buffer(3)]],
                  device float*       y  [[buffer(4)]],
                  constant MMParams&  p  [[buffer(5)]],
                  device const uchar* wB [[buffer(6)]],
                  device const T*     sB [[buffer(7)]],
                  device const T*     bB [[buffer(8)]],
                  device const uchar* wC [[buffer(9)]],
                  device const T*     sC [[buffer(10)]],
                  device const T*     bC [[buffer(11)]],
                  device const T*     biasA [[buffer(12)]],
                  device const T*     biasB [[buffer(13)]],
                  device const T*     biasC [[buffer(14)]],
                  uint2 tgid [[threadgroup_position_in_grid]],
                  uint  tid  [[thread_index_in_threadgroup]],
                  uint  sgid [[simdgroup_index_in_threadgroup]],
                  uint  lane [[thread_index_in_simdgroup]]) {
    constexpr int NB = QXK / 128;               // 128-wide blocks per staged chunk
    threadgroup float Xs[QXK * 8];              // [block][step kk][fragment row c][token]
    const int sgRow = (int(tgid.x) * QXNSG + int(sgid)) * (8 * QXRF);
    const int nt = min(8, p.T);
    const uint qid = lane / 4;
    const int fm = int((qid & 4) + ((lane / 2) % 4));     // fragment row: weight row / k slot of X
    const int fn = int((qid & 2) * 2 + (lane % 2) * 2);   // fragment columns fn, fn + 1
    const ulong rowBytes = ulong(p.K) / 2;
    const int gpr = p.K / p.gs;
    const int jOff = (fn / 2) * 32;                       // this lane's 32-value run in a block
    // Per fragment: the slot ([A|B|C]; o1, o2 are multiples of 8) and this lane's row in it.
    // Fragments past the last row compute nothing, but every thread stages x and reaches the barriers.
    device const uchar* wrow[QXRF]; device const T* srow[QXRF]; device const T* brow[QXRF];
    float bias[QXRF];
    bool live[QXRF];
    int nf = 0;                                 // live fragments (a prefix)
    for (int r = 0; r < QXRF; r++) {
        const int g = sgRow + 8 * r;
        live[r] = g < p.O;
        nf += live[r] ? 1 : 0;
        device const uchar* w; device const T* sc; device const T* bi; device const T* rb;
        int rowBase;
        if (g < p.o1) { w = wA; sc = sA; bi = bA; rb = biasA; rowBase = g; }
        else if (g < p.o1 + p.o2) { w = wB; sc = sB; bi = bB; rb = biasB; rowBase = g - p.o1; }
        else { w = wC; sc = sC; bi = bC; rb = biasC; rowBase = g - p.o1 - p.o2; }
        const int row = live[r] ? rowBase + min(fm, p.O - g - 1) : 0;
        wrow[r] = w + ulong(row) * rowBytes;
        srow[r] = sc + row * gpr;
        brow[r] = bi + row * gpr;
        bias[r] = live[r] && p.hasBias ? float(rb[row]) : 0.0f;
    }
    simdgroup_matrix<float, 8, 8> C[QXRF][QXACC];
    for (int r = 0; r < QXRF; r++) for (int a = 0; a < QXACC; a++) C[r][a] = simdgroup_matrix<float, 8, 8>(0);
    for (int k0 = 0; k0 < p.K; k0 += QXK) {
        // This chunk's weights first: the loads do not wait for the x staging.
        uint4 wq[NB][QXRF];
        float s[NB][QXRF], b[NB][QXRF];
        for (int i = 0; i < NB; i++) {
            const int k = k0 + i * 128 + jOff;
            for (int r = 0; r < QXRF; r++) {
                if (live[r] && k < p.K) {
                    wq[i][r] = *(device const uint4*)(wrow[r] + (ulong(k) >> 1));
                    s[i][r] = float(srow[r][k / p.gs]); b[i][r] = float(brow[r][k / p.gs]);
                } else { wq[i][r] = uint4(0); s[i][r] = 0.0f; b[i][r] = 0.0f; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the previous chunk's reads are done
        for (int idx = int(tid); idx < 8 * QXK / 4; idx += QXNSG * 32) {
            const int t = idx / (QXK / 4), kl = (idx % (QXK / 4)) * 4;
            float4 v = float4(0);
            if (t < nt && k0 + kl < p.K) v = *(device const float4*)(x + t * p.xStride + k0 + kl);
            const int blk = kl / 128, c = ((kl % 128) / 32) * 2, kk = (kl % 32) / 2;
            threadgroup float* d = Xs + ((blk * 16 + kk) * 8 + c) * 8 + t;
            d[0] = v.x; d[8] = v.y; d[64] = v.z; d[72] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nf == 0) continue;
        for (int i = 0; i < NB; i++) {
            if (k0 + i * 128 >= p.K) break;
            threadgroup const float* xb = Xs + i * 1024 + fm * 8 + fn;
            for (int kk = 0; kk < 16; kk++) {
                simdgroup_matrix<float, 8, 8> B;
                const float2 xv = *(threadgroup const float2*)(xb + kk * 64);
                B.thread_elements()[0] = xv.x;
                B.thread_elements()[1] = xv.y;
                for (int r = 0; r < QXRF; r++) {
                    const uint u = wq[i][r][kk / 4] >> (8 * (kk % 4));
                    simdgroup_matrix<float, 8, 8> A;
                    A.thread_elements()[0] = float(u & 0xFu) * s[i][r] + b[i][r];
                    A.thread_elements()[1] = float((u >> 4) & 0xFu) * s[i][r] + b[i][r];
                    simdgroup_multiply_accumulate(C[r][kk % QXACC], A, B, C[r][kk % QXACC]);
                }
            }
        }
    }
    for (int r = 0; r < QXRF; r++) {
        const int g = sgRow + 8 * r;
        if (!live[r] || fm >= p.O - g) continue;
        for (int i = 0; i < 2; i++) {
            float v = bias[r];
            for (int a = 0; a < QXACC; a++) v += C[r][a].thread_elements()[i];
            if (fn + i < nt) y[(fn + i) * p.yStride + g + fm] = v;
        }
    }
}

// Small-batch 4-bit matvec, scalar (TT tokens; instantiated for 2): qmv's algebra (x pre-scaled by
// 16^-j, so a nibble is extracted by a mask only) with every token's x in registers, so each weight
// is loaded and unpacked once per TT tokens. KL values per lane per row, R rows per simdgroup share
// one x read. Token rows past p.T repeat the last token (not stored). Same fused [A|B|C] layout as
// `qmv` (R divides 8, so a simdgroup's rows stay in one slot).
#define QTNSG 2
template <typename T, int TT, int R, int KL>
kernel void qmvt4(device const uchar* wA [[buffer(0)]],
                  device const T*     sA [[buffer(1)]],
                  device const T*     bA [[buffer(2)]],
                  device const float* x  [[buffer(3)]],
                  device float*       y  [[buffer(4)]],
                  constant MMParams&  p  [[buffer(5)]],
                  device const uchar* wB [[buffer(6)]],
                  device const T*     sB [[buffer(7)]],
                  device const T*     bB [[buffer(8)]],
                  device const uchar* wC [[buffer(9)]],
                  device const T*     sC [[buffer(10)]],
                  device const T*     bC [[buffer(11)]],
                  device const T*     biasA [[buffer(12)]],
                  device const T*     biasB [[buffer(13)]],
                  device const T*     biasC [[buffer(14)]],
                  uint2 tgid [[threadgroup_position_in_grid]],
                  uint  tid  [[thread_index_in_threadgroup]],
                  uint  sgid [[simdgroup_index_in_threadgroup]],
                  uint  lane [[thread_index_in_simdgroup]]) {
    const int gRow = (int(tgid.x) * QTNSG + int(sgid)) * R;
    if (gRow >= p.O) return;
    device const uchar* w; device const T* sc; device const T* bi; device const T* rb;
    int rowBase;
    if (gRow < p.o1) { w = wA; sc = sA; bi = bA; rb = biasA; rowBase = gRow; }
    else if (gRow < p.o1 + p.o2) { w = wB; sc = sB; bi = bB; rb = biasB; rowBase = gRow - p.o1; }
    else { w = wC; sc = sC; bi = bC; rb = biasC; rowBase = gRow - p.o1 - p.o2; }
    const int nr = min(R, p.O - gRow);
    const int nt = min(TT, p.T);
    const ulong rowBytes = ulong(p.K) / 2;
    const int gpr = p.K / p.gs;
    float acc[R][TT];
    for (int r = 0; r < R; r++) for (int t = 0; t < TT; t++) acc[r][t] = 0.0f;
    device const uchar* wb = w + ulong(rowBase) * rowBytes;
    device const T* sb = sc + ulong(rowBase) * ulong(gpr);
    device const T* bb = bi + ulong(rowBase) * ulong(gpr);
    const float4 sLo = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
    const float4 sHi = sLo * (1.0f / 65536.0f);
    const uint4 mLo = uint4(0xFu, 0xF0u, 0xF00u, 0xF000u);
    const uint4 mHi = mLo << 16;
    constexpr int NW = KL / 8;                  // packed uints per lane per row
    for (int k = int(lane) * KL; k < p.K; k += 32 * KL) {
        float4 xv[TT][2 * NW];
        float xs[TT];
        for (int t = 0; t < TT; t++) {
            device const float4* xp = (device const float4*)(x + min(t, nt - 1) * p.xStride + k);
            float4 sum = float4(0);
            for (int i = 0; i < 2 * NW; i++) {
                const float4 v = xp[i];
                sum += v;
                xv[t][i] = v * ((i & 1) ? sHi : sLo);
            }
            xs[t] = dot(sum, float4(1.0f));
        }
        const int g = k / p.gs;
        const ulong off = ulong(k) >> 1;
        for (int r = 0; r < R; r++) {
            const int rr = min(r, nr - 1);
            uint wv[NW];
            if (NW == 2) { const uint2 u = *(device const uint2*)(wb + ulong(rr) * rowBytes + off); wv[0] = u.x; wv[NW - 1] = u.y; }
            else wv[0] = *(device const uint*)(wb + ulong(rr) * rowBytes + off);
            float4 q[2 * NW];
            for (int i = 0; i < NW; i++) { q[2 * i] = float4(uint4(wv[i]) & mLo); q[2 * i + 1] = float4(uint4(wv[i]) & mHi); }
            const float s = float(sb[rr * gpr + g]), b = float(bb[rr * gpr + g]);
            for (int t = 0; t < TT; t++) {
                float d = 0.0f;
                for (int i = 0; i < 2 * NW; i++) d += dot(q[i], xv[t][i]);
                acc[r][t] += s * d + b * xs[t];
            }
        }
    }
    for (int r = 0; r < R; r++) {
        for (int t = 0; t < TT; t++) {
            const float v = simd_sum(acc[r][t]);
            if (lane == 0 && r < nr && t < nt)
                y[t * p.yStride + gRow + r] = v + (p.hasBias ? float(rb[rowBase + r]) : 0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill path for dense weights (dgemm): tiled GEMM on simdgroup matrices. Y[T, O] = X[T, K] · W[O, K]ᵀ
// Threadgroup tile: 32 tokens × 32 output rows, K-step 32, 4 simdgroups (2×2),
// each owning a 16×16 block of 8×8 accumulators. Weights are dequantized into
// threadgroup memory once per tile and shared by all 32 tokens. (Quantized weights: qgemm below.)
// ---------------------------------------------------------------------------
#define GBM 32
#define GBN 32
#define GBK 32

inline void gemm_tile_mma(threadgroup const float* Xs, threadgroup const float* Ws,
                          thread simdgroup_matrix<float, 8, 8> (&C)[2][2], uint sm, uint sn) {
    for (int kk = 0; kk < GBK; kk += 8) {
        simdgroup_matrix<float, 8, 8> A[2], B[2];
        for (int i = 0; i < 2; i++)
            simdgroup_load(A[i], Xs + (sm * 16 + i * 8) * GBK + kk, GBK);
        for (int j = 0; j < 2; j++)
            simdgroup_load(B[j], Ws + (sn * 16 + j * 8) * GBK + kk, GBK, ulong2(0, 0), true);
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
    }
}

inline void gemm_load_x(threadgroup float* Xs, device const float* x, constant MMParams& p,
                        int tBase, int k0, uint tid) {
    // 32×32 floats, 128 threads → 8 floats (two float4) per thread
    for (int i = 0; i < 2; i++) {
        const int idx = int(tid) * 2 + i;          // float4 index 0..255
        const int r = idx / (GBK / 4), c4 = idx % (GBK / 4);
        float4 v = float4(0);
        if (tBase + r < p.T) v = *(device const float4*)(x + (tBase + r) * p.xStride + k0 + c4 * 4);
        *(threadgroup float4*)(Xs + r * GBK + c4 * 4) = v;
    }
}

inline void gemm_store(threadgroup float* S, thread simdgroup_matrix<float, 8, 8> (&C)[2][2],
                       device float* y, constant MMParams& p, int tBase, int oBase, uint sm, uint sn, uint tid) {
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            simdgroup_store(C[i][j], S + (sm * 16 + i * 8) * GBN + sn * 16 + j * 8, GBN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < GBM * GBN; idx += 128) {
        const int r = idx / GBN, c = idx % GBN;
        if (tBase + r < p.T && oBase + c < p.O) y[(tBase + r) * p.yStride + oBase + c] = S[idx];
    }
}

// ---------------------------------------------------------------------------
// Prefill GEMM for quantized weights: 4 simdgroups (2×2), each owning NI×NJ 8×8
// accumulators, so the threadgroup tile is 16 NI tokens × 16 NJ output rows,
// K-step 32. qgemm_* is NI = NJ = 2 (32×32); qgemm64_* is NI = NJ = 4 (64×64,
// 4 multiply-accumulates per fragment loaded from threadgroup memory instead of 2).
// Every output element sees the same chain in both (fp32 dequant s * q + b, 8×8×8
// MMAs with k ascending in steps of 8), so the two tiles give identical results.
// Rows past T / O are clamped rather than zeroed: they only feed outputs that are
// dropped. Measured on M2 Pro: full unrolling is essential (without it the 4×4 tile
// runs 4× slower); PAD = 4 (LD = 36) eliminates bank conflicts on 32×32, 32×64 and
// 128×64, while 64×64 keeps PAD = 0 (16 KB) so two threadgroups fit in 32 KB.
// ---------------------------------------------------------------------------

// 8 consecutive weights of one row, dequantized to fp32 (zeros when !ok).
// 4-bit uses shift-free mask extraction scaled by exact powers of 2 before fma(q, s, b),
// avoiding subnormal scale underflow and staying bit-identical to shifts for all fp32/bf16/f16 scales.
template <int BITS, typename T>
inline void gemm_dequant8(device const uchar* wrow, device const T* srow, device const T* brow,
                          int k, int g, bool ok, thread float4& qa, thread float4& qb) {
    qa = float4(0); qb = float4(0);
    if (ok) {
        const float s = float(srow[g]), b = float(brow[g]);
        if (BITS == 4) {
            const uint w = *(device const uint*)(wrow + (ulong(k) >> 1));
            const float4 sLo = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
            const float4 sHi = sLo * (1.0f / 65536.0f);
            const uint4 wi = uint4(w);
            qa = fma(float4(wi & uint4(0xFu, 0xF0u, 0xF00u, 0xF000u)) * sLo, s, b);
            qb = fma(float4(wi & uint4(0xF0000u, 0xF00000u, 0xF000000u, 0xF0000000u)) * sHi, s, b);
        } else {
            unpack8<BITS>(wrow + ulong(k) * BITS / 8, qa, qb);
            qa = qa * s + b; qb = qb * s + b;
        }
    }
}

template <int BITS, typename T, int NI, int NJ, int PAD>
kernel void qgemm(device const uchar* wA     [[buffer(0)]],
                  device const T*     sA     [[buffer(1)]],
                  device const T*     bA     [[buffer(2)]],
                  device const float* x      [[buffer(3)]],
                  device float*       y      [[buffer(4)]],
                  constant MMParams&  p      [[buffer(5)]],
                  device const uchar* wB     [[buffer(6)]],
                  device const T*     sB     [[buffer(7)]],
                  device const T*     bB     [[buffer(8)]],
                  device const uchar* wC     [[buffer(9)]],
                  device const T*     sC     [[buffer(10)]],
                  device const T*     bC     [[buffer(11)]],
                  uint2 tgid [[threadgroup_position_in_grid]],
                  uint  tid  [[thread_index_in_threadgroup]],
                  uint  sgid [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 16 * NI, BN = 16 * NJ, BK = GBK, LD = BK + PAD;
    constexpr int XV = BM / 16;                 // float4s of x per thread per K-step
    constexpr int WV = BN / 32;                 // 8-weight chunks per thread per K-step
    constexpr int SH = (BM + BN) * LD > BM * BN ? (BM + BN) * LD : BM * BN;
    alignas(16) threadgroup float sh[SH];       // Xs then Ws; reused to stage edge tiles
    threadgroup float* Xs = sh;
    threadgroup float* Ws = sh + BM * LD;
    const int oBase = int(tgid.x) * BN, tBase = int(tgid.y) * BM;
    device const uchar* w = wA; device const T* scales = sA; device const T* biases = bA;
    int rBase = oBase, oPart = p.o1 > 0 ? p.o1 : p.O;
    if (p.o1 > 0 && oBase >= p.o1) {
        if (oBase < p.o1 + p.o2) { w = wB; scales = sB; biases = bB; rBase = oBase - p.o1; oPart = p.o2; }
        else { w = wC; scales = sC; biases = bC; rBase = oBase - p.o1 - p.o2; oPart = p.O - p.o1 - p.o2; }
    }
    const int sm = int(sgid) / 2, sn = int(sgid) % 2;
    simdgroup_matrix<float, 8, 8> C[NI][NJ];
    UNROLL for (int i = 0; i < NI; i++) UNROLL for (int j = 0; j < NJ; j++) C[i][j] = simdgroup_matrix<float, 8, 8>(0);
    const ulong rowBytes = ulong(p.K) * BITS / 8;
    const int gpr = p.K / p.gs;
    // Weights: thread → rows tid / 4 + 32 v, 8-value chunk tid % 4.
    const int wr = int(tid) / 4, wc = int(tid) % 4;
    ulong wo[WV];
    UNROLL for (int v = 0; v < WV; v++) wo[v] = ulong(min(rBase + wr + 32 * v, oPart - 1));
    // Activations: thread → token rows tid / 8 + 16 v, columns (tid % 8) * 4 ..< + 4.
    const int xr = int(tid) / 8, xc = (int(tid) % 8) * 4;
    int xo[XV];
    UNROLL for (int v = 0; v < XV; v++) xo[v] = min(tBase + xr + 16 * v, p.T - 1) * p.xStride + xc;
    for (int k0 = 0; k0 < p.K; k0 += BK) {
        const int g = (p.gs & 31) == 0 ? (k0 / p.gs) : ((k0 + wc * 8) / p.gs);
        UNROLL for (int v = 0; v < WV; v++) {
            float4 qa, qb;
            gemm_dequant8<BITS, T>(w + wo[v] * rowBytes, scales + wo[v] * gpr, biases + wo[v] * gpr, k0 + wc * 8, g, true, qa, qb);
            *(threadgroup float4*)(Ws + (wr + 32 * v) * LD + wc * 8) = qa;
            *(threadgroup float4*)(Ws + (wr + 32 * v) * LD + wc * 8 + 4) = qb;
        }
        UNROLL for (int v = 0; v < XV; v++)
            *(threadgroup float4*)(Xs + (xr + 16 * v) * LD + xc) = *(device const float4*)(x + xo[v] + k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<float, 8, 8> A[NI], B[NJ];
            UNROLL for (int i = 0; i < NI; i++) simdgroup_load(A[i], Xs + (sm * 8 * NI + i * 8) * LD + kk, LD);
            UNROLL for (int j = 0; j < NJ; j++) simdgroup_load(B[j], Ws + (sn * 8 * NJ + j * 8) * LD + kk, LD, ulong2(0, 0), true);
            UNROLL for (int i = 0; i < NI; i++)
                UNROLL for (int j = 0; j < NJ; j++)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tBase + BM <= p.T && oBase + BN <= p.O) {
        device float* yb = y + (tBase + sm * 8 * NI) * p.yStride + oBase + sn * 8 * NJ;
        UNROLL for (int i = 0; i < NI; i++)
            UNROLL for (int j = 0; j < NJ; j++)
                simdgroup_store(C[i][j], yb + (i * 8) * p.yStride + j * 8, p.yStride);
        return;
    }
    UNROLL for (int i = 0; i < NI; i++)
        UNROLL for (int j = 0; j < NJ; j++)
            simdgroup_store(C[i][j], sh + (sm * 8 * NI + i * 8) * BN + sn * 8 * NJ + j * 8, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < BM * BN; idx += 128) {
        const int r = idx / BN, c = idx % BN;
        if (tBase + r < p.T && oBase + c < p.O) y[(tBase + r) * p.yStride + oBase + c] = sh[idx];
    }
}

// 128 × 64 prefill GEMM tile: 8 simdgroups (4 × 2, 256 threads), each owning 4 × 4 fp32 8×8
// accumulators, BK = 32, LD = 36 (bank-conflict-free, 27.6 KB). Each dequantized weight is reused
// across 128 tokens (half the weight bandwidth and dequantization work of 64×64) and every thread
// dequantizes one 8-weight chunk per K-step. Supports fused [A | B | C] projections when each
// part's outDim is a multiple of 64. Identical fp32 arithmetic chain to qgemm.
template <int BITS, typename T>
kernel void qgemm128x64(device const uchar* wA     [[buffer(0)]],
                        device const T*     sA     [[buffer(1)]],
                        device const T*     bA     [[buffer(2)]],
                        device const float* x      [[buffer(3)]],
                        device float*       y      [[buffer(4)]],
                        constant MMParams&  p      [[buffer(5)]],
                        device const uchar* wB     [[buffer(6)]],
                        device const T*     sB     [[buffer(7)]],
                        device const T*     bB     [[buffer(8)]],
                        device const uchar* wC     [[buffer(9)]],
                        device const T*     sC     [[buffer(10)]],
                        device const T*     bC     [[buffer(11)]],
                        uint2 tgid [[threadgroup_position_in_grid]],
                        uint  tid  [[thread_index_in_threadgroup]],
                        uint  sgid [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 128, BN = 64, BK = 32, LD = 36;
    alignas(16) threadgroup float sh[(BM + BN) * LD];
    threadgroup float* Xs = sh;
    threadgroup float* Ws = sh + BM * LD;
    const int oBase = int(tgid.x) * BN, tBase = int(tgid.y) * BM;
    device const uchar* w = wA; device const T* scales = sA; device const T* biases = bA;
    int rBase = oBase, oPart = p.o1 > 0 ? p.o1 : p.O;
    if (p.o1 > 0 && oBase >= p.o1) {
        if (oBase < p.o1 + p.o2) { w = wB; scales = sB; biases = bB; rBase = oBase - p.o1; oPart = p.o2; }
        else { w = wC; scales = sC; biases = bC; rBase = oBase - p.o1 - p.o2; oPart = p.O - p.o1 - p.o2; }
    }
    const int sm = int(sgid) / 2, sn = int(sgid) % 2;   // sm in 0..3, sn in 0..1
    simdgroup_matrix<float, 8, 8> C[4][4];
    UNROLL for (int i = 0; i < 4; i++) UNROLL for (int j = 0; j < 4; j++) C[i][j] = simdgroup_matrix<float, 8, 8>(0);
    const ulong rowBytes = ulong(p.K) * BITS / 8;
    const int gpr = p.K / p.gs;
    const int wr = int(tid) / 4, wc = int(tid) % 4;
    const ulong wo = ulong(min(rBase + wr, oPart - 1));
    device const uchar* wrow = w + wo * rowBytes;
    device const T* srow = scales + wo * ulong(gpr);
    device const T* brow = biases + wo * ulong(gpr);
    const int xr = int(tid) / 8, xc = (int(tid) % 8) * 4;
    int xo[4];
    UNROLL for (int v = 0; v < 4; v++) xo[v] = min(tBase + xr + 32 * v, p.T - 1) * p.xStride + xc;
    for (int k0 = 0; k0 < p.K; k0 += BK) {
        const int g = (p.gs & 31) == 0 ? (k0 / p.gs) : ((k0 + wc * 8) / p.gs);
        float4 qa, qb;
        gemm_dequant8<BITS, T>(wrow, srow, brow, k0 + wc * 8, g, true, qa, qb);
        *(threadgroup float4*)(Ws + wr * LD + wc * 8) = qa;
        *(threadgroup float4*)(Ws + wr * LD + wc * 8 + 4) = qb;
        UNROLL for (int v = 0; v < 4; v++)
            *(threadgroup float4*)(Xs + (xr + 32 * v) * LD + xc) = *(device const float4*)(x + xo[v] + k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<float, 8, 8> A[4], B[4];
            UNROLL for (int i = 0; i < 4; i++) simdgroup_load(A[i], Xs + (sm * 32 + i * 8) * LD + kk, LD);
            UNROLL for (int j = 0; j < 4; j++) simdgroup_load(B[j], Ws + (sn * 32 + j * 8) * LD + kk, LD, ulong2(0, 0), true);
            UNROLL for (int i = 0; i < 4; i++)
                UNROLL for (int j = 0; j < 4; j++)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tBase + BM <= p.T && oBase + BN <= p.O) {
        device float* yb = y + (tBase + sm * 32) * p.yStride + oBase + sn * 32;
        UNROLL for (int i = 0; i < 4; i++)
            UNROLL for (int j = 0; j < 4; j++)
                simdgroup_store(C[i][j], yb + (i * 8) * p.yStride + j * 8, p.yStride);
        return;
    }
    // Edge tile: stage in two 64×64 halves (4,096 floats each <= 6,912 floats in sh).
    for (int half_ = 0; half_ < 2; half_++) {
        if (half_ > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm / 2 == half_) {
            UNROLL for (int i = 0; i < 4; i++)
                UNROLL for (int j = 0; j < 4; j++)
                    simdgroup_store(C[i][j], sh + ((sm % 2) * 32 + i * 8) * BN + sn * 32 + j * 8, BN);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int r0 = tBase + half_ * 64;
        for (int idx = int(tid); idx < 64 * BN; idx += 256) {
            const int r = idx / BN, c = idx % BN;
            if (r0 + r < p.T && oBase + c < p.O) y[(r0 + r) * p.yStride + oBase + c] = sh[idx];
        }
    }
}

// ---------------------------------------------------------------------------
// Short prompts (5..16 tokens): BM = 8 or 16 token tile, K-step 64, matching
// qgemm's fp32 MMA chain so tiles agree bitwise.
// ---------------------------------------------------------------------------
#define SBK 64

template <int BITS, typename T, int BM>
kernel void qgemms(device const uchar* w      [[buffer(0)]],
                   device const T*     scales [[buffer(1)]],
                   device const T*     biases [[buffer(2)]],
                   device const float* x      [[buffer(3)]],
                   device float*       y      [[buffer(4)]],
                   constant MMParams&  p      [[buffer(5)]],
                   uint2 tgid [[threadgroup_position_in_grid]],
                   uint  tid  [[thread_index_in_threadgroup]],
                   uint  sgid [[simdgroup_index_in_threadgroup]]) {
    static_assert(BM == 8 || BM == 16, "token tile");
    constexpr int XV = BM * SBK / 4 / 128;      // float4s of x staged per thread per step (1 or 2)
    threadgroup float Xs[BM * SBK];             // also the output staging area (BM × GBN floats)
    threadgroup float Ws[GBN * SBK];
    const int oBase = int(tgid.x) * GBN, tBase = int(tgid.y) * BM;
    const int sn = int(sgid);                   // output columns sn*8 ..< sn*8+8 of the tile
    simdgroup_matrix<float, 8, 8> C[BM / 8];
    for (int i = 0; i < BM / 8; i++) C[i] = simdgroup_matrix<float, 8, 8>(0);
    const ulong rowBytes = ulong(p.K) * BITS / 8;
    const int gpr = p.K / p.gs;
    const int wr = int(tid) / 4, wc = int(tid) % 4;
    const int orow = oBase + wr;
    const bool rowOK = orow < p.O;
    const ulong srcRow = rowOK ? ulong(orow) : 0ul;
    device const uchar* wrow = w + srcRow * rowBytes;
    device const T* srow = scales + srcRow * ulong(gpr);
    device const T* brow = biases + srcRow * ulong(gpr);
    int xr[XV], xc[XV];
    bool xok[XV];
    for (int v = 0; v < XV; v++) {
        const int idx = int(tid) + 128 * v;
        xr[v] = idx / (SBK / 4); xc[v] = (idx % (SBK / 4)) * 4;
        xok[v] = tBase + xr[v] < p.T;
    }
    float4 wq[4], xq[XV];
    gemm_dequant8<BITS, T>(wrow, srow, brow, wc * 8, (wc * 8) / p.gs, rowOK, wq[0], wq[1]);
    gemm_dequant8<BITS, T>(wrow, srow, brow, (wc + 4) * 8, ((wc + 4) * 8) / p.gs, rowOK, wq[2], wq[3]);
    for (int v = 0; v < XV; v++)
        xq[v] = xok[v] ? *(device const float4*)(x + (tBase + xr[v]) * p.xStride + xc[v]) : float4(0);
    for (int k0 = 0; k0 < p.K; k0 += SBK) {
        for (int v = 0; v < XV; v++) *(threadgroup float4*)(Xs + xr[v] * SBK + xc[v]) = xq[v];
        *(threadgroup float4*)(Ws + wr * SBK + wc * 8) = wq[0];
        *(threadgroup float4*)(Ws + wr * SBK + wc * 8 + 4) = wq[1];
        *(threadgroup float4*)(Ws + wr * SBK + (wc + 4) * 8) = wq[2];
        *(threadgroup float4*)(Ws + wr * SBK + (wc + 4) * 8 + 4) = wq[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int kn = k0 + SBK;
        if (kn < p.K) {                         // prefetch the next step while this one multiplies
            gemm_dequant8<BITS, T>(wrow, srow, brow, kn + wc * 8, (kn + wc * 8) / p.gs, rowOK, wq[0], wq[1]);
            gemm_dequant8<BITS, T>(wrow, srow, brow, kn + (wc + 4) * 8, (kn + (wc + 4) * 8) / p.gs, rowOK, wq[2], wq[3]);
            for (int v = 0; v < XV; v++)
                xq[v] = xok[v] ? *(device const float4*)(x + (tBase + xr[v]) * p.xStride + kn + xc[v]) : float4(0);
        }
        UNROLL for (int kk = 0; kk < SBK; kk += 8) {
            simdgroup_matrix<float, 8, 8> A, B;
            simdgroup_load(B, Ws + (sn * 8) * SBK + kk, SBK, ulong2(0, 0), true);
            UNROLL for (int i = 0; i < BM / 8; i++) {
                simdgroup_load(A, Xs + (i * 8) * SBK + kk, SBK);
                simdgroup_multiply_accumulate(C[i], A, B, C[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < BM / 8; i++) simdgroup_store(C[i], Xs + (i * 8) * GBN + sn * 8, GBN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < BM * GBN; idx += 128) {
        const int r = idx / GBN, c = idx % GBN;
        if (tBase + r < p.T && oBase + c < p.O) y[(tBase + r) * p.yStride + oBase + c] = Xs[idx];
    }
}

template <typename T>
kernel void dgemm(device const T*     w [[buffer(0)]],
                  device const float* x [[buffer(3)]],
                  device float*       y [[buffer(4)]],
                  constant MMParams&  p [[buffer(5)]],
                  uint2 tgid [[threadgroup_position_in_grid]],
                  uint  tid  [[thread_index_in_threadgroup]],
                  uint  sgid [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[GBM * GBK];
    threadgroup float Ws[GBN * GBK];
    const int oBase = int(tgid.x) * GBN, tBase = int(tgid.y) * GBM;
    const uint sm = sgid / 2, sn = sgid % 2;
    simdgroup_matrix<float, 8, 8> C[2][2];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) C[i][j] = simdgroup_matrix<float, 8, 8>(0);
    const int wr = int(tid) / 4, wc = int(tid) % 4;
    const int orow = oBase + wr;
    for (int k0 = 0; k0 < p.K; k0 += GBK) {
        gemm_load_x(Xs, x, p, tBase, k0, tid);
        for (int i = 0; i < 8; i++)
            Ws[wr * GBK + wc * 8 + i] = orow < p.O ? float(w[ulong(orow) * ulong(p.K) + k0 + wc * 8 + i]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_tile_mma(Xs, Ws, C, sm, sn);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    gemm_store(Xs, C, y, p, tBase, oBase, sm, sn, tid);
}

// Dense matmul with half / bfloat / float weights.
template <typename T, int TT>
kernel void dmm(device const T*     w [[buffer(0)]],
                device const float* x [[buffer(3)]],
                device float*       y [[buffer(4)]],
                constant MMParams&  p [[buffer(5)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint  sgid [[simdgroup_index_in_threadgroup]],
                uint  lane [[thread_index_in_simdgroup]]) {
    const int rowBase = (int(tgid.x) * QNSG + int(sgid)) * QROWS;
    const int tBase = int(tgid.y) * TT;
    if (rowBase >= p.O) return;
    const int nt = min(TT, p.T - tBase);
    const int chunks = p.K / 4;
    const int nr = min(QROWS, p.O - rowBase);
    float acc[QROWS][TT];
    for (int r = 0; r < QROWS; r++) for (int t = 0; t < TT; t++) acc[r][t] = 0.0f;
    for (int c = int(lane); c < chunks; c += 32) {
        const int k = c * 4;
        float4 xv[TT];
        for (int t = 0; t < TT; t++)
            xv[t] = (t < nt) ? *(device const float4*)(x + (tBase + t) * p.xStride + k) : float4(0);
        for (int r = 0; r < nr; r++) {
            device const T* wp = w + ulong(rowBase + r) * ulong(p.K) + k;
            const float4 wv = float4(float(wp[0]), float(wp[1]), float(wp[2]), float(wp[3]));
            for (int t = 0; t < TT; t++) acc[r][t] += dot(wv, xv[t]);
        }
    }
    for (int r = 0; r < nr; r++) {
        for (int t = 0; t < TT; t++) {
            const float v = simd_sum(acc[r][t]);
            if (lane == 0 && t < nt) y[(tBase + t) * p.yStride + rowBase + r] = v;
        }
    }
}

// Embedding lookups -------------------------------------------------------
template <int BITS, typename T>
kernel void qembed(device const uchar* w      [[buffer(0)]],
                   device const T*     scales [[buffer(1)]],
                   device const T*     biases [[buffer(2)]],
                   device const int*   ids    [[buffer(3)]],
                   device float*       out    [[buffer(4)]],
                   constant MMParams&  p      [[buffer(5)]],
                   uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x), t = int(gid.y);
    if (c >= p.K / 8 || t >= p.T) return;
    const int row = ids[t];
    const ulong rowBytes = ulong(p.K) * BITS / 8;
    float4 qa, qb;
    unpack8<BITS>(w + ulong(row) * rowBytes + ulong(c) * BITS, qa, qb);
    const int gpr = p.K / p.gs;
    const int g = (c * 8) / p.gs;
    const float s = float(scales[row * gpr + g]);
    const float b = float(biases[row * gpr + g]);
    device float4* o = (device float4*)(out + t * p.K + c * 8);
    o[0] = qa * s + b;
    o[1] = qb * s + b;
}

template <typename T>
kernel void dembed(device const T*    w   [[buffer(0)]],
                   device const int*  ids [[buffer(3)]],
                   device float*      out [[buffer(4)]],
                   constant MMParams& p   [[buffer(5)]],
                   uint2 gid [[thread_position_in_grid]]) {
    const int k = int(gid.x), t = int(gid.y);
    if (k >= p.K || t >= p.T) return;
    out[t * p.K + k] = float(w[ulong(ids[t]) * ulong(p.K) + k]);
}

// RMSNorm over rows; also used per-head for q_norm / k_norm. ----------------
template <typename T>
kernel void rms_norm(device const float* x [[buffer(0)]],
                     device float*       y [[buffer(1)]],
                     device const T*     w [[buffer(2)]],
                     constant NormParams& p [[buffer(3)]],
                     uint row  [[threadgroup_position_in_grid]],
                     uint tid  [[thread_index_in_threadgroup]],
                     uint tsz  [[threads_per_threadgroup]],
                     uint sgid [[simdgroup_index_in_threadgroup]],
                     uint nsg  [[simdgroups_per_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const int t = int(row) / p.headsPerRow, h = int(row) % p.headsPerRow;
    device const float* xr = x + t * p.rowStride + h * p.dim;
    device float* yr = y + t * p.rowStride + h * p.dim;
    const int n4 = p.dim / 4;   // dim is a multiple of 4 and the rows are 16-byte aligned (checked on the host)
    threadgroup float buf[32];
    if (n4 <= int(tsz)) {
        const float4 v = int(tid) < n4 ? ((device const float4*)xr)[tid] : float4(0.0f);
        float ss = simd_sum(dot(v, v));
        if (lane == 0) buf[sgid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
            float s = lane < nsg ? buf[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0) buf[0] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(buf[0] / float(p.dim) + p.eps);
        if (int(tid) < n4) {
            const float4 ww = float4(float(w[4 * tid]), float(w[4 * tid + 1]), float(w[4 * tid + 2]), float(w[4 * tid + 3]));
            ((device float4*)yr)[tid] = v * inv * ww;
        }
        return;
    }
    float ss = 0.0f;
    for (int i = int(tid); i < n4; i += int(tsz)) { const float4 v = ((device const float4*)xr)[i]; ss += dot(v, v); }
    ss = simd_sum(ss);
    if (lane == 0) buf[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float v = lane < nsg ? buf[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) buf[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(buf[0] / float(p.dim) + p.eps);
    for (int i = int(tid); i < n4; i += int(tsz)) {
        const float4 v = ((device const float4*)xr)[i];
        const float4 ww = float4(float(w[4 * i]), float(w[4 * i + 1]), float(w[4 * i + 2]), float(w[4 * i + 3]));
        ((device float4*)yr)[i] = v * inv * ww;
    }
}

// Fused post-projection step, one threadgroup (D threads) per (head, token):
//   q heads: optional per-head RMSNorm, RoPE, written back in place
//   k heads: optional per-head RMSNorm, RoPE, appended to the K cache
//   v heads: optional weightless RMSNorm (Gemma 4), appended to the V cache; with kEqV they
//            read the raw k head (Gemma 4 global layers without v_proj)
// D <= 1024 (checked on the host). Dispatch only the nH q heads for a layer that reuses
// another layer's KV cache.
struct QKVPostParams { int D; int nH; int nKV; int rowStride; int offset; int maxSeq; int traditional; int rotDim; float eps; int hasNorm; int vNorm; int kEqV; int gateHeads; };

template <typename T>
kernel void qkv_post(device float*       qkv     [[buffer(0)]],
                     device const float* invFreq [[buffer(1)]],
                     device half*        kc      [[buffer(2)]],
                     device half*        vc      [[buffer(3)]],
                     device const T*     qn      [[buffer(4)]],
                     device const T*     kn      [[buffer(5)]],
                     constant QKVPostParams& p   [[buffer(6)]],
                     threadgroup float*  buf     [[threadgroup(0)]],
                     uint2 tg   [[threadgroup_position_in_grid]],
                     uint  tid  [[thread_index_in_threadgroup]],
                     uint  sgid [[simdgroup_index_in_threadgroup]],
                     uint  nsg  [[simdgroups_per_threadgroup]],
                     uint  lane [[thread_index_in_simdgroup]]) {
    const int h = int(tg.x), t = int(tg.y), i = int(tid);
    // gateHeads: Qwen 3.5 rows hold [q | output gate | k | v]; k and v sit gateHeads heads further on.
    device float* base = qkv + t * p.rowStride + (h + (h >= p.nH ? p.gateHeads : 0)) * p.D;
    const int pos = p.offset + t;
    const int row = kv_slot(pos, p.maxSeq);
    const bool isV = h >= p.nH + p.nKV;
    float v = (isV && p.kEqV) ? base[i - p.nKV * p.D] : base[i];
    threadgroup float red[32];
    if (isV) {
        if (p.vNorm) {   // uniform per threadgroup
            float ss = simd_sum(v * v);
            if (lane == 0) red[sgid] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0;
            for (uint s = 0; s < nsg; s++) tot += red[s];
            v *= rsqrt(tot / float(p.D) + p.eps);
        }
        vc[(ulong(h - p.nH - p.nKV) * ulong(p.maxSeq) + ulong(row)) * ulong(p.D) + i] = half(v);
        return;
    }
    const bool isQ = h < p.nH;
    if (p.hasNorm) {
        float ss = simd_sum(v * v);
        if (lane == 0) red[sgid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0;
        for (uint s = 0; s < nsg; s++) tot += red[s];
        v = v * rsqrt(tot / float(p.D) + p.eps) * float(isQ ? qn[i] : kn[i]);
    }
    buf[i] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = v;
    if (i < p.rotDim) {
        const int half_ = p.rotDim / 2;
        int fi, partner; bool first;
        if (p.traditional) { fi = i / 2; partner = i ^ 1; first = (i & 1) == 0; }
        else { fi = i % half_; first = i < half_; partner = first ? i + half_ : i - half_; }
        const float ang = float(pos) * invFreq[fi];
        const float c = precise::cos(ang), s = precise::sin(ang);
        out = first ? v * c - buf[partner] * s : v * c + buf[partner] * s;
    }
    if (isQ) base[i] = out;
    else kc[(ulong(h - p.nH) * ulong(p.maxSeq) + ulong(row)) * ulong(p.D) + i] = half(out);
}

// h += r; y = RMSNorm(h) * w   (residual add fused with the next norm)
template <typename T>
kernel void add_rms_norm(device float*       hbuf [[buffer(0)]],
                         device const float* r    [[buffer(1)]],
                         device float*       y    [[buffer(2)]],
                         device const T*     w    [[buffer(3)]],
                         constant NormParams& p   [[buffer(4)]],
                         uint row  [[threadgroup_position_in_grid]],
                         uint tid  [[thread_index_in_threadgroup]],
                         uint tsz  [[threads_per_threadgroup]],
                         uint sgid [[simdgroup_index_in_threadgroup]],
                         uint nsg  [[simdgroups_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    device float* hr = hbuf + row * p.rowStride;
    device const float* rr = r + row * p.rowStride;
    device float* yr = y + row * p.rowStride;
    const int n4 = p.dim / 4;   // dim is a multiple of 4 and the rows are 16-byte aligned (checked on the host)
    threadgroup float buf[32];
    if (n4 <= int(tsz)) {
        float4 v = float4(0.0f);
        if (int(tid) < n4) {
            v = ((device const float4*)hr)[tid] + ((device const float4*)rr)[tid];
            ((device float4*)hr)[tid] = v;
        }
        float ss = simd_sum(dot(v, v));
        if (lane == 0) buf[sgid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0;
        for (uint s = 0; s < nsg; s++) tot += buf[s];
        const float inv = rsqrt(tot / float(p.dim) + p.eps);
        if (int(tid) < n4) {
            const float4 ww = float4(float(w[4 * tid]), float(w[4 * tid + 1]), float(w[4 * tid + 2]), float(w[4 * tid + 3]));
            ((device float4*)yr)[tid] = v * inv * ww;
        }
        return;
    }
    float ss = 0.0f;
    for (int i = int(tid); i < n4; i += int(tsz)) {
        const float4 v = ((device const float4*)hr)[i] + ((device const float4*)rr)[i];
        ((device float4*)hr)[i] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) buf[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint s = 0; s < nsg; s++) tot += buf[s];
    const float inv = rsqrt(tot / float(p.dim) + p.eps);
    for (int i = int(tid); i < n4; i += int(tsz)) {
        const float4 v = ((device const float4*)hr)[i];
        const float4 ww = float4(float(w[4 * i]), float(w[4 * i + 1]), float(w[4 * i + 2]), float(w[4 * i + 3]));
        ((device float4*)yr)[i] = v * inv * ww;
    }
}

// h = (h + RMSNorm(r) * wr) * hScale; y = RMSNorm(h) * w   (Gemma 2/3/4: the block output is
// normalized before the residual add, fused with the next norm; hScale is Gemma 4's layer_scalar)
template <typename T>
kernel void norm_add_rms_norm(device float*       hbuf [[buffer(0)]],
                              device const float* r    [[buffer(1)]],
                              device float*       y    [[buffer(2)]],
                              device const T*     w    [[buffer(3)]],
                              constant NormParams& p   [[buffer(4)]],
                              device const T*     wr   [[buffer(5)]],
                              constant float&     hScale [[buffer(6)]],
                              uint row  [[threadgroup_position_in_grid]],
                              uint tid  [[thread_index_in_threadgroup]],
                              uint tsz  [[threads_per_threadgroup]],
                              uint sgid [[simdgroup_index_in_threadgroup]],
                              uint nsg  [[simdgroups_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    device float* hr = hbuf + row * p.rowStride;
    device const float* rr = r + row * p.rowStride;
    device float* yr = y + row * p.rowStride;
    const int n4 = p.dim / 4;   // dim is a multiple of 4 and the rows are 16-byte aligned (checked on the host)
    threadgroup float buf[2][32];
    if (n4 <= int(tsz)) {
        const float4 rv = int(tid) < n4 ? ((device const float4*)rr)[tid] : float4(0.0f);
        float ss = simd_sum(dot(rv, rv));
        if (lane == 0) buf[0][sgid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0;
        for (uint s = 0; s < nsg; s++) tot += buf[0][s];
        const float invR = rsqrt(tot / float(p.dim) + p.eps);
        float4 v = float4(0.0f);
        if (int(tid) < n4) {
            const float4 ww = float4(float(wr[4 * tid]), float(wr[4 * tid + 1]), float(wr[4 * tid + 2]), float(wr[4 * tid + 3]));
            v = (((device const float4*)hr)[tid] + rv * invR * ww) * hScale;
            ((device float4*)hr)[tid] = v;
        }
        ss = simd_sum(dot(v, v));
        if (lane == 0) buf[1][sgid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tot = 0;
        for (uint s = 0; s < nsg; s++) tot += buf[1][s];
        const float inv = rsqrt(tot / float(p.dim) + p.eps);
        if (int(tid) < n4) {
            const float4 ww = float4(float(w[4 * tid]), float(w[4 * tid + 1]), float(w[4 * tid + 2]), float(w[4 * tid + 3]));
            ((device float4*)yr)[tid] = v * inv * ww;
        }
        return;
    }
    float ss = 0.0f;
    for (int i = int(tid); i < n4; i += int(tsz)) { const float4 v = ((device const float4*)rr)[i]; ss += dot(v, v); }
    ss = simd_sum(ss);
    if (lane == 0) buf[0][sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint s = 0; s < nsg; s++) tot += buf[0][s];
    const float invR = rsqrt(tot / float(p.dim) + p.eps);
    ss = 0.0f;
    for (int i = int(tid); i < n4; i += int(tsz)) {
        const float4 ww = float4(float(wr[4 * i]), float(wr[4 * i + 1]), float(wr[4 * i + 2]), float(wr[4 * i + 3]));
        const float4 v = (((device const float4*)hr)[i] + ((device const float4*)rr)[i] * invR * ww) * hScale;
        ((device float4*)hr)[i] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) buf[1][sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tot = 0;
    for (uint s = 0; s < nsg; s++) tot += buf[1][s];
    const float inv = rsqrt(tot / float(p.dim) + p.eps);
    for (int i = int(tid); i < n4; i += int(tsz)) {
        const float4 v = ((device const float4*)hr)[i];
        const float4 ww = float4(float(w[4 * i]), float(w[4 * i + 1]), float(w[4 * i + 2]), float(w[4 * i + 3]));
        ((device float4*)yr)[i] = v * inv * ww;
    }
}

// Causal attention over the KV cache with grouped-query heads.
// One threadgroup per (head, query token); ANSG simdgroups split the keys
// (simdgroup s takes keys s, s+ANSG, ...) and keep an online softmax, then
// merge their partial results in simdgroup order.
// Contiguous lane ownership (lane owns dims [lane*E ..< (lane+1)*E]) enables
// 4/8/16-byte coalesced vector loads of Q, K, V and output stores; all four
// decode attention kernels share this layout so split and full-budget sparse
// stay bit-identical to single-threadgroup decode.
#define AU 2

template <int E>
inline void attn_load_q(device const float* q, float scale, uint lane, thread float* qr) {
    device const float* qp = q + int(lane) * E;
    if (E == 2) {
        const float2 v = *(device const float2*)qp * scale;
        qr[0] = v.x; qr[1] = v.y;
    } else if (E == 4) {
        const float4 v = *(device const float4*)qp * scale;
        qr[0] = v.x; qr[1] = v.y; qr[2] = v.z; qr[3] = v.w;
    } else if (E == 8) {
        device const float4* q4 = (device const float4*)qp;
        const float4 v0 = q4[0] * scale, v1 = q4[1] * scale;
        qr[0] = v0.x; qr[1] = v0.y; qr[2] = v0.z; qr[3] = v0.w;
        qr[4] = v1.x; qr[5] = v1.y; qr[6] = v1.z; qr[7] = v1.w;
    } else if (E == 16) {
        device const float4* q4 = (device const float4*)qp;
        for (int i = 0; i < 4; i++) {
            const float4 v = q4[i] * scale;
            qr[4*i] = v.x; qr[4*i+1] = v.y; qr[4*i+2] = v.z; qr[4*i+3] = v.w;
        }
    } else {
        for (int e = 0; e < E; e++) qr[e] = qp[e] * scale;
    }
}

template <int E>
inline void attn_load_half(device const half* src, uint lane, thread half* dst) {
    device const half* p = src + int(lane) * E;
    if (E == 2) {
        const half2 v = *(device const half2*)p;
        dst[0] = v.x; dst[1] = v.y;
    } else if (E == 4) {
        const half4 v = *(device const half4*)p;
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    } else if (E == 8) {
        const uint4 w = *(device const uint4*)p;
        const half4 a = as_type<half4>(w.xy), b = as_type<half4>(w.zw);
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    } else if (E == 16) {
        device const uint4* wp = (device const uint4*)p;
        for (int i = 0; i < 2; i++) {
            const uint4 w = wp[i];
            const half4 a = as_type<half4>(w.xy), b = as_type<half4>(w.zw);
            dst[8*i] = a.x; dst[8*i+1] = a.y; dst[8*i+2] = a.z; dst[8*i+3] = a.w;
            dst[8*i+4] = b.x; dst[8*i+5] = b.y; dst[8*i+6] = b.z; dst[8*i+7] = b.w;
        }
    } else {
        for (int e = 0; e < E; e++) dst[e] = p[e];
    }
}

// One online-softmax step for one key: k/v are this lane's E contiguous elements.
template <int E, bool CAP>
inline void attn_update(thread const float* qr, thread float* acc, thread float& m, thread float& l,
                        thread const half* k, thread const half* v, float cap) {
    float s = 0.0f;
    for (int e = 0; e < E; e++) s = fma(qr[e], float(k[e]), s);
    s = attn_cap<CAP>(simd_sum(s), cap);
    const float mn = max(m, s);
    const float cr = exp(m - mn), pe = exp(s - mn);
    l = fma(l, cr, pe);
    for (int e = 0; e < E; e++) acc[e] = fma(acc[e], cr, pe * float(v[e]));
    m = mn;
}

// Merges N partial (max, sum, acc) results in order 0..N-1 and writes the output row.
template <int E, int N, typename P>
inline void attn_merge(P tm, P tl, P ta, uint lane, device float* op) {
    float M = -1e30f;
    for (int s = 0; s < N; s++) M = max(M, tm[s]);
    float Ls = 0.0f;
    float o[E];
    for (int e = 0; e < E; e++) o[e] = 0.0f;
    for (int s = 0; s < N; s++) {
        const float f = exp(tm[s] - M);
        Ls += tl[s] * f;
        for (int e = 0; e < E; e++) o[e] += ta[s * E * 32 + e * 32 + lane] * f;
    }
    const float inv = 1.0f / Ls;
    device float* dst = op + int(lane) * E;
    if (E == 2) {
        *(device float2*)dst = float2(o[0], o[1]) * inv;
    } else if (E == 4) {
        *(device float4*)dst = float4(o[0], o[1], o[2], o[3]) * inv;
    } else if (E == 8) {
        device float4* d4 = (device float4*)dst;
        d4[0] = float4(o[0], o[1], o[2], o[3]) * inv;
        d4[1] = float4(o[4], o[5], o[6], o[7]) * inv;
    } else if (E == 16) {
        device float4* d4 = (device float4*)dst;
        for (int i = 0; i < 4; i++) d4[i] = float4(o[4*i], o[4*i+1], o[4*i+2], o[4*i+3]) * inv;
    } else {
        for (int e = 0; e < E; e++) dst[e] = o[e] * inv;
    }
}

template <int E, int ANSG, bool CAP>
kernel void attention(device const float* qkv [[buffer(0)]],
                      device const half*  kc  [[buffer(1)]],
                      device const half*  vc  [[buffer(2)]],
                      device float*       out [[buffer(3)]],
                      constant AttnParams& p  [[buffer(4)]],
                      uint2 tg   [[threadgroup_position_in_grid]],
                      uint  sg   [[simdgroup_index_in_threadgroup]],
                      uint  lane [[thread_index_in_simdgroup]]) {
    const int h = int(tg.x), t = int(tg.y);
    const int kvh = h / (p.nH / p.nKV);
    device const float* q = qkv + t * p.qStride + h * p.D;
    float qr[E], acc[E];
    attn_load_q<E>(q, p.scale, lane, qr);
    for (int e = 0; e < E; e++) acc[e] = 0.0f;
    float m = -1e30f, l = 0.0f;
    const int L = p.offset + t + 1;
    device const half* kb = kc + ulong(kvh) * ulong(p.maxSeq) * ulong(p.D);
    device const half* vb = vc + ulong(kvh) * ulong(p.maxSeq) * ulong(p.D);
    for (int j0 = attn_first_key(p, L - 1) + int(sg); j0 < L; j0 += ANSG * AU) {
        half kh[AU][E], vh[AU][E];
        for (int u = 0; u < AU; u++) {
            const int j = kv_slot(min(j0 + u * ANSG, L - 1), p.maxSeq);   // clamped: rows past L are loaded but unused
            attn_load_half<E>(kb + ulong(j) * ulong(p.D), lane, kh[u]);
            attn_load_half<E>(vb + ulong(j) * ulong(p.D), lane, vh[u]);
        }
        for (int u = 0; u < AU; u++)
            if (j0 + u * ANSG < L) attn_update<E, CAP>(qr, acc, m, l, kh[u], vh[u], p.softcap);
    }
    threadgroup float tm[ANSG], tl[ANSG];
    threadgroup float ta[ANSG * E * 32];
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    for (int e = 0; e < E; e++) ta[sg * E * 32 + e * 32 + lane] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) attn_merge<E, ANSG>((threadgroup const float*)tm, (threadgroup const float*)tl,
                                     (threadgroup const float*)ta, lane, out + t * p.outStride + h * p.D);
}

// Long-context decode, split across threadgroups. The work is the
// `attention<E, ASPLIT_V>` kernel's, re-arranged without changing any result:
// virtual simdgroup v = tg.y * nsg + sg takes keys v, v+ASPLIT_V, ...
// for G query heads of one KV head (each K/V row is read once per GQA
// group), and writes its partial (max, sum, acc) per head. attention_combine
// then merges the ASPLIT_V partials per head in the same order. Large heads
// (256/512, Gemma) take their query heads in sub-groups of G: tg.z selects the
// sub-group, so the registers stay bounded and each K/V row is read once per sub-group.
// A small batch (T = 2..8, speculative verification) runs every query token t as its own
// decode step at position offset + t: tg.x = kvh · T + t (the tokens of one KV head are
// neighbours in the grid, so their K/V reads meet in the cache).
// Partials layout (floats), per token: pm[nH*V] | pl[nH*V] | pa[nH*V*D], row = h*V + v.
#define ASPLIT_V 32
template <int E, int G, bool CAP>
kernel void attention_split(device const float* qkv  [[buffer(0)]],
                            device const half*  kc   [[buffer(1)]],
                            device const half*  vc   [[buffer(2)]],
                            device float*       part [[buffer(3)]],
                            constant AttnParams& p   [[buffer(4)]],
                            uint3 tg   [[threadgroup_position_in_grid]],
                            uint  sg   [[simdgroup_index_in_threadgroup]],
                            uint  nsg  [[simdgroups_per_threadgroup]],
                            uint  lane [[thread_index_in_simdgroup]]) {
    const int t = int(tg.x) % p.T, kvh = int(tg.x) / p.T;
    const int v = int(tg.y) * int(nsg) + int(sg);
    const int h0 = kvh * (p.nH / p.nKV) + int(tg.z) * G;
    float qr[G][E], acc[G][E], m[G], l[G];
    for (int g = 0; g < G; g++) {
        attn_load_q<E>(qkv + t * p.qStride + (h0 + g) * p.D, p.scale, lane, qr[g]);
        for (int e = 0; e < E; e++) acc[g][e] = 0.0f;
        m[g] = -1e30f; l[g] = 0.0f;
    }
    const int L = p.offset + t + 1;
    device const half* kb = kc + ulong(kvh) * ulong(p.maxSeq) * ulong(p.D);
    device const half* vb = vc + ulong(kvh) * ulong(p.maxSeq) * ulong(p.D);
    for (int j0 = attn_first_key(p, L - 1) + v; j0 < L; j0 += ASPLIT_V * AU) {
        half kh[AU][E], vh[AU][E];
        for (int u = 0; u < AU; u++) {
            const int j = kv_slot(min(j0 + u * ASPLIT_V, L - 1), p.maxSeq);
            attn_load_half<E>(kb + ulong(j) * ulong(p.D), lane, kh[u]);
            attn_load_half<E>(vb + ulong(j) * ulong(p.D), lane, vh[u]);
        }
        for (int u = 0; u < AU; u++)
            if (j0 + u * ASPLIT_V < L)
                for (int g = 0; g < G; g++) attn_update<E, CAP>(qr[g], acc[g], m[g], l[g], kh[u], vh[u], p.softcap);
    }
    // Virtual simdgroups with no keys still write (-1e30, 0, 0), exactly like the fused kernel.
    const int rows = p.nH * ASPLIT_V;
    device float* pt = part + ulong(t) * ulong(rows) * ulong(2 + p.D);
    for (int g = 0; g < G; g++) {
        const int r = (h0 + g) * ASPLIT_V + v;
        if (lane == 0) { pt[r] = m[g]; pt[rows + r] = l[g]; }
        device float* pa = pt + 2 * rows + r * p.D;
        for (int e = 0; e < E; e++) pa[e * 32 + lane] = acc[g][e];
    }
}

// One simdgroup per (head, token): merge the ASPLIT_V partials of attention_split.
template <int E>
kernel void attention_combine(device const float* part [[buffer(0)]],
                              device float*       out  [[buffer(1)]],
                              constant AttnParams& p   [[buffer(2)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const int h = int(tg.x), t = int(tg.y);
    const int rows = p.nH * ASPLIT_V;
    const int r = h * ASPLIT_V;
    device const float* pt = part + ulong(t) * ulong(rows) * ulong(2 + p.D);
    attn_merge<E, ASPLIT_V>((device const float*)(pt + r), (device const float*)(pt + rows + r),
                            (device const float*)(pt + 2 * rows + r * p.D), lane, out + t * p.outStride + h * p.D);
}

// ---------------------------------------------------------------------------
// Decode attention of the hybrid models (Qwen 3.5: head_dim 256, few KV heads, an output gate).
// Not bit-identical to `attention` / `attention_split` (the lane sums are ordered differently), so
// it is only selected for `isHybrid` models. One simdgroup takes the G query heads of a KV head
// (each K/V row is read once per group); a lane owns 8 contiguous dims, so a key costs one 16-byte
// K load and one V load, and U keys are in flight per iteration (the serial chain over the keys,
// whose memory latency bounds the old kernel, is HV·U times shorter than the context). Virtual
// simdgroup v (HNSG per threadgroup, HV per KV head) takes keys v, v + HV, ... The threadgroup
// merges its simdgroups' partials; with one threadgroup per KV head (HV == HNSG) it writes the
// output row directly, times sigmoid(gate) (GATE: the gate follows the q section of the projection
// row), else one partial per threadgroup for attention_hyb_combine, which also applies the gate.
// Partials (floats), per token: pm[nH·NT] | pl[nH·NT] | pa[nH·NT·D], row = h·NT + n (NT = HV/HNSG).
// A small batch (T = 2..8) runs every token t as its own step: tg.x = kvh·T + t.
// ---------------------------------------------------------------------------
inline float hyb_gate(device const float* qkv, constant AttnParams& p, int t, int h, int i) {
    return 1.0f / (1.0f + exp(-qkv[t * p.qStride + p.nH * p.D + h * p.D + i]));
}
// One online-softmax step for one key of head g: k0/k1, v0/v1 are this lane's 8 dims.
inline void hyb_update(float4 q0, float4 q1, thread float4& a0, thread float4& a1, thread float& m, thread float& l,
                       float4 k0, float4 k1, float4 v0, float4 v1) {
    const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
    const float mn = max(m, s);
    const float cr = exp(m - mn), pe = exp(s - mn);
    l = l * cr + pe;
    a0 = a0 * cr + pe * v0;
    a1 = a1 * cr + pe * v1;
    m = mn;
}
template <int G, int HV, int HNSG, int U, bool GATE>
kernel void attention_hyb(device const float* qkv  [[buffer(0)]],
                          device const half*  kc   [[buffer(1)]],
                          device const half*  vc   [[buffer(2)]],
                          device float*       out  [[buffer(3)]],
                          constant AttnParams& p   [[buffer(4)]],
                          uint2 tg   [[threadgroup_position_in_grid]],
                          uint  sg   [[simdgroup_index_in_threadgroup]],
                          uint  lane [[thread_index_in_simdgroup]]) {
    constexpr int NT = HV / HNSG;   // threadgroups per KV head
    const int t = int(tg.x) % p.T, kvh = int(tg.x) / p.T;
    const int v = int(tg.y) * HNSG + int(sg);
    const int h0 = kvh * (p.nH / p.nKV);
    float4 q0[G], q1[G], a0[G], a1[G];
    float m[G], l[G];
    for (int g = 0; g < G; g++) {
        device const float4* q = (device const float4*)(qkv + t * p.qStride + (h0 + g) * p.D + int(lane) * 8);
        q0[g] = q[0] * p.scale; q1[g] = q[1] * p.scale;
        a0[g] = float4(0.0f); a1[g] = float4(0.0f);
        m[g] = -1e30f; l[g] = 0.0f;
    }
    const int L = p.offset + t + 1;
    device const half* kb = kc + ulong(kvh) * ulong(p.maxSeq) * ulong(p.D);
    device const half* vb = vc + ulong(kvh) * ulong(p.maxSeq) * ulong(p.D);
    for (int j0 = attn_first_key(p, L - 1) + v; j0 < L; j0 += HV * U) {
        uint4 kw[U], vw[U];
        for (int u = 0; u < U; u++) {
            const int j = kv_slot(min(j0 + u * HV, L - 1), p.maxSeq);   // clamped: rows past L are loaded but unused
            kw[u] = ((device const uint4*)(kb + ulong(j) * ulong(p.D)))[lane];
            vw[u] = ((device const uint4*)(vb + ulong(j) * ulong(p.D)))[lane];
        }
        for (int u = 0; u < U; u++) {
            if (j0 + u * HV >= L) break;
            const float4 k0 = float4(as_type<half4>(kw[u].xy)), k1 = float4(as_type<half4>(kw[u].zw));
            const float4 v0 = float4(as_type<half4>(vw[u].xy)), v1 = float4(as_type<half4>(vw[u].zw));
            for (int g = 0; g < G; g++) hyb_update(q0[g], q1[g], a0[g], a1[g], m[g], l[g], k0, k1, v0, v1);
        }
    }
    // Merge the threadgroup's HNSG partials, one head per round (bounded threadgroup memory).
    threadgroup float tm[HNSG], tl[HNSG];
    threadgroup float4 ta[HNSG * 64];
    for (int g = 0; g < G; g++) {
        if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) { tm[sg] = m[g]; tl[sg] = l[g]; }
        ta[sg * 64 + lane * 2] = a0[g]; ta[sg * 64 + lane * 2 + 1] = a1[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) continue;
        float M = -1e30f;
        for (int s = 0; s < HNSG; s++) M = max(M, tm[s]);
        float Ls = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (int s = 0; s < HNSG; s++) {
            const float f = exp(tm[s] - M);
            Ls += tl[s] * f;
            o0 += ta[s * 64 + lane * 2] * f; o1 += ta[s * 64 + lane * 2 + 1] * f;
        }
        const int h = h0 + g;
        if (NT == 1) {
            const float inv = 1.0f / Ls;
            float4 g0 = float4(1.0f), g1 = float4(1.0f);
            if (GATE) {
                for (int e = 0; e < 4; e++) { g0[e] = hyb_gate(qkv, p, t, h, int(lane) * 8 + e); g1[e] = hyb_gate(qkv, p, t, h, int(lane) * 8 + 4 + e); }
            }
            device float4* op = (device float4*)(out + t * p.outStride + h * p.D + int(lane) * 8);
            op[0] = o0 * inv * g0; op[1] = o1 * inv * g1;
        } else {
            const int rows = p.nH * NT, r = h * NT + int(tg.y);
            device float* pt = out + ulong(t) * ulong(rows) * ulong(2 + p.D);
            if (lane == 0) { pt[r] = M; pt[rows + r] = Ls; }
            device float4* pa = (device float4*)(pt + 2 * rows + r * p.D + int(lane) * 8);
            pa[0] = o0; pa[1] = o1;
        }
    }
}

// One threadgroup of CNSG simdgroups per (head, token): simdgroup s merges partials s, s + CNSG, ...
// of attention_hyb, the threadgroup merges those CNSG results, and the gate is applied.
template <int NT, int CNSG, bool GATE>
kernel void attention_hyb_combine(device const float* part [[buffer(0)]],
                                  device float*       out  [[buffer(1)]],
                                  constant AttnParams& p   [[buffer(2)]],
                                  device const float* qkv  [[buffer(3)]],
                                  uint2 tg  [[threadgroup_position_in_grid]],
                                  uint  sg   [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const int h = int(tg.x), t = int(tg.y);
    const int rows = p.nH * NT, r = h * NT;
    device const float* pt = part + ulong(t) * ulong(rows) * ulong(2 + p.D);
    device const float* tm = pt + r;
    device const float* tl = pt + rows + r;
    device const float4* ta = (device const float4*)(pt + 2 * rows + r * p.D + int(lane) * 8);
    float M = -1e30f;
    for (int s = int(sg); s < NT; s += CNSG) M = max(M, tm[s]);
    float Ls = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (int s = int(sg); s < NT; s += CNSG) {
        const float f = exp(tm[s] - M);
        Ls += tl[s] * f;
        o0 += ta[s * (p.D / 4)] * f; o1 += ta[s * (p.D / 4) + 1] * f;
    }
    if (CNSG > 1) {
        threadgroup float cm[CNSG], cl[CNSG];
        threadgroup float4 ca[CNSG * 64];
        if (lane == 0) { cm[sg] = M; cl[sg] = Ls; }
        ca[sg * 64 + lane * 2] = o0; ca[sg * 64 + lane * 2 + 1] = o1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        M = -1e30f;
        for (int s = 0; s < CNSG; s++) M = max(M, cm[s]);
        Ls = 0.0f; o0 = float4(0.0f); o1 = float4(0.0f);
        for (int s = 0; s < CNSG; s++) {
            const float f = exp(cm[s] - M);
            Ls += cl[s] * f;
            o0 += ca[s * 64 + lane * 2] * f; o1 += ca[s * 64 + lane * 2 + 1] * f;
        }
    }
    const float inv = 1.0f / Ls;
    float4 g0 = float4(1.0f), g1 = float4(1.0f);
    if (GATE) {
        for (int e = 0; e < 4; e++) { g0[e] = hyb_gate(qkv, p, t, h, int(lane) * 8 + e); g1[e] = hyb_gate(qkv, p, t, h, int(lane) * 8 + 4 + e); }
    }
    device float4* op = (device float4*)(out + t * p.outStride + h * p.D + int(lane) * 8);
    op[0] = o0 * inv * g0; op[1] = o1 * inv * g1;
}

// ---------------------------------------------------------------------------
// Sparse decode attention (on by default from `SparseAttention.minContext`). After the training-free
// variant of Latent Sparse Attention (arXiv 2610.42147), without its clustering and tree search:
// every `pool` consecutive keys of a full-attention layer get one index key (their mean, f16);
// a decode query scores the index blocks between the sink and the recent window, per KV head with
// the sum of its query heads' dot products (or summed over every head: one shared selection), keeps the best `p` blocks
// and attends to the sink, those blocks' keys and the window. It changes outputs.
//   index:  sparse_index (whenever positions are written) → idx[block][kvh][D]
//   decode: sparse_score → scores[row][n] for blocks b0 + n, n < nb (rows: nKV, or 1 shared)
//           sparse_select → a list of attended positions per row, ascending
//           attention_sparse (+ attention_combine) over its KV head's list
// ---------------------------------------------------------------------------
struct SparseParams { int pool; int nKV; int D; int maxSeq; int b0; int nb; int nH; int p; int sinkEnd; int winStart; int L; int listStride; int rows; };

// Index keys of blocks b0 ..< b0 + nb: idx[b][kvh][d] = mean over the block's `pool` cached keys.
// Grid (nb, nKV), D threads (one per element).
kernel void sparse_index(device const half* kc  [[buffer(0)]],
                         device half*       idx [[buffer(1)]],
                         constant SparseParams& p [[buffer(2)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint  d  [[thread_index_in_threadgroup]]) {
    const int b = p.b0 + int(tg.x), kvh = int(tg.y);
    device const half* kp = kc + (ulong(kvh) * ulong(p.maxSeq) + ulong(b) * ulong(p.pool)) * ulong(p.D) + d;
    float s = 0.0f;
    for (int i = 0; i < p.pool; i++) s += float(kp[ulong(i) * ulong(p.D)]);
    idx[(ulong(b) * ulong(p.nKV) + ulong(kvh)) * ulong(p.D) + d] = half(s / float(p.pool));
}

// Block scores of the decode query (row 0 of the q|k|v buffer, RoPE applied):
// per KV head (p.rows == nKV) scores[kvh][n] = qsum_kvh · idx[b0 + n][kvh]; shared (p.rows == 1)
// scores[n] = sum over query heads h of q_h · idx[b0 + n][kvh(h)] = sum over kvh of qsum_kvh · idx[b0 + n][kvh],
// where qsum_kvh adds the queries of the KV head's group. Each threadgroup sums the queries into
// threadgroup memory; simdgroup s of threadgroup g scores blocks (g · SSC_NSG + s) · SSC_BPS + i.
#define SPARSE_MAX_W 4096   // nKV · D (checked on the host: Transformer.sparseMaxWidth)
#define SSC_NSG 8
#define SSC_BPS 8
kernel void sparse_score(device const float* qkv    [[buffer(0)]],
                         device const half*  idx    [[buffer(1)]],
                         device float*       scores [[buffer(2)]],
                         constant SparseParams& p   [[buffer(3)]],
                         uint tg   [[threadgroup_position_in_grid]],
                         uint tid  [[thread_index_in_threadgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 qs[SPARSE_MAX_W / 4];
    threadgroup float* qf = (threadgroup float*)qs;
    const int W = p.nKV * p.D, G = p.nH / p.nKV;
    for (int i = int(tid); i < W; i += SSC_NSG * 32) {
        const int kvh = i / p.D, d = i - kvh * p.D;
        device const float* q = qkv + kvh * G * p.D + d;
        float s = 0.0f;
        for (int g = 0; g < G; g++) s += q[g * p.D];
        qf[i] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int W4 = W / 4, D4 = p.D / 4;
    const int first = (int(tg) * SSC_NSG + int(sg)) * SSC_BPS;
    for (int i = 0; i < SSC_BPS; i++) {
        const int n = first + i;
        if (n >= p.nb) break;   // uniform per simdgroup
        device const half4* row = (device const half4*)(idx + ulong(p.b0 + n) * ulong(W));
        if (p.rows == 1) {
            float s = 0.0f;
            for (int e = int(lane); e < W4; e += 32) s += dot(qs[e], float4(row[e]));
            s = simd_sum(s);
            if (lane == 0) scores[n] = s;
        } else if (32 % p.nKV == 0 && D4 % (32 / p.nKV) == 0) {
            // One score per KV head: scores[kvh · nb + n]. The lanes split into nKV groups of `lph`
            // (a power of two), one group per KV head.
            const int lph = 32 / p.nKV, h = int(lane) / lph, sub = int(lane) % lph;
            float s = 0.0f;
            for (int e = h * D4 + sub; e < (h + 1) * D4; e += lph) s += dot(qs[e], float4(row[e]));
            for (int o = lph / 2; o > 0; o /= 2) s += simd_shuffle_xor(s, ushort(o));
            if (sub == 0) scores[h * p.nb + n] = s;
        } else {
            for (int h = 0; h < p.nKV; h++) {
                float s = 0.0f;
                for (int e = h * D4 + int(lane); e < (h + 1) * D4; e += 32) s += dot(qs[e], float4(row[e]));
                s = simd_sum(s);
                if (lane == 0) scores[h * p.nb + n] = s;
            }
        }
    }
}

// Order-preserving key of a score: a larger score has a larger key (total order, NaN included).
inline uint sparse_key(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

// Keeps the p highest-scoring of the nb blocks (of equal scores, the lower blocks first) and writes
// the attended positions in ascending order: [0, sinkEnd), the kept blocks' keys, [winStart, L).
// That is sinkEnd + p · pool + (L - winStart) entries (the host computes the count too). The host
// guarantees 1 <= p <= nb, sinkEnd == b0 · pool and winStart == (b0 + nb) · pool.
// One threadgroup per selection row (a multiple of 32 threads, at most 1024): row r reads scores
// r · nb ..< (r + 1) · nb and writes its list at r · listStride (p.rows rows: 1, or one per KV head;
// the host sizes both buffers). A radix select of the p-th largest key,
// 8 bits per round, then a stable compaction with prefix sums.
kernel void sparse_select(device const float* allScores [[buffer(0)]],
                          device int*         allLists  [[buffer(1)]],
                          constant SparseParams& p   [[buffer(2)]],
                          uint row  [[threadgroup_position_in_grid]],
                          uint tid  [[thread_index_in_threadgroup]],
                          uint ntg  [[threads_per_threadgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]],
                          uint nsg  [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint pick[2];
    threadgroup uint sumGt[32], sumEq[32];
    const int N = p.nb, NT = int(ntg);
    device const float* scores = allScores + ulong(row) * ulong(N);
    device int* list = allLists + ulong(row) * ulong(p.listStride);
    // `want`: how many keys are still to be kept among those matching `prefix` in the bits decided so far.
    uint prefix = 0, mask = 0, want = uint(p.p);
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = int(tid); i < 256; i += NT) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        if (tid == 0) { pick[0] = 0; pick[1] = want; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int n = int(tid); n < N; n += NT) {
            const uint k = sparse_key(scores[n]);
            if ((k & mask) == prefix) atomic_fetch_add_explicit(&hist[(k >> uint(shift)) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            // Lane l holds bins 255 - 8l down to 248 - 8l: the bin where the count from the top reaches `want`.
            uint c[8], tot = 0;
            for (int i = 0; i < 8; i++) { c[i] = atomic_load_explicit(&hist[255 - 8 * int(lane) - i], memory_order_relaxed); tot += c[i]; }
            const uint before = simd_prefix_exclusive_sum(tot);
            if (before < want && want <= before + tot) {
                uint acc = before;
                for (int i = 0; i < 8; i++) {
                    if (acc + c[i] >= want) { pick[0] = uint(255 - 8 * int(lane) - i); pick[1] = want - acc; break; }
                    acc += c[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= pick[0] << uint(shift);
        mask |= 255u << uint(shift);
        want = pick[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);   // pick is rewritten by the next round
    }
    // `prefix` is now the p-th largest key: every block above it is kept, and of the blocks equal
    // to it the first `want`. Each thread compacts a contiguous run of blocks, in (simdgroup, lane)
    // order: the order of the prefix sums below.
    const int chunk = (N + NT - 1) / NT;
    const int n0 = min(N, (int(sg) * 32 + int(lane)) * chunk), n1 = min(N, n0 + chunk);
    uint gt = 0, eq = 0;
    for (int n = n0; n < n1; n++) {
        const uint k = sparse_key(scores[n]);
        gt += k > prefix ? 1u : 0u;
        eq += k == prefix ? 1u : 0u;
    }
    uint gtBefore = simd_prefix_exclusive_sum(gt), eqBefore = simd_prefix_exclusive_sum(eq);
    if (lane == 31) { sumGt[sg] = gtBefore + gt; sumEq[sg] = eqBefore + eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint a = lane < nsg ? sumGt[lane] : 0u, b = lane < nsg ? sumEq[lane] : 0u;
        const uint ea = simd_prefix_exclusive_sum(a), eb = simd_prefix_exclusive_sum(b);
        if (lane < nsg) { sumGt[lane] = ea; sumEq[lane] = eb; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gtBefore += sumGt[sg];
    eqBefore += sumEq[sg];
    uint kept = gtBefore + min(eqBefore, want), tie = eqBefore;
    for (int n = n0; n < n1; n++) {
        const uint k = sparse_key(scores[n]);
        bool take = k > prefix;
        if (k == prefix) { take = tie < want; tie++; }
        if (take && kept < uint(p.p)) {   // (the bound always holds; it keeps every write inside the list)
            const int base = (p.b0 + n) * p.pool;
            device int* o = list + p.sinkEnd + int(kept) * p.pool;
            for (int i = 0; i < p.pool; i++) o[i] = base + i;
            kept++;
        }
    }
    for (int i = int(tid); i < p.sinkEnd; i += NT) list[i] = i;
    const int w0 = p.sinkEnd + p.p * p.pool;
    for (int i = int(tid); i < p.L - p.winStart; i += NT) list[w0 + i] = p.winStart + i;
}

// Decode attention over the `count` positions in its KV head's list: attention_split's work (same grid,
// partials and attention_combine) with key n of the list in place of position n. With the list
// 0, 1, ..., L - 1 it is bit-identical to attention_split. Positions are clamped to the context,
// so any list content reads inside the cache.
template <int E, int G, bool CAP>
kernel void attention_sparse(device const float* qkv   [[buffer(0)]],
                             device const half*  kc    [[buffer(1)]],
                             device const half*  vc    [[buffer(2)]],
                             device float*       part  [[buffer(3)]],
                             constant AttnParams& p    [[buffer(4)]],
                             device const int*   lists [[buffer(5)]],
                             constant int2&      cl    [[buffer(6)]],   // entries per list, entries between KV heads' lists (0: shared)
                             uint3 tg   [[threadgroup_position_in_grid]],
                             uint  sg   [[simdgroup_index_in_threadgroup]],
                             uint  nsg  [[simdgroups_per_threadgroup]],
                             uint  lane [[thread_index_in_simdgroup]]) {
    const int kvh = int(tg.x), count = cl.x;
    device const int* list = lists + ulong(kvh) * ulong(max(cl.y, 0));
    const int v = int(tg.y) * int(nsg) + int(sg);
    const int h0 = kvh * (p.nH / p.nKV) + int(tg.z) * G;
    float qr[G][E], acc[G][E], m[G], l[G];
    for (int g = 0; g < G; g++) {
        attn_load_q<E>(qkv + (h0 + g) * p.D, p.scale, lane, qr[g]);
        for (int e = 0; e < E; e++) acc[g][e] = 0.0f;
        m[g] = -1e30f; l[g] = 0.0f;
    }
    const int L = p.offset + 1;
    device const half* kb = kc + ulong(kvh) * ulong(p.maxSeq) * ulong(p.D);
    device const half* vb = vc + ulong(kvh) * ulong(p.maxSeq) * ulong(p.D);
    for (int n0 = v; n0 < count; n0 += ASPLIT_V * AU) {
        half kh[AU][E], vh[AU][E];
        for (int u = 0; u < AU; u++) {
            const int n = min(n0 + u * ASPLIT_V, count - 1);
            const int j = kv_slot(clamp(list[n], 0, L - 1), p.maxSeq);
            attn_load_half<E>(kb + ulong(j) * ulong(p.D), lane, kh[u]);
            attn_load_half<E>(vb + ulong(j) * ulong(p.D), lane, vh[u]);
        }
        for (int u = 0; u < AU; u++)
            if (n0 + u * ASPLIT_V < count)
                for (int g = 0; g < G; g++) attn_update<E, CAP>(qr[g], acc[g], m[g], l[g], kh[u], vh[u], p.softcap);
    }
    // Virtual simdgroups with no keys write (-1e30, 0, 0), as in attention_split.
    const int rows = p.nH * ASPLIT_V;
    for (int g = 0; g < G; g++) {
        const int r = (h0 + g) * ASPLIT_V + v;
        if (lane == 0) { part[r] = m[g]; part[rows + r] = l[g]; }
        device float* pa = part + 2 * rows + r * p.D;
        for (int e = 0; e < E; e++) pa[e * 32 + lane] = acc[g][e];
    }
}

// Prefill attention: one threadgroup per (head, block of QB queries). Each K/V
// row is loaded once and scored against all QB queries; 8 simdgroups split the
// keys with per-query online softmax, merged through threadgroup memory.
template <int E, int QB, bool CAP>
kernel void attention_prefill(device const float* qkv [[buffer(0)]],
                              device const half*  kc  [[buffer(1)]],
                              device const half*  vc  [[buffer(2)]],
                              device float*       out [[buffer(3)]],
                              constant AttnParams& p  [[buffer(4)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint  tid  [[thread_index_in_threadgroup]],
                              uint  sg   [[simdgroup_index_in_threadgroup]],
                              uint  lane [[thread_index_in_simdgroup]]) {
    const int NSG = 8;
    const int h = int(tg.x), t0 = int(tg.y) * QB;
    const int nq = min(QB, p.T - t0);
    const int kvh = h / (p.nH / p.nKV);
    float qr[QB][E], acc[QB][E], m[QB], l[QB];
    for (int qi = 0; qi < QB; qi++) {
        m[qi] = -1e30f; l[qi] = 0.0f;
        device const float* q = qkv + (t0 + min(qi, nq - 1)) * p.qStride + h * p.D;
        for (int e = 0; e < E; e++) { qr[qi][e] = q[e * 32 + lane] * p.scale; acc[qi][e] = 0.0f; }
    }
    const int L = p.offset + t0 + nq;
    device const half* kb = kc + ulong(kvh) * ulong(p.maxSeq) * ulong(p.D);
    device const half* vb = vc + ulong(kvh) * ulong(p.maxSeq) * ulong(p.D);
    const int jlo = attn_first_key(p, p.offset + t0);   // the first query's first key
    for (int j = jlo + int(sg); j < L; j += NSG) {
        float kv[E], vv[E];
        device const half* kp = kb + ulong(kv_slot(j, p.maxSeq)) * ulong(p.D);
        device const half* vp = vb + ulong(kv_slot(j, p.maxSeq)) * ulong(p.D);
        for (int e = 0; e < E; e++) { kv[e] = float(kp[e * 32 + lane]); vv[e] = float(vp[e * 32 + lane]); }
        for (int qi = 0; qi < QB; qi++) {
            if (qi >= nq || j > p.offset + t0 + qi) continue;   // causal mask (uniform per simdgroup)
            if (j < attn_first_key(p, p.offset + t0 + qi)) continue;   // sliding window
            float s = 0.0f;
            for (int e = 0; e < E; e++) s += qr[qi][e] * kv[e];
            s = attn_cap<CAP>(simd_sum(s), p.softcap);
            const float mn = max(m[qi], s);
            const float cr = exp(m[qi] - mn), pe = exp(s - mn);
            l[qi] = l[qi] * cr + pe;
            for (int e = 0; e < E; e++) acc[qi][e] = acc[qi][e] * cr + pe * vv[e];
            m[qi] = mn;
        }
    }
    threadgroup float tm[NSG][QB], tl[NSG][QB];
    threadgroup float o[QB][E * 32];
    if (lane == 0) for (int qi = 0; qi < QB; qi++) { tm[sg][qi] = m[qi]; tl[sg][qi] = l[qi]; }
    for (int i = int(tid); i < QB * E * 32; i += NSG * 32) o[i / (E * 32)][i % (E * 32)] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M[QB], Ls[QB];
    for (int qi = 0; qi < QB; qi++) {
        M[qi] = -1e30f;
        for (int s = 0; s < NSG; s++) M[qi] = max(M[qi], tm[s][qi]);
        Ls[qi] = 0.0f;
        for (int s = 0; s < NSG; s++) Ls[qi] += tl[s][qi] * exp(tm[s][qi] - M[qi]);
    }
    for (int s = 0; s < NSG; s++) {
        if (int(sg) == s) {
            for (int qi = 0; qi < nq; qi++) {
                const float f = exp(m[qi] - M[qi]);
                for (int e = 0; e < E; e++) o[qi][e * 32 + lane] += acc[qi][e] * f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int qi = int(sg); qi < nq; qi += NSG) {
        device float* op = out + (t0 + qi) * p.outStride + h * p.D;
        const float inv = 1.0f / Ls[qi];
        for (int e = 0; e < E; e++) op[e * 32 + lane] = o[qi][e * 32 + lane] * inv;
    }
}

// Flash attention for prefill on simdgroup matrices.
// Threadgroup = (head, 32 queries); 4 simdgroups × 8 query rows; key blocks of BK
// (16, or 8 for head_dim 256). K/V blocks are staged as half (the cache type) in two
// threadgroup buffers: the next block is read into registers with 16-byte loads while
// the current one is multiplied, so each block costs one barrier. S = Q·Kᵀ and
// O += P·V use 8×8 MMA on fragments converted exactly from half; the online-softmax
// rescale of O is applied to each lane's fragment elements. Query blocks are
// scheduled latest (heaviest) first. DD = head_dim / 8.
template <int D, int BK, int CPT>
inline void flash_load(device const half* kb, device const half* vb, int j0, int L, int maxSeq, uint tid,
                       thread uint4 (&kq)[CPT], thread uint4 (&vq)[CPT]) {
    constexpr int RC = D / 8, CH = BK * RC;     // 8-half chunks per row / per block
    for (int v = 0; v < CPT; v++) {
        const int idx = int(tid) + 128 * v;
        if (CH % 128 != 0 && idx >= CH) break;
        const int r = idx / RC, j = j0 + r;
        if (j < L) {
            const ulong src = ulong(kv_slot(j, maxSeq)) * D + (idx - r * RC) * 8;
            kq[v] = *(device const uint4*)(kb + src);
            vq[v] = *(device const uint4*)(vb + src);
        } else {
            kq[v] = uint4(0); vq[v] = uint4(0);
        }
    }
}

template <int D, int BK, int CPT>
inline void flash_stage(threadgroup half* Ks, uint tid, thread uint4 (&kq)[CPT], thread uint4 (&vq)[CPT]) {
    constexpr int CH = BK * D / 8;
    for (int v = 0; v < CPT; v++) {
        const int idx = int(tid) + 128 * v;
        if (CH % 128 != 0 && idx >= CH) break;
        *(threadgroup uint4*)(Ks + idx * 8) = kq[v];
        *(threadgroup uint4*)(Ks + BK * D + idx * 8) = vq[v];
    }
}

inline simdgroup_matrix<float, 8, 8> flash_frag(threadgroup const half* src, int ld, bool transpose) {
    simdgroup_matrix<half, 8, 8> hm;
    simdgroup_load(hm, src, ld, ulong2(0, 0), transpose);
    simdgroup_matrix<float, 8, 8> fm;
    fm.thread_elements()[0] = float(hm.thread_elements()[0]);
    fm.thread_elements()[1] = float(hm.thread_elements()[1]);
    return fm;
}

template <int DD, int BK, bool CAP>
kernel void flash_prefill(device const float* qkv [[buffer(0)]],
                          device const half*  kc  [[buffer(1)]],
                          device const half*  vc  [[buffer(2)]],
                          device float*       out [[buffer(3)]],
                          constant AttnParams& p  [[buffer(4)]],
                          uint2 tg   [[threadgroup_position_in_grid]],
                          uint  tid  [[thread_index_in_threadgroup]],
                          uint  sg   [[simdgroup_index_in_threadgroup]],
                          uint  lane [[thread_index_in_simdgroup]]) {
    constexpr int D = DD * 8;
    constexpr int NB = BK / 8;                   // 8×8 score tiles per key block
    constexpr int CPL = BK / 4;                  // score columns per lane (4 lanes per row)
    constexpr int CPT = (BK * D / 8 + 127) / 128;   // 16-byte K (and V) chunks per thread per block
    threadgroup half KV[2][2 * BK * D];          // two stages of [K block | V block]
    threadgroup float Ssh[4][8 * BK];
    // Per-row factors handed from the softmax lanes to the fragment lanes (simd_shuffle by
    // a computed lane gave wrong values here).
    threadgroup float Rf[4][8];

    const int h = int(tg.x), t0 = ((p.T + 31) / 32 - 1 - int(tg.y)) * 32;
    const int kvh = h / (p.nH / p.nKV);
    const int qRow0 = t0 + int(sg) * 8;           // first query (batch index) of this simdgroup
    const int lastQ = min(t0 + 32, p.T) - 1;
    const int L = p.offset + lastQ + 1;           // keys needed by this block

    simdgroup_matrix<float, 8, 8> Q[DD], O[DD];
    for (int d = 0; d < DD; d++) {
        simdgroup_load(Q[d], qkv + qRow0 * p.qStride + h * D + d * 8, p.qStride);
        O[d] = simdgroup_matrix<float, 8, 8>(0);
    }

    const int r = int(lane) / 4, c0 = (int(lane) % 4) * CPL;   // softmax ownership: row r, CPL columns
    const int qAbs = p.offset + qRow0 + r;                     // absolute position of row r
    const bool rowValid = qRow0 + r < p.T;
    float m = -1e30f, l = 0.0f;
    // Fragment ownership: this lane holds row fr (columns fc, fc + 1) of every 8×8 fragment.
    const int fr = (int(lane) / 4 & 4) + (int(lane) / 2) % 4;

    device const half* kb = kc + ulong(kvh) * ulong(p.maxSeq) * ulong(D);
    device const half* vb = vc + ulong(kvh) * ulong(p.maxSeq) * ulong(D);

    const int qFirst = attn_first_key(p, p.offset + t0);       // first key of the block's first query
    uint4 kq[CPT], vq[CPT];
    int stage = 0;
    flash_load<D, BK, CPT>(kb, vb, qFirst / BK * BK, L, p.maxSeq, tid, kq, vq);
    flash_stage<D, BK, CPT>(KV[0], tid, kq, vq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j0 = qFirst / BK * BK; j0 < L; j0 += BK) {
        const int jn = j0 + BK;
        if (jn < L) flash_load<D, BK, CPT>(kb, vb, jn, L, p.maxSeq, tid, kq, vq);
        threadgroup const half* Ks = KV[stage];
        threadgroup const half* Vs = KV[stage] + BK * D;
        // Skip key blocks that are entirely in the future for all 8 rows of this simdgroup.
        if (j0 <= p.offset + qRow0 + 7) {
            simdgroup_matrix<float, 8, 8> S[NB];
            UNROLL for (int b = 0; b < NB; b++) S[b] = simdgroup_matrix<float, 8, 8>(0);
            for (int d = 0; d < DD; d++) {
                UNROLL for (int b = 0; b < NB; b++) {
                    simdgroup_matrix<float, 8, 8> Kt = flash_frag(Ks + b * 8 * D + d * 8, D, true);
                    simdgroup_multiply_accumulate(S[b], Q[d], Kt, S[b]);
                }
            }
            UNROLL for (int b = 0; b < NB; b++) simdgroup_store(S[b], &Ssh[sg][b * 8], BK);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float s[CPL];
            float bmax = -1e30f;
            const int jMin = attn_first_key(p, qAbs);
            for (int c = 0; c < CPL; c++) {
                const int j = j0 + c0 + c;
                s[c] = (rowValid && j <= qAbs && j >= jMin && j < L) ? attn_cap<CAP>(Ssh[sg][r * BK + c0 + c] * p.scale, p.softcap) : -1e30f;
                bmax = max(bmax, s[c]);
            }
            bmax = max(bmax, simd_shuffle_xor(bmax, 1));
            bmax = max(bmax, simd_shuffle_xor(bmax, 2));
            const float mn = max(m, bmax);
            float bsum = 0.0f;
            for (int c = 0; c < CPL; c++) {
                const float pe = s[c] <= -1e29f ? 0.0f : exp(s[c] - mn);
                Ssh[sg][r * BK + c0 + c] = pe;
                bsum += pe;
            }
            bsum += simd_shuffle_xor(bsum, 1);
            bsum += simd_shuffle_xor(bsum, 2);
            const float corr = exp(m - mn);
            l = l * corr + bsum;
            m = mn;
            if (c0 == 0) Rf[sg][r] = corr;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float fcorr = Rf[sg][fr];             // the factor of fragment row fr

            simdgroup_matrix<float, 8, 8> P[NB];
            UNROLL for (int b = 0; b < NB; b++) simdgroup_load(P[b], &Ssh[sg][b * 8], BK);
            for (int d = 0; d < DD; d++) {
                O[d].thread_elements()[0] *= fcorr;
                O[d].thread_elements()[1] *= fcorr;
                UNROLL for (int b = 0; b < NB; b++) {
                    simdgroup_matrix<float, 8, 8> Vb = flash_frag(Vs + b * 8 * D + d * 8, D, false);
                    simdgroup_multiply_accumulate(O[d], P[b], Vb, O[d]);
                }
            }
        }
        if (jn < L) flash_stage<D, BK, CPT>(KV[stage ^ 1], tid, kq, vq);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage ^= 1;
    }
    // Write out: stage each simdgroup's 8×D block in the K/V stages (2·BK·D floats: all four blocks
    // at once for BK = 16, two at a time for BK = 8) and normalise rows by l. (Scaling the fragment
    // elements in registers instead was not bit-identical to this.)
    const float inv = l > 0 ? 1.0f / l : 0.0f;
    constexpr int STAGE = BK / 4;                // simdgroups staged per round (4 or 2)
    for (int round = 0; round < 4 / STAGE; round++) {
        if (round > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) / STAGE != round) continue;
        threadgroup float* Osh = (threadgroup float*)&KV[0][0] + (int(sg) % STAGE) * 8 * D;
        for (int d = 0; d < DD; d++) simdgroup_store(O[d], Osh + d * 8, D);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rowValid) {
            device float* op = out + (qRow0 + r) * p.outStride + h * D;
            for (int c = int(lane) % 4; c < D; c += 4) op[c] = Osh[r * D + c] * inv;
        }
    }
}

// Elementwise ---------------------------------------------------------------
// out[t, i] = silu(gu[t, i]) * gu[t, cols + i] (vectorized float4 when cols % 4 == 0)
kernel void silu_mul(device const float* gu  [[buffer(0)]],
                     device float*       out [[buffer(1)]],
                     constant EWParams&  p   [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const int i = int(gid.x) * 4, t = int(gid.y);
    if (i >= p.cols) return;
    if (i + 4 <= p.cols && (p.cols & 3) == 0 && (p.stride & 3) == 0) {
        const float4 g = *(device const float4*)(gu + t * p.stride + i);
        const float4 u = *(device const float4*)(gu + t * p.stride + p.cols + i);
        *(device float4*)(out + t * p.cols + i) = (g / (1.0f + exp(-g))) * u;
    } else {
        for (int j = 0; j < 4 && i + j < p.cols; j++) {
            const float g = gu[t * p.stride + i + j];
            const float u = gu[t * p.stride + p.cols + i + j];
            out[t * p.cols + i + j] = act_mul(0, g, u);
        }
    }
}

// out[t, i] = gelu(gu[t, i]) * gu[t, cols + i]   (Gemma's GeGLU; tanh approximation)
kernel void gelu_tanh_mul(device const float* gu  [[buffer(0)]],
                          device float*       out [[buffer(1)]],
                          constant EWParams&  p   [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const int i = int(gid.x) * 4, t = int(gid.y);
    if (i >= p.cols) return;
    if (i + 4 <= p.cols && (p.cols & 3) == 0 && (p.stride & 3) == 0) {
        const float4 g = *(device const float4*)(gu + t * p.stride + i);
        const float4 u = *(device const float4*)(gu + t * p.stride + p.cols + i);
        *(device float4*)(out + t * p.cols + i) = 0.5f * g * (1.0f + precise::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    } else {
        for (int j = 0; j < 4 && i + j < p.cols; j++) {
            const float g = gu[t * p.stride + i + j];
            const float u = gu[t * p.stride + p.cols + i + j];
            out[t * p.cols + i + j] = act_mul(1, g, u);
        }
    }
}

// out[t, i] = gelu(gu[t, i]) * gu[t, cols + i]   (exact GELU, Gemma 1)
kernel void gelu_mul(device const float* gu  [[buffer(0)]],
                     device float*       out [[buffer(1)]],
                     constant EWParams&  p   [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const int i = int(gid.x) * 4, t = int(gid.y);
    if (i >= p.cols) return;
    for (int j = 0; j < 4 && i + j < p.cols; j++) {
        const float g = gu[t * p.stride + i + j];
        const float u = gu[t * p.stride + p.cols + i + j];
        out[t * p.cols + i + j] = act_mul(2, g, u);
    }
}

// a[i] = (a[i] + b[i] * s.x) * s.y   (Gemma 4 per-layer inputs)
kernel void add_scaled(device float*       a [[buffer(0)]],
                       device const float* b [[buffer(1)]],
                       constant EWParams&  p [[buffer(2)]],
                       constant float2&    s [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    if (int(gid) < p.n) a[gid] = (a[gid] + b[gid] * s.x) * s.y;
}

// g[t, i] = gelu(g[t, i]) * x[t * stride + i], in place over cols columns (Gemma 4 per-layer input gate)
kernel void gelu_tanh_gate(device float*       g [[buffer(0)]],
                           device const float* x [[buffer(1)]],
                           constant EWParams&  p [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const int i = int(gid.x), t = int(gid.y);
    if (i >= p.cols) return;
    const float a = g[t * p.cols + i];
    g[t * p.cols + i] = act_mul(1, a, x[t * p.stride + i]);
}

// a[i] *= s   (Gemma's embedding scale)
kernel void scale_inplace(device float*       a [[buffer(0)]],
                          constant EWParams&  p [[buffer(1)]],
                          constant float&     s [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    if (int(gid) < p.n) a[gid] *= s;
}

// a[i] = tanh(a[i] / cap) * cap   (final-logit soft-capping)
kernel void softcap_inplace(device float*       a   [[buffer(0)]],
                            constant EWParams&  p   [[buffer(1)]],
                            constant float&     cap [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    if (int(gid) < p.n) a[gid] = precise::tanh(a[gid] / cap) * cap;
}

kernel void add_inplace(device float*       a [[buffer(0)]],
                        device const float* b [[buffer(1)]],
                        constant EWParams&  p [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (int(gid) < p.n) a[gid] += b[gid];
}

template <typename T>
kernel void add_bias(device float*      y [[buffer(0)]],
                     device const T*    b [[buffer(1)]],
                     constant EWParams& p [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const int o = int(gid.x), t = int(gid.y);
    if (o >= p.cols) return;
    y[t * p.stride + o] += float(b[o]);
}

// a[t, i] *= sigmoid(g[t * stride + i])   (Qwen 3.5 attention output gate, vectorized float4)
kernel void sigmoid_gate(device float*       a [[buffer(0)]],
                         device const float* g [[buffer(1)]],
                         constant EWParams&  p [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const int i = int(gid.x) * 4, t = int(gid.y);
    if (i >= p.cols) return;
    if (i + 4 <= p.cols && (p.cols & 3) == 0 && (p.stride & 3) == 0) {
        const float4 gv = *(device const float4*)(g + t * p.stride + i);
        device float4* ap = (device float4*)(a + t * p.cols + i);
        *ap *= 1.0f / (1.0f + exp(-gv));
    } else {
        for (int j = 0; j < 4 && i + j < p.cols; j++)
            a[t * p.cols + i + j] *= 1.0f / (1.0f + exp(-g[t * p.stride + i + j]));
    }
}

// ---------------------------------------------------------------------------
// Qwen 3.5 Gated DeltaNet (linear attention). A token's projections are laid out
// [q (Hk·D) | k (Hk·D) | v (Hv·D) | z (Hv·D) | b (Hv) | a (Hv)], `cols` floats per row, D = 128.
// q, k and v go through a causal depthwise convolution (up to 4 taps) and SiLU. The convolution
// input of position p is kept at row p mod 4 of a ring, so position p reads p-3..p-1 from it
// (zero before position 0: a pass at offset 0 starts from an empty state). q and k are scaled
// L2-normalized, g = exp(-exp(A_log) · softplus(a + dt_bias)), beta = sigmoid(b), and each value
// head h (key head h / (Hv / Hk)) updates its f32 state S [D][D] (row = value channel):
//   S = g · S;  delta = (v - S k) · beta;  S += delta kᵀ;  y = S q
// y is RMS-normalized per head, times the norm weight and silu(z).
// Decode runs all of it in one dispatch (`gdn_step`); a batch runs `gdn_conv`, `gdn_prep`,
// `gdn_scan` and `gdn_norm`. Both use the helpers below with the same lane layout, so a prefill
// and token-by-token decode give bit-identical results.
// ---------------------------------------------------------------------------
#define GDN_D 128
struct GDNParams { int T; int offset; int cols; int Hk; int Hv; int convDim; int outStride; float eps; };

inline float gdn_silu(float x) { return x / (1.0f + exp(-x)); }

// Causal convolution of positions p-3..p (x3 is p's input; w.w multiplies it), then SiLU.
inline float gdn_conv4(float4 w, float x0, float x1, float x2, float x3) {
    return gdn_silu(fma(w.w, x3, fma(w.z, x2, fma(w.y, x1, w.x * x0))));
}

// Convolution input of channel c at position pos (zero before the sequence starts).
inline float gdn_ring(device const float* ring, int convDim, int c, int pos) {
    return pos < 0 ? 0.0f : ring[(pos & 3) * convDim + c];
}

// q (simdgroups 0-3) and k (4-7) scale factors from the per-simdgroup sums of squares: mlx-lm's
// normalize_qk, an RMS norm with eps 1e-6 / D, then × 1/D for q and × 1/sqrt(D) for k.
inline float2 gdn_qk_scale(threadgroup const float* red, uint sgid) {
    const int b = sgid < 4 ? 0 : 4;
    const float tot = ((red[b] + red[b + 1]) + red[b + 2]) + red[b + 3];
    return float2(rsqrt(tot / float(GDN_D) + 1e-6f / float(GDN_D)), sgid < 4 ? 1.0f / float(GDN_D) : 0.08838834764831845f);
}

// (g, beta) of one value head: g = exp(-exp(A_log) · softplus(a + dt_bias)), beta = sigmoid(b).
inline float2 gdn_gate(float a, float b, float negA, float dtb) {
    const float x = a + dtb;
    const float e = exp(-abs(x)), u = 1.0f + e;
    const float sp = max(x, 0.0f) + (log(u) - ((u - 1.0f) - e) / u);   // logaddexp(x, 0), log1p-accurate
    return float2(exp(negA * sp), 1.0f / (1.0f + exp(-b)));
}

// One recurrence step of one state row. LPR lanes share a row; lane `part` holds the float4
// columns j·LPR + part (j < D / 4 / LPR), and q / k are read at the same float4 indices.
template <int LPR, typename P>
inline float gdn_update(thread float4* s, P q, P k, int part, float g, float beta, float v) {
    constexpr int N = GDN_D / 4 / LPR;
    float kv = 0.0f;
    for (int j = 0; j < N; j++) { s[j] *= g; kv += dot(s[j], k[j * LPR + part]); }
    for (ushort m = 1; m < LPR; m <<= 1) kv += simd_shuffle_xor(kv, m);
    const float4 delta = float4((v - kv) * beta);
    float y = 0.0f;
    for (int j = 0; j < N; j++) { s[j] = fma(k[j * LPR + part], delta, s[j]); y += dot(s[j], q[j * LPR + part]); }
    for (ushort m = 1; m < LPR; m <<= 1) y += simd_shuffle_xor(y, m);
    return y;
}

// Gated RMS norm of one value head (threads 0..D-1 hold y; every thread calls it).
inline void gdn_out(float y, float z, int i, uint sgid, uint lane, threadgroup float* red, float w, float eps,
                    device float* out) {
    const float ss = simd_sum(y * y);
    if (lane == 0 && sgid < 4) red[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < GDN_D) {
        const float inv = rsqrt((((red[0] + red[1]) + red[2]) + red[3]) / float(GDN_D) + eps);
        out[i] = ((y * inv) * w) * gdn_silu(z);
    }
}

// Decode (T = 1): one threadgroup (128 · LPR threads) per value head h.
template <int LPR>
kernel void gdn_step(device float*        proj   [[buffer(0)]],
                     device const float4* convW  [[buffer(1)]],
                     device float*        ring   [[buffer(2)]],
                     device float*        state  [[buffer(3)]],
                     device const float*  negA   [[buffer(4)]],
                     device const float*  dtBias [[buffer(5)]],
                     device const float*  normW  [[buffer(6)]],
                     device float*        out    [[buffer(7)]],
                     constant GDNParams&  p      [[buffer(8)]],
                     uint h    [[threadgroup_position_in_grid]],
                     uint tid  [[thread_index_in_threadgroup]],
                     uint sgid [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr int RPS = 32 / LPR, N = GDN_D / 4 / LPR;
    const int ratio = p.Hv / p.Hk, hk = int(h) / ratio, keyDim = p.Hk * GDN_D, valueDim = p.Hv * GDN_D;
    const int i = int(tid), pos = p.offset;
    threadgroup float4 sq[GDN_D / 4], sk[GDN_D / 4];
    threadgroup float sv[GDN_D], sy[GDN_D], red[8];
    // This lane's part of its state row (loads overlap the convolution).
    const int part = int(lane) % LPR, row = int(sgid) * RPS + int(lane) / LPR;
    device float4* srow = (device float4*)(state + (ulong(h) * GDN_D + ulong(row)) * GDN_D);
    float4 s[N];
    for (int j = 0; j < N; j++) s[j] = pos == 0 ? float4(0.0f) : srow[j * LPR + part];
    // Convolution: threads 0..D-1 take q channels, D..2D-1 k, 2D..3D-1 v. Key heads shared by several
    // value heads are written to the ring by the first of them only.
    float cv = 0.0f;
    if (i < 3 * GDN_D) {
        const int c = i < GDN_D ? hk * GDN_D + i : i < 2 * GDN_D ? keyDim + hk * GDN_D + (i - GDN_D) : 2 * keyDim + int(h) * GDN_D + (i - 2 * GDN_D);
        const float x3 = proj[c];
        cv = gdn_conv4(convW[c], gdn_ring(ring, p.convDim, c, pos - 3), gdn_ring(ring, p.convDim, c, pos - 2),
                       gdn_ring(ring, p.convDim, c, pos - 1), x3);
        if (i >= 2 * GDN_D || int(h) % ratio == 0) ring[(pos & 3) * p.convDim + c] = x3;
    }
    const float ss = simd_sum(cv * cv);
    if (lane == 0 && sgid < 8) red[sgid] = ss;
    if (i >= 2 * GDN_D && i < 3 * GDN_D) sv[i - 2 * GDN_D] = cv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < 2 * GDN_D) {
        const float2 sc = gdn_qk_scale(red, sgid);
        if (i < GDN_D) ((threadgroup float*)sq)[i] = (cv * sc.x) * sc.y;
        else ((threadgroup float*)sk)[i - GDN_D] = (cv * sc.x) * sc.y;
    }
    const float2 gb = gdn_gate(proj[2 * keyDim + 2 * valueDim + p.Hv + int(h)], proj[2 * keyDim + 2 * valueDim + int(h)], negA[h], dtBias[h]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float y = gdn_update<LPR>(s, (threadgroup const float4*)sq, (threadgroup const float4*)sk, part, gb.x, gb.y, sv[row]);
    for (int j = 0; j < N; j++) srow[j * LPR + part] = s[j];
    if (part == 0) sy[row] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float yv = i < GDN_D ? sy[i] : 0.0f;
    const float z = i < GDN_D ? proj[2 * keyDim + valueDim + int(h) * GDN_D + i] : 0.0f;
    gdn_out(yv, z, i, sgid, lane, red, i < GDN_D ? normW[i] : 0.0f, p.eps, out + int(h) * GDN_D);
}

// Batch, step 1: convolution + SiLU in place, one thread per channel walking the T tokens.
kernel void gdn_conv(device float*        proj  [[buffer(0)]],
                     device const float4* convW [[buffer(1)]],
                     device float*        ring  [[buffer(2)]],
                     constant GDNParams&  p     [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= p.convDim) return;
    const float4 w = convW[c];
    float x0 = gdn_ring(ring, p.convDim, c, p.offset - 3);
    float x1 = gdn_ring(ring, p.convDim, c, p.offset - 2);
    float x2 = gdn_ring(ring, p.convDim, c, p.offset - 1);
    for (int t = 0; t < p.T; t++) {
        device float* x = proj + t * p.cols + c;
        const float x3 = *x;
        *x = gdn_conv4(w, x0, x1, x2, x3);
        if (t >= p.T - 4) ring[((p.offset + t) & 3) * p.convDim + c] = x3;
        x0 = x1; x1 = x2; x2 = x3;
    }
}

// Batch, step 2: one threadgroup (2D threads) per (key head, token): q and k normalized in place,
// and (g, beta) of the key head's value heads written over their (a, b).
kernel void gdn_prep(device float*       proj   [[buffer(0)]],
                     device const float* negA   [[buffer(1)]],
                     device const float* dtBias [[buffer(2)]],
                     constant GDNParams& p      [[buffer(3)]],
                     uint2 tg   [[threadgroup_position_in_grid]],
                     uint  tid  [[thread_index_in_threadgroup]],
                     uint  sgid [[simdgroup_index_in_threadgroup]],
                     uint  lane [[thread_index_in_simdgroup]]) {
    const int hk = int(tg.x), t = int(tg.y), i = int(tid);
    const int keyDim = p.Hk * GDN_D, valueDim = p.Hv * GDN_D, ratio = p.Hv / p.Hk;
    device float* r = proj + t * p.cols;
    device float* x = r + (i < GDN_D ? hk * GDN_D + i : keyDim + hk * GDN_D + (i - GDN_D));
    const float v = *x;
    threadgroup float red[8];
    const float ss = simd_sum(v * v);
    if (lane == 0) red[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 sc = gdn_qk_scale(red, sgid);
    *x = (v * sc.x) * sc.y;
    if (i < ratio) {
        const int h = hk * ratio + i;
        device float* bp = r + 2 * keyDim + 2 * valueDim + h;
        device float* ap = bp + p.Hv;
        const float2 gb = gdn_gate(*ap, *bp, negA[h], dtBias[h]);
        *ap = gb.x;
        *bp = gb.y;
    }
}

// Batch, step 3: the recurrence over the T tokens. Threadgroups of whole simdgroups, RPS = 32 / LPR
// state rows per simdgroup; y replaces v in place. Stages BT tokens of (q, k, g, beta) into
// threadgroup memory so all rows in the threadgroup share coalesced loads (bit-identical to direct loads).
template <int LPR>
kernel void gdn_scan(device float*       proj  [[buffer(0)]],
                     device float*       state [[buffer(1)]],
                     constant GDNParams& p     [[buffer(2)]],
                     uint2 tg   [[threadgroup_position_in_grid]],
                     uint  tid  [[thread_index_in_threadgroup]],
                     uint  sgid [[simdgroup_index_in_threadgroup]],
                     uint  nsg  [[simdgroups_per_threadgroup]],
                     uint  lane [[thread_index_in_simdgroup]]) {
    constexpr int RPS = 32 / LPR, N = GDN_D / 4 / LPR, BT = 8;
    const int tsz = int(nsg) * 32;
    const int h = int(tg.y), ratio = p.Hv / p.Hk, hk = h / ratio, keyDim = p.Hk * GDN_D, valueDim = p.Hv * GDN_D;
    const int part = int(lane) % LPR, row = (int(tg.x) * int(nsg) + int(sgid)) * RPS + int(lane) / LPR;
    device float4* srow = (device float4*)(state + (ulong(h) * GDN_D + ulong(row)) * GDN_D);
    float4 s[N];
    for (int j = 0; j < N; j++) s[j] = p.offset == 0 ? float4(0.0f) : srow[j * LPR + part];
    threadgroup float4 sq[BT][GDN_D / 4], sk[BT][GDN_D / 4];
    threadgroup float sg[BT], sb[BT];
    for (int t0 = 0; t0 < p.T; t0 += BT) {
        const int n = min(BT, p.T - t0);
        for (int idx = int(tid); idx < n * (GDN_D / 4); idx += int(tsz)) {
            const int dt = idx / (GDN_D / 4), j = idx % (GDN_D / 4);
            device const float* r = proj + (t0 + dt) * p.cols;
            sq[dt][j] = ((device const float4*)(r + hk * GDN_D))[j];
            sk[dt][j] = ((device const float4*)(r + keyDim + hk * GDN_D))[j];
        }
        if (int(tid) < n) {
            device const float* r = proj + (t0 + int(tid)) * p.cols;
            sg[tid] = r[2 * keyDim + 2 * valueDim + p.Hv + h];
            sb[tid] = r[2 * keyDim + 2 * valueDim + h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int dt = 0; dt < n; dt++) {
            device float* v = proj + (t0 + dt) * p.cols + 2 * keyDim + h * GDN_D + row;
            const float y = gdn_update<LPR>(s, (threadgroup const float4*)sq[dt], (threadgroup const float4*)sk[dt],
                                            part, sg[dt], sb[dt], *v);
            if (part == 0) *v = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int j = 0; j < N; j++) srow[j * LPR + part] = s[j];
}

// Batch, step 4: gated RMS norm, one threadgroup (D threads) per (value head, token).
kernel void gdn_norm(device const float* proj  [[buffer(0)]],
                     device const float* normW [[buffer(1)]],
                     device float*       out   [[buffer(2)]],
                     constant GDNParams& p     [[buffer(3)]],
                     uint2 tg   [[threadgroup_position_in_grid]],
                     uint  tid  [[thread_index_in_threadgroup]],
                     uint  sgid [[simdgroup_index_in_threadgroup]],
                     uint  lane [[thread_index_in_simdgroup]]) {
    const int h = int(tg.x), t = int(tg.y), i = int(tid), keyDim = p.Hk * GDN_D, valueDim = p.Hv * GDN_D;
    device const float* r = proj + t * p.cols;
    threadgroup float red[4];
    gdn_out(r[2 * keyDim + h * GDN_D + i], r[2 * keyDim + valueDim + h * GDN_D + i], i, sgid, lane, red, normW[i], p.eps,
            out + t * p.outStride + h * GDN_D);
}

// ---------------------------------------------------------------------------
// Token selection on the GPU, in the same command buffer as the forward pass,
// so the next decode step can be queued before this one has finished and the
// GPU never waits for the CPU. One threadgroup: repetition penalty, then argmax
// (greedy) or exact top-k → softmax → min-p → top-p → one xorshift draw. The
// token goes to hist[pos + 1], which the next step's embedding lookup reads.
// ---------------------------------------------------------------------------
struct SampleParams { int V; int pos; int window; int topK; float penalty; float temperature; float topP; float minP; };

#define SMP_CAP 1024     // candidate pool (the exact top-k is sorted out of at most this many logits)

// Order-preserving float → uint key (larger value → larger key) and back.
inline uint smp_key(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
inline float smp_val(ulong key) { const uint u = uint(key >> 32); return as_type<float>((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u); }
inline int smp_id(ulong key) { return int(~uint(key)); }

#define SMP_BLK 256      // logits per block of the first pass (one simdgroup, 8 contiguous values per lane)
#define SMP_POOL_MIN 128 // smallest accepted pool-size window top (see `cap` below)

// Maximum of block b of the logits and the lowest index holding it (the whole simdgroup).
inline void smp_block(device const float* logits, int V, int b, uint lane, thread float& m, thread int& idx) {
    const int i0 = b * SMP_BLK + int(lane) * 8;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    if (i0 + 8 <= V) {
        const float4 a = *(device const float4*)(logits + i0), c = *(device const float4*)(logits + i0 + 4);
        const float v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        for (int j = 0; j < 8; j++) if (v[j] > best) { best = v[j]; bi = i0 + j; }
    } else {
        for (int i = i0; i < V; i++) { const float v = logits[i]; if (v > best) { best = v; bi = i; } }
    }
    m = simd_max(best);
    idx = simd_min(best == m ? bi : 0x7fffffff);
}

// First pass of the token selection, one simdgroup per block of SMP_BLK logits, the whole GPU at
// work: bmax[b] / barg[b] = the block's maximum and its lowest index. `sample_token` reduces the
// blocks for the maximum and scans only the blocks that can hold a candidate, instead of one
// threadgroup (one GPU core) reading the whole vocabulary once per pass.
kernel void sample_blocks(device const float*    logits [[buffer(0)]],
                          constant SampleParams& p      [[buffer(4)]],
                          device float*          bmax   [[buffer(6)]],
                          device int*            barg   [[buffer(7)]],
                          uint tg   [[threadgroup_position_in_grid]],
                          uint sgid [[simdgroup_index_in_threadgroup]],
                          uint nsg  [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const int nb = (p.V + SMP_BLK - 1) / SMP_BLK;
    const int b = int(tg) * int(nsg) + int(sgid);
    if (b >= nb) return;
    float m; int idx;
    smp_block(logits, p.V, b, lane, m, idx);
    if (lane == 0) { bmax[b] = m; barg[b] = idx; }
}

// Second pass (one threadgroup) after `sample_blocks`: the token for hist[pos + 1].
kernel void sample_token(device float*          logits [[buffer(0)]],
                         device int*            hist   [[buffer(1)]],
                         device ulong*          rng    [[buffer(2)]],   // [0] xorshift64 state, then the pool-width hint (float)
                         device int*            status [[buffer(3)]],   // status[pos + 1]: 0 ok, 1 non-finite logits
                         constant SampleParams& p      [[buffer(4)]],
                         device int*            diag   [[buffer(5)]],   // [0] pool size, [1] attempts (profiling)
                         device float*          bmax   [[buffer(6)]],   // sample_blocks: block maxima
                         device int*            barg   [[buffer(7)]],   //                and their indices
                         uint tid  [[thread_index_in_threadgroup]],
                         uint tsz  [[threads_per_threadgroup]],
                         uint sgid [[simdgroup_index_in_threadgroup]],
                         uint nsg  [[simdgroups_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shf[32];
    threadgroup int   shi[32];
    threadgroup ulong cand[SMP_CAP];
    threadgroup ulong sorted[SMP_CAP];
    threadgroup float prob[SMP_CAP];
    threadgroup atomic_uint np;
    const int V = p.V, pos = p.pos;

    // 1. Repetition penalty, once per distinct token among the last `window` of hist[0...pos].
    if (p.penalty != 1.0f) {
        const int n = min(p.window, pos + 1);
        for (int j = int(tid); j < n; j += int(tsz)) {
            const int t = hist[pos - j];
            bool dup = false;
            for (int j2 = 0; j2 < j; j2++) dup = dup || (hist[pos - j2] == t);
            if (!dup && t >= 0 && t < V) { const float v = logits[t]; logits[t] = v > 0.0f ? v / p.penalty : v * p.penalty; }
        }
        threadgroup_barrier(mem_flags::mem_device);
        // The blocks holding a penalized token get their maximum recomputed (one simdgroup per
        // token; two tokens of one block write the same values).
        for (int j = int(sgid); j < n; j += int(nsg)) {
            const int t = hist[pos - j];
            bool dup = false;
            for (int j2 = 0; j2 < j; j2++) dup = dup || (hist[pos - j2] == t);
            if (dup || t < 0 || t >= V) continue;
            const int b = t / SMP_BLK;
            float m; int idx;
            smp_block(logits, V, b, lane, m, idx);
            if (lane == 0) { bmax[b] = m; barg[b] = idx; }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    // 2. Max logit and its lowest index, from the block maxima of `sample_blocks` (ascending blocks,
    //    strictly greater wins: the lowest index of the maximum). Passes over the logits take 8
    //    contiguous values per lane (two vector loads in flight) so they are not bound by load latency.
    const int V8 = V & ~7;
    const int nb = (V + SMP_BLK - 1) / SMP_BLK;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int b = int(tid); b < nb; b += int(tsz)) { const float v = bmax[b]; if (v > best) { best = v; bi = barg[b]; } }
    const float sm = simd_max(best);
    const int si = simd_min(best == sm ? bi : 0x7fffffff);
    if (lane == 0) { shf[sgid] = sm; shi[sgid] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        const float v = lane < nsg ? shf[lane] : -INFINITY;
        const int j = lane < nsg ? shi[lane] : 0x7fffffff;
        const float mm = simd_max(v);
        const int ii = simd_min(v == mm ? j : 0x7fffffff);
        if (lane == 0) { shf[0] = mm; shi[0] = ii; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float M = shf[0];
    const int argmax = shi[0];
    if (!isfinite(M)) { if (tid == 0) { hist[pos + 1] = 0; status[pos + 1] = 1; diag[0] = 0; diag[1] = 0; } return; }
    if (p.temperature <= 0.001f) { if (tid == 0) { hist[pos + 1] = argmax; status[pos + 1] = 0; diag[0] = 0; diag[1] = 0; } return; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Pool = { x >= M - delta } with k <= |pool| <= SMP_CAP, so it holds the exact top k. delta
    //    starts from the width that worked last step (kept in the state buffer) and is bisected on
    //    a miss; each attempt is one pass with one atomic per 32 logits. If more than the cap tie
    //    at the maximum (delta = 0), an index bound is bisected instead, so the lowest ids win.
    //    k is capped at SMP_CAP (the CPU sampler caps a disabled top-k at 512 for the same reason).
    const int k = min(p.topK > 0 ? min(p.topK, V) : min(512, V), SMP_CAP);
    // Aim for a pool of at most ~2k so sorting it stays cheap (SMP_CAP is the hard limit). The pool
    // only has to hold the top k: its size does not change the selection, so the window is a cost
    // trade-off (wider: fewer attempts, longer sort). SMP_POOL_MIN is a tuning point.
    const uint cap = uint(min(SMP_CAP, max(2 * k, SMP_POOL_MIN)));
    device float* hint = (device float*)(rng + 1);
    float delta = hint[0];
    if (!(delta > 0.0f) || !(delta < 1.0e6f)) delta = 8.0f;
    float loD = 0.0f, hiD = INFINITY;   // |pool| < k at loD, > cap at hiD
    int limitB = V, loB = 0, hiB = V;   // index bound, used only once delta has reached 0
    uint count = 0;
    int attempts = 0;
    // An attempt first bounds the pool with the block maxima: every block whose maximum reaches
    // the threshold holds 1 to SMP_BLK candidates, so a threshold that `above` blocks reach gives
    // above <= |pool| <= above · SMP_BLK. When that already decides the attempt the scan is skipped;
    // the pool kept at the end always comes from a real scan (`force` repeats a skipped attempt, and
    // the 64th attempt scans).
    bool force = false;
    for (int attempt = 0; attempt < 64; attempt++) {
        if (tid == 0) atomic_store_explicit(&np, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float thr = M - delta;
        int above = -1;
        if (delta > 0.0f && limitB == V) {
            uint c = 0;
            for (int b = int(tid); b < nb; b += int(tsz)) c += bmax[b] >= thr ? 1u : 0u;
            c = simd_sum(c);
            if (lane == 0) shi[sgid] = int(c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            above = 0;
            for (uint s = 0; s < nsg; s++) above += shi[s];
        }
        // The last attempt always scans, so a loop that runs out of attempts still keeps a real pool.
        const bool scanned = force || attempt == 63 || above < 0 || !(uint(above) > cap || above * SMP_BLK < k);
        if (!scanned) {
            count = uint(above) > cap ? uint(above) : uint(above * SMP_BLK);
        } else {
        attempts++;   // scans (the bounded attempts cost nothing to speak of)
        // One SMP_BLK block per simdgroup step (8 per lane), skipping the blocks whose maximum is
        // below the threshold; one atomic reserves the step's pool slots.
        for (int base = int(sgid) * SMP_BLK; base < V8; base += int(nsg) * SMP_BLK) {
            if (bmax[base / SMP_BLK] < thr) continue;
            const int i0 = base + int(lane) * 8;
            float v[8];
            if (i0 < V8) {
                const float4 a = *(device const float4*)(logits + i0), b = *(device const float4*)(logits + i0 + 4);
                v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
            } else {
                for (int j = 0; j < 8; j++) v[j] = -INFINITY;
            }
            uint c = 0;
            for (int j = 0; j < 8; j++) c += (v[j] >= thr && i0 + j < limitB) ? 1u : 0u;
            const uint total = simd_sum(c);
            if (total == 0u) continue;
            uint slot = 0;
            if (lane == 0) slot = atomic_fetch_add_explicit(&np, total, memory_order_relaxed);
            slot = simd_broadcast(slot, 0) + simd_prefix_exclusive_sum(c);
            for (int j = 0; j < 8; j++) {
                if (v[j] >= thr && i0 + j < limitB) {
                    if (slot < SMP_CAP) cand[slot] = (ulong(smp_key(v[j])) << 32) | ulong(~uint(i0 + j));
                    slot++;
                }
            }
        }
        for (int i = V8 + int(tid); i < V && i < limitB; i += int(tsz)) {
            const float v = logits[i];
            if (v >= thr) {
                const uint slot = atomic_fetch_add_explicit(&np, 1u, memory_order_relaxed);
                if (slot < SMP_CAP) cand[slot] = (ulong(smp_key(v)) << 32) | ulong(~uint(i));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        count = atomic_load_explicit(&np, memory_order_relaxed);
        }
        if (force) break;                                   // the repeated attempt: keep its pool
        if (count >= uint(k) && count <= cap) break;        // (never true for a skipped attempt)
        if (delta == 0.0f) {                                // ties at the max: bisect the index bound
            if (count > cap) hiB = limitB; else loB = limitB;
            limitB = (loB + hiB) / 2;
            if (limitB <= loB || limitB >= hiB) break;
        } else if (count > cap) {
            hiD = delta;
            delta = loD > 0.0f ? 0.5f * (loD + hiD) : 0.5f * delta;
            // The interval collapsed, or the threshold can no longer move: only the max level fits.
            if (delta <= loD || delta >= hiD || M - delta >= M) delta = 0.0f;
        } else {
            if (delta >= 1.0e6f) {                          // fewer than k finite logits: take what there is
                if (scanned) break;
                force = true; continue;
            }
            const float used = delta;
            loD = delta;
            delta = hiD < INFINITY ? 0.5f * (loD + hiD) : 4.0f * max(delta, 0.25f);
            if (delta <= loD || delta >= hiD) {             // no float between the bounds: keep this pool
                if (scanned) break;
                delta = used; force = true;
            }
        }
    }
    if (tid == 0) {
        if (delta > 0.0f) hint[0] = delta;
        diag[0] = int(count); diag[1] = attempts;
        diag[2] += attempts; diag[3] += int(min(count, uint(SMP_CAP))); diag[4] = max(diag[4], attempts);   // running totals (profiling)
    }
    const int pool = int(min(count, uint(SMP_CAP)));
    const int n = min(k, pool);

    // 5. Sort descending (value, then lowest index). Keys are distinct, so a rank sort (one pass
    //    per entry over the pool) is cheapest for the usual small pool; large pools use a bitonic
    //    network over the whole SMP_CAP array (unused slots hold 0, the smallest key).
    if (pool <= 256) {
        for (int i = int(tid); i < pool; i += int(tsz)) {
            const ulong me = cand[i];
            uint r = 0;
            for (int j = 0; j < pool; j++) r += cand[j] > me ? 1u : 0u;
            if (int(r) < n) sorted[r] = me;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (int i = pool + int(tid); i < SMP_CAP; i += int(tsz)) cand[i] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint size = 2; size <= SMP_CAP; size <<= 1) {
            for (uint stride = size >> 1; stride > 0; stride >>= 1) {
                for (uint q = tid; q < SMP_CAP / 2; q += tsz) {
                    const uint i = (q / stride) * (stride * 2) + (q % stride), j = i + stride;
                    const bool desc = (i & size) == 0;
                    const ulong a = cand[i], b = cand[j];
                    if ((a < b) == desc) { cand[i] = b; cand[j] = a; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (int i = int(tid); i < n; i += int(tsz)) sorted[i] = cand[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Softmax over the top k, min-p and top-p cuts, one draw.
    const float invT = 1.0f / p.temperature;
    for (int i = int(tid); i < n; i += int(tsz)) prob[i] = exp((smp_val(sorted[i]) - M) * invT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < n; i++) total += prob[i];
        int cut = n;
        if (p.minP > 0.0f) {
            const float th = p.minP * prob[0];
            for (int i = 0; i < n; i++) if (prob[i] < th) { cut = i; break; }
        }
        if (p.topP < 1.0f) {
            float acc = 0.0f;
            for (int i = 0; i < cut; i++) { acc += prob[i] / total; if (acc >= p.topP) { cut = i + 1; break; } }
        }
        cut = max(1, cut);
        float tot = 0.0f;
        for (int i = 0; i < cut; i++) tot += prob[i];
        ulong s = rng[0];
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        rng[0] = s;
        float r = float(s >> 40) * (1.0f / 16777216.0f);
        int chosen = smp_id(sorted[cut - 1]);
        for (int i = 0; i < cut; i++) { r -= prob[i] / tot; if (r <= 0.0f) { chosen = smp_id(sorted[i]); break; } }
        hist[pos + 1] = chosen; status[pos + 1] = 0;
    }
}

// ---------------------------------------------------------------------------
// Sieve Head (docs/sieve-head.md): the output projection by rows. `head_sketch`
// writes every row's sketch logit (a low-rank, 4-bit copy of the head) into `logits`. `head_cut`
// finds their maximum, `head_hist` and `head_cut2` how far below it at most `rows` rows sit (never
// further than `delta`), `head_select` lists those rows, and `head_exact` replaces their values by
// the head's own. The other rows keep the sketch value. Not exact: a row the sketch ranks below
// the cut is missed.
// ---------------------------------------------------------------------------
struct HeadParams { int V; float delta; int rows; int K; };
#define HEAD_NSG 2      // simdgroups (rows) per threadgroup of head_exact
#define HEAD_BINS 1024  // histogram bins over (maximum - delta, maximum]

// Distance of a sketch logit below the maximum, in histogram bins. One expression for the
// histogram and the selection, so they agree on every row.
inline float head_bin(float top, float v, float delta) { return (top - v) * (float(HEAD_BINS) / delta); }

// y[row] = sketch[row] · x, one thread per row (rows are K / 2 bytes: too short to share among a
// simdgroup), and the maximum of each block of SMP_BLK rows. 4-bit codes, groups of 64, f16 scales.
kernel void head_sketch(device const uint*   w      [[buffer(0)]],
                        device const half*   scales [[buffer(1)]],
                        device const half*   biases [[buffer(2)]],
                        device const float*  x      [[buffer(3)]],
                        device float*        y      [[buffer(4)]],
                        constant HeadParams& p      [[buffer(5)]],
                        device float*        bmax   [[buffer(6)]],
                        uint tg   [[threadgroup_position_in_grid]],
                        uint tid  [[thread_index_in_threadgroup]],
                        uint sg   [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmax[SMP_BLK / 32];
    const int row = int(tg) * SMP_BLK + int(tid);
    float v = -INFINITY;
    if (row < p.V) {
        const int groups = p.K / 64;
        device const uint* wr = w + ulong(row) * ulong(p.K / 8);
        device const half* sr = scales + ulong(row) * ulong(groups);
        device const half* br = biases + ulong(row) * ulong(groups);
        float acc = 0.0f;
        for (int g = 0; g < groups; g++) {
            device const float4* xp = (device const float4*)(x + g * 64);
            float4 dq = float4(0.0f), xs = float4(0.0f);
            for (int c = 0; c < 8; c++) {
                const uint q = wr[g * 8 + c];
                const float4 qa = float4(float(q & 0xF), float((q >> 4) & 0xF), float((q >> 8) & 0xF), float((q >> 12) & 0xF));
                const float4 qb = float4(float((q >> 16) & 0xF), float((q >> 20) & 0xF), float((q >> 24) & 0xF), float(q >> 28));
                const float4 xa = xp[2 * c], xb = xp[2 * c + 1];
                dq += qa * xa + qb * xb;
                xs += xa + xb;
            }
            acc += float(sr[g]) * dot(dq, float4(1.0f)) + float(br[g]) * dot(xs, float4(1.0f));
        }
        v = acc;
        y[row] = v;
    }
    const float m = simd_max(v);
    if (lane == 0) tmax[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mm = tmax[0];
        for (int i = 1; i < SMP_BLK / 32; i++) mm = max(mm, tmax[i]);
        bmax[tg] = mm;
    }
}

// One simdgroup: state[0] = the largest sketch logit; the histogram cleared.
kernel void head_cut(device const float*  bmax  [[buffer(0)]],
                     constant HeadParams& p     [[buffer(1)]],
                     device float*        state [[buffer(2)]],
                     device uint*         hist  [[buffer(3)]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const int nb = (p.V + SMP_BLK - 1) / SMP_BLK;
    float m = -INFINITY;
    for (int b = int(lane); b < nb; b += 32) m = max(m, bmax[b]);
    m = simd_max(m);
    for (int b = int(lane); b < HEAD_BINS; b += 32) hist[b] = 0u;
    if (lane == 0) state[0] = m;
}

// Counts the rows within delta of the maximum by their distance from it.
kernel void head_hist(device const float*  logits [[buffer(0)]],
                      constant HeadParams& p      [[buffer(1)]],
                      device const float*  bmax   [[buffer(2)]],
                      device const float*  state  [[buffer(3)]],
                      device atomic_uint*  hist   [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    if (int(i) >= p.V) return;
    const float top = state[0];
    if (!(head_bin(top, bmax[i / SMP_BLK], p.delta) < float(HEAD_BINS))) return;
    const float b = head_bin(top, logits[i], p.delta);
    if (b >= 0.0f && b < float(HEAD_BINS)) atomic_fetch_add_explicit(hist + int(b), 1u, memory_order_relaxed);
}

// One simdgroup (32 bins per lane): state[1] = n, the number of leading bins that together hold
// at most `rows` rows; state[2] = 0 (the list's length, an atomic counter for head_select). The
// rows selected are exactly those counted in bins below n, so the list never exceeds `rows`.
kernel void head_cut2(constant HeadParams& p     [[buffer(1)]],
                      device float*        state [[buffer(2)]],
                      device const uint*   hist  [[buffer(3)]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint own = 0u;
    for (int j = 0; j < HEAD_BINS / 32; j++) own += hist[int(lane) * (HEAD_BINS / 32) + j];
    uint cum = simd_prefix_exclusive_sum(own);
    uint n = 0u;
    for (int j = 0; j < HEAD_BINS / 32; j++) {
        cum += hist[int(lane) * (HEAD_BINS / 32) + j];
        if (cum > uint(p.rows)) break;
        n++;
    }
    n = simd_sum(n);
    if (lane == 0) { state[1] = float(n); ((device uint*)state)[2] = 0u; }
}

// Appends every row in the bins below n to `list`. The order of the list is not deterministic;
// what is computed from it is (each row's logit goes to its own slot).
kernel void head_select(device const float*  logits [[buffer(0)]],
                        constant HeadParams& p      [[buffer(1)]],
                        device const float*  bmax   [[buffer(2)]],
                        device const float*  state  [[buffer(3)]],
                        device atomic_uint*  count  [[buffer(4)]],
                        device int*          list   [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    if (int(i) >= p.V) return;
    const float top = state[0], n = state[1];
    if (!(head_bin(top, bmax[i / SMP_BLK], p.delta) < n)) return;
    const float b = head_bin(top, logits[i], p.delta);
    if (b >= 0.0f && b < n) {
        const uint e = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
        list[e] = int(i);
    }
}

// y[row] = W[row] · x for each listed row, one simdgroup per row (qmm's arithmetic for one row).
template <int BITS, typename T>
kernel void head_exact(device const uchar* w      [[buffer(0)]],
                       device const T*     scales [[buffer(1)]],
                       device const T*     biases [[buffer(2)]],
                       device const float* x      [[buffer(3)]],
                       device float*       y      [[buffer(4)]],
                       constant MMParams&  p      [[buffer(5)]],
                       device const uint*  count  [[buffer(6)]],
                       device const int*   list   [[buffer(7)]],
                       uint3 tgid [[threadgroup_position_in_grid]],
                       uint  sgid [[simdgroup_index_in_threadgroup]],
                       uint  lane [[thread_index_in_simdgroup]]) {
    const uint e = tgid.x * HEAD_NSG + sgid;
    if (e >= count[0]) return;
    const int row = list[e];
    if (row < 0 || row >= p.O) return;
    const int chunks = p.K / 8;
    const ulong rowBytes = ulong(p.K) * BITS / 8;
    const int gpr = p.K / p.gs;
    device const uchar* wbase = w + ulong(row) * rowBytes;
    device const T* sbase = scales + ulong(row) * gpr;
    device const T* bbase = biases + ulong(row) * gpr;
    float acc = 0.0f;
    for (int c = int(lane); c < chunks; c += 32) {
        const int k = c * 8;
        const int g = k / p.gs;
        device const float4* xp = (device const float4*)(x + k);
        const float4 xa = xp[0], xb = xp[1];
        float4 qa, qb;
        unpack8<BITS>(wbase + ulong(c) * BITS, qa, qb);
        acc += float(sbase[g]) * (dot(qa, xa) + dot(qb, xb)) + float(bbase[g]) * dot(xa + xb, float4(1.0f));
    }
    const float v = simd_sum(acc);
    if (lane == 0) y[row] = v;
}

// Explicit instantiations ----------------------------------------------------
#define INST_QMM(B, T, TN, TT) \
  template [[host_name("qmm_" #B "_" #TN "_" #TT)]] kernel void qmm<B, T, TT>( \
    device const uchar*, device const T*, device const T*, device const float*, device float*, \
    constant MMParams&, uint2, uint, uint);
#define INST_QNEW(B, T, TN) \
  template [[host_name("qmv_" #B "_" #TN)]] kernel void qmv<B, T, 0, 0>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, device const float*, uint2, uint, uint); \
  template [[host_name("qmv_gate_" #B "_" #TN)]] kernel void qmv<B, T, 1, 0>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, device const float*, uint2, uint, uint); \
  template [[host_name("qgemm_" #B "_" #TN)]] kernel void qgemm<B, T, 2, 2, 4>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, uint2, uint, uint); \
  template [[host_name("qgemms_" #B "_" #TN "_8")]] kernel void qgemms<B, T, 8>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, uint2, uint, uint); \
  template [[host_name("qgemms_" #B "_" #TN "_16")]] kernel void qgemms<B, T, 16>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, uint2, uint, uint);
// 4-bit remainder variants (TAIL 4 / 8 / 16), plain and gated.
#define INST_QMV_TAIL(T, TN) \
  template [[host_name("qmv_t4_4_" #TN)]] kernel void qmv<4, T, 0, 4>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, device const float*, uint2, uint, uint); \
  template [[host_name("qmv_t8_4_" #TN)]] kernel void qmv<4, T, 0, 8>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, device const float*, uint2, uint, uint); \
  template [[host_name("qmv_t16_4_" #TN)]] kernel void qmv<4, T, 0, 16>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, device const float*, uint2, uint, uint); \
  template [[host_name("qmv_gate_t4_4_" #TN)]] kernel void qmv<4, T, 1, 4>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, device const float*, uint2, uint, uint); \
  template [[host_name("qmv_gate_t8_4_" #TN)]] kernel void qmv<4, T, 1, 8>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, device const float*, uint2, uint, uint); \
  template [[host_name("qmv_gate_t16_4_" #TN)]] kernel void qmv<4, T, 1, 16>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, device const float*, uint2, uint, uint);
INST_QMV_TAIL(half, f16) INST_QMV_TAIL(bfloat, bf16) INST_QMV_TAIL(float, f32)
#define INST_QGEMM64(B, T, TN) \
  template [[host_name("qgemm32x64_" #B "_" #TN)]] kernel void qgemm<B, T, 2, 4, 4>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, uint2, uint, uint); \
  template [[host_name("qgemm64_" #B "_" #TN)]] kernel void qgemm<B, T, 4, 4, 0>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, uint2, uint, uint); \
  template [[host_name("qgemm128x64_" #B "_" #TN)]] kernel void qgemm128x64<B, T>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, uint2, uint, uint);
#define INST_QGEMM64_ALL(B) INST_QGEMM64(B, half, f16) INST_QGEMM64(B, bfloat, bf16) INST_QGEMM64(B, float, f32)
INST_QGEMM64_ALL(2) INST_QGEMM64_ALL(3) INST_QGEMM64_ALL(4) INST_QGEMM64_ALL(5) INST_QGEMM64_ALL(6) INST_QGEMM64_ALL(8)
#define INST_QMM_ALL(B) \
  INST_QNEW(B, half, f16) INST_QNEW(B, bfloat, bf16) INST_QNEW(B, float, f32) \
  INST_QMM(B, half, f16, 1) INST_QMM(B, half, f16, 8) \
  INST_QMM(B, bfloat, bf16, 1) INST_QMM(B, bfloat, bf16, 8) \
  INST_QMM(B, float, f32, 1) INST_QMM(B, float, f32, 8) \
  template [[host_name("qembed_" #B "_f16")]] kernel void qembed<B, half>(device const uchar*, device const half*, device const half*, device const int*, device float*, constant MMParams&, uint2); \
  template [[host_name("qembed_" #B "_bf16")]] kernel void qembed<B, bfloat>(device const uchar*, device const bfloat*, device const bfloat*, device const int*, device float*, constant MMParams&, uint2); \
  template [[host_name("qembed_" #B "_f32")]] kernel void qembed<B, float>(device const uchar*, device const float*, device const float*, device const int*, device float*, constant MMParams&, uint2);

INST_QMM_ALL(2)
INST_QMM_ALL(3)
INST_QMM_ALL(4)
INST_QMM_ALL(5)
INST_QMM_ALL(6)
INST_QMM_ALL(8)

#define INST_HEAD(B) \
  template [[host_name("head_exact_" #B "_f16")]] kernel void head_exact<B, half>(device const uchar*, device const half*, device const half*, device const float*, device float*, constant MMParams&, device const uint*, device const int*, uint3, uint, uint); \
  template [[host_name("head_exact_" #B "_bf16")]] kernel void head_exact<B, bfloat>(device const uchar*, device const bfloat*, device const bfloat*, device const float*, device float*, constant MMParams&, device const uint*, device const int*, uint3, uint, uint); \
  template [[host_name("head_exact_" #B "_f32")]] kernel void head_exact<B, float>(device const uchar*, device const float*, device const float*, device const float*, device float*, constant MMParams&, device const uint*, device const int*, uint3, uint, uint);
INST_HEAD(2) INST_HEAD(3) INST_HEAD(4) INST_HEAD(5) INST_HEAD(6) INST_HEAD(8)

#define INST_QMVX(T, TN) \
  template [[host_name("qmvx4_" #TN)]] kernel void qmvx4<T>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, uint2, uint, uint, uint);
INST_QMVX(half, f16) INST_QMVX(bfloat, bf16) INST_QMVX(float, f32)
// Two tokens, 4 rows per simdgroup, 8 values per lane per row (measured on Qwen3-8B: 16 values
// per lane or 8 rows per simdgroup are slower; with 4 tokens the registers spill or the per-token
// FMAs make it no faster than qmvx4).
#define INST_QMVT(T, TN) \
  template [[host_name("qmvt4_" #TN)]] kernel void qmvt4<T, 2, 4, 8>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, uint2, uint, uint, uint);
INST_QMVT(half, f16) INST_QMVT(bfloat, bf16) INST_QMVT(float, f32)

#define INST_DENSE(T, TN) \
  template [[host_name("dmm_" #TN "_1")]] kernel void dmm<T, 1>(device const T*, device const float*, device float*, constant MMParams&, uint2, uint, uint); \
  template [[host_name("dmm_" #TN "_8")]] kernel void dmm<T, 8>(device const T*, device const float*, device float*, constant MMParams&, uint2, uint, uint); \
  template [[host_name("dgemm_" #TN)]] kernel void dgemm<T>(device const T*, device const float*, device float*, constant MMParams&, uint2, uint, uint); \
  template [[host_name("dembed_" #TN)]] kernel void dembed<T>(device const T*, device const int*, device float*, constant MMParams&, uint2); \
  template [[host_name("rms_norm_" #TN)]] kernel void rms_norm<T>(device const float*, device float*, device const T*, constant NormParams&, uint, uint, uint, uint, uint, uint); \
  template [[host_name("qkv_post_" #TN)]] kernel void qkv_post<T>(device float*, device const float*, device half*, device half*, device const T*, device const T*, constant QKVPostParams&, threadgroup float*, uint2, uint, uint, uint, uint); \
  template [[host_name("add_rms_norm_" #TN)]] kernel void add_rms_norm<T>(device float*, device const float*, device float*, device const T*, constant NormParams&, uint, uint, uint, uint, uint, uint); \
  template [[host_name("norm_add_rms_norm_" #TN)]] kernel void norm_add_rms_norm<T>(device float*, device const float*, device float*, device const T*, constant NormParams&, device const T*, constant float&, uint, uint, uint, uint, uint, uint); \
  template [[host_name("add_bias_" #TN)]] kernel void add_bias<T>(device float*, device const T*, constant EWParams&, uint2); \
  template [[host_name("qmvp_" #TN)]] kernel void qmvp<T, false>(device const uchar*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const uchar*, device const T*, uint2, uint2, uint, uint); \
  template [[host_name("qmvp1k_" #TN)]] kernel void qmvp<T, true>(device const uchar*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const uchar*, device const T*, uint2, uint2, uint, uint); \
  template [[host_name("qmvq1_" #TN)]] kernel void qmvq1<T>(device const uchar*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const uchar*, device const T*, uint2, uint2, uint, uint); \
  template [[host_name("qmv16_" #TN)]] kernel void qmv16<T>(device const uchar*, device const T*, device const T*, device const float*, device float*, constant MMParams&, device const uchar*, device const T*, device const T*, device const uchar*, device const T*, device const T*, device const T*, device const T*, device const T*, uint2, uint, uint);

INST_DENSE(half, f16)
INST_DENSE(bfloat, bf16)
INST_DENSE(float, f32)

template [[host_name("gdn_step_4")]] kernel void gdn_step<4>(device float*, device const float4*, device float*, device float*, device const float*, device const float*, device const float*, device float*, constant GDNParams&, uint, uint, uint, uint);
template [[host_name("gdn_step_8")]] kernel void gdn_step<8>(device float*, device const float4*, device float*, device float*, device const float*, device const float*, device const float*, device float*, constant GDNParams&, uint, uint, uint, uint);
template [[host_name("gdn_scan_4")]] kernel void gdn_scan<4>(device float*, device float*, constant GDNParams&, uint2, uint, uint, uint, uint);
template [[host_name("gdn_scan_8")]] kernel void gdn_scan<8>(device float*, device float*, constant GDNParams&, uint2, uint, uint, uint, uint);

#define INST_ATTN_SG(E, SG, CAP, SFX) \
  template [[host_name("attention_" #E "_" #SG SFX)]] kernel void attention<E, SG, CAP>(device const float*, device const half*, device const half*, device float*, constant AttnParams&, uint2, uint, uint);
#define INST_ATTN(E) INST_ATTN_SG(E, 8, false, "") INST_ATTN_SG(E, 16, false, "") INST_ATTN_SG(E, 32, false, "")
INST_ATTN(1)
INST_ATTN(2)
INST_ATTN(3)
INST_ATTN(4)
INST_ATTN(5)
INST_ATTN(6)
INST_ATTN(8)
// head_dim 512 (Gemma 4 global layers): 8 simdgroups keep the merge buffer within 32 KB.
INST_ATTN_SG(16, 8, false, "")
// Soft-capped variants for Gemma 2's head sizes (128 and 256).
INST_ATTN_SG(4, 32, true, "_cap")
INST_ATTN_SG(8, 16, true, "_cap")
// Each split shape also gets its sparse kernel (same shapes; the host looks both up by the same name).
#define INST_ASPLIT_C(E, G, CAP, SFX) \
  template [[host_name("attention_split_" #E "_" #G SFX)]] kernel void attention_split<E, G, CAP>(device const float*, device const half*, device const half*, device float*, constant AttnParams&, uint3, uint, uint, uint); \
  template [[host_name("attention_sparse_" #E "_" #G SFX)]] kernel void attention_sparse<E, G, CAP>(device const float*, device const half*, device const half*, device float*, constant AttnParams&, device const int*, constant int2&, uint3, uint, uint, uint);
#define INST_ASPLIT(E, G) INST_ASPLIT_C(E, G, false, "")
INST_ASPLIT(2, 1) INST_ASPLIT(2, 2) INST_ASPLIT(2, 3) INST_ASPLIT(2, 4)
INST_ASPLIT(2, 5) INST_ASPLIT(2, 6) INST_ASPLIT(2, 7) INST_ASPLIT(2, 8)
INST_ASPLIT(3, 1) INST_ASPLIT(3, 2) INST_ASPLIT(3, 3) INST_ASPLIT(3, 4)
INST_ASPLIT(4, 1) INST_ASPLIT(4, 2) INST_ASPLIT(4, 3) INST_ASPLIT(4, 4)
INST_ASPLIT(4, 5)   // Qwen3 / Qwen2.5 14B (G = 8 measured not bit-identical to attention_4_32, so not instantiated)
INST_ASPLIT_C(4, 1, true, "_cap") INST_ASPLIT_C(4, 2, true, "_cap") INST_ASPLIT_C(4, 3, true, "_cap") INST_ASPLIT_C(4, 4, true, "_cap")
// head_dim 256 / 512 (Gemma): query heads in sub-groups of up to 4 / 2.
INST_ASPLIT(8, 1) INST_ASPLIT(8, 2) INST_ASPLIT(8, 4)
INST_ASPLIT(16, 1) INST_ASPLIT(16, 2)
INST_ASPLIT_C(8, 1, true, "_cap") INST_ASPLIT_C(8, 2, true, "_cap") INST_ASPLIT_C(8, 4, true, "_cap")
#define INST_ACOMB(E) \
  template [[host_name("attention_combine_" #E)]] kernel void attention_combine<E>(device const float*, device float*, constant AttnParams&, uint2, uint);
// Hybrid (Qwen 3.5) decode attention: G query heads per KV head, HV virtual simdgroups (HNSG per
// threadgroup), U keys in flight; "_g" applies the sigmoid output gate.
#define INST_AHYB_G(G, HV, HNSG, U, GATE, SFX) \
  template [[host_name("attention_hyb_" #G "_" #HV "_" #HNSG "_" #U SFX)]] kernel void attention_hyb<G, HV, HNSG, U, GATE>(device const float*, device const half*, device const half*, device float*, constant AttnParams&, uint2, uint, uint);
#define INST_AHYB(G, HV, HNSG, U) INST_AHYB_G(G, HV, HNSG, U, true, "_g") INST_AHYB_G(G, HV, HNSG, U, false, "")
INST_AHYB(4, 8, 8, 1) INST_AHYB(4, 8, 8, 2) INST_AHYB(4, 8, 8, 4)                          // fused (one threadgroup per KV head)
INST_AHYB(4, 128, 8, 4) INST_AHYB(4, 128, 8, 2) INST_AHYB(4, 64, 8, 2) INST_AHYB(4, 64, 8, 4) INST_AHYB(4, 32, 8, 4) INST_AHYB(4, 32, 8, 2)
#define INST_AHYBC(NT, CNSG) \
  template [[host_name("attention_hyb_combine_" #NT "_" #CNSG "_g")]] kernel void attention_hyb_combine<NT, CNSG, true>(device const float*, device float*, constant AttnParams&, device const float*, uint2, uint, uint); \
  template [[host_name("attention_hyb_combine_" #NT "_" #CNSG)]] kernel void attention_hyb_combine<NT, CNSG, false>(device const float*, device float*, constant AttnParams&, device const float*, uint2, uint, uint);
INST_AHYBC(4, 1) INST_AHYBC(4, 4) INST_AHYBC(8, 1) INST_AHYBC(8, 8) INST_AHYBC(16, 1) INST_AHYBC(16, 8)
INST_ACOMB(2) INST_ACOMB(3) INST_ACOMB(4) INST_ACOMB(8) INST_ACOMB(16)
#define INST_ATTNP_C(E, QB, CAP, SFX) \
  template [[host_name("attention_prefill_" #E SFX)]] kernel void attention_prefill<E, QB, CAP>(device const float*, device const half*, device const half*, device float*, constant AttnParams&, uint2, uint, uint, uint);
#define INST_ATTNP(E, QB) INST_ATTNP_C(E, QB, false, "")
INST_ATTNP(1, 8)
INST_ATTNP(2, 8)
INST_ATTNP(3, 8)
INST_ATTNP(4, 8)
INST_ATTNP(5, 4)
INST_ATTNP(6, 4)
INST_ATTNP(8, 4)
INST_ATTNP(16, 2)
INST_ATTNP_C(8, 4, true, "_cap")
#define INST_FLASH_C(DD, BK, CAP, SFX) \
  template [[host_name("flash_prefill_" #DD SFX)]] kernel void flash_prefill<DD, BK, CAP>(device const float*, device const half*, device const half*, device float*, constant AttnParams&, uint2, uint, uint, uint);
#define INST_FLASH(DD) INST_FLASH_C(DD, 16, false, "")
INST_FLASH(4)
INST_FLASH(8)
INST_FLASH(12)
INST_FLASH(16)
INST_FLASH_C(16, 16, true, "_cap")
// head_dim 256 (Gemma): 8-key blocks keep the K/V block within threadgroup memory.
INST_FLASH_C(32, 8, false, "")
INST_FLASH_C(32, 8, true, "_cap")
"""#
}
