#include "t16-matmul.cuh"

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <vector>
#include <mma.h>
#include "t16-gemv.cuh"
#include "quantize.cuh"

using namespace nvcuda;

// K2 (t16): exact EXL3 trellis decode.
//
//   window = 16 circular bits at stream position tpos (K bits per step)
//   x = window * 0x83DCD12D (u32); s = 0x6400 + byte_sum(x)
//   h = reinterpret_f16(low 16 bits of s); val = hfma(h, 0x1EEE, 0xC931)
//
// The trellis tile (i, j) is 16K little-endian uint16 words at
//   data + j*nb1 + i*nb2,
// and the decoded 16x16 tile is row-major (in, out): position 16*r + c holds the
// window inv_perm[16*r + c]. One block decodes one tile for up to K2_T16_TOK_BLK
// token columns; threads are (c = tid/16, r = tid%16) so the 16-lane reduction over
// r is a width-16 shuffle.

#define K2_T16_TOK_BLK 32

// inv_perm[q]: window stream position for the row-major tile position q = 16*r + c
// (inverse of exllamav3's tensor_core_perm, verified against k2_codec).
static __constant__ uint8_t c_k2_t16_inv_perm[256] = {
      0,  32,  64,  96, 128, 160, 192, 224,   4,  36,  68, 100, 132, 164, 196, 228,
      1,  33,  65,  97, 129, 161, 193, 225,   5,  37,  69, 101, 133, 165, 197, 229,
      8,  40,  72, 104, 136, 168, 200, 232,  12,  44,  76, 108, 140, 172, 204, 236,
      9,  41,  73, 105, 137, 169, 201, 233,  13,  45,  77, 109, 141, 173, 205, 237,
     16,  48,  80, 112, 144, 176, 208, 240,  20,  52,  84, 116, 148, 180, 212, 244,
     17,  49,  81, 113, 145, 177, 209, 241,  21,  53,  85, 117, 149, 181, 213, 245,
     24,  56,  88, 120, 152, 184, 216, 248,  28,  60,  92, 124, 156, 188, 220, 252,
     25,  57,  89, 121, 153, 185, 217, 249,  29,  61,  93, 125, 157, 189, 221, 253,
      2,  34,  66,  98, 130, 162, 194, 226,   6,  38,  70, 102, 134, 166, 198, 230,
      3,  35,  67,  99, 131, 163, 195, 227,   7,  39,  71, 103, 135, 167, 199, 231,
     10,  42,  74, 106, 138, 170, 202, 234,  14,  46,  78, 110, 142, 174, 206, 238,
     11,  43,  75, 107, 139, 171, 203, 235,  15,  47,  79, 111, 143, 175, 207, 239,
     18,  50,  82, 114, 146, 178, 210, 242,  22,  54,  86, 118, 150, 182, 214, 246,
     19,  51,  83, 115, 147, 179, 211, 243,  23,  55,  87, 119, 151, 183, 215, 247,
     26,  58,  90, 122, 154, 186, 218, 250,  30,  62,  94, 126, 158, 190, 222, 254,
     27,  59,  91, 123, 155, 187, 219, 251,  31,  63,  95, 127, 159, 191, 223, 255,
};



static __global__ void k2_t16_matmul_kernel(
        const uint16_t * __restrict__ trellis,
        const float    * __restrict__ x,
        float          * __restrict__ y,
        int K, int I, int J, int n,
        size_t nb1, size_t nb2) {
    const int j    = blockIdx.x;
    const int t0   = blockIdx.y * K2_T16_TOK_BLK;
    const int tid  = threadIdx.x;
    const int c    = tid >> 4;
    const int r    = tid & 15;
    const int q    = 16*r + c;
    const int tpos = c_k2_t16_inv_perm[q];
    const int b    = tpos*K + K - 16 + 256*K;
    const int ih   = b >> 5;
    const int il   = (b + 15) >> 5;
    const int sh   = (il + 1)*32 - (b + 16);
    const int nw   = 8*K;

    float acc[K2_T16_TOK_BLK];
#pragma unroll
    for (int t = 0; t < K2_T16_TOK_BLK; ++t) {
        acc[t] = 0.0f;
    }

    const int ntok = min(K2_T16_TOK_BLK, n - t0);
    const char * tile0 = (const char *) trellis + j*nb1;
    int buf = 0;
    for (int i = 0; i < I; ++i) {
        const uint32_t * p = (const uint32_t *)(tile0 + i*nb2);
        buf ^= 1;
        const uint32_t w1 = k2_t16_fshr(p[il % nw], p[ih % nw], (uint32_t) sh);
        const float v = k2_t16_mul1((uint16_t)(w1 & 0xFFFFu));
        const float * xr = x + (16*i + r);
        for (int t = 0; t < ntok; ++t) {
            acc[t] += v * xr[(t0 + t)*(size_t)(16*I)];
        }
    }

#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
        for (int t = 0; t < K2_T16_TOK_BLK; ++t) {
            acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], off, 16);
        }
    }

    if (r == 0) {
        float * yc = y + (16*j + c);
        for (int t = 0; t < ntok; ++t) {
            yc[(t0 + t)*(size_t)(16*J)] = acc[t];
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor-core prefill (n > 1): f16-MMA, v2.
//
// v1 (kept in git history) ran one MMA per warp per input tile with two block-wide
// __syncthreads() per tile and re-read the activation tile once per 16-output row: 1606 t/s
// pp512, 38% of this card's f16-with-f32-accumulate ceiling (~4267 t/s) and 5.3x behind an
// IQ4_KS.  v2 fixes the structure:
//   * block = 8 warps over a 64-output x 128-token tile: warp (m, nh) owns output tile
//     j0+m and 64 tokens, so each input tile costs 4 MMA per warp (32 per block) instead of 1;
//   * every warp decodes its OWN 16x16 weight tile into its own shared slot and stages its own
//     activations, so the loop needs only __syncwarp() -- no block-wide barrier at all
//     (the duplicate decode by the two warps sharing an output tile is ~200 ops per tile, far
//     cheaper than a barrier);
//   * activations are read as float4 (16 B per lane, 8 tokens per instruction) and written to
//     shared as two half2 stores -- coalesced and 8-byte aligned by construction.
//
// Precision: k2_t16_mul1 returns __half2float of an fp16 hfma result, so the decoded weight is
// already an fp16 value and __float2half round-trips exactly; only the activations round
// (f32 -> f16).  Accumulators are f32.
// ---------------------------------------------------------------------------

#define K2_T16_MMA_WARPS   8
#define K2_T16_MMA_M       4                      // output tiles per block (16 each)
#define K2_T16_MMA_NHALF   2                      // token halves per warp
#define K2_T16_MMA_TOKENS  (K2_T16_MMA_NHALF*64)  // 128 tokens per block
#define K2_T16_MMA_NFRAG   4                      // 16-token MMA fragments per warp

// Pipeline stage: decode the block's 4 weight tiles and convert the activation tile, into the
// given shared buffers.  Kept as a device function so the loop can stage tile i+1 *before* the
// mma of tile i -- the whole point of the software pipeline below.
static __device__ __forceinline__ void k2_t16_mma_stage(
        const uint16_t * __restrict__ trellis,
        const float    * __restrict__ x,
        half           * sA_buf,
        half           * sX_buf,
        int K, int I, int n, size_t nb1, size_t nb2,
        int i, int j0, int t0, int tid, int nw) {
    const int q    = tid;                       // 256 threads cover one 16x16 tile exactly
    const int cc   = q >> 4;
    const int rr   = q & 15;
    const int tpos = c_k2_t16_inv_perm[16*rr + cc];
    const int bpos = tpos*K + K - 16 + 256*K;
    const int ih   = bpos >> 5;
    const int il   = (bpos + 15) >> 5;
    const int sh   = (il + 1)*32 - (bpos + 16);
#pragma unroll
    for (int mt = 0; mt < K2_T16_MMA_M; ++mt) {
        const uint32_t * pp = (const uint32_t *)((const char *) trellis + (j0 + mt)*nb1 + i*nb2);
        const uint32_t w1 = k2_t16_fshr(pp[il % nw], pp[ih % nw], (uint32_t) sh);
        sA_buf[mt*(16*24) + 24*cc + rr] = __float2half(k2_t16_mul1((uint16_t)(w1 & 0xFFFFu)));
    }
    // activations: 16 in x 128 tokens, 8 values per thread
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int idx = tid + 256*e;            // float4 slot 0..511
        const int t   = idx >> 2;
        const int k4  = (idx & 3) * 4;
        const int gtok = t0 + t;
        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gtok < n) {
            xv = *(const float4 *)(x + (16*i + k4) + (size_t)gtok*(size_t)(16*I));
        }
        half * dst = &sX_buf[t*24 + k4];
        *reinterpret_cast<half2 *>(dst)     = __floats2half2_rn(xv.x, xv.y);
        *reinterpret_cast<half2 *>(dst + 2) = __floats2half2_rn(xv.z, xv.w);
    }
}

static __device__ __forceinline__ float k2_acc_f(float v) { return v; }
static __device__ __forceinline__ float k2_acc_f(half v)  { return __half2float(v); }

// FACCH: accumulate in f16 (HMMA.16816.F16, 2x the F32-accumulate rate on GeForce) and
// store the epilogue through a half shared tile.  Also drops the accumulator from 32 to 16
// registers per thread, which is what caps this kernel at 3 blocks/SM.
template <bool FACCH>
static __global__ void __launch_bounds__(32*K2_T16_MMA_WARPS)
k2_t16_mma_kernel(
        const uint16_t * __restrict__ trellis,
        const float    * __restrict__ x,
        float          * __restrict__ y,
        int K, int I, int J, int n,
        size_t nb1, size_t nb2) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j0   = blockIdx.x * K2_T16_MMA_M;
    const int t0   = blockIdx.y * K2_T16_MMA_TOKENS;

    const int m  = warp >> 1;
    const int nh = warp & 1;
    const int j  = j0 + m;
    if (j >= J) {
        return;
    }

    // Double buffered: the loop stages tile i+1 into one buffer while the mma reads the other,
    // so ALU (decode + f32->f16 conversion) and tensor-core work overlap instead of alternating
    // behind a barrier -- that alternation was what capped the first versions near 40-50% of the
    // f16-with-f32-accumulate ceiling.
    __shared__ __align__(16) half sA[2][K2_T16_MMA_M][16*24];
    __shared__ __align__(16) half sX[2][K2_T16_MMA_TOKENS][24];
    using acc_t = typename std::conditional<FACCH, half, float>::type;
    __shared__ __align__(16) acc_t sY[K2_T16_MMA_WARPS][256];   // per-warp epilogue tile

    const int nw = 8*K;
    const int tok_base = t0 + nh*64;
    const int ntok     = min(64, n - tok_base);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[K2_T16_MMA_NFRAG];
    wmma::fragment<wmma::accumulator, 16, 16, 16, acc_t>              fc[K2_T16_MMA_NFRAG];
#pragma unroll
    for (int f = 0; f < K2_T16_MMA_NFRAG; ++f) {
        wmma::fill_fragment(fc[f], acc_t(0));
    }

    k2_t16_mma_stage(trellis, x, &sA[0][0][0], &sX[0][0][0], K, I, n, nb1, nb2, 0, j0, t0, tid, nw);
    __syncthreads();

    for (int i = 0; i < I; ++i) {
        const int cur = i & 1;
        const int nxt = cur ^ 1;
        if (i + 1 < I) {
            k2_t16_mma_stage(trellis, x, &sA[nxt][0][0], &sX[nxt][0][0], K, I, n, nb1, nb2,
                             i + 1, j0, t0, tid, nw);
        }
        if (ntok > 0) {
            wmma::load_matrix_sync(fa, &sA[cur][m][0], 24);
#pragma unroll
            for (int f = 0; f < K2_T16_MMA_NFRAG; ++f) {
                if (f*16 < ntok) {
                    wmma::load_matrix_sync(fb[f], &sX[cur][nh*64 + f*16][0], 24);
                    wmma::mma_sync(fc[f], fa, fb[f], fc[f]);
                }
            }
        }
        __syncthreads();
    }

    if (ntok > 0) {
        acc_t * sYw = sY[warp];
#pragma unroll
        for (int f = 0; f < K2_T16_MMA_NFRAG; ++f) {
            if (f*16 >= ntok) {
                continue;
            }
            wmma::store_matrix_sync(sYw, fc[f], 16, wmma::mem_row_major);
            __syncwarp();
            const int ftok = min(16, ntok - f*16);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int idx = lane + 32*e;
                const int mm  = idx >> 4;
                const int t   = idx & 15;
                if (t < ftok) {
                    y[(16*j + mm) + (size_t)(tok_base + f*16 + t)*(size_t)(16*J)] = k2_acc_f(sYw[idx]);
                }
            }
            __syncwarp();
        }
    }
}

// ---------------------------------------------------------------------------
// int8 tensor-core prefill, MMQ-shaped (K2_T16_INT8=1; the f16-MMA path stays the default).
//
// Follows mmq.cuh's structure rather than my first attempt: a large K iteration (BK = 128 = 8
// input tiles) and activation scales fixed PER ITERATION, so
//   * there is no full-row pre-pass over x (that pass dominated the first attempt: 786 KB per
//     block, and the int8 kernel ran at 736 t/s, slower than f16),
//   * the int32 accumulator is folded into f32 once per 128 k (12 folds over K = 1536) instead of
//     once per 32 (48 folds), which was the overhead that made f16-accumulate worthless.
//
// Block: 64 output x 64 tokens.  Warp (m, nh) owns output tile j0+m and 32 tokens -> 4 fragments
// of 8 tokens, 4 MMA steps of k=32 per iteration = 16 mma per warp per BK.
// Shared: sW[2][4][16*128] + sX[2][64*128] int8 = 32 KB, plus scales/sums and the epilogue.
//
// Numerics (validated on CPU before this was written): requantising the tile to int8 costs 0.68%
// of the tile's standard deviation; the per-iteration activation scale adds ~0.8%.  End to end
// 0.83% of the output magnitude against the trellis's own ~13% weight error.  The alphabet is
// all-positive, so the signed int8 product needs the rank-1 correction c*sum_k q8[k,t], folded in
// with the same per-iteration scale.
// ---------------------------------------------------------------------------

#define K2_I8_SCALE   0.0271743f   // d_w = s_h*A = (510/127)*0x1EEE; v = d_w*q_w
#define K2_I8_OFFSET  0.0f         // codebook is affine in an integer: no rank-1 term
#define K2_I8_SLOPE   0.249030f
#define K2_I8_HMID    1534.0f      // exact zero crossing h0 = 1534 (was 1533.90 -> -7e-4 DC)
#define K2_I8_BK      128          // 8 input tiles per iteration
#define K2_I8_TOK     64           // tokens per block
#define K2_I8_OUT     4            // output tiles per block
#define K2_I8_NFRAG   4            // 4 fragments x 8 tokens = 32 tokens per warp
#define K2_I8_STRIDE  144          // 36 ints: bank = (4*grp + tig) % 32 -> 32 distinct

static __device__ __forceinline__ int k2_i8_w(uint32_t window) {
    // the funnel returns the 16 valid bits in the LOW half; multiplying the full 32-bit
    // value puts the next trellis step's bits into bytes 2-3 of xx, i.e. straight into the
    // byte sum -> plausible magnitude, uncorrelated weights.
    const uint32_t xx = (window & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t ss = 0x6400u + ((xx & 0xFFu) + ((xx >> 8) & 0xFFu) + ((xx >> 16) & 0xFFu) + (xx >> 24));
    const float hf = __half2float(__ushort_as_half((unsigned short)(ss & 0xFFFFu)));
    return __float2int_rn(K2_I8_SLOPE*(hf - K2_I8_HMID));
}

static __device__ __forceinline__ void k2_i8_mma(int32_t & d0, int32_t & d1, int32_t & d2, int32_t & d3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void k2_i8_stage(
        const uint16_t * __restrict__ trellis, const float * __restrict__ x,
        int8_t * sW, int8_t * sX, float * sD, int32_t * sQ, uint32_t * sT, const uint32_t * sPerm,
        int K, int nw, int KIN, int n, size_t nb1, size_t nb2, int it, int j0, int t0) {
    const int tid  = threadIdx.x;
    // ---- trellis words for this k-block, staged into smem FIRST.
    // Was: 2 GLOBAL loads per weight from a scattered address (p[ilw], p[ihw] straight into
    // `trellis`). Each tile's 8K words are reused by all 16 rows x 4 output tiles, so the
    // staging turns 2*8192 global loads per block-iteration into 4*8*nw coalesced loads.
    // This is the whole reason the fused path measured 5.5 G weights/s against the standalone
    // decode kernel's 33 G/s.
    {
        const int ntw = 4*8*nw;                    // 4 output tiles x 8 input tiles x nw words
        for (int idx = tid; idx < ntw; idx += 256) {
            const int mt_ = idx / (8*nw);
            const int r_  = idx - mt_*(8*nw);
            const int t_  = r_ / nw, w_ = r_ - t_*nw;
            sT[idx] = *((const uint32_t *)((const char *) trellis
                        + (size_t)(j0 + mt_)*nb1 + (size_t)(it*8 + t_)*nb2) + w_);
        }
    }
    __syncthreads();
    // ---- weights: 4 tiles x 16 out x 128 in = 8192 values.
    // One thread owns a QUAD of 4 consecutive k for one out: the 4 codebook lookups share
    // the pointer and the tile index, and the 4 int8 values go out as ONE 32-bit store.
    // A warp then writes 128 consecutive bytes (conflict-free); the previous form did 32
    // byte-stores strided by K2_I8_STRIDE, i.e. 8-way bank conflicts on every write.
    for (int e = 0; e < 8; ++e) {
        const int v    = tid + 256*e;                 // 0..2047
        const int mt   = v >> 9;                      // /512 -> output tile
        const int rem  = v & 511;                     // out*32 + quad
        const int out  = rem >> 5;
        const int qd   = rem & 31;                    // k quad 0..31
        const int k    = qd*4;
        const int ti   = it*8 + (qd >> 2);            // input tile (4 quads per 16-k tile)
        const int ko   = (qd & 3)*4;                  // k within that tile
        const uint32_t * p = &sT[mt*(8*nw) + (qd >> 2)*nw];   // staged above (ti - it*8 == qd>>2)
        const int bbase = 256*K - 16 + K;
        uint32_t packed = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tpos = (int)sPerm[16*(ko + j) + out];
            const int bpos = tpos*K + bbase;
            const int ih   = bpos >> 5;
            const int il   = (bpos + 15) >> 5;
            const int sh   = (il + 1)*32 - (bpos + 16);
            int ilw = il; if (ilw >= nw) ilw -= nw; if (ilw >= nw) ilw -= nw;
            int ihw = ih; if (ihw >= nw) ihw -= nw; if (ihw >= nw) ihw -= nw;
            const uint32_t w1 = k2_t16_fshr(p[ilw], p[ihw], (uint32_t) sh);
            packed |= (uint32_t)(uint8_t)(int8_t)k2_i8_w(w1) << (8*j);
        }
        *(uint32_t *)(&sW[mt*(16*K2_I8_STRIDE) + out*K2_I8_STRIDE + k]) = packed;
    }
    // ---- activations: ONE WARP PER TOKEN, 4 values per lane (coalesced float4).
    // The previous form had 4 threads on the same token 128 B apart, so a warp-load
    // touched 32 separate sectors instead of 4 -- 8x the traffic, and it dominated.
    {
        const int w  = tid >> 5;                      // warp 0..7
        const int ln = tid & 31;
        const int kbase = it*K2_I8_BK + ln*4;
        #pragma unroll
        for (int tt = 0; tt < K2_I8_TOK/8; ++tt) {    // 8 tokens per warp
            const int tok  = tt*8 + w;
            const int gtok = t0 + tok;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gtok < n) v = *(const float4 *)(x + kbase + (size_t)gtok*(size_t)KIN);
            float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            const float d   = mx / 127.0f;
            const float inv = d > 0.0f ? 1.0f/d : 0.0f;
            int32_t q4 = 0, qs = 0;
            if (gtok < n && d > 0.0f) {
                const int a = __float2int_rn(v.x*inv), b = __float2int_rn(v.y*inv),
                          c = __float2int_rn(v.z*inv), e = __float2int_rn(v.w*inv);
                q4 = (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((e & 0xFF) << 24);
                qs = a + b + c + e;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xFFFFFFFFu, qs, o);
            *(int32_t *)(&sX[tok*K2_I8_STRIDE + ln*4]) = q4;
            if (ln == 0) { sD[tok] = d; sQ[tok] = qs; }
        }
    }
}

static __global__ void __launch_bounds__(256) k2_t16_mmq_kernel(
        const uint16_t * __restrict__ trellis,
        const float    * __restrict__ x,
        float          * __restrict__ y,
        int K, int I, int J, int n,
        size_t nb1, size_t nb2) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tig  = lane & 3;
    const int j0   = blockIdx.x * K2_I8_OUT;
    const int t0   = blockIdx.y * K2_I8_TOK;
    const int m    = warp >> 1;
    const int nh   = warp & 1;
    const int j    = j0 + m;
    if (j >= J) {
        return;
    }

    __shared__ __align__(16) int8_t sW[2][K2_I8_OUT*16*K2_I8_STRIDE];
    __shared__ __align__(16) int8_t sX[2][K2_I8_TOK*K2_I8_STRIDE];
    __shared__ __align__(16) float  sD[2][K2_I8_TOK];
    __shared__ __align__(16) int32_t sQ[2][K2_I8_TOK];
    __shared__ __align__(16) uint32_t sT[4*8*48];          // 4 out tiles x 8 in tiles x 8K words (K<=6)
    __shared__ __align__(16) uint32_t sPerm[256];          // c_k2_t16_inv_perm in smem: a thread-dependent
                                                           // index into __constant__ serialises up to 32-way

    const int nw  = 8*K;
    const int KIN = 16*I;

    int32_t acc[K2_I8_NFRAG][4];
    float   sum[K2_I8_NFRAG][4];
#pragma unroll
    for (int f = 0; f < K2_I8_NFRAG; ++f) {
#pragma unroll
        for (int r = 0; r < 4; ++r) { acc[f][r] = 0; sum[f][r] = 0.0f; }
    }

    for (int q = tid; q < 256; q += 256) sPerm[q] = (uint32_t)c_k2_t16_inv_perm[q];
    __syncthreads();

    const int nstep = KIN / K2_I8_BK;
    k2_i8_stage(trellis, x, sW[0], sX[0], sD[0], sQ[0], sT, sPerm, K, nw, KIN, n, nb1, nb2, 0, j0, t0);
    __syncthreads();

    for (int it = 0; it < nstep; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        if (it + 1 < nstep) {
            k2_i8_stage(trellis, x, sW[nxt], sX[nxt], sD[nxt], sQ[nxt], sT, sPerm, K, nw, KIN, n, nb1, nb2,
                        it + 1, j0, t0);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {                    // 4 MMA steps of k = 32
            const int8_t * A = &sW[cur][m*16*K2_I8_STRIDE + ks*32];
            const uint32_t a0 = *(const uint32_t *)(A + grp*K2_I8_STRIDE       + tig*4);
            const uint32_t a1 = *(const uint32_t *)(A + (grp + 8)*K2_I8_STRIDE + tig*4);
            const uint32_t a2 = *(const uint32_t *)(A + grp*K2_I8_STRIDE       + tig*4 + 16);
            const uint32_t a3 = *(const uint32_t *)(A + (grp + 8)*K2_I8_STRIDE + tig*4 + 16);
#pragma unroll
            for (int f = 0; f < K2_I8_NFRAG; ++f) {
                const int8_t * B = &sX[cur][(nh*32 + f*8 + grp)*K2_I8_STRIDE + ks*32];
                const uint32_t b0 = *(const uint32_t *)(B + tig*4);
                const uint32_t b1 = *(const uint32_t *)(B + tig*4 + 16);
                k2_i8_mma(acc[f][0], acc[f][1], acc[f][2], acc[f][3], a0, a1, a2, a3, b0, b1);
            }
        }
        // fold this iteration's int32 partials into f32 with the per-iteration scales
#pragma unroll
        for (int f = 0; f < K2_I8_NFRAG; ++f) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int col = tig*2 + (r & 1);
                const int tok = nh*32 + f*8 + col;
                const float d = sD[cur][tok];
                const float sq = (float)sQ[cur][tok];
                sum[f][r] += d*(K2_I8_SCALE*(float)acc[f][r] + K2_I8_OFFSET*sq);
                acc[f][r] = 0;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int f = 0; f < K2_I8_NFRAG; ++f) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = grp + 8*(r >> 1);
            const int col = tig*2 + (r & 1);
            const int gtok = t0 + nh*32 + f*8 + col;
            if (gtok < n) {
                y[(16*j + row) + (size_t)gtok*(size_t)(16*J)] = sum[f][r];
            }
        }
    }
}


// ---------------------------------------------------------------------------
// Decode a trellis payload into a dense F16 matrix [in, out].
//
// This is the amortisation lever: the trellis decode is per weight, but it only has to
// happen ONCE per matmul call, not once per 128-token tile.  Materialising f16 (the
// decode's native output, so this is exact) lets an ordinary f16 matmul run on it.
// Memory is per tensor, not per model: the graph allocator reuses the buffer as soon as
// the following matmul has consumed it.
// ---------------------------------------------------------------------------
static __global__ void k2_decode_kernel(
        const uint16_t * __restrict__ trellis, char * __restrict__ dst,
        int K, int I, int J, size_t nb1, size_t nb2, size_t dnb1) {
    const int ti = blockIdx.x;                  // input tile
    const int j0 = blockIdx.y * 4;              // 4 output tiles per block-row (ILP)
    const int t  = threadIdx.x;                 // 16 k x 16 rows
    const int k  = t & 15;
    const int ir = t >> 4;

    // The index triple depends only on (k, ir), so it is computed ONCE for all four tiles
    // instead of once per weight -- this was the dominant per-weight cost.
    const int nw   = 8*K;
    const int tpos = c_k2_t16_inv_perm[16*k + ir];
    const int bpos = tpos*K + (K - 16) + 256*K;
    const int ih   = bpos >> 5;
    const int il   = (bpos + 15) >> 5;
    const int sh   = (il + 1)*32 - (bpos + 16);
    int ilw = il; if (ilw >= nw) ilw -= nw; if (ilw >= nw) ilw -= nw;
    int ihw = ih; if (ihw >= nw) ihw -= nw; if (ihw >= nw) ihw -= nw;

    const int in    = 16*ti + k;
    const int nblk  = 16*I/32;                  // Q8_0 blocks per row
    const int kk    = in & 31;

    // Stage the four tiles' raw words in smem: they are 4x8K words total (<= 768 B) and
    // every thread reads from them, so the global gathers leave the hot loop entirely.
    __shared__ uint32_t sW[4*48];
    {
        const int nt = 4*nw;
        for (int idx = threadIdx.x; idx < nt; idx += blockDim.x) {
            const int jj = idx / nw, w = idx - jj*nw;
            const int j  = j0 + jj;
            if (j < J) sW[idx] = *((const uint32_t *)((const char *) trellis + (size_t) j*nb1 + (size_t) ti*nb2) + w);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
        const int j = j0 + jj;
        if (j >= J) break;
        const uint32_t * p = &sW[jj*nw];
        const uint32_t w1 = k2_t16_fshr(p[ilw], p[ihw], (uint32_t) sh);
        // the trellis alphabet is affine in an integer: int8 = (bs - 510)/s_h
        const uint32_t xx = (w1 & 0xFFFFu) * 0x83DCD12Du;
        // byte sum in one dp4a (was 3 shifts + 3 ands + 3 adds): +2.0% pp512, 4/4 interleaved
        const int bs = __dp4a(xx, 0x01010101u, 0u);
        // bs is a sum of four bytes (0..1020), so 0.2490196*bs - 127 lands exactly in
        // [-127, 127]: the clamp below was dead code (removing it is bit-exact, worth ~2.4%)
        int qw = __float2int_rn(0.2490196f*bs - 127.0f);

        const int out = 16*j + ir;
        // v1 must agree with v2's destination layout: the decoded tensor is Q8_0_K2 (32 B, no d).
        block_q8_0_k2 * blk = (block_q8_0_k2 *)((char *) dst + (size_t) out*dnb1) + (size_t)(in >> 5);
        blk->qs[kk] = (int8_t) qw;
    }
}

// v2: ONE WARP PER BLOCK OF 32 CONTIGUOUS INPUTS. The v1 kernel put k=0..15 and
// ir=0,1 in the same warp, so each warp wrote two 16-byte half-sectors of two different
// rows; measured 84 GB/s effective (~23% of peak) and 35% of prefill time. A block is
// exactly 32 inputs, so mapping kb = threadIdx.x & 31 makes a warp write one full
// 32-byte sector.
//
// THE DESTINATION IS block_q8_0_k2 (32 B, qs[32] only), NOT block_q8_0. K2's trellis
// alphabet has ONE global scale (d_w = 0.0271743f), so Q8_0's per-block d was always the
// same redundant 2-byte half: it bought nothing and cost a sector split. Its qs starts at
// +2, so the block store landed at 34*ib + 2 == (2*ib + 2) mod 32 - 15 of every 16 warp
// stores straddled TWO 32-B sectors, doubling the write traffic of the pass. A 32-byte
// block puts the store at 32*ib, i.e. every warp store is exactly one aligned sector, and
// the scale becomes a constant supplied by the MMQ loader (t16-mmq-k2.cuh) instead of a
// value this kernel had to write once per block. Same volume, coalesced-store test:
// 1,697 -> 1,886 t/s (the store pattern alone was ~30 ms of a ~297 ms decode pass;
// staging through shared memory to fix it lost more than it gained - v3/v5).
// The qs bytes are the same qw as before, so what the loader reads is bit-identical.
#ifndef K2_DEC_J
#define K2_DEC_J 16                              // output tiles per decode block (was 4)
#endif
static __global__ __launch_bounds__(256) void k2_decode_kernel_v2(
        const uint16_t * __restrict__ trellis, char * __restrict__ dst,
        int K, int I, int J, size_t nb1, size_t nb2, size_t dnb1) {
    const int ib = blockIdx.x;                  // Q8_0 block over the input dim
    const int j0 = blockIdx.y * K2_DEC_J;       // K2_DEC_J output tiles per block-row
    const int t  = threadIdx.x;
    const int kb = t & 31;                      // position inside the Q8_0 block
    const int ir0 = t >> 5;                     // 8 of 16 rows per pass

    const int ti = 2*ib + (kb >> 4);            // the tile this input belongs to
    const int k  = kb & 15;

    const int nw = 8*K;
    __shared__ uint32_t sW[2 * K2_DEC_J * 48];
    {
        const int nt = 2*K2_DEC_J*nw;
        for (int idx = t; idx < nt; idx += blockDim.x) {
            const int tt = idx / (K2_DEC_J*nw);
            const int r  = idx - tt*(K2_DEC_J*nw);
            const int jj = r / nw, w = r - jj*nw;
            const int j  = j0 + jj;
            if (j < J) {
                sW[idx] = *((const uint32_t *)((const char *) trellis
                             + (size_t) j*nb1 + (size_t)(2*ib + tt)*nb2) + w);
            }
        }
    }
    __syncthreads();

    const int nblk = 16*I/32;
    const uint32_t * base = &sW[(kb >> 4) * (K2_DEC_J*nw)];
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int ir   = ir0 + 8*pass;
        const int tpos = c_k2_t16_inv_perm[16*k + ir];
        const int bpos = tpos*K + (K - 16) + 256*K;
        const int ih   = bpos >> 5;
        const int il   = (bpos + 15) >> 5;
        const int sh   = (il + 1)*32 - (bpos + 16);
        int ilw = il; if (ilw >= nw) ilw -= nw; if (ilw >= nw) ilw -= nw;
        int ihw = ih; if (ihw >= nw) ihw -= nw; if (ihw >= nw) ihw -= nw;
        // FULLY UNROLLABLE: no early break in the loop body. The staging already zero-fills
        // out-of-range tiles, so the arithmetic for j >= J is harmless and only the STORE is
        // predicated. A `break` here stopped the compiler from pipelining the two smem loads
        // per weight, which is the kernel's stall (measured 36-65 G weights/s vs a ~320 G
        // ALU bound).
        #pragma unroll
        for (int jj = 0; jj < K2_DEC_J; ++jj) {
            const uint32_t w1 = k2_t16_fshr(base[jj*nw + ilw], base[jj*nw + ihw], (uint32_t) sh);
            const uint32_t xx = (w1 & 0xFFFFu) * 0x83DCD12Du;
            const int bs = __dp4a(xx, 0x01010101u, 0u);
            const int qw = __float2int_rn(0.2490196f*bs - 127.0f);
            const int j = j0 + jj;
            if (j < J) {
                const int out = 16*j + ir;
                block_q8_0_k2 * blk = (block_q8_0_k2 *)((char *) dst + (size_t) out*dnb1) + (size_t) ib;
                blk->qs[kb] = (int8_t) qw;
            }
        }
    }
}

// v3 (default for a 7B-class tensor): FULL 128-B LINES.
//
// v2's store was one 32-B sector per warp, but a CTA writes 256 rows that are `dst->nb[1]`
// apart: 8 KB of data spread over ~900 KB, i.e. 0.9 % density at 32 B per row. Every one of
// those 32-B stores is then its own DRAM transaction (a co-scheduled 128-B store variant of
// the same volume measured 1,886 vs 1,697 t/s = ~13 ms of a pass).
//
// The line a row needs is 4 consecutive Q8_0 blocks = 128 B, so v3 rotates the CTA's region:
// 4 consecutive blocks x 4 output tiles instead of 1 block x 16 tiles. Output volume (8 KB),
// weight volume (32 tile-rows = 6 KB) and CTA count are all identical to v2; only the store
// shape changes. The values are the same expression, evaluated on the same (kb, ir, j) triple,
// so the decoded bytes are bit-identical.
//
//   ... per pass (8 of the 16 rows): every thread decodes its 4 blocks x 4 tiles into a
//   staging buffer laid out [row][tile][block][kb], then each warp reads one 16-B chunk per
//   lane (8 lanes = one full 128-B line) and writes it as one int4 store.
//
// Buffers: 2 x 4 KB staging (one per pass) + 6.3 KB of weight tiles = 14.1 KB per CTA, which
// still fits 6 CTAs/SM. Do NOT grow the staging buffer: v3a/v5 lost 12-45 % to occupancy by
// staging the whole 17-23 KB CTA output in one buffer.
#ifndef K2_DEC_J3
#define K2_DEC_J3 4                              // output tiles per CTA (4 = one 128-B line/row)
#endif
static __global__ __launch_bounds__(256) void k2_decode_kernel_v3(
        const uint16_t * __restrict__ trellis, char * __restrict__ dst,
        int K, int I, int J, size_t nb1, size_t nb2, size_t dnb1) {
    const int ib0 = 4*blockIdx.x;               // 4 consecutive Q8_0 blocks (128 inputs)
    const int j0  = blockIdx.y * K2_DEC_J3;     // K2_DEC_J3 output tiles per CTA
    const int t   = threadIdx.x;
    const int kb  = t & 31;                     // position inside the Q8_0 block
    const int ir0 = t >> 5;                     // 8 of 16 rows per pass
    const int wr  = t >> 5;                     // one warp = one row of the staging buffer
    const int lane = t & 31;

    const int tt = kb >> 4;                     // the tile this input belongs to
    const int k  = kb & 15;

    const int nw = 8*K;
    const int sj = nw + 1;                      // +1 word: lanes 0-15 and 16-31 read the two
    const int st = K2_DEC_J3*sj;                //   half-tiles at the same (tile, word) offset;
    const int sb = 2*st;                        //   the padding makes those different banks

    __shared__ uint32_t sW[4*2*K2_DEC_J3*49];   // [blk][tt][jj][w], nw <= 48 words
    __shared__ __align__(16) int8_t sS[2][8*K2_DEC_J3*128];   // [pass][row][tile][blk][kb]

    // Stage the 32 tile-rows this CTA needs (8 tiles x 4 output tiles): warp w takes 4 of
    // them, lanes cover the nw words of a row. Nested loops, no runtime-divisor division.
    {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = 4*wr + q;           // 0..31
            const int bt  = row >> 2;           // blk*2 + tt
            const int jj  = row & 3;
            const int j   = j0 + jj;
            if (j < J) {
                const uint32_t * src = (const uint32_t *)((const char *) trellis
                        + (size_t) j*nb1 + (size_t) (2*ib0 + 2*(bt >> 1) + (bt & 1))*nb2);
                uint32_t * sdst = &sW[bt*st + jj*sj];
                for (int w = lane; w < nw; w += 32) {
                    sdst[w] = src[w];
                }
            }
        }
    }
    __syncthreads();

    const uint32_t * b0 = &sW[tt*st];
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int ir   = ir0 + 8*pass;
        const int tpos = c_k2_t16_inv_perm[16*k + ir];
        const int bpos = tpos*K + (K - 16) + 256*K;
        const int ih   = bpos >> 5;
        const int il   = (bpos + 15) >> 5;
        const int sh   = (il + 1)*32 - (bpos + 16);
        int ilw = il; if (ilw >= nw) ilw -= nw; if (ilw >= nw) ilw -= nw;
        int ihw = ih; if (ihw >= nw) ihw -= nw; if (ihw >= nw) ihw -= nw;
        // same expression as v1/v2, same (kb, ir, j) triple -> same byte, now staged
        int8_t * sp = &sS[pass][ir0*(K2_DEC_J3*128)];
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const uint32_t * base = b0 + blk*sb;
            #pragma unroll
            for (int jj = 0; jj < K2_DEC_J3; ++jj) {
                const uint32_t w1 = k2_t16_fshr(base[jj*sj + ilw], base[jj*sj + ihw], (uint32_t) sh);
                const uint32_t xx = (w1 & 0xFFFFu) * 0x83DCD12Du;
                const int bs = __dp4a(xx, 0x01010101u, 0u);
                const int qw = __float2int_rn(0.2490196f*bs - 127.0f);
                sp[jj*128 + blk*32 + kb] = (int8_t) qw;
            }
        }
        __syncthreads();                        // staging buffer `pass` is complete
        // 32 lines of 128 B (8 rows x 4 tiles); warp w owns row w, 8 lanes per line.
        const int line = 4*wr + (lane >> 3);
        const int r8   = line >> 2;
        const int jj   = line & 3;
        const int j    = j0 + jj;
        const int4 v = *(const int4 *) (&sS[pass][line*128 + (lane & 7)*16]);
        if (j < J) {
            const int out = 16*j + 8*pass + r8;
            *(int4 *) ((char *) dst + (size_t) out*dnb1 + (size_t) 32*ib0 + (size_t) ((lane & 7)*16)) = v;
        }
        // The two passes use different buffers, so the next pass's decode needs no barrier
        // here: the store above is issued and the decode continues behind it.
    }
}

static __device__ __forceinline__ void k2_fwht128(float v[4], int lane);   // defined below

// K2 SwiGLU with both operands still in the Hadamard basis: rotate+scale each side, then
// silu(gate)*up - one pass, 12 B/element instead of the three passes (8+8+12) it replaces.
// One warp per 128-value block; the block layout matches the graph's rotations exactly.
static __global__ __launch_bounds__(32) void k2_swiglu_kernel(
        const float * __restrict__ g,  const float * __restrict__ u,
        const float * __restrict__ sg, const float * __restrict__ su,
        float * __restrict__ out, int64_t ne0, int64_t nb1, int dst_plain) {
    const int64_t col = (int64_t) blockIdx.x * 128 + 4*(threadIdx.x & 31);
    const int64_t row = blockIdx.y;
    const int lane = threadIdx.x & 31;

    const float4 gv = *(const float4 *)((const char *) g + row*nb1 + col*sizeof(float));
    const float4 uv = *(const float4 *)((const char *) u + row*nb1 + col*sizeof(float));
    float g4[4] = { gv.x, gv.y, gv.z, gv.w };
    float u4[4] = { uv.x, uv.y, uv.z, uv.w };
    if (!(dst_plain)) {                       // diagnostic: inputs already rotated
        // ORDER MATTERS: the graph applies sv as the Hadamard's s_OUT
        // (ggml_hadamard_scaled_inplace(x, block, nullptr, sv) -> hadamard_f32*::s_out), i.e.
        // sv * H(z) - never H(sv * z). sv is a per-column scale, so the two differ completely.
        k2_fwht128(g4, lane);
        k2_fwht128(u4, lane);
        if (sg != nullptr) { for (int i = 0; i < 4; ++i) g4[i] *= sg[col+i]; }
        if (su != nullptr) { for (int i = 0; i < 4; ++i) u4[i] *= su[col+i]; }
    }
    // EXACT reference expression (unary.cu fused_mul_silu_f32, no limit):
    //     dst = g * u / (1 + expf(-g))
    // Same operand order and the precise expf, so with the same H/sv the fusion is
    // bit-identical to the three passes it replaces (__expf would shift PPL in the 4th digit).
    float4 o;
    o.x = g4[0]*u4[0]/(1.0f + expf(-g4[0]));
    o.y = g4[1]*u4[1]/(1.0f + expf(-g4[1]));
    o.z = g4[2]*u4[2]/(1.0f + expf(-g4[2]));
    o.w = g4[3]*u4[3]/(1.0f + expf(-g4[3]));
    *(float4 *)((char *) out + row*(int64_t) ne0*sizeof(float) + col*sizeof(float)) = o;
}

void ggml_cuda_op_k2_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * g = dst->src[0];
    const ggml_tensor * u = dst->src[2];
    const float * sg = dst->src[1] ? (const float *) dst->src[1]->data : nullptr;
    const float * su = dst->src[3] ? (const float *) dst->src[3]->data : nullptr;
    GGML_ASSERT(g->type == GGML_TYPE_F32 && u->type == GGML_TYPE_F32);
    GGML_ASSERT(g->ne[0] % 128 == 0);
    dim3 grid((unsigned) (g->ne[0]/128), (unsigned) g->ne[1]);
    k2_swiglu_kernel<<<grid, 32, 0, ctx.stream()>>>(
            (const float *) g->data, (const float *) u->data, sg, su, (float *) dst->data,
            g->ne[0], g->nb[1], (int) dst->op_params[0]);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_k2_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // TIMING DIAGNOSTIC ONLY: K2_SKIP_DEC=1 makes the decode a no-op so the cost of the
    // weight materialisation can be isolated from the matmul in a bench. Weights are
    // garbage (uninitialised buffer) - never use the output of such a run.
    static const bool skip = [](){ const char * e = getenv("K2_SKIP_DEC"); return e != nullptr && e[0] != '0'; }();
    if (skip) { return; }
    const ggml_tensor * w = dst->src[0];
    const int K = (int) w->ne[0] / 16;
    const int I = (int) w->ne[2];
    const int J = (int) w->ne[1];
    cudaStream_t stream = ctx.stream();

    static const bool v2 = [](){ const char * e = getenv("K2_DECODE_V2"); return !(e && e[0]=='0'); }();
    // A/B switch for the store shape: K2_DECODE_V3=0 keeps the 1-block x 16-tile (32-B sector)
    // kernel, so both can be measured in one binary.
    static const bool v3 = [](){ const char * e = getenv("K2_DECODE_V3"); return !(e && e[0]=='0'); }();
    if (v2 && v3 && (I % 8) == 0) {
        // 128-B-line stores: see the v3 design note above.
        dim3 grid(I/8, (J + K2_DEC_J3 - 1) / K2_DEC_J3);
        k2_decode_kernel_v3<<<grid, 256, 0, stream>>>(
                (const uint16_t *) w->data, (char *) dst->data, K, I, J, w->nb[1], w->nb[2], dst->nb[1]);
    } else if (v2 && (I % 2) == 0) {
        dim3 grid(I/2, (J + K2_DEC_J - 1) / K2_DEC_J);
        k2_decode_kernel_v2<<<grid, 256, 0, stream>>>(
                (const uint16_t *) w->data, (char *) dst->data, K, I, J, w->nb[1], w->nb[2], dst->nb[1]);
    } else {
        dim3 grid(I, (J + 3) / 4);
        k2_decode_kernel<<<grid, 256, 0, stream>>>(
                (const uint16_t *) w->data, (char *) dst->data, K, I, J, w->nb[1], w->nb[2], dst->nb[1]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool k2_t16_int8_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char * e = getenv("K2_T16_INT8");
        cached = (e != nullptr && e[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

// implemented in template-instances/mmq-instance-k2.cu (keeps mmq.cuh's templates out of this TU)
void   k2_mmq_launch(ggml_backend_cuda_context & ctx, const char * wdata, const char * q8, float * dstf,
                     int64_t k, int64_t rows, int64_t stride01, int64_t pad_cols, int64_t ncols, int64_t ne0,
                     long long nb2);

static bool k2_t16_mmq_enabled() {
    static int cached = -1;
    if (cached < 0) { const char * e = getenv("K2_T16_MMQ"); cached = (e != nullptr && e[0] == '1') ? 1 : 0; }
    return cached != 0;
}

static bool k2_t16_f16acc_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char * e = getenv("K2_T16_F16ACC");
        cached = (e != nullptr && e[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

static bool k2_t16_mma_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char * e = getenv("K2_T16_NOMMA");
        cached = (e != nullptr && e[0] == '1') ? 0 : 1;
    }
    return cached != 0;
}

// ---------------------------------------------------------------------------
// Fast decode GEMV (design §1/§2): one warp per k-split, 2 out-tiles per block,
// quad window extraction + half2 decode + HFMA2 dot, fp32 fold every 4 k-steps.
// Correctness oracle = the simple kernel above; enable with K2_T16_FAST=1.
// K <= 5 only (the single-funnel quad form is exact there; K=6 uses the simple path).
// ---------------------------------------------------------------------------

// Per-K instances (template-instances/mmvq-instance-t16-k*.cu). The dispatch stays here; the
// instantiation of each rate lives in its own TU, which is the upstream convention.
void k2_t16_gemv_k2(int nw, int pf, dim3 grid, dim3 block, cudaStream_t stream,
                    const uint16_t * tw, const float * xf, float * yf, int I, int J, size_t nb1, size_t nb2);
void k2_t16_gemv_k3(int nw, int pf, dim3 grid, dim3 block, cudaStream_t stream,
                    const uint16_t * tw, const float * xf, float * yf, int I, int J, size_t nb1, size_t nb2);
void k2_t16_gemv_k4(int nw, int pf, dim3 grid, dim3 block, cudaStream_t stream,
                    const uint16_t * tw, const float * xf, float * yf, int I, int J, size_t nb1, size_t nb2);
void k2_t16_gemv_k5(int nw, int pf, dim3 grid, dim3 block, cudaStream_t stream,
                    const uint16_t * tw, const float * xf, float * yf, int I, int J, size_t nb1, size_t nb2);
void k2_t16_gemv_k6(int nw, int pf, dim3 grid, dim3 block, cudaStream_t stream,
                    const uint16_t * tw, const float * xf, float * yf, int I, int J, size_t nb1, size_t nb2);

// --- MoE helpers -----------------------------------------------------------------
// 128-point Walsh-Hadamard (same as the graph's hadamard: FWHT * 1/sqrt(128)),
// one warp per 128 values, 4 values per lane.
static __device__ __forceinline__ void k2_fwht128(float v[4], int lane) {
#pragma unroll
    for (int h = 1; h <= 2; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; i += 2 * h) {
            const float a = v[i], b = v[i + h];
            v[i] = a + b;
            v[i + h] = a - b;
        }
    }
#pragma unroll
    for (int h = 4; h < 128; h <<= 1) {
        const int lp = h >> 2;
        const bool up = ((lane & lp) == 0);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], lp);
            v[k] = up ? (v[k] + o) : (o - v[k]);
        }
    }
    const float sc = 0.08838834764831845f;   // 1/sqrt(128)
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= sc;
}

static __global__ void k2_moe_prep_kernel(const float * __restrict__ x,
                                          const float * __restrict__ su,      // may be null (f32)
                                          const int32_t * __restrict__ ids,
                                          int64_t ids_nb1,
                                          float * __restrict__ xp,
                                          int in, int n_used, int nwarp,
                                          int64_t x_nb1, int64_t su_nb1) {
    const int gwarp = int((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (gwarp >= nwarp) return;
    const int lane = int(threadIdx.x & 31);
    const int blocks = in >> 7;
    const int blk = gwarp % blocks;
    const int tu = gwarp / blocks;
    const int u = tu % n_used, t = tu / n_used;
    const int32_t e = *(const int32_t *)((const char *) ids + (int64_t) t * ids_nb1 + (int64_t) u * 4);
    const int base = (blk << 7) + (lane << 2);
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = base + k;
        float xv = x[t * x_nb1 + i];
        if (su) {
            xv *= *(const float *)((const char *) su + (int64_t) e * su_nb1 + (int64_t) i * 4);
        }
        v[k] = xv;
    }
    k2_fwht128(v, lane);
#pragma unroll
    for (int k = 0; k < 4; ++k) xp[(int64_t) tu * in + base + k] = v[k];
}

static __global__ void k2_t16_moe_kernel(const uint16_t * __restrict__ tr,
                                         const float    * __restrict__ xp,    // [in, n_used * n]
                                         const int32_t  * __restrict__ ids,
                                         float          * __restrict__ y,
                                         int K, int I, int J, int n_used,
                                         int64_t ids_nb1, size_t nb1, size_t nb2, size_t nb3,
                                         int64_t y_nb1, int64_t y_nb2) {
    const int j    = blockIdx.x;
    const int u    = blockIdx.y;
    const int t    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int c    = tid >> 4;
    const int r    = tid & 15;
    const int q    = 16 * r + c;
    const int tpos = c_k2_t16_inv_perm[q];
    const int b    = tpos * K + K - 16 + 256 * K;
    const int ih   = b >> 5, il = (b + 15) >> 5;
    const int sh   = (il + 1) * 32 - (b + 16);
    const int nw   = 8 * K;

    const int32_t e = *(const int32_t *)((const char *) ids + (int64_t) t * ids_nb1 + (int64_t) u * 4);
    const char * tile0 = (const char *) tr + (size_t) e * nb3 + (size_t) j * nb1;
    const float * xcol = xp + (int64_t)(t * n_used + u) * (16 * I);

    float acc = 0.0f;
    for (int i = 0; i < I; ++i) {
        const uint32_t * p = (const uint32_t *)(tile0 + (size_t) i * nb2);
        const uint32_t w1  = k2_t16_fshr(p[il % nw], p[ih % nw], (uint32_t) sh);
        acc += k2_t16_mul1((uint16_t)(w1 & 0xFFFFu)) * xcol[16 * i + r];
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
    }
    if (r == 0) {
        float * ycol = (float *)((char *) y + (int64_t) u * y_nb1 + (int64_t) t * y_nb2);
        ycol[16 * j + c] = acc;
    }
}

static __global__ void k2_moe_post_kernel(float * __restrict__ y,
                                          const float * __restrict__ sv,      // may be null (f32)
                                          const int32_t * __restrict__ ids,
                                          int64_t ids_nb1,
                                          int out, int n_used, int nwarp,
                                          int64_t y_nb1, int64_t y_nb2, int64_t sv_nb1) {
    const int gwarp = int((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (gwarp >= nwarp) return;
    const int lane = int(threadIdx.x & 31);
    const int blocks = out >> 7;
    const int blk = gwarp % blocks;
    const int tu = gwarp / blocks;
    const int u = tu % n_used, t = tu / n_used;
    const int32_t e = *(const int32_t *)((const char *) ids + (int64_t) t * ids_nb1 + (int64_t) u * 4);
    const int base = (blk << 7) + (lane << 2);
    float * ycol = (float *)((char *) y + (int64_t) u * y_nb1 + (int64_t) t * y_nb2);
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = ycol[base + k];
    k2_fwht128(v, lane);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float val = v[k];
        if (sv) {
            val *= *(const float *)((const char *) sv + (int64_t) e * sv_nb1 + (int64_t) (base + k) * 4);
        }
        ycol[base + k] = val;
    }
}

void ggml_cuda_op_t16_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const ggml_tensor * su  = dst->src[3];
    const ggml_tensor * sv  = dst->src[4];

    GGML_ASSERT(w->type == GGML_TYPE_I16 && ggml_is_contiguous(w));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(!su || su->type == GGML_TYPE_F32);
    GGML_ASSERT(!sv || sv->type == GGML_TYPE_F32);

    const int K = (int) (w->ne[0] / 16);
    const int J = (int) w->ne[1];
    const int I = (int) w->ne[2];
    const int E = (int) w->ne[3];
    const int in = 16 * I, out = 16 * J;
    const int n = (int) x->ne[1];
    const int n_used = (int) ids->ne[0];
    GGML_ASSERT(K >= 2 && K <= 6);
    GGML_ASSERT(x->ne[0] == in && dst->ne[0] == out && dst->ne[1] == n_used && dst->ne[2] == n);
    GGML_ASSERT(in % 128 == 0 && out % 128 == 0);

    cudaStream_t stream = ctx.stream();
    const int threads = 256;

    // xp = H(x[:,t] * su_e) per (t,u)
    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float> xp(pool, (size_t) n * n_used * in);
    const int warps_in = n * n_used * (in / 128);
    k2_moe_prep_kernel<<<(warps_in * 32 + threads - 1) / threads, threads, 0, stream>>>(
            (const float *) x->data,
            su ? (const float *) su->data : nullptr,
            (const int32_t *) ids->data, ids->nb[1],
            xp.get(), in, n_used, warps_in,
            x->nb[1] / sizeof(float), su ? su->nb[1] / 4 : 0);

    // y = w_e^T xp (one device launch; reads ids on the GPU)
    (void) E;
    k2_t16_moe_kernel<<<dim3(J, n_used, n), 256, 0, stream>>>(
            (const uint16_t *) w->data, xp.get(), (const int32_t *) ids->data, (float *) dst->data,
            K, I, J, n_used, ids->nb[1], w->nb[1], w->nb[2], w->nb[3], dst->nb[1], dst->nb[2]);

    // y = sv_e * H(y), in place
    const int warps_out = n * n_used * (out / 128);
    k2_moe_post_kernel<<<(warps_out * 32 + threads - 1) / threads, threads, 0, stream>>>(
            (float *) dst->data,
            sv ? (const float *) sv->data : nullptr,
            (const int32_t *) ids->data, ids->nb[1],
            out, n_used, warps_out,
            dst->nb[1], dst->nb[2], sv ? sv->nb[1] / 4 : 0);

    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_t16_matmul(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];

    GGML_ASSERT(w->type == GGML_TYPE_I16 && w->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(w));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));

    const int K = (int) (w->ne[0] / 16);
    const int J = (int) w->ne[1];
    const int I = (int) w->ne[2];
    const int n = (int) x->ne[1];
    GGML_ASSERT(K >= 2 && K <= 6);
    GGML_ASSERT((int) w->ne[0] == 16*K);
    GGML_ASSERT(x->ne[0] == 16*I && dst->ne[0] == 16*J && dst->ne[1] == n);

    cudaStream_t stream = ctx.stream();
    if (n == 1 && K >= 2 && K <= 6 && J % 2 == 0 && k2_t16_fast_enabled()) {
        const int nw = k2_t16_nw();
        const int pf = k2_t16_pf();
        const dim3 grid(J / 2);
        const dim3 block(32, nw);
        const uint16_t * tw = (const uint16_t *) w->data;
        const float    * xf = (const float *) x->data;
        float          * yf = (float *) dst->data;
        if      (K == 2) k2_t16_gemv_k2(nw, pf, grid, block, stream, tw, xf, yf, I, J, w->nb[1], w->nb[2]);
        else if (K == 3) k2_t16_gemv_k3(nw, pf, grid, block, stream, tw, xf, yf, I, J, w->nb[1], w->nb[2]);
        else if (K == 4) k2_t16_gemv_k4(nw, pf, grid, block, stream, tw, xf, yf, I, J, w->nb[1], w->nb[2]);
        else {
            // wide path (K=5/6): two words per lane, block shape (32, nw)
            const dim3 blkW(32, nw);
            if (K == 5) k2_t16_gemv_k5(nw, pf, grid, blkW, stream, tw, xf, yf, I, J, w->nb[1], w->nb[2]);
            else        k2_t16_gemv_k6(nw, pf, grid, blkW, stream, tw, xf, yf, I, J, w->nb[1], w->nb[2]);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (n > 1 && k2_t16_mmq_enabled()) {
        static bool traced_mmq = false;
        if (!traced_mmq) { traced_mmq = true;
            fprintf(stderr, "[k2] path=mmq K=%d I=%d J=%d n=%d\n", K, I, J, n); }
        const int64_t kk  = int64_t(16)*I;
        const int64_t pad = GGML_PAD(kk, MATRIX_ROW_PADDING);
        // n*pad q8_1 blocks + slack for MMQ's x-padding (it reads up to mmq_x_max extra rows)
        const size_t q8_bytes = size_t(n)*size_t(pad)*sizeof(block_q8_1)/QK8_1 + 65536;
        ggml_cuda_pool_alloc<char> q8(ctx.pool(), q8_bytes);
        quantize_mmq_q8_1_cuda((const float *) x->data, q8.get(), kk, n, 1, pad, GGML_TYPE_K2_T16, stream);
        CUDA_CHECK(cudaGetLastError());
        k2_mmq_launch(ctx, (const char *) w->data, q8.get(), (float *) dst->data,
                      kk, int64_t(16)*J, int64_t(w->nb[1]/16), pad, n, int64_t(16)*J,
                      (long long) w->nb[2]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // ne[0] is 16*K, NOT the input dim: the guard that matters is that the input has a whole number
    // of BK tiles (I % 8 == 0 for BK = 128 = 8 tiles of 16).
    if (n > 1 && k2_t16_int8_enabled() && J % K2_I8_OUT == 0 && I % 8 == 0) {
        static bool traced = false;
        if (!traced) {
            traced = true;
            fprintf(stderr, "[k2] path=int8 K=%d I=%d J=%d n=%d\n", K, I, J, n);
        }
        dim3 grid(J / K2_I8_OUT, (n + K2_I8_TOK - 1) / K2_I8_TOK);
        k2_t16_mmq_kernel<<<grid, 256, 0, stream>>>(
                (const uint16_t *) w->data, (const float *) x->data, (float *) dst->data,
                K, I, J, n, w->nb[1], w->nb[2]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (n > 1 && k2_t16_mma_enabled() && k2_t16_f16acc_enabled()) {
        static bool traced_acc = false;
        if (!traced_acc) { traced_acc = true; fprintf(stderr, "[k2] path=mma-f16acc K=%d n=%d\n", K, n); }
        dim3 grid((J + K2_T16_MMA_M - 1) / K2_T16_MMA_M,
                  (n + K2_T16_MMA_TOKENS - 1) / K2_T16_MMA_TOKENS);
        k2_t16_mma_kernel<true><<<grid, 32*K2_T16_MMA_WARPS, 0, stream>>>(
                (const uint16_t *) w->data, (const float *) x->data, (float *) dst->data,
                K, I, J, n, w->nb[1], w->nb[2]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (n > 1 && k2_t16_mma_enabled()) {
        dim3 grid((J + K2_T16_MMA_M - 1) / K2_T16_MMA_M,
                  (n + K2_T16_MMA_TOKENS - 1) / K2_T16_MMA_TOKENS);
        k2_t16_mma_kernel<false><<<grid, 32*K2_T16_MMA_WARPS, 0, stream>>>(
                (const uint16_t *) w->data, (const float *) x->data, (float *) dst->data,
                K, I, J, n, w->nb[1], w->nb[2]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    dim3 grid(J, (n + K2_T16_TOK_BLK - 1) / K2_T16_TOK_BLK);
    k2_t16_matmul_kernel<<<grid, 256, 0, stream>>>(
            (const uint16_t *) w->data, (const float *) x->data, (float *) dst->data,
            K, I, J, n, w->nb[1], w->nb[2]);
    CUDA_CHECK(cudaGetLastError());
}
