// K2 t16 trellis -> int8 MMQ tiles (loader + type traits).
// Kept out of mmq.cuh so edits rebuild one TU instead of every MMQ instance.
#pragma once
#include "mmq.cuh"

#ifndef K2_MMQ_NB2_DEFINED
// nvcc treats `extern __device__` as a per-TU definition; the TU that owns it defines
// K2_MMQ_NB2_DEFINED before including this header.
extern __device__ long long g_k2_nb2;
static __device__ __forceinline__ bool tbase_is_first() { return g_k2_nb2 > 0; }
#endif

// ---------------------------------------------------------------------------
// K2 t16 (trellis) -> int8 MMQ tiles.
//
// The virtual type's column block is 16 (one trellis tile), so blocks_per_iter =
// MMQ_ITER_K/16 = 16 and block_id = kbx0 + kqsx is exactly the input-tile index.
// The trellis payload is [16K words, out/16, in/16]: the band for output row i is at
// x + (i - i%16)*stride with stride = nb1/16, and the input tiles of that band are
// strided by nb2 (a 5-D tensor, unlike R16's contiguous blocks), so nb2 is supplied
// by the launcher through g_k2_nb2 (defined in mmq-instance-k2.cu).
//
// Weight values are the codebook's int8 requantisation: v = d_w * q_w with the single
// global d_w = 0.0271743f written into every x_df slot (K2's alphabet is affine in an
// integer, so there is no per-block scale and no zero point).
// ---------------------------------------------------------------------------
template <int mmq_y, int nwarps, bool need_check>
static __device__ __forceinline__ void load_tiles_k2(
        const char * __restrict__ x, int * __restrict__ x_tile,
        const int & kbx0, const int & i_max, const int & stride, int blocks_per_ne00) {
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + WARP_SIZE*2);

    constexpr int qstep = 8;                         // 32-column blocks per 256-column chunk
    const int kqsx = threadIdx.x % qstep;
    const int blk  = (kbx0 + kqsx) % blocks_per_ne00; // 32-column block = two 16-column tiles
    const int K    = stride >> 1;                    // stride = nb1/16 = 2K bytes
    const int nw   = 8*K;
    const uint32_t * ta = (const uint32_t *)(x + (2*blk    )*g_k2_nb2);
    const uint32_t * tb = (const uint32_t *)(x + (2*blk + 1)*g_k2_nb2);

    // inv_perm lives in __constant__ memory, but every lane here indexes a DIFFERENT
    // entry, and the constant cache serialises divergent reads.  Stage it in smem.
    __shared__ uint32_t sIdx[256];   // (ir,k) -> il | ih<<6 | sh<<12, precomputed per K
    // Raw words of the two 16-row bands this iteration covers (8 bands per 128-row block).
    // Every band-tile (8K words) is shared by all 16 rows of its band, so decoding straight
    // from global re-issued ~16x more loads than there are words.
    __shared__ uint32_t sW[2*16*48];              // 6 KB, sized for K = 6

    {
        const int t = threadIdx.x + threadIdx.y*WARP_SIZE;
        if (t < 256) {
            const int ir = t >> 4, k = t & 15;
            const int tpos = c_k2_t16_inv_perm[16*k + ir];
            const int bpos = tpos*K + (K - 16) + 256*K;
            const int ih = (bpos >> 5) % nw;
            const int il = ((bpos + 15) >> 5) % nw;
            const int sh = (((bpos + 15) >> 5) + 1)*32 - (bpos + 16);
            sIdx[t] = (uint32_t)(il | (ih << 6) | (sh << 12));
        }
    }

    #pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * WARP_SIZE/qstep) {
        const int band0 = i0 >> 4;                // first of the two bands in this step
        {
            const int nitems = 2*16*nw;
            for (int idx = threadIdx.x + threadIdx.y*WARP_SIZE; idx < nitems; idx += nwarps*WARP_SIZE) {
                const int tile = idx / nw;
                const int w    = idx - tile*nw;
                const int bd   = tile >> 4;       // 0..1 within this step
                const int ti   = tile & 15;
                sW[idx] = *((const uint32_t *)((const char *) x + (band0 + bd)*(stride*16)
                                                                  + (2*kbx0 + ti)*g_k2_nb2) + w);
            }
        }
        __syncthreads();

        int i = i0 + threadIdx.y*(WARP_SIZE/qstep) + threadIdx.x/qstep;
        if (need_check) i = min(i, i_max);

        const int ir = i & 15;
        const int lb = (i - i0) >> 4;             // band within this step (0 or 1)
        uint32_t r[8];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t * p = &sW[(lb*16 + 2*kqsx + half)*nw];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t packed = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int k   = 4*q + j;
                    const uint32_t ix = sIdx[ir*16 + k];
                    const int ilw = (int)(ix & 63);
                    const int ihw = (int)((ix >> 6) & 63);
                    const int sh  = (int)(ix >> 12);
                    const uint32_t w1 = k2_t16_fshr(p[ilw], p[ihw], (uint32_t) sh);
                    const uint32_t xx = (w1 & 0xFFFFu) * 0x83DCD12Du;
                    // byte sum in ONE instruction: the four bytes of xx are the four
                    // bit-plane contributions, so dp4a with all-ones is exactly the sum.
                    const int bs = __dp4a(xx, 0x01010101u, 0u);
                    int qw = __float2int_rn(0.2490196f*bs - 127.0f);
                    qw = max(-127, min(127, qw));
                    packed |= (uint32_t)(uint8_t)(int8_t)qw << (8*j);
                }
                r[half*4 + q] = packed;
            }
        }
        #pragma unroll
        for (int q = 0; q < 8; ++q) x_qs[i*MMQ_MMA_TILE_X_K_Q8_0 + 8*kqsx + q] = r[q];
        __syncthreads();   // sW is overwritten by the next iteration's staging
        // one scale per 32-column block (8 per row), all the same global d_w
        #pragma unroll
        for (int sd = 0; sd < 8; ++sd) x_df[i*MMQ_MMA_TILE_X_K_Q8_0 + sd] = 0.0271743f;
    }
}

template <int mmq_x, int mmq_y, int nwarps, bool need_check>
struct mmq_type_traits<mmq_x, mmq_y, nwarps, need_check, GGML_TYPE_K2_T16> {
    static constexpr load_tiles_mmq_t load_tiles   = load_tiles_k2<mmq_y, nwarps, need_check>;
    static constexpr vec_dot_mmq_t    vec_dot_mma  = vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y, nwarps, MMQ_Q8_1_DS_LAYOUT_D4>;
    static constexpr vec_dot_mmq_t    vec_dot_dp4a = vec_dot_q8_0_q8_1_dp4a<mmq_x, mmq_y, nwarps>;
};
