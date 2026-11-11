#include "hadamard.cuh"
#include "dequantize.cuh"

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#include <intrin.h>
#include <ammintrin.h>
#include <nmmintrin.h>
#include <immintrin.h>
#include <stdlib.h>
static inline int popcount(uint32_t x) { return __popcnt(x); }
#else
static inline int popcount(uint32_t x) { return __builtin_popcount(x); }
#endif

template <int nh>
static __device__ __forceinline__ void hadamard_butterfly(float * ys, int tid, float & scale) {
    constexpr float ksqrt2 = 0.707106781f;
    #pragma unroll
    for (int h = 2; h < nh; h <<= 1) {
        __syncthreads();
        const int ii = tid/h, jj = tid%h;
        const int j  = 2*h*ii + jj;
        const float u = ys[j], v = ys[j+h];
        ys[j+0] = u + v;
        ys[j+h] = u - v;
        scale *= ksqrt2;
    }
}

template <int nh>
static __global__ void hadamard_f32(const char * src, char * dst, int ne0,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3,
        const float * __restrict__ s_in, const float * __restrict__ s_out) {

    constexpr float ksqrt2 = 0.707106781f;
    const int nc  = ne0/nh;
    const int ii1 = blockIdx.x;
    const int i1  = ii1 / nc;
    const int ic  = ii1 % nc;
    const int i2  = blockIdx.y;
    const int i3  = blockIdx.z;
    const int tid = threadIdx.x;

    const float * x = (const float *)((const char *)src + i1*nb01 + i2*nb02 + i3*nb03) + ic*nh;
          float * y = (      float *)((const char *)dst + i1*nb1  + i2*nb2  + i3*nb3)  + ic*nh;

    const int soff = ic*nh + 2*tid;
    float a0 = x[2*tid+0];
    float a1 = x[2*tid+1];
    if (s_in != nullptr) { a0 *= s_in[soff]; a1 *= s_in[soff+1]; }

    __shared__ float ys[nh];
    ys[2*tid+0] = a0 + a1;
    ys[2*tid+1] = a0 - a1;
    float scale = ksqrt2;

    hadamard_butterfly<nh>(ys, tid, scale);

    __syncthreads();
    float o0 = ys[2*tid+0] * scale;
    float o1 = ys[2*tid+1] * scale;
    if (s_out != nullptr) { o0 *= s_out[soff]; o1 *= s_out[soff+1]; }
    y[2*tid+0] = o0;
    y[2*tid+1] = o1;
}

template <int nh>
static __global__ void hadamard_f16(const char * src, char * dst, int ne0,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3) {

    constexpr float ksqrt2 = 0.707106781f;
    const int nc  = ne0/nh;
    const int ii1 = blockIdx.x;
    const int i1  = ii1 / nc;
    const int ic  = ii1 % nc;
    const int i2  = blockIdx.y;
    const int i3  = blockIdx.z;
    const int tid = threadIdx.x;

    const half * x = (const half *)((const char *)src + i1*nb01 + i2*nb02 + i3*nb03) + ic*nh;
    float      * y = (      float *)((const char *)dst + i1*nb1  + i2*nb2  + i3*nb3)  + ic*nh;

    __shared__ float ys[nh];
    const float a = __half2float(x[2*tid + 0]);
    const float b = __half2float(x[2*tid + 1]);
    ys[2*tid + 0] = a + b;
    ys[2*tid + 1] = a - b;
    float scale = ksqrt2;

    hadamard_butterfly<nh>(ys, tid, scale);

    __syncthreads();
    y[2*tid + 0] = ys[2*tid + 0] * scale;
    y[2*tid + 1] = ys[2*tid + 1] * scale;
}

template <int nh, int qk, void (*dequant)(const void *, int64_t, int, dfloat2&), bool qr2>
static __global__ void hadamard_quant(const char * src, char * dst, int ne0,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3) {

    constexpr float ksqrt2 = 0.707106781f;
    const int nc  = ne0/nh;
    const int ii1 = blockIdx.x;
    const int i1  = ii1 / nc;
    const int ic  = ii1 % nc;
    const int i2  = blockIdx.y;
    const int i3  = blockIdx.z;
    const int tid = threadIdx.x;

    const void * row_src = (const char *)src + i1*nb01 + i2*nb02 + i3*nb03;
    float * y = (float *)((const char *)dst + i1*nb1 + i2*nb2 + i3*nb3) + ic*nh;

    __shared__ float ys[nh];
    float scale = ksqrt2;

    if (!qr2) {
        const int abs_off = ic*nh + 2*tid;
        const int ib      = abs_off / qk;
        const int iqs     = abs_off % qk;
        dfloat2 v;
        dequant(row_src, ib, iqs, v);
        ys[2*tid + 0] = (float)v.x + (float)v.y;
        ys[2*tid + 1] = (float)v.x - (float)v.y;
    } else {
        constexpr int qk_half = qk/2;
        const int b     = tid / qk_half;
        const int iqs   = tid % qk_half;
        const int ib    = ic*(nh/qk) + b;
        dfloat2 v;
        dequant(row_src, ib, iqs, v);
        ys[b*qk + iqs + 0      ] = (float)v.x;
        ys[b*qk + iqs + qk_half] = (float)v.y;
        __syncthreads();
        const float a = ys[2*tid + 0];
        const float c = ys[2*tid + 1];
        __syncthreads();
        ys[2*tid + 0] = a + c;
        ys[2*tid + 1] = a - c;
    }

    hadamard_butterfly<nh>(ys, tid, scale);

    __syncthreads();
    y[2*tid + 0] = ys[2*tid + 0] * scale;
    y[2*tid + 1] = ys[2*tid + 1] * scale;
}

// loop-based variant for block sizes whose pair count exceeds the per-block thread limit
// (e.g. the 4096 block size used by prism.hadamard folded models)
template <int nh>
static __global__ void hadamard_f32_loop(const char * src, char * dst, int ne0,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3) {

    constexpr float ksqrt2 = 0.707106781f;
    const int nc  = ne0/nh;
    const int ii1 = blockIdx.x;
    const int i1  = ii1 / nc;
    const int ic  = ii1 % nc;
    const int i2  = blockIdx.y;
    const int i3  = blockIdx.z;

    const float * x = (const float *)((const char *)src + i1*nb01 + i2*nb02 + i3*nb03) + ic*nh;
          float * y = (      float *)((const char *)dst + i1*nb1  + i2*nb2  + i3*nb3)  + ic*nh;

    __shared__ float ys[nh];
    for (int i = threadIdx.x; i < nh/2; i += blockDim.x) {
        ys[2*i+0] = x[2*i+0] + x[2*i+1];
        ys[2*i+1] = x[2*i+0] - x[2*i+1];
    }
    float scale = ksqrt2;
    for (int h = 2; h < nh; h <<= 1) {
        __syncthreads();
        for (int i = threadIdx.x; i < nh/2; i += blockDim.x) {
            const int ii = i/h, jj = i%h;
            const int j  = 2*h*ii + jj;
            const float u = ys[j], v = ys[j+h];
            ys[j+0] = u + v;
            ys[j+h] = u - v;
        }
        scale *= ksqrt2;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nh/2; i += blockDim.x) {
        y[2*i+0] = ys[2*i+0] * scale;
        y[2*i+1] = ys[2*i+1] * scale;
    }
}


// Warp-per-transform: the smem version runs 64 threads with 7 __syncthreads() for a 128-point
// Hadamard; this one needs no shared memory and no barriers.  Each lane holds 4 consecutive
// values, the first two butterfly stages are in-register and the rest are __shfl_xor swaps.
// Same stages in the same order => bit-identical results.
template <int nh>
static __global__ void hadamard_f32_warp(const char * src, char * dst, int ne0, int ne1,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3,
        const float * __restrict__ s_in, const float * __restrict__ s_out) {
    static_assert(nh == 128, "warp kernel covers the 128-point transform");
    constexpr float ksqrt2 = 0.707106781f;
    const int nc     = ne0/nh;
    const int nrows  = nc*ne1;
    const int warps  = blockDim.x >> 5;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int ii1    = blockIdx.x*warps + warp;
    if (ii1 >= nrows) return;
    const int i1 = ii1 / nc;
    const int ic = ii1 % nc;
    const int i2 = blockIdx.y;
    const int i3 = blockIdx.z;

    const float * x = (const float *)((const char *)src + i1*nb01 + i2*nb02 + i3*nb03) + ic*nh;
          float * y = (      float *)((const char *)dst + i1*nb1  + i2*nb2  + i3*nb3)  + ic*nh;

    const int b    = 4*lane;
    const int soff = ic*nh + b;          // s_in/s_out are indexed from the row start
    float a0 = x[b+0], a1 = x[b+1], a2 = x[b+2], a3 = x[b+3];
    if (s_in != nullptr) {
        a0 *= s_in[soff+0]; a1 *= s_in[soff+1]; a2 *= s_in[soff+2]; a3 *= s_in[soff+3];
    }
    // h = 1 then h = 2, entirely in registers
    float u0 = a0 + a1, u1 = a0 - a1, u2 = a2 + a3, u3 = a2 - a3;
    float v0 = u0 + u2, v1 = u1 + u3, v2 = u0 - u2, v3 = u1 - u3;
    // h = 4 .. 64: partner lane = lane ^ (h/4)
    #pragma unroll
    for (int h = 4; h < nh; h <<= 1) {
        const int  p = h >> 2;
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, p);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, p);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, p);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, p);
        if ((lane & p) == 0) {
            v0 += o0; v1 += o1; v2 += o2; v3 += o3;
        } else {
            v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
        }
    }
    float scale = ksqrt2;
    #pragma unroll
    for (int h = 2; h < nh; h <<= 1) scale *= ksqrt2;

    float o0 = v0*scale, o1 = v1*scale, o2 = v2*scale, o3 = v3*scale;
    if (s_out != nullptr) {
        o0 *= s_out[soff+0]; o1 *= s_out[soff+1]; o2 *= s_out[soff+2]; o3 *= s_out[soff+3];
    }
    y[b+0] = o0; y[b+1] = o1; y[b+2] = o2; y[b+3] = o3;
}

static bool k2_had_warp_on() {
    static int c = -1;
    if (c < 0) { const char * e = getenv("K2_HAD_WARP"); c = !(e != nullptr && e[0] == '0'); }
    return c != 0;
}

static void hadamard_f32_cuda(int nh, const char * x, char * y, int ne0, int ne1, int ne2, int ne3,
        size_t nb01, size_t nb02, size_t nb03, size_t nb1, size_t nb2, size_t nb3,
        const float * s_in, const float * s_out, cudaStream_t stream) {
    int nc = ne0/nh;
    int nrows = nc*ne1;
    dim3 num_blocks = dim3(nrows, ne2, ne3);
    switch (nh) {
        case  64: hadamard_f32< 64><<<num_blocks,  32, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3, s_in, s_out); break;
        case 128:
            if (k2_had_warp_on()) {
                const int nrows_w = nc*ne1;
                hadamard_f32_warp<128><<<dim3((nrows_w + 3)/4, ne2, ne3), 128, 0, stream>>>(
                        x, y, ne0, ne1, nb01, nb02, nb03, nb1, nb2, nb3, s_in, s_out);
            } else {
                hadamard_f32<128><<<num_blocks,  64, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3, s_in, s_out);
            }
            break;
        case 256: hadamard_f32<256><<<num_blocks, 128, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3, s_in, s_out); break;
        case 512: hadamard_f32<512><<<num_blocks, 256, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3, s_in, s_out); break;
        case 1024: hadamard_f32<1024><<<num_blocks, 512, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3, s_in, s_out); break;
        case 2048: GGML_ASSERT(s_in == nullptr && s_out == nullptr);
                   hadamard_f32_loop<2048><<<num_blocks, 256, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3); break;
        case 4096: GGML_ASSERT(s_in == nullptr && s_out == nullptr);
                   hadamard_f32_loop<4096><<<num_blocks, 256, 0, stream>>>(x, y, ne0, nb01, nb02, nb03, nb1, nb2, nb3); break;
        default: GGML_ABORT("Unsupported Hadamard block size");
    }
}

#define LAUNCH_HADAMARD_F16(NH) \
    hadamard_f16<NH><<<num_blocks, NH/2, 0, stream>>>( \
            (const char *)src->data, (char *)dst->data, src->ne[0], \
            src->nb[1], src->nb[2], src->nb[3], dst->nb[1], dst->nb[2], dst->nb[3])

#define DISPATCH_HADAMARD_F16_NH \
    switch (nh) { \
        case  64: LAUNCH_HADAMARD_F16( 64); break; \
        case 128: LAUNCH_HADAMARD_F16(128); break; \
        case 256: LAUNCH_HADAMARD_F16(256); break; \
        case 512: LAUNCH_HADAMARD_F16(512); break; \
        default: GGML_ABORT("Unsupported Hadamard block size"); \
    }

#define LAUNCH_HADAMARD_QUANT(NH, DEQUANT, QK, QR2) \
    hadamard_quant<NH, QK, DEQUANT, QR2><<<num_blocks, NH/2, 0, stream>>>( \
            (const char *)src->data, (char *)dst->data, src->ne[0], \
            src->nb[1], src->nb[2], src->nb[3], dst->nb[1], dst->nb[2], dst->nb[3])

#define DISPATCH_HADAMARD_QUANT_NH(DEQUANT, QK, QR2) \
    switch (nh) { \
        case  64: LAUNCH_HADAMARD_QUANT( 64, DEQUANT, QK, QR2); break; \
        case 128: LAUNCH_HADAMARD_QUANT(128, DEQUANT, QK, QR2); break; \
        case 256: LAUNCH_HADAMARD_QUANT(256, DEQUANT, QK, QR2); break; \
        case 512: LAUNCH_HADAMARD_QUANT(512, DEQUANT, QK, QR2); break; \
        default: GGML_ABORT("Unsupported Hadamard block size"); \
    }

void ggml_cuda_op_hadamard(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(src, dst));

    const int nh = dst->op_params[0];
    GGML_ASSERT(dst->ne[0]%nh == 0);
    GGML_ASSERT(nh > 1 && popcount(nh) == 1);

    cudaStream_t stream = ctx.stream();

    if (src->type == GGML_TYPE_F32) {
        // optional per-ne0 scales: src[1] applied before the transform, src[2] after
        const float * s_in  = dst->src[1] != nullptr ? (const float *) dst->src[1]->data : nullptr;
        const float * s_out = dst->src[2] != nullptr ? (const float *) dst->src[2]->data : nullptr;
        hadamard_f32_cuda(nh, (const char *)src->data, (char *)dst->data,
                src->ne[0], src->ne[1], src->ne[2], src->ne[3],
                src->nb[1], src->nb[2], src->nb[3], dst->nb[1], dst->nb[2], dst->nb[3],
                s_in, s_out, stream);
        return;
    }

    dim3 num_blocks((src->ne[0]/nh) * src->ne[1], src->ne[2], src->ne[3]);

    switch (src->type) {
        case GGML_TYPE_F16:    DISPATCH_HADAMARD_F16_NH;                                   break;
        case GGML_TYPE_Q8_0:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q8_0,   QK8_0,  false); break;
        case GGML_TYPE_Q4_0:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q4_0,   QK4_0,  true);  break;
        case GGML_TYPE_Q4_1:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q4_1,   QK4_1,  true);  break;
        case GGML_TYPE_Q5_0:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q5_0,   QK5_0,  true);  break;
        case GGML_TYPE_Q5_1:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q5_1,   QK5_1,  true);  break;
        case GGML_TYPE_Q6_0:   DISPATCH_HADAMARD_QUANT_NH(dequantize_q6_0,   QK6_0,  true);  break;
        case GGML_TYPE_IQ4_NL: DISPATCH_HADAMARD_QUANT_NH(dequantize_iq4_nl, QK4_NL, true);  break;
        default:
            GGML_ABORT("hadamard: unsupported source type");
    }
}
