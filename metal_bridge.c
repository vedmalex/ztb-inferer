// Apple Metal GPU Compute Bridge for ztb-inferer (macOS arm64/x86_64)
// Pure C11 + Objective-C runtime (<objc/message.h>) + Metal.framework.
// Provides zero-copy mmap weight binding and unified-memory GPU shaders for:
//   - Q8_0 & Q4_K GEMM: 1-way, 4-way/8-way scalar register unrolling, and 64x32 hardware simdgroup_half8x8->float8x8 MMA
//   - Full-stack bidirectional MiniCPM-4 transformer (ztb_metal_bidir_stack: ALL layers in 1 MTLCommandBuffer)
//   - AudioVAE V2: CausalConv1d (k=1 pointwise & k=7 depthwise), CausalConvTranspose1d, Snake1d, fused ResidualUnit

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <objc/runtime.h>
#include <objc/message.h>

extern void *MTLCreateSystemDefaultDevice(void);
extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *pool);

typedef struct {
    size_t width;
    size_t height;
    size_t depth;
} MTLSize;

// Typed objc_msgSend helpers (required on arm64!)
#define MSG0(r, s)           ((id (*)(id, SEL))objc_msgSend)((r), (s))
#define MSG1_P(r, s, a)      ((id (*)(id, SEL, void *))objc_msgSend)((r), (s), (a))
#define MSG1_U(r, s, a)      ((id (*)(id, SEL, size_t))objc_msgSend)((r), (s), (a))
#define MSG1_V(r, s, a)      ((void (*)(id, SEL, void *))objc_msgSend)((r), (s), (a))
#define MSG0_V(r, s)         ((void (*)(id, SEL))objc_msgSend)((r), (s))
#define MSG0_P(r, s)         ((void *(*)(id, SEL))objc_msgSend)((r), (s))
#define MSG2_UU(r, s, a, b)  ((id (*)(id, SEL, size_t, size_t))objc_msgSend)((r), (s), (a), (b))
#define MSG3_PUU(r, s, a, b, c) ((id (*)(id, SEL, const void *, size_t, size_t))objc_msgSend)((r), (s), (a), (b), (c))
#define MSG4_PUUP(r, s, a, b, c, d) ((id (*)(id, SEL, void *, size_t, size_t, void *))objc_msgSend)((r), (s), (a), (b), (c), (d))
#define MSG3_PPP(r, s, a, b, c) ((id (*)(id, SEL, id, id, id *))objc_msgSend)((r), (s), (a), (b), (c))
#define MSG2_PP(r, s, a, b)  ((id (*)(id, SEL, id, id *))objc_msgSend)((r), (s), (a), (b))
#define MSG3_VPUU(r, s, a, b, c) ((void (*)(id, SEL, id, size_t, size_t))objc_msgSend)((r), (s), (a), (b), (c))
#define MSG3_VCPUU(r, s, a, b, c) ((void (*)(id, SEL, const void *, size_t, size_t))objc_msgSend)((r), (s), (a), (b), (c))
#define MSG2_VSIZE(r, s, a, b) ((void (*)(id, SEL, MTLSize, MTLSize))objc_msgSend)((r), (s), (a), (b))

static const char *ZTB_MSL_SRC =
"#include <metal_stdlib>\n"
"#include <metal_simdgroup_matrix>\n"
"using namespace metal;\n"
"\n"
"struct MatmulParams {\n"
"    uint rows;\n"
"    uint cols;\n"
"    uint batch;\n"
"    uint has_bias;\n"
"};\n"
"\n"
"// Q8_0 block: 2 bytes f16 scale + 32 x int8 = 34 bytes\n"
"kernel void q8_0_matmul(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint tid                  [[thread_index_in_threadgroup]]\n"
") {\n"
"    uint r = tgid.x;\n"
"    uint b = tgid.y;\n"
"    if (r >= p.rows || b >= p.batch) return;\n"
"    uint n_blocks = p.cols / 32;\n"
"    uint row_bytes = n_blocks * 34;\n"
"    device const uchar *w_row = w_raw + (ulong)r * row_bytes;\n"
"    device const float *x_row = x + (ulong)b * p.cols;\n"
"    float acc = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        device const uchar *bp = w_row + blk * 34;\n"
"        ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"        float d = float(as_type<half>(d_bits));\n"
"        int8_t q = as_type<int8_t>(bp[2 + tid]);\n"
"        acc = fma(d * float(q), x_row[blk * 32 + tid], acc);\n"
"    }\n"
"    float sum = simd_sum(acc);\n"
"    if (tid == 0) {\n"
"        if (p.has_bias != 0) sum += bias[r];\n"
"        out[(ulong)b * p.rows + r] = sum;\n"
"    }\n"
"}\n"
"\n"
"// Batch=1 Q8_0 MatVec: 4 rows per simdgroup, 2 simdgroups = 8 rows/TG, shared x load\n"
"kernel void q8_0_matvec_r4(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint r0 = (tgid.x * 2 + sgid) * 4;\n"
"    if (r0 >= p.rows) return;\n"
"    uint n_blocks = p.cols / 32;\n"
"    uint row_bytes = n_blocks * 34;\n"
"    device const uchar *w0 = w_raw + (ulong)r0 * row_bytes;\n"
"    device const uchar *w1 = w_raw + (ulong)min(r0 + 1, p.rows - 1) * row_bytes;\n"
"    device const uchar *w2 = w_raw + (ulong)min(r0 + 2, p.rows - 1) * row_bytes;\n"
"    device const uchar *w3 = w_raw + (ulong)min(r0 + 3, p.rows - 1) * row_bytes;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        uint bo = blk * 34;\n"
"        float xv = x[blk * 32 + lane];\n"
"        device const uchar *p0 = w0 + bo;\n"
"        device const uchar *p1 = w1 + bo;\n"
"        device const uchar *p2 = w2 + bo;\n"
"        device const uchar *p3 = w3 + bo;\n"
"        a0 = fma(float(*(device const half *)p0) * float(as_type<int8_t>(p0[2 + lane])), xv, a0);\n"
"        a1 = fma(float(*(device const half *)p1) * float(as_type<int8_t>(p1[2 + lane])), xv, a1);\n"
"        a2 = fma(float(*(device const half *)p2) * float(as_type<int8_t>(p2[2 + lane])), xv, a2);\n"
"        a3 = fma(float(*(device const half *)p3) * float(as_type<int8_t>(p3[2 + lane])), xv, a3);\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        out[r0] = s0 + ((p.has_bias != 0) ? bias[r0] : 0.0f);\n"
"        if (r0 + 1 < p.rows) out[r0 + 1] = s1 + ((p.has_bias != 0) ? bias[r0 + 1] : 0.0f);\n"
"        if (r0 + 2 < p.rows) out[r0 + 2] = s2 + ((p.has_bias != 0) ? bias[r0 + 2] : 0.0f);\n"
"        if (r0 + 3 < p.rows) out[r0 + 3] = s3 + ((p.has_bias != 0) ? bias[r0 + 3] : 0.0f);\n"
"    }\n"
"}\n"
"\n"
"// 4-way scalar batched Q8_0 GEMM (2..4 tokens): 4 explicit scalar registers, 4 rows/TG\n"
"kernel void q8_0_matmul_b4(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b0 = tgid.x * 4;\n"
"    uint r  = tgid.y * 4 + sgid;\n"
"    if (r >= p.rows || b0 >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_blocks = cols / 32;\n"
"    uint row_bytes = n_blocks * 34;\n"
"    device const uchar *w_row = w_raw + (ulong)r * row_bytes;\n"
"    device const float *xb = x + (ulong)b0 * cols;\n"
"    uint o1 = (b0 + 1 < p.batch) ? cols : 0;\n"
"    uint o2 = (b0 + 2 < p.batch) ? (cols * 2) : 0;\n"
"    uint o3 = (b0 + 3 < p.batch) ? (cols * 3) : 0;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        device const uchar *bp = w_row + blk * 34;\n"
"        ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"        float w = float(as_type<half>(d_bits)) * float(as_type<int8_t>(bp[2 + lane]));\n"
"        uint xi = blk * 32 + lane;\n"
"        a0 = fma(w, xb[xi],      a0);\n"
"        a1 = fma(w, xb[xi + o1], a1);\n"
"        a2 = fma(w, xb[xi + o2], a2);\n"
"        a3 = fma(w, xb[xi + o3], a3);\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        float bv = (p.has_bias != 0) ? bias[r] : 0.0f;\n"
"        out[(ulong)b0 * p.rows + r] = s0 + bv;\n"
"        if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] = s1 + bv;\n"
"        if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] = s2 + bv;\n"
"        if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] = s3 + bv;\n"
"    }\n"
"}\n"
"\n"
"// 8-way scalar batched Q8_0 GEMM (5..8 tokens, e.g. LocEnc batch=5 in 1 pass, 0 barriers!)\n"
"kernel void q8_0_matmul_b8(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b0 = tgid.x * 8;\n"
"    uint r  = tgid.y * 4 + sgid;\n"
"    if (r >= p.rows || b0 >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_blocks = cols / 32;\n"
"    uint row_bytes = n_blocks * 34;\n"
"    device const uchar *w_row = w_raw + (ulong)r * row_bytes;\n"
"    device const float *xb = x + (ulong)b0 * cols;\n"
"    uint o1 = (b0 + 1 < p.batch) ? (cols * 1) : 0;\n"
"    uint o2 = (b0 + 2 < p.batch) ? (cols * 2) : 0;\n"
"    uint o3 = (b0 + 3 < p.batch) ? (cols * 3) : 0;\n"
"    uint o4 = (b0 + 4 < p.batch) ? (cols * 4) : 0;\n"
"    uint o5 = (b0 + 5 < p.batch) ? (cols * 5) : 0;\n"
"    uint o6 = (b0 + 6 < p.batch) ? (cols * 6) : 0;\n"
"    uint o7 = (b0 + 7 < p.batch) ? (cols * 7) : 0;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        device const uchar *bp = w_row + blk * 34;\n"
"        ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"        float w = float(as_type<half>(d_bits)) * float(as_type<int8_t>(bp[2 + lane]));\n"
"        uint xi = blk * 32 + lane;\n"
"        a0 = fma(w, xb[xi],      a0);\n"
"        a1 = fma(w, xb[xi + o1], a1);\n"
"        a2 = fma(w, xb[xi + o2], a2);\n"
"        a3 = fma(w, xb[xi + o3], a3);\n"
"        a4 = fma(w, xb[xi + o4], a4);\n"
"        a5 = fma(w, xb[xi + o5], a5);\n"
"        a6 = fma(w, xb[xi + o6], a6);\n"
"        a7 = fma(w, xb[xi + o7], a7);\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    float s4 = simd_sum(a4), s5 = simd_sum(a5), s6 = simd_sum(a6), s7 = simd_sum(a7);\n"
"    if (lane == 0) {\n"
"        float bv = (p.has_bias != 0) ? bias[r] : 0.0f;\n"
"        out[(ulong)(b0 + 0) * p.rows + r] = s0 + bv;\n"
"        if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] = s1 + bv;\n"
"        if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] = s2 + bv;\n"
"        if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] = s3 + bv;\n"
"        if (b0 + 4 < p.batch) out[(ulong)(b0 + 4) * p.rows + r] = s4 + bv;\n"
"        if (b0 + 5 < p.batch) out[(ulong)(b0 + 5) * p.rows + r] = s5 + bv;\n"
"        if (b0 + 6 < p.batch) out[(ulong)(b0 + 6) * p.rows + r] = s6 + bv;\n"
"        if (b0 + 7 < p.batch) out[(ulong)(b0 + 7) * p.rows + r] = s7 + bv;\n"
"    }\n"
"}\n"
"\n"
"// 64x32 hardware simdgroup_half8x8 -> simdgroup_float8x8 Q8_0 GEMM (8 simdgroups = 256 threads, 8 KB TG mem)\n"
"// Reads weights ONCE for up to 32 batch tokens (covers all 22 LocDiT CFG tokens in 1 pass, 4x faster than 1-way!)\n"
"kernel void q8_0_matmul_mm64_h16(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b_base = tgid.x * 32;\n"
"    uint r_base = tgid.y * 64;\n"
"    if (r_base >= p.rows || b_base >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_blocks = cols / 32;\n"
"    uint row_bytes = n_blocks * 34;\n"
"    uint n_valid = min(32u, p.batch - b_base);\n"
"\n"
"    threadgroup half smem[4096]; // 8 KB: sa[2048] + sb[1024], reused as float[2048] on store\n"
"    threadgroup half *sa = smem;\n"
"    threadgroup half *sb = smem + 2048;\n"
"\n"
"    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    bool do_c1 = (n_valid > 8);\n"
"    bool do_c2 = (n_valid > 16);\n"
"    bool do_c3 = (n_valid > 24);\n"
"    uint n_load = do_c3 ? 32 : (do_c2 ? 24 : (do_c1 ? 16 : 8));\n"
"    uint a_row = sgid * 8;\n"
"    bool full_rows = (r_base + a_row + 8 <= p.rows);\n"
"    device const uchar *w_sg = w_raw + (ulong)(r_base + a_row) * row_bytes;\n"
"\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        uint blk_off = blk * 34;\n"
"        if (full_rows) {\n"
"            for (uint i = 0; i < 8; ++i) {\n"
"                device const uchar *bp = w_sg + (ulong)i * row_bytes + blk_off;\n"
"                float d = float(*(device const half *)bp);\n"
"                sa[(a_row + i) * 32 + lane] = half(d * float(as_type<int8_t>(bp[2 + lane])));\n"
"            }\n"
"        } else {\n"
"            for (uint i = 0; i < 8; ++i) {\n"
"                uint r = r_base + a_row + i;\n"
"                half wv = half(0.0f);\n"
"                if (r < p.rows) {\n"
"                    device const uchar *bp = w_raw + (ulong)r * row_bytes + blk_off;\n"
"                    float d = float(*(device const half *)bp);\n"
"                    wv = half(d * float(as_type<int8_t>(bp[2 + lane])));\n"
"                }\n"
"                sa[(a_row + i) * 32 + lane] = wv;\n"
"            }\n"
"        }\n"
"        uint x_col = blk * 32 + lane;\n"
"        for (uint n_loc = sgid; n_loc < n_load; n_loc += 8) {\n"
"            sb[n_loc * 32 + lane] = (n_loc < n_valid) ? half(x[(ulong)(b_base + n_loc) * cols + x_col]) : half(0.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint kk = 0; kk < 32; kk += 8) {\n"
"            simdgroup_half8x8 ma, mb;\n"
"            simdgroup_load(ma, sa + a_row * 32 + kk, 32);\n"
"            simdgroup_load(mb, sb + 0 * 32 + kk, 32, ulong2(0), true);\n"
"            simdgroup_multiply_accumulate(c0, ma, mb, c0);\n"
"            if (do_c1) {\n"
"                simdgroup_load(mb, sb + 8 * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c1, ma, mb, c1);\n"
"            }\n"
"            if (do_c2) {\n"
"                simdgroup_load(mb, sb + 16 * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c2, ma, mb, c2);\n"
"            }\n"
"            if (do_c3) {\n"
"                simdgroup_load(mb, sb + 24 * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c3, ma, mb, c3);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"\n"
"    threadgroup float *sc = (threadgroup float *)smem;\n"
"    simdgroup_store(c0, sc + a_row * 32 + 0, 32);\n"
"    if (do_c1) simdgroup_store(c1, sc + a_row * 32 + 8, 32);\n"
"    if (do_c2) simdgroup_store(c2, sc + a_row * 32 + 16, 32);\n"
"    if (do_c3) simdgroup_store(c3, sc + a_row * 32 + 24, 32);\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    if (lane < n_valid) {\n"
"        uint b = b_base + lane;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r_loc = a_row + i;\n"
"            uint r = r_base + r_loc;\n"
"            if (r < p.rows) {\n"
"                float val = sc[r_loc * 32 + lane];\n"
"                if (p.has_bias != 0) val += bias[r];\n"
"                out[(ulong)b * p.rows + r] = val;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"// Q4_K block: 144 bytes per 256 elements (d f16, dmin f16, scales[12], qs[128])\n"
"inline void get_scale_min_k4(uint j, device const uchar *q, thread uchar &sc, thread uchar &m) {\n"
"    if (j < 4) {\n"
"        sc = q[j] & 63;\n"
"        m  = q[j + 4] & 63;\n"
"    } else {\n"
"        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);\n"
"        m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);\n"
"    }\n"
"}\n"
"\n"
"kernel void q4_k_matmul(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint tid                  [[thread_index_in_threadgroup]]\n"
") {\n"
"    uint r = tgid.x;\n"
"    uint b = tgid.y;\n"
"    if (r >= p.rows || b >= p.batch) return;\n"
"    uint n_blocks = p.cols / 256;\n"
"    uint row_bytes = n_blocks * 144;\n"
"    device const uchar *w_row = w_raw + (ulong)r * row_bytes;\n"
"    device const float *x_row = x + (ulong)b * p.cols;\n"
"    float acc = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        device const uchar *bp = w_row + blk * 144;\n"
"        ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"        ushort m_bits = (ushort)bp[2] | ((ushort)bp[3] << 8);\n"
"        float d = float(as_type<half>(d_bits));\n"
"        float dmin = float(as_type<half>(m_bits));\n"
"        device const uchar *sc_ptr = bp + 4;\n"
"        device const uchar *qs = bp + 16;\n"
"        uint xbase = blk * 256;\n"
"        for (uint ch = 0; ch < 4; ++ch) {\n"
"            uchar sc0, m0, sc1, m1;\n"
"            get_scale_min_k4(ch * 2,     sc_ptr, sc0, m0);\n"
"            get_scale_min_k4(ch * 2 + 1, sc_ptr, sc1, m1);\n"
"            float d1 = d * float(sc0), min1 = dmin * float(m0);\n"
"            float d2 = d * float(sc1), min2 = dmin * float(m1);\n"
"            uchar byte = qs[ch * 32 + tid];\n"
"            float w0 = d1 * float(byte & 0x0Fu) - min1;\n"
"            float w1 = d2 * float(byte >> 4)    - min2;\n"
"            acc = fma(w0, x_row[xbase + ch * 64 + tid], fma(w1, x_row[xbase + ch * 64 + 32 + tid], acc));\n"
"        }\n"
"    }\n"
"    float sum = simd_sum(acc);\n"
"    if (tid == 0) {\n"
"        if (p.has_bias != 0) sum += bias[r];\n"
"        out[(ulong)b * p.rows + r] = sum;\n"
"    }\n"
"}\n"
"\n"
"// Batch=1 Q4_K MatVec: 4 rows per simdgroup, 2 simdgroups = 8 rows/TG, shared x load\n"
"kernel void q4_k_matvec_r4(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint r0 = (tgid.x * 2 + sgid) * 4;\n"
"    if (r0 >= p.rows) return;\n"
"    uint n_blocks = p.cols / 256;\n"
"    uint row_bytes = n_blocks * 144;\n"
"    device const uchar *w0 = w_raw + (ulong)r0 * row_bytes;\n"
"    device const uchar *w1 = w_raw + (ulong)min(r0 + 1, p.rows - 1) * row_bytes;\n"
"    device const uchar *w2 = w_raw + (ulong)min(r0 + 2, p.rows - 1) * row_bytes;\n"
"    device const uchar *w3 = w_raw + (ulong)min(r0 + 3, p.rows - 1) * row_bytes;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        uint bo = blk * 144;\n"
"        uint xbase = blk * 256;\n"
"        device const uchar *p0 = w0 + bo;\n"
"        device const uchar *p1 = w1 + bo;\n"
"        device const uchar *p2 = w2 + bo;\n"
"        device const uchar *p3 = w3 + bo;\n"
"        float d0 = float(*(device const half *)p0), dm0 = float(*(device const half *)(p0 + 2));\n"
"        float d1 = float(*(device const half *)p1), dm1 = float(*(device const half *)(p1 + 2));\n"
"        float d2 = float(*(device const half *)p2), dm2 = float(*(device const half *)(p2 + 2));\n"
"        float d3 = float(*(device const half *)p3), dm3 = float(*(device const half *)(p3 + 2));\n"
"        for (uint ch = 0; ch < 4; ++ch) {\n"
"            float xv0 = x[xbase + ch * 64 + lane];\n"
"            float xv1 = x[xbase + ch * 64 + 32 + lane];\n"
"            uint qo = 16 + ch * 32 + lane;\n"
"            uchar sc0, m0, sc1, m1;\n"
"            get_scale_min_k4(ch*2, p0+4, sc0, m0); get_scale_min_k4(ch*2+1, p0+4, sc1, m1);\n"
"            uchar b0 = p0[qo];\n"
"            a0 = fma(d0*float(sc0)*float(b0&15u) - dm0*float(m0), xv0, fma(d0*float(sc1)*float(b0>>4) - dm0*float(m1), xv1, a0));\n"
"            get_scale_min_k4(ch*2, p1+4, sc0, m0); get_scale_min_k4(ch*2+1, p1+4, sc1, m1);\n"
"            uchar b1 = p1[qo];\n"
"            a1 = fma(d1*float(sc0)*float(b1&15u) - dm1*float(m0), xv0, fma(d1*float(sc1)*float(b1>>4) - dm1*float(m1), xv1, a1));\n"
"            get_scale_min_k4(ch*2, p2+4, sc0, m0); get_scale_min_k4(ch*2+1, p2+4, sc1, m1);\n"
"            uchar b2 = p2[qo];\n"
"            a2 = fma(d2*float(sc0)*float(b2&15u) - dm2*float(m0), xv0, fma(d2*float(sc1)*float(b2>>4) - dm2*float(m1), xv1, a2));\n"
"            get_scale_min_k4(ch*2, p3+4, sc0, m0); get_scale_min_k4(ch*2+1, p3+4, sc1, m1);\n"
"            uchar b3 = p3[qo];\n"
"            a3 = fma(d3*float(sc0)*float(b3&15u) - dm3*float(m0), xv0, fma(d3*float(sc1)*float(b3>>4) - dm3*float(m1), xv1, a3));\n"
"        }\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        out[r0] = s0 + ((p.has_bias != 0) ? bias[r0] : 0.0f);\n"
"        if (r0 + 1 < p.rows) out[r0 + 1] = s1 + ((p.has_bias != 0) ? bias[r0 + 1] : 0.0f);\n"
"        if (r0 + 2 < p.rows) out[r0 + 2] = s2 + ((p.has_bias != 0) ? bias[r0 + 2] : 0.0f);\n"
"        if (r0 + 3 < p.rows) out[r0 + 3] = s3 + ((p.has_bias != 0) ? bias[r0 + 3] : 0.0f);\n"
"    }\n"
"}\n"
"\n"
"// 4-way scalar batched Q4_K GEMM (2..4 tokens)\n"
"kernel void q4_k_matmul_b4(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b0 = tgid.x * 4;\n"
"    uint r  = tgid.y * 4 + sgid;\n"
"    if (r >= p.rows || b0 >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_blocks = cols / 256;\n"
"    uint row_bytes = n_blocks * 144;\n"
"    device const uchar *w_row = w_raw + (ulong)r * row_bytes;\n"
"    device const float *xb = x + (ulong)b0 * cols;\n"
"    uint o1 = (b0 + 1 < p.batch) ? cols : 0;\n"
"    uint o2 = (b0 + 2 < p.batch) ? (cols * 2) : 0;\n"
"    uint o3 = (b0 + 3 < p.batch) ? (cols * 3) : 0;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        device const uchar *bp = w_row + blk * 144;\n"
"        ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"        ushort m_bits = (ushort)bp[2] | ((ushort)bp[3] << 8);\n"
"        float d = float(as_type<half>(d_bits));\n"
"        float dmin = float(as_type<half>(m_bits));\n"
"        device const uchar *sc_ptr = bp + 4;\n"
"        device const uchar *qs = bp + 16;\n"
"        uint xbase = blk * 256;\n"
"        for (uint ch = 0; ch < 4; ++ch) {\n"
"            uchar sc0, m0, sc1, m1;\n"
"            get_scale_min_k4(ch * 2,     sc_ptr, sc0, m0);\n"
"            get_scale_min_k4(ch * 2 + 1, sc_ptr, sc1, m1);\n"
"            float d1 = d * float(sc0), min1 = dmin * float(m0);\n"
"            float d2 = d * float(sc1), min2 = dmin * float(m1);\n"
"            uchar byte = qs[ch * 32 + lane];\n"
"            float w0 = d1 * float(byte & 0x0Fu) - min1;\n"
"            float w1 = d2 * float(byte >> 4)    - min2;\n"
"            uint i0 = xbase + ch * 64 + lane;\n"
"            uint i1 = i0 + 32;\n"
"            a0 = fma(w0, xb[i0],      fma(w1, xb[i1],      a0));\n"
"            a1 = fma(w0, xb[i0 + o1], fma(w1, xb[i1 + o1], a1));\n"
"            a2 = fma(w0, xb[i0 + o2], fma(w1, xb[i1 + o2], a2));\n"
"            a3 = fma(w0, xb[i0 + o3], fma(w1, xb[i1 + o3], a3));\n"
"        }\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        float bv = (p.has_bias != 0) ? bias[r] : 0.0f;\n"
"        out[(ulong)b0 * p.rows + r] = s0 + bv;\n"
"        if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] = s1 + bv;\n"
"        if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] = s2 + bv;\n"
"        if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] = s3 + bv;\n"
"    }\n"
"}\n"
"\n"
"// 8-way scalar batched Q4_K GEMM (5..8 tokens, e.g. LocEnc batch=5 in 1 pass)\n"
"kernel void q4_k_matmul_b8(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b0 = tgid.x * 8;\n"
"    uint r  = tgid.y * 4 + sgid;\n"
"    if (r >= p.rows || b0 >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_blocks = cols / 256;\n"
"    uint row_bytes = n_blocks * 144;\n"
"    device const uchar *w_row = w_raw + (ulong)r * row_bytes;\n"
"    device const float *xb = x + (ulong)b0 * cols;\n"
"    uint o1 = (b0 + 1 < p.batch) ? (cols * 1) : 0;\n"
"    uint o2 = (b0 + 2 < p.batch) ? (cols * 2) : 0;\n"
"    uint o3 = (b0 + 3 < p.batch) ? (cols * 3) : 0;\n"
"    uint o4 = (b0 + 4 < p.batch) ? (cols * 4) : 0;\n"
"    uint o5 = (b0 + 5 < p.batch) ? (cols * 5) : 0;\n"
"    uint o6 = (b0 + 6 < p.batch) ? (cols * 6) : 0;\n"
"    uint o7 = (b0 + 7 < p.batch) ? (cols * 7) : 0;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        device const uchar *bp = w_row + blk * 144;\n"
"        ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"        ushort m_bits = (ushort)bp[2] | ((ushort)bp[3] << 8);\n"
"        float d = float(as_type<half>(d_bits));\n"
"        float dmin = float(as_type<half>(m_bits));\n"
"        device const uchar *sc_ptr = bp + 4;\n"
"        device const uchar *qs = bp + 16;\n"
"        uint xbase = blk * 256;\n"
"        for (uint ch = 0; ch < 4; ++ch) {\n"
"            uchar sc0, m0, sc1, m1;\n"
"            get_scale_min_k4(ch * 2,     sc_ptr, sc0, m0);\n"
"            get_scale_min_k4(ch * 2 + 1, sc_ptr, sc1, m1);\n"
"            float d1 = d * float(sc0), min1 = dmin * float(m0);\n"
"            float d2 = d * float(sc1), min2 = dmin * float(m1);\n"
"            uchar byte = qs[ch * 32 + lane];\n"
"            float w0 = d1 * float(byte & 0x0Fu) - min1;\n"
"            float w1 = d2 * float(byte >> 4)    - min2;\n"
"            uint i0 = xbase + ch * 64 + lane;\n"
"            uint i1 = i0 + 32;\n"
"            a0 = fma(w0, xb[i0],      fma(w1, xb[i1],      a0));\n"
"            a1 = fma(w0, xb[i0 + o1], fma(w1, xb[i1 + o1], a1));\n"
"            a2 = fma(w0, xb[i0 + o2], fma(w1, xb[i1 + o2], a2));\n"
"            a3 = fma(w0, xb[i0 + o3], fma(w1, xb[i1 + o3], a3));\n"
"            a4 = fma(w0, xb[i0 + o4], fma(w1, xb[i1 + o4], a4));\n"
"            a5 = fma(w0, xb[i0 + o5], fma(w1, xb[i1 + o5], a5));\n"
"            a6 = fma(w0, xb[i0 + o6], fma(w1, xb[i1 + o6], a6));\n"
"            a7 = fma(w0, xb[i0 + o7], fma(w1, xb[i1 + o7], a7));\n"
"        }\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    float s4 = simd_sum(a4), s5 = simd_sum(a5), s6 = simd_sum(a6), s7 = simd_sum(a7);\n"
"    if (lane == 0) {\n"
"        float bv = (p.has_bias != 0) ? bias[r] : 0.0f;\n"
"        out[(ulong)(b0 + 0) * p.rows + r] = s0 + bv;\n"
"        if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] = s1 + bv;\n"
"        if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] = s2 + bv;\n"
"        if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] = s3 + bv;\n"
"        if (b0 + 4 < p.batch) out[(ulong)(b0 + 4) * p.rows + r] = s4 + bv;\n"
"        if (b0 + 5 < p.batch) out[(ulong)(b0 + 5) * p.rows + r] = s5 + bv;\n"
"        if (b0 + 6 < p.batch) out[(ulong)(b0 + 6) * p.rows + r] = s6 + bv;\n"
"        if (b0 + 7 < p.batch) out[(ulong)(b0 + 7) * p.rows + r] = s7 + bv;\n"
"    }\n"
"}\n"
"\n"
"// 64x32 hardware simdgroup_half8x8 -> simdgroup_float8x8 Q4_K GEMM (8 simdgroups = 256 threads, 8 KB TG mem)\n"
"kernel void q4_k_matmul_mm64_h16(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b_base = tgid.x * 32;\n"
"    uint r_base = tgid.y * 64;\n"
"    if (r_base >= p.rows || b_base >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_blocks = cols / 256;\n"
"    uint row_bytes = n_blocks * 144;\n"
"    uint n_valid = min(32u, p.batch - b_base);\n"
"\n"
"    threadgroup half smem[4096]; // 8 KB: sa[2048] + sb[1024], reused as float[2048] on store\n"
"    threadgroup half *sa = smem;\n"
"    threadgroup half *sb = smem + 2048;\n"
"\n"
"    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    bool do_c1 = (n_valid > 8);\n"
"    bool do_c2 = (n_valid > 16);\n"
"    bool do_c3 = (n_valid > 24);\n"
"    uint n_load = do_c3 ? 32 : (do_c2 ? 24 : (do_c1 ? 16 : 8));\n"
"    uint a_row = sgid * 8;\n"
"    bool full_rows = (r_base + a_row + 8 <= p.rows);\n"
"    device const uchar *w_sg = w_raw + (ulong)(r_base + a_row) * row_bytes;\n"
"\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        uint blk_off = blk * 144;\n"
"        uint xbase = blk * 256;\n"
"        for (uint ch = 0; ch < 4; ++ch) {\n"
"            for (uint half_ch = 0; half_ch < 2; ++half_ch) {\n"
"                uint k_off = xbase + ch * 64 + half_ch * 32;\n"
"                if (full_rows) {\n"
"                    for (uint i = 0; i < 8; ++i) {\n"
"                        device const uchar *bp = w_sg + (ulong)i * row_bytes + blk_off;\n"
"                        float d    = float(*(device const half *)bp);\n"
"                        float dmin = float(*(device const half *)(bp + 2));\n"
"                        uchar sc, mn;\n"
"                        get_scale_min_k4(ch * 2 + half_ch, bp + 4, sc, mn);\n"
"                        uchar byte = bp[16 + ch * 32 + lane];\n"
"                        uint q = (half_ch == 0) ? (byte & 0x0Fu) : (byte >> 4);\n"
"                        sa[(a_row + i) * 32 + lane] = half((d * float(sc)) * float(q) - (dmin * float(mn)));\n"
"                    }\n"
"                } else {\n"
"                    for (uint i = 0; i < 8; ++i) {\n"
"                        uint r = r_base + a_row + i;\n"
"                        half wv = half(0.0f);\n"
"                        if (r < p.rows) {\n"
"                            device const uchar *bp = w_raw + (ulong)r * row_bytes + blk_off;\n"
"                            float d    = float(*(device const half *)bp);\n"
"                            float dmin = float(*(device const half *)(bp + 2));\n"
"                            uchar sc, mn;\n"
"                            get_scale_min_k4(ch * 2 + half_ch, bp + 4, sc, mn);\n"
"                            uchar byte = bp[16 + ch * 32 + lane];\n"
"                            uint q = (half_ch == 0) ? (byte & 0x0Fu) : (byte >> 4);\n"
"                            wv = half((d * float(sc)) * float(q) - (dmin * float(mn)));\n"
"                        }\n"
"                        sa[(a_row + i) * 32 + lane] = wv;\n"
"                    }\n"
"                }\n"
"                uint x_col = k_off + lane;\n"
"                for (uint n_loc = sgid; n_loc < n_load; n_loc += 8) {\n"
"                    sb[n_loc * 32 + lane] = (n_loc < n_valid) ? half(x[(ulong)(b_base + n_loc) * cols + x_col]) : half(0.0f);\n"
"                }\n"
"                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"                for (uint kk = 0; kk < 32; kk += 8) {\n"
"                    simdgroup_half8x8 ma, mb;\n"
"                    simdgroup_load(ma, sa + a_row * 32 + kk, 32);\n"
"                    simdgroup_load(mb, sb + 0 * 32 + kk, 32, ulong2(0), true);\n"
"                    simdgroup_multiply_accumulate(c0, ma, mb, c0);\n"
"                    if (do_c1) {\n"
"                        simdgroup_load(mb, sb + 8 * 32 + kk, 32, ulong2(0), true);\n"
"                        simdgroup_multiply_accumulate(c1, ma, mb, c1);\n"
"                    }\n"
"                    if (do_c2) {\n"
"                        simdgroup_load(mb, sb + 16 * 32 + kk, 32, ulong2(0), true);\n"
"                        simdgroup_multiply_accumulate(c2, ma, mb, c2);\n"
"                    }\n"
"                    if (do_c3) {\n"
"                        simdgroup_load(mb, sb + 24 * 32 + kk, 32, ulong2(0), true);\n"
"                        simdgroup_multiply_accumulate(c3, ma, mb, c3);\n"
"                    }\n"
"                }\n"
"                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    threadgroup float *sc = (threadgroup float *)smem;\n"
"    simdgroup_store(c0, sc + a_row * 32 + 0, 32);\n"
"    if (do_c1) simdgroup_store(c1, sc + a_row * 32 + 8, 32);\n"
"    if (do_c2) simdgroup_store(c2, sc + a_row * 32 + 16, 32);\n"
"    if (do_c3) simdgroup_store(c3, sc + a_row * 32 + 24, 32);\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    if (lane < n_valid) {\n"
"        uint b = b_base + lane;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r_loc = a_row + i;\n"
"            uint r = r_base + r_loc;\n"
"            if (r < p.rows) {\n"
"                float val = sc[r_loc * 32 + lane];\n"
"                if (p.has_bias != 0) val += bias[r];\n"
"                out[(ulong)b * p.rows + r] = val;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"// ==================== Q4_0 (GGUF type 2: 18 bytes / 32 elems: f16 d + qs[16]) ====================\n"
"kernel void q4_0_matmul(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint tid                  [[thread_index_in_threadgroup]]\n"
") {\n"
"    uint r = tgid.x;\n"
"    uint b = tgid.y;\n"
"    if (r >= p.rows || b >= p.batch) return;\n"
"    uint n_blocks = p.cols / 32;\n"
"    uint row_bytes = n_blocks * 18;\n"
"    device const uchar *w_row = w_raw + (ulong)r * row_bytes;\n"
"    device const float *x_row = x + (ulong)b * p.cols;\n"
"    uint j = tid & 15;\n"
"    float acc = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        device const uchar *bp = w_row + blk * 18;\n"
"        ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"        float d = float(as_type<half>(d_bits));\n"
"        uchar byte = bp[2 + j];\n"
"        int q = (tid < 16) ? (int(byte & 0x0Fu) - 8) : (int(byte >> 4) - 8);\n"
"        acc = fma(d * float(q), x_row[blk * 32 + tid], acc);\n"
"    }\n"
"    float sum = simd_sum(acc);\n"
"    if (tid == 0) {\n"
"        if (p.has_bias != 0) sum += bias[r];\n"
"        out[(ulong)b * p.rows + r] = sum;\n"
"    }\n"
"}\n"
"\n"
"kernel void q4_0_matvec_r4(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint r0 = (tgid.x * 2 + sgid) * 4;\n"
"    if (r0 >= p.rows) return;\n"
"    uint n_blocks = p.cols / 32;\n"
"    uint row_bytes = n_blocks * 18;\n"
"    device const uchar *w0 = w_raw + (ulong)r0 * row_bytes;\n"
"    device const uchar *w1 = w_raw + (ulong)min(r0 + 1, p.rows - 1) * row_bytes;\n"
"    device const uchar *w2 = w_raw + (ulong)min(r0 + 2, p.rows - 1) * row_bytes;\n"
"    device const uchar *w3 = w_raw + (ulong)min(r0 + 3, p.rows - 1) * row_bytes;\n"
"    uint j = lane & 15;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        uint bo = blk * 18;\n"
"        float xv = x[blk * 32 + lane];\n"
"        device const uchar *p0 = w0 + bo, *p1 = w1 + bo, *p2 = w2 + bo, *p3 = w3 + bo;\n"
"        uchar b0 = p0[2 + j], b1 = p1[2 + j], b2 = p2[2 + j], b3 = p3[2 + j];\n"
"        int q0 = (lane < 16) ? (int(b0 & 0x0Fu) - 8) : (int(b0 >> 4) - 8);\n"
"        int q1 = (lane < 16) ? (int(b1 & 0x0Fu) - 8) : (int(b1 >> 4) - 8);\n"
"        int q2 = (lane < 16) ? (int(b2 & 0x0Fu) - 8) : (int(b2 >> 4) - 8);\n"
"        int q3 = (lane < 16) ? (int(b3 & 0x0Fu) - 8) : (int(b3 >> 4) - 8);\n"
"        a0 = fma(float(*(device const half *)p0) * float(q0), xv, a0);\n"
"        a1 = fma(float(*(device const half *)p1) * float(q1), xv, a1);\n"
"        a2 = fma(float(*(device const half *)p2) * float(q2), xv, a2);\n"
"        a3 = fma(float(*(device const half *)p3) * float(q3), xv, a3);\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        out[r0] = s0 + ((p.has_bias != 0) ? bias[r0] : 0.0f);\n"
"        if (r0 + 1 < p.rows) out[r0 + 1] = s1 + ((p.has_bias != 0) ? bias[r0 + 1] : 0.0f);\n"
"        if (r0 + 2 < p.rows) out[r0 + 2] = s2 + ((p.has_bias != 0) ? bias[r0 + 2] : 0.0f);\n"
"        if (r0 + 3 < p.rows) out[r0 + 3] = s3 + ((p.has_bias != 0) ? bias[r0 + 3] : 0.0f);\n"
"    }\n"
"}\n"
"\n"
"kernel void q4_0_matmul_b4(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b0 = tgid.x * 4;\n"
"    uint r  = tgid.y * 4 + sgid;\n"
"    if (r >= p.rows || b0 >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_blocks = cols / 32;\n"
"    uint row_bytes = n_blocks * 18;\n"
"    device const uchar *w_row = w_raw + (ulong)r * row_bytes;\n"
"    device const float *xb = x + (ulong)b0 * cols;\n"
"    uint o1 = (b0 + 1 < p.batch) ? cols : 0;\n"
"    uint o2 = (b0 + 2 < p.batch) ? (cols * 2) : 0;\n"
"    uint o3 = (b0 + 3 < p.batch) ? (cols * 3) : 0;\n"
"    uint j = lane & 15;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        device const uchar *bp = w_row + blk * 18;\n"
"        ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"        uchar byte = bp[2 + j];\n"
"        int q = (lane < 16) ? (int(byte & 0x0Fu) - 8) : (int(byte >> 4) - 8);\n"
"        float w = float(as_type<half>(d_bits)) * float(q);\n"
"        uint xi = blk * 32 + lane;\n"
"        a0 = fma(w, xb[xi],      a0);\n"
"        a1 = fma(w, xb[xi + o1], a1);\n"
"        a2 = fma(w, xb[xi + o2], a2);\n"
"        a3 = fma(w, xb[xi + o3], a3);\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        float bv = (p.has_bias != 0) ? bias[r] : 0.0f;\n"
"        out[(ulong)b0 * p.rows + r] = s0 + bv;\n"
"        if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] = s1 + bv;\n"
"        if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] = s2 + bv;\n"
"        if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] = s3 + bv;\n"
"    }\n"
"}\n"
"\n"
"kernel void q4_0_matmul_mm64_h16(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b_base = tgid.x * 32;\n"
"    uint r_base = tgid.y * 64;\n"
"    if (r_base >= p.rows || b_base >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_blocks = cols / 32;\n"
"    uint row_bytes = n_blocks * 18;\n"
"    uint n_valid = min(32u, p.batch - b_base);\n"
"    threadgroup half smem[4096];\n"
"    threadgroup half *sa = smem;\n"
"    threadgroup half *sb = smem + 2048;\n"
"    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    bool do_c1 = (n_valid > 8), do_c2 = (n_valid > 16), do_c3 = (n_valid > 24);\n"
"    uint n_load = do_c3 ? 32 : (do_c2 ? 24 : (do_c1 ? 16 : 8));\n"
"    uint a_row = sgid * 8;\n"
"    uint j = lane & 15;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        uint blk_off = blk * 18;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r = r_base + a_row + i;\n"
"            half wv = half(0.0f);\n"
"            if (r < p.rows) {\n"
"                device const uchar *bp = w_raw + (ulong)r * row_bytes + blk_off;\n"
"                float d = float(*(device const half *)bp);\n"
"                uchar byte = bp[2 + j];\n"
"                int q = (lane < 16) ? (int(byte & 0x0Fu) - 8) : (int(byte >> 4) - 8);\n"
"                wv = half(d * float(q));\n"
"            }\n"
"            sa[(a_row + i) * 32 + lane] = wv;\n"
"        }\n"
"        uint x_col = blk * 32 + lane;\n"
"        for (uint n_loc = sgid; n_loc < n_load; n_loc += 8) {\n"
"            sb[n_loc * 32 + lane] = (n_loc < n_valid) ? half(x[(ulong)(b_base + n_loc) * cols + x_col]) : half(0.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint kk = 0; kk < 32; kk += 8) {\n"
"            simdgroup_half8x8 ma, mb;\n"
"            simdgroup_load(ma, sa + a_row * 32 + kk, 32);\n"
"            simdgroup_load(mb, sb + 0 * 32 + kk, 32, ulong2(0), true);\n"
"            simdgroup_multiply_accumulate(c0, ma, mb, c0);\n"
"            if (do_c1) { simdgroup_load(mb, sb + 8 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c1, ma, mb, c1); }\n"
"            if (do_c2) { simdgroup_load(mb, sb + 16 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c2, ma, mb, c2); }\n"
"            if (do_c3) { simdgroup_load(mb, sb + 24 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c3, ma, mb, c3); }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    threadgroup float *sc = (threadgroup float *)smem;\n"
"    simdgroup_store(c0, sc + a_row * 32 + 0, 32);\n"
"    if (do_c1) simdgroup_store(c1, sc + a_row * 32 + 8, 32);\n"
"    if (do_c2) simdgroup_store(c2, sc + a_row * 32 + 16, 32);\n"
"    if (do_c3) simdgroup_store(c3, sc + a_row * 32 + 24, 32);\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (lane < n_valid) {\n"
"        uint b = b_base + lane;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r_loc = a_row + i;\n"
"            uint r = r_base + r_loc;\n"
"            if (r < p.rows) {\n"
"                float val = sc[r_loc * 32 + lane];\n"
"                if (p.has_bias != 0) val += bias[r];\n"
"                out[(ulong)b * p.rows + r] = val;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"// ==================== Q5_0 (GGUF type 6: 22 bytes / 32 elems: f16 d + qh[4] + qs[16]) ====================\n"
"inline int decode_q5_0_lane(device const uchar *bp, uint lane) {\n"
"    uint qh = (uint)bp[2] | ((uint)bp[3] << 8) | ((uint)bp[4] << 16) | ((uint)bp[5] << 24);\n"
"    uchar byte = bp[6 + (lane & 15)];\n"
"    uint nib = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);\n"
"    uint hi  = ((qh >> lane) & 1u) << 4;\n"
"    return int(nib | hi) - 16;\n"
"}\n"
"\n"
"kernel void q5_0_matmul(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint tid                  [[thread_index_in_threadgroup]]\n"
") {\n"
"    uint r = tgid.x;\n"
"    uint b = tgid.y;\n"
"    if (r >= p.rows || b >= p.batch) return;\n"
"    uint n_blocks = p.cols / 32;\n"
"    uint row_bytes = n_blocks * 22;\n"
"    device const uchar *w_row = w_raw + (ulong)r * row_bytes;\n"
"    device const float *x_row = x + (ulong)b * p.cols;\n"
"    float acc = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        device const uchar *bp = w_row + blk * 22;\n"
"        ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"        float d = float(as_type<half>(d_bits));\n"
"        acc = fma(d * float(decode_q5_0_lane(bp, tid)), x_row[blk * 32 + tid], acc);\n"
"    }\n"
"    float sum = simd_sum(acc);\n"
"    if (tid == 0) {\n"
"        if (p.has_bias != 0) sum += bias[r];\n"
"        out[(ulong)b * p.rows + r] = sum;\n"
"    }\n"
"}\n"
"\n"
"kernel void q5_0_matvec_r4(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint r0 = (tgid.x * 2 + sgid) * 4;\n"
"    if (r0 >= p.rows) return;\n"
"    uint n_blocks = p.cols / 32;\n"
"    uint row_bytes = n_blocks * 22;\n"
"    device const uchar *w0 = w_raw + (ulong)r0 * row_bytes;\n"
"    device const uchar *w1 = w_raw + (ulong)min(r0 + 1, p.rows - 1) * row_bytes;\n"
"    device const uchar *w2 = w_raw + (ulong)min(r0 + 2, p.rows - 1) * row_bytes;\n"
"    device const uchar *w3 = w_raw + (ulong)min(r0 + 3, p.rows - 1) * row_bytes;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        uint bo = blk * 22;\n"
"        float xv = x[blk * 32 + lane];\n"
"        device const uchar *p0 = w0 + bo, *p1 = w1 + bo, *p2 = w2 + bo, *p3 = w3 + bo;\n"
"        a0 = fma(float(*(device const half *)p0) * float(decode_q5_0_lane(p0, lane)), xv, a0);\n"
"        a1 = fma(float(*(device const half *)p1) * float(decode_q5_0_lane(p1, lane)), xv, a1);\n"
"        a2 = fma(float(*(device const half *)p2) * float(decode_q5_0_lane(p2, lane)), xv, a2);\n"
"        a3 = fma(float(*(device const half *)p3) * float(decode_q5_0_lane(p3, lane)), xv, a3);\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        out[r0] = s0 + ((p.has_bias != 0) ? bias[r0] : 0.0f);\n"
"        if (r0 + 1 < p.rows) out[r0 + 1] = s1 + ((p.has_bias != 0) ? bias[r0 + 1] : 0.0f);\n"
"        if (r0 + 2 < p.rows) out[r0 + 2] = s2 + ((p.has_bias != 0) ? bias[r0 + 2] : 0.0f);\n"
"        if (r0 + 3 < p.rows) out[r0 + 3] = s3 + ((p.has_bias != 0) ? bias[r0 + 3] : 0.0f);\n"
"    }\n"
"}\n"
"\n"
"kernel void q5_0_matmul_b4(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b0 = tgid.x * 4;\n"
"    uint r  = tgid.y * 4 + sgid;\n"
"    if (r >= p.rows || b0 >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_blocks = cols / 32;\n"
"    uint row_bytes = n_blocks * 22;\n"
"    device const uchar *w_row = w_raw + (ulong)r * row_bytes;\n"
"    device const float *xb = x + (ulong)b0 * cols;\n"
"    uint o1 = (b0 + 1 < p.batch) ? cols : 0;\n"
"    uint o2 = (b0 + 2 < p.batch) ? (cols * 2) : 0;\n"
"    uint o3 = (b0 + 3 < p.batch) ? (cols * 3) : 0;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        device const uchar *bp = w_row + blk * 22;\n"
"        ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8);\n"
"        float w = float(as_type<half>(d_bits)) * float(decode_q5_0_lane(bp, lane));\n"
"        uint xi = blk * 32 + lane;\n"
"        a0 = fma(w, xb[xi],      a0);\n"
"        a1 = fma(w, xb[xi + o1], a1);\n"
"        a2 = fma(w, xb[xi + o2], a2);\n"
"        a3 = fma(w, xb[xi + o3], a3);\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        float bv = (p.has_bias != 0) ? bias[r] : 0.0f;\n"
"        out[(ulong)b0 * p.rows + r] = s0 + bv;\n"
"        if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] = s1 + bv;\n"
"        if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] = s2 + bv;\n"
"        if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] = s3 + bv;\n"
"    }\n"
"}\n"
"\n"
"kernel void q5_0_matmul_mm64_h16(\n"
"    device const uchar *w_raw [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant MatmulParams &p  [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b_base = tgid.x * 32;\n"
"    uint r_base = tgid.y * 64;\n"
"    if (r_base >= p.rows || b_base >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_blocks = cols / 32;\n"
"    uint row_bytes = n_blocks * 22;\n"
"    uint n_valid = min(32u, p.batch - b_base);\n"
"    threadgroup half smem[4096];\n"
"    threadgroup half *sa = smem;\n"
"    threadgroup half *sb = smem + 2048;\n"
"    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    bool do_c1 = (n_valid > 8), do_c2 = (n_valid > 16), do_c3 = (n_valid > 24);\n"
"    uint n_load = do_c3 ? 32 : (do_c2 ? 24 : (do_c1 ? 16 : 8));\n"
"    uint a_row = sgid * 8;\n"
"    for (uint blk = 0; blk < n_blocks; ++blk) {\n"
"        uint blk_off = blk * 22;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r = r_base + a_row + i;\n"
"            half wv = half(0.0f);\n"
"            if (r < p.rows) {\n"
"                device const uchar *bp = w_raw + (ulong)r * row_bytes + blk_off;\n"
"                float d = float(*(device const half *)bp);\n"
"                wv = half(d * float(decode_q5_0_lane(bp, lane)));\n"
"            }\n"
"            sa[(a_row + i) * 32 + lane] = wv;\n"
"        }\n"
"        uint x_col = blk * 32 + lane;\n"
"        for (uint n_loc = sgid; n_loc < n_load; n_loc += 8) {\n"
"            sb[n_loc * 32 + lane] = (n_loc < n_valid) ? half(x[(ulong)(b_base + n_loc) * cols + x_col]) : half(0.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint kk = 0; kk < 32; kk += 8) {\n"
"            simdgroup_half8x8 ma, mb;\n"
"            simdgroup_load(ma, sa + a_row * 32 + kk, 32);\n"
"            simdgroup_load(mb, sb + 0 * 32 + kk, 32, ulong2(0), true);\n"
"            simdgroup_multiply_accumulate(c0, ma, mb, c0);\n"
"            if (do_c1) { simdgroup_load(mb, sb + 8 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c1, ma, mb, c1); }\n"
"            if (do_c2) { simdgroup_load(mb, sb + 16 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c2, ma, mb, c2); }\n"
"            if (do_c3) { simdgroup_load(mb, sb + 24 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c3, ma, mb, c3); }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    threadgroup float *sc = (threadgroup float *)smem;\n"
"    simdgroup_store(c0, sc + a_row * 32 + 0, 32);\n"
"    if (do_c1) simdgroup_store(c1, sc + a_row * 32 + 8, 32);\n"
"    if (do_c2) simdgroup_store(c2, sc + a_row * 32 + 16, 32);\n"
"    if (do_c3) simdgroup_store(c3, sc + a_row * 32 + 24, 32);\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (lane < n_valid) {\n"
"        uint b = b_base + lane;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r_loc = a_row + i;\n"
"            uint r = r_base + r_loc;\n"
"            if (r < p.rows) {\n"
"                float val = sc[r_loc * 32 + lane];\n"
"                if (p.has_bias != 0) val += bias[r];\n"
"                out[(ulong)b * p.rows + r] = val;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"// ==================== TZF INT4 (TinyASR Zipformer2 grouped INT4) ====================\n"
"struct TzfInt4Params {\n"
"    uint rows;\n"
"    uint cols;\n"
"    uint batch;\n"
"    uint group;\n"
"    uint row_padded;\n"
"    uint scale_is_f16;\n"
"    uint has_bias;\n"
"};\n"
"\n"
"inline float read_tzf_scale(device const uchar *scale_buf, ulong sc_idx, uint scale_is_f16) {\n"
"    if (scale_is_f16 != 0) {\n"
"        device const uchar *sp = scale_buf + sc_idx * 2;\n"
"        ushort bits = (ushort)sp[0] | ((ushort)sp[1] << 8);\n"
"        return float(as_type<half>(bits));\n"
"    } else {\n"
"        device const uchar *sp = scale_buf + sc_idx * 4;\n"
"        uint bits = (uint)sp[0] | ((uint)sp[1] << 8) | ((uint)sp[2] << 16) | ((uint)sp[3] << 24);\n"
"        return as_type<float>(bits);\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_int4_matmul(\n"
"    device const uchar *raw_buf   [[buffer(0)]],\n"
"    device const uchar *scale_buf [[buffer(1)]],\n"
"    device const float *x         [[buffer(2)]],\n"
"    device const float *bias      [[buffer(3)]],\n"
"    device float *out             [[buffer(4)]],\n"
"    constant TzfInt4Params &p     [[buffer(5)]],\n"
"    uint3 tgid                    [[threadgroup_position_in_grid]],\n"
"    uint lane                     [[thread_index_in_simdgroup]]\n"
") {\n"
"    uint r = tgid.x;\n"
"    uint b = tgid.y;\n"
"    if (r >= p.rows || b >= p.batch) return;\n"
"    uint gpr = p.row_padded / p.group;\n"
"    device const float *x_row = x + (ulong)b * p.cols;\n"
"    float acc = 0.0f;\n"
"    for (uint c = lane; c < p.cols; c += 32) {\n"
"        ulong idx = (ulong)r * p.row_padded + c;\n"
"        uchar byte = raw_buf[idx >> 1];\n"
"        uint nib = ((idx & 1) == 0) ? (byte & 0x0Fu) : (byte >> 4);\n"
"        float sc = read_tzf_scale(scale_buf, (ulong)r * gpr + (c / p.group), p.scale_is_f16);\n"
"        acc = fma(float(int(nib) - 8) * sc, x_row[c], acc);\n"
"    }\n"
"    float sum = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        if (p.has_bias != 0) sum += bias[r];\n"
"        out[(ulong)b * p.rows + r] = sum;\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_int4_matmul_b4(\n"
"    device const uchar *raw_buf   [[buffer(0)]],\n"
"    device const uchar *scale_buf [[buffer(1)]],\n"
"    device const float *x         [[buffer(2)]],\n"
"    device const float *bias      [[buffer(3)]],\n"
"    device float *out             [[buffer(4)]],\n"
"    constant TzfInt4Params &p     [[buffer(5)]],\n"
"    uint3 tgid                    [[threadgroup_position_in_grid]],\n"
"    uint lane                     [[thread_index_in_simdgroup]],\n"
"    uint sgid                     [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b0 = tgid.x * 4;\n"
"    uint r  = tgid.y * 4 + sgid;\n"
"    if (r >= p.rows || b0 >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint gpr = p.row_padded / p.group;\n"
"    device const float *xb = x + (ulong)b0 * cols;\n"
"    uint o1 = (b0 + 1 < p.batch) ? cols : 0;\n"
"    uint o2 = (b0 + 2 < p.batch) ? (cols * 2) : 0;\n"
"    uint o3 = (b0 + 3 < p.batch) ? (cols * 3) : 0;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint c = lane; c < cols; c += 32) {\n"
"        ulong idx = (ulong)r * p.row_padded + c;\n"
"        uchar byte = raw_buf[idx >> 1];\n"
"        uint nib = ((idx & 1) == 0) ? (byte & 0x0Fu) : (byte >> 4);\n"
"        float sc = read_tzf_scale(scale_buf, (ulong)r * gpr + (c / p.group), p.scale_is_f16);\n"
"        float w = float(int(nib) - 8) * sc;\n"
"        a0 = fma(w, xb[c],      a0);\n"
"        a1 = fma(w, xb[c + o1], a1);\n"
"        a2 = fma(w, xb[c + o2], a2);\n"
"        a3 = fma(w, xb[c + o3], a3);\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        float bv = (p.has_bias != 0) ? bias[r] : 0.0f;\n"
"        out[(ulong)b0 * p.rows + r] = s0 + bv;\n"
"        if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] = s1 + bv;\n"
"        if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] = s2 + bv;\n"
"        if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] = s3 + bv;\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_int4_matmul_mm64_h16(\n"
"    device const uchar *raw_buf   [[buffer(0)]],\n"
"    device const uchar *scale_buf [[buffer(1)]],\n"
"    device const float *x         [[buffer(2)]],\n"
"    device const float *bias      [[buffer(3)]],\n"
"    device float *out             [[buffer(4)]],\n"
"    constant TzfInt4Params &p     [[buffer(5)]],\n"
"    uint3 tgid                    [[threadgroup_position_in_grid]],\n"
"    uint lane                     [[thread_index_in_simdgroup]],\n"
"    uint sgid                     [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b_base = tgid.x * 32;\n"
"    uint r_base = tgid.y * 64;\n"
"    if (r_base >= p.rows || b_base >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_kblocks = (cols + 31) / 32;\n"
"    uint gpr = p.row_padded / p.group;\n"
"    uint n_valid = min(32u, p.batch - b_base);\n"
"    threadgroup half smem[4096];\n"
"    threadgroup half *sa = smem;\n"
"    threadgroup half *sb = smem + 2048;\n"
"    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    bool do_c1 = (n_valid > 8), do_c2 = (n_valid > 16), do_c3 = (n_valid > 24);\n"
"    uint n_load = do_c3 ? 32 : (do_c2 ? 24 : (do_c1 ? 16 : 8));\n"
"    uint a_row = sgid * 8;\n"
"    for (uint kb = 0; kb < n_kblocks; ++kb) {\n"
"        uint c = kb * 32 + lane;\n"
"        bool c_ok = (c < cols);\n"
"        uint g = c_ok ? (c / p.group) : 0;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r = r_base + a_row + i;\n"
"            half wv = half(0.0f);\n"
"            if (r < p.rows && c_ok) {\n"
"                ulong idx = (ulong)r * p.row_padded + c;\n"
"                uchar byte = raw_buf[idx >> 1];\n"
"                uint nib = ((idx & 1) == 0) ? (byte & 0x0Fu) : (byte >> 4);\n"
"                float sc = read_tzf_scale(scale_buf, (ulong)r * gpr + g, p.scale_is_f16);\n"
"                wv = half(float(int(nib) - 8) * sc);\n"
"            }\n"
"            sa[(a_row + i) * 32 + lane] = wv;\n"
"        }\n"
"        for (uint n_loc = sgid; n_loc < n_load; n_loc += 8) {\n"
"            sb[n_loc * 32 + lane] = (n_loc < n_valid && c_ok) ? half(x[(ulong)(b_base + n_loc) * cols + c]) : half(0.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint kk = 0; kk < 32; kk += 8) {\n"
"            simdgroup_half8x8 ma, mb;\n"
"            simdgroup_load(ma, sa + a_row * 32 + kk, 32);\n"
"            simdgroup_load(mb, sb + 0 * 32 + kk, 32, ulong2(0), true);\n"
"            simdgroup_multiply_accumulate(c0, ma, mb, c0);\n"
"            if (do_c1) { simdgroup_load(mb, sb + 8 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c1, ma, mb, c1); }\n"
"            if (do_c2) { simdgroup_load(mb, sb + 16 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c2, ma, mb, c2); }\n"
"            if (do_c3) { simdgroup_load(mb, sb + 24 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c3, ma, mb, c3); }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    threadgroup float *sc = (threadgroup float *)smem;\n"
"    simdgroup_store(c0, sc + a_row * 32 + 0, 32);\n"
"    if (do_c1) simdgroup_store(c1, sc + a_row * 32 + 8, 32);\n"
"    if (do_c2) simdgroup_store(c2, sc + a_row * 32 + 16, 32);\n"
"    if (do_c3) simdgroup_store(c3, sc + a_row * 32 + 24, 32);\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (lane < n_valid) {\n"
"        uint b = b_base + lane;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r_loc = a_row + i;\n"
"            uint r = r_base + r_loc;\n"
"            if (r < p.rows) {\n"
"                float val = sc[r_loc * 32 + lane];\n"
"                if (p.has_bias != 0) val += bias[r];\n"
"                out[(ulong)b * p.rows + r] = val;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"// AudioVAE V2: Pointwise Conv1d (k=1): x[in_c, seq_len] * w[out_c, in_c] -> out[out_c, seq_len]\n"
"struct Conv1dParams {\n"
"    uint in_c;\n"
"    uint out_c;\n"
"    uint seq_len;\n"
"    uint k_size;\n"
"    uint dilation;\n"
"    uint stride;\n"
"};\n"
"\n"
"kernel void vae_conv1d_k1(\n"
"    device const float *x    [[buffer(0)]],\n"
"    device const float *w    [[buffer(1)]],\n"
"    device const float *b    [[buffer(2)]],\n"
"    device float *out        [[buffer(3)]],\n"
"    constant Conv1dParams &p [[buffer(4)]],\n"
"    uint2 gid                [[thread_position_in_grid]]\n"
") {\n"
"    uint t = gid.x;\n"
"    uint oc = gid.y;\n"
"    if (t >= p.seq_len || oc >= p.out_c) return;\n"
"    float sum = b[oc];\n"
"    device const float *w_row = w + (ulong)oc * p.in_c;\n"
"    for (uint ic = 0; ic < p.in_c; ++ic) {\n"
"        sum += w_row[ic] * x[(ulong)ic * p.seq_len + t];\n"
"    }\n"
"    out[(ulong)oc * p.seq_len + t] = sum;\n"
"}\n"
"\n"
"kernel void vae_conv1d_dw(\n"
"    device const float *x    [[buffer(0)]],\n"
"    device const float *w    [[buffer(1)]],\n"
"    device const float *b    [[buffer(2)]],\n"
"    device float *out        [[buffer(3)]],\n"
"    constant Conv1dParams &p [[buffer(4)]],\n"
"    uint2 gid                [[thread_position_in_grid]]\n"
") {\n"
"    uint t = gid.x;\n"
"    uint oc = gid.y;\n"
"    if (t >= p.seq_len || oc >= p.out_c) return;\n"
"    int pad_left = int((p.k_size - 1) * p.dilation);\n"
"    float sum = b[oc];\n"
"    device const float *x_ch = x + (ulong)oc * p.seq_len;\n"
"    device const float *w_ch = w + (ulong)oc * p.k_size;\n"
"    for (uint k = 0; k < p.k_size; ++k) {\n"
"        int it = int(t) - pad_left + int(k * p.dilation);\n"
"        if (it >= 0 && uint(it) < p.seq_len) {\n"
"            sum += x_ch[uint(it)] * w_ch[k];\n"
"        }\n"
"    }\n"
"    out[(ulong)oc * p.seq_len + t] = sum;\n"
"}\n"
"\n"
"// Causal ConvTranspose1d: out[oc, ot] = b[oc] + sum_{ic, k} x[ic, it] * w[(ic*out_c + oc)*k_size + k]\n"
"kernel void vae_conv_transpose1d(\n"
"    device const float *x    [[buffer(0)]],\n"
"    device const float *w    [[buffer(1)]],\n"
"    device const float *b    [[buffer(2)]],\n"
"    device float *out        [[buffer(3)]],\n"
"    constant Conv1dParams &p [[buffer(4)]],\n"
"    uint2 gid                [[thread_position_in_grid]]\n"
") {\n"
"    uint ot = gid.x;\n"
"    uint oc = gid.y;\n"
"    uint out_len = p.seq_len * p.stride;\n"
"    if (ot >= out_len || oc >= p.out_c) return;\n"
"    float sum = b[oc];\n"
"    uint it_hi = ot / p.stride;\n"
"    uint it_lo = (ot + 1 >= p.k_size) ? ((ot - p.k_size + p.stride) / p.stride) : 0;\n"
"    for (uint it = it_lo; it <= it_hi && it < p.seq_len; ++it) {\n"
"        uint k = ot - it * p.stride;\n"
"        if (k < p.k_size) {\n"
"            for (uint ic = 0; ic < p.in_c; ++ic) {\n"
"                sum += x[(ulong)ic * p.seq_len + it] * w[((ulong)ic * p.out_c + oc) * p.k_size + k];\n"
"            }\n"
"        }\n"
"    }\n"
"    out[(ulong)oc * out_len + ot] = sum;\n"
"}\n"
"\n"
"kernel void vae_snake1d(\n"
"    device float *x          [[buffer(0)]],\n"
"    device const float *a    [[buffer(1)]],\n"
"    constant Conv1dParams &p [[buffer(2)]],\n"
"    uint2 gid                [[thread_position_in_grid]]\n"
") {\n"
"    uint t = gid.x;\n"
"    uint c = gid.y;\n"
"    if (t >= p.seq_len || c >= p.out_c) return;\n"
"    float alpha = a[c];\n"
"    ulong idx = (ulong)c * p.seq_len + t;\n"
"    float v = x[idx];\n"
"    float s = sin(alpha * v);\n"
"    x[idx] = v + (s * s) / (alpha + 1.0e-9f);\n"
"}\n"
"\n"
"kernel void silu_mul_in_place(\n"
"    device float *gate       [[buffer(0)]],\n"
"    device const float *up   [[buffer(1)]],\n"
"    constant uint &n         [[buffer(2)]],\n"
"    uint gid                 [[thread_position_in_grid]]\n"
") {\n"
"    if (gid >= n) return;\n"
"    float g = gate[gid];\n"
"    gate[gid] = (g / (1.0f + exp(-g))) * up[gid];\n"
"}\n"
"\n"
"kernel void gelu_tanh_mul_in_place(\n"
"    device float *gate       [[buffer(0)]],\n"
"    device const float *up   [[buffer(1)]],\n"
"    constant uint &n         [[buffer(2)]],\n"
"    uint gid                 [[thread_position_in_grid]]\n"
") {\n"
"    if (gid >= n) return;\n"
"    float g = gate[gid];\n"
"    float inner = clamp(0.7978845608f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);\n"
"    gate[gid] = (0.5f * g * (1.0f + tanh(inner))) * up[gid];\n"
"}\n"
"\n"
"kernel void add_in_place(\n"
"    device float *dst        [[buffer(0)]],\n"
"    device const float *src  [[buffer(1)]],\n"
"    constant uint &n         [[buffer(2)]],\n"
"    uint gid                 [[thread_position_in_grid]]\n"
") {\n"
"    if (gid >= n) return;\n"
"    dst[gid] += src[gid];\n"
"}\n"
"\n"
"struct RmsNormParams {\n"
"    uint batch;\n"
"    uint d_model;\n"
"    float eps;\n"
"};\n"
"\n"
"kernel void rms_norm_batch(\n"
"    device const float *x     [[buffer(0)]],\n"
"    device const float *w     [[buffer(1)]],\n"
"    device float *out         [[buffer(2)]],\n"
"    constant RmsNormParams &p [[buffer(3)]],\n"
"    uint tgid                 [[threadgroup_position_in_grid]],\n"
"    uint tid                  [[thread_index_in_threadgroup]],\n"
"    uint tgsz                 [[threads_per_threadgroup]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b = tgid;\n"
"    if (b >= p.batch) return;\n"
"    device const float *xr = x + (ulong)b * p.d_model;\n"
"    device float *orow = out + (ulong)b * p.d_model;\n"
"    float partial = 0.0f;\n"
"    for (uint i = tid; i < p.d_model; i += tgsz) {\n"
"        float v = xr[i];\n"
"        partial = fma(v, v, partial);\n"
"    }\n"
"    partial = simd_sum(partial);\n"
"    threadgroup float sg_sums[8];\n"
"    if (lane == 0) sg_sums[sgid] = partial;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint n_sg = (tgsz + 31) / 32;\n"
"    if (sgid == 0) {\n"
"        float val = (lane < n_sg) ? sg_sums[lane] : 0.0f;\n"
"        float total = simd_sum(val);\n"
"        if (lane == 0) sg_sums[0] = rsqrt(total / float(p.d_model) + p.eps);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv_rms = sg_sums[0];\n"
"    for (uint i = tid; i < p.d_model; i += tgsz) {\n"
"        orow[i] = xr[i] * inv_rms * w[i];\n"
"    }\n"
"}\n"
"\n"
"struct RopeParams {\n"
"    uint batch;\n"
"    uint seq_len;\n"
"    uint n_heads;\n"
"    uint n_kv_heads;\n"
"    uint head_dim;\n"
"};\n"
"\n"
"kernel void apply_rope_batch(\n"
"    device float *q          [[buffer(0)]],\n"
"    device float *k          [[buffer(1)]],\n"
"    device const float *cos_a [[buffer(2)]],\n"
"    device const float *sin_a [[buffer(3)]],\n"
"    constant RopeParams &p   [[buffer(4)]],\n"
"    uint3 gid                [[thread_position_in_grid]]\n"
") {\n"
"    uint half_d = p.head_dim / 2;\n"
"    uint i = gid.x;\n"
"    uint h = gid.y;\n"
"    uint b = gid.z;\n"
"    if (i >= half_d || h >= p.n_heads + p.n_kv_heads || b >= p.batch) return;\n"
"    uint t = b % p.seq_len;\n"
"    float c = cos_a[(ulong)t * half_d + i];\n"
"    float s = sin_a[(ulong)t * half_d + i];\n"
"    device float *v;\n"
"    if (h < p.n_heads) {\n"
"        v = q + ((ulong)b * p.n_heads + h) * p.head_dim;\n"
"    } else {\n"
"        uint kh = h - p.n_heads;\n"
"        v = k + ((ulong)b * p.n_kv_heads + kh) * p.head_dim;\n"
"    }\n"
"    float x0 = v[i];\n"
"    float x1 = v[i + half_d];\n"
"    v[i]          = x0 * c - x1 * s;\n"
"    v[i + half_d] = x1 * c + x0 * s;\n"
"}\n"
"\n"
"struct BidirAttnParams {\n"
"    uint n_seqs;\n"
"    uint seq_len;\n"
"    uint n_heads;\n"
"    uint n_kv_heads;\n"
"    uint head_dim;\n"
"    float attn_scale;\n"
"};\n"
"\n"
"// Independent bidirectional GQA attention per sequence s in 0..n_seqs (1 simdgroup per (head, t, s))\n"
"kernel void bidir_gqa_attn(\n"
"    device const float *q         [[buffer(0)]],\n"
"    device const float *k         [[buffer(1)]],\n"
"    device const float *v         [[buffer(2)]],\n"
"    device float *out             [[buffer(3)]],\n"
"    constant BidirAttnParams &p   [[buffer(4)]],\n"
"    uint3 tgid                    [[threadgroup_position_in_grid]],\n"
"    uint lane                     [[thread_index_in_simdgroup]]\n"
") {\n"
"    uint hi = tgid.x;\n"
"    uint t  = tgid.y;\n"
"    uint s  = tgid.z;\n"
"    if (hi >= p.n_heads || t >= p.seq_len || s >= p.n_seqs) return;\n"
"    uint kv_group = p.n_heads / p.n_kv_heads;\n"
"    uint kh = hi / kv_group;\n"
"    uint s_base = s * p.seq_len;\n"
"    uint g_t = s_base + t;\n"
"    uint hd = p.head_dim;\n"
"    uint q_dim = p.n_heads * hd;\n"
"    uint kv_dim = p.n_kv_heads * hd;\n"
"    device const float *q_ptr = q + (ulong)g_t * q_dim + (ulong)hi * hd;\n"
"    device float *out_ptr     = out + (ulong)g_t * q_dim + (ulong)hi * hd;\n"
"\n"
"    if (hd <= 128) {\n"
"        uint c0 = lane;\n"
"        uint c1 = lane + 32;\n"
"        uint c2 = lane + 64;\n"
"        uint c3 = lane + 96;\n"
"        float q0 = (c0 < hd) ? q_ptr[c0] : 0.0f;\n"
"        float q1 = (c1 < hd) ? q_ptr[c1] : 0.0f;\n"
"        float q2 = (c2 < hd) ? q_ptr[c2] : 0.0f;\n"
"        float q3 = (c3 < hd) ? q_ptr[c3] : 0.0f;\n"
"        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n"
"        float m = -INFINITY;\n"
"        float l = 0.0f;\n"
"        for (uint j = 0; j < p.seq_len; ++j) {\n"
"            uint g_j = s_base + j;\n"
"            device const float *k_ptr = k + (ulong)g_j * kv_dim + (ulong)kh * hd;\n"
"            device const float *v_ptr = v + (ulong)g_j * kv_dim + (ulong)kh * hd;\n"
"            float dot = 0.0f;\n"
"            if (c0 < hd) dot = fma(q0, k_ptr[c0], dot);\n"
"            if (c1 < hd) dot = fma(q1, k_ptr[c1], dot);\n"
"            if (c2 < hd) dot = fma(q2, k_ptr[c2], dot);\n"
"            if (c3 < hd) dot = fma(q3, k_ptr[c3], dot);\n"
"            float sc = simd_sum(dot) * p.attn_scale;\n"
"            float m_new = (j == 0) ? sc : max(m, sc);\n"
"            float alpha = (j == 0) ? 0.0f : exp(m - m_new);\n"
"            float beta  = exp(sc - m_new);\n"
"            l = l * alpha + beta;\n"
"            m = m_new;\n"
"            if (c0 < hd) o0 = fma(beta, v_ptr[c0], o0 * alpha);\n"
"            if (c1 < hd) o1 = fma(beta, v_ptr[c1], o1 * alpha);\n"
"            if (c2 < hd) o2 = fma(beta, v_ptr[c2], o2 * alpha);\n"
"            if (c3 < hd) o3 = fma(beta, v_ptr[c3], o3 * alpha);\n"
"        }\n"
"        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;\n"
"        if (c0 < hd) out_ptr[c0] = o0 * inv_l;\n"
"        if (c1 < hd) out_ptr[c1] = o1 * inv_l;\n"
"        if (c2 < hd) out_ptr[c2] = o2 * inv_l;\n"
"        if (c3 < hd) out_ptr[c3] = o3 * inv_l;\n"
"    } else {\n"
"        for (uint c = lane; c < hd; c += 32) out_ptr[c] = 0.0f;\n"
"        float m = -INFINITY;\n"
"        float l = 0.0f;\n"
"        for (uint j = 0; j < p.seq_len; ++j) {\n"
"            uint g_j = s_base + j;\n"
"            device const float *k_ptr = k + (ulong)g_j * kv_dim + (ulong)kh * hd;\n"
"            device const float *v_ptr = v + (ulong)g_j * kv_dim + (ulong)kh * hd;\n"
"            float dot = 0.0f;\n"
"            for (uint c = lane; c < hd; c += 32) dot = fma(q_ptr[c], k_ptr[c], dot);\n"
"            float sc = simd_sum(dot) * p.attn_scale;\n"
"            float m_new = (j == 0) ? sc : max(m, sc);\n"
"            float alpha = (j == 0) ? 0.0f : exp(m - m_new);\n"
"            float beta  = exp(sc - m_new);\n"
"            l = l * alpha + beta;\n"
"            m = m_new;\n"
"            for (uint c = lane; c < hd; c += 32) out_ptr[c] = fma(beta, v_ptr[c], out_ptr[c] * alpha);\n"
"        }\n"
"        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;\n"
"        for (uint c = lane; c < hd; c += 32) out_ptr[c] *= inv_l;\n"
"    }\n"
"}\n"
"\n"
"struct CausalRopeKvParams {\n"
"    uint n_toks;\n"
"    uint start_pos;\n"
"    uint layer_idx;\n"
"    uint max_seq;\n"
"    uint n_heads;\n"
"    uint n_kv_heads;\n"
"    uint head_dim;\n"
"    uint use_rope;\n"
"};\n"
"\n"
"// Fused LongRoPE (Q & K) + GPU KV-cache write at [start_pos .. start_pos + n_toks)\n"
"kernel void causal_rope_kv_write(\n"
"    device float *q                [[buffer(0)]],\n"
"    device const float *k_in       [[buffer(1)]],\n"
"    device const float *v_in       [[buffer(2)]],\n"
"    device float *kv_k             [[buffer(3)]],\n"
"    device float *kv_v             [[buffer(4)]],\n"
"    device const float *cos_a      [[buffer(5)]],\n"
"    device const float *sin_a      [[buffer(6)]],\n"
"    constant CausalRopeKvParams &p [[buffer(7)]],\n"
"    uint3 gid                      [[thread_position_in_grid]]\n"
") {\n"
"    uint half_d = p.head_dim / 2;\n"
"    uint i = gid.x;\n"
"    uint h = gid.y;\n"
"    uint t = gid.z;\n"
"    if (i >= half_d || h >= p.n_heads + p.n_kv_heads || t >= p.n_toks) return;\n"
"    if (h < p.n_heads) {\n"
"        if (p.use_rope != 0) {\n"
"            float c = cos_a[(ulong)t * half_d + i];\n"
"            float s = sin_a[(ulong)t * half_d + i];\n"
"            device float *qp = q + ((ulong)t * p.n_heads + h) * p.head_dim;\n"
"            float x0 = qp[i];\n"
"            float x1 = qp[i + half_d];\n"
"            qp[i]          = x0 * c - x1 * s;\n"
"            qp[i + half_d] = x1 * c + x0 * s;\n"
"        }\n"
"    } else {\n"
"        uint kh = h - p.n_heads;\n"
"        ulong src_base = ((ulong)t * p.n_kv_heads + kh) * p.head_dim;\n"
"        ulong dst_base = (((ulong)p.layer_idx * p.n_kv_heads + kh) * p.max_seq + (p.start_pos + t)) * p.head_dim;\n"
"        float k0 = k_in[src_base + i];\n"
"        float k1 = k_in[src_base + i + half_d];\n"
"        if (p.use_rope != 0) {\n"
"            float c = cos_a[(ulong)t * half_d + i];\n"
"            float s = sin_a[(ulong)t * half_d + i];\n"
"            kv_k[dst_base + i]          = k0 * c - k1 * s;\n"
"            kv_k[dst_base + i + half_d] = k1 * c + k0 * s;\n"
"        } else {\n"
"            kv_k[dst_base + i]          = k0;\n"
"            kv_k[dst_base + i + half_d] = k1;\n"
"        }\n"
"        kv_v[dst_base + i]          = v_in[src_base + i];\n"
"        kv_v[dst_base + i + half_d] = v_in[src_base + i + half_d];\n"
"    }\n"
"}\n"
"\n"
"struct CausalAttnParams {\n"
"    uint n_toks;\n"
"    uint start_pos;\n"
"    uint layer_idx;\n"
"    uint max_seq;\n"
"    uint n_heads;\n"
"    uint n_kv_heads;\n"
"    uint head_dim;\n"
"    float attn_scale;\n"
"};\n"
"\n"
"// Causal GQA attention over GPU-resident KV-cache: supports both prefill (n_toks>1) & decode (n_toks==1)\n"
"kernel void causal_gqa_attn(\n"
"    device const float *q        [[buffer(0)]],\n"
"    device const float *kv_k     [[buffer(1)]],\n"
"    device const float *kv_v     [[buffer(2)]],\n"
"    device float *out            [[buffer(3)]],\n"
"    constant CausalAttnParams &p [[buffer(4)]],\n"
"    uint3 tgid                   [[threadgroup_position_in_grid]],\n"
"    uint lane                    [[thread_index_in_simdgroup]]\n"
") {\n"
"    uint hi = tgid.x;\n"
"    uint t  = tgid.y;\n"
"    if (hi >= p.n_heads || t >= p.n_toks) return;\n"
"    uint kv_group = p.n_heads / p.n_kv_heads;\n"
"    uint kh = hi / kv_group;\n"
"    uint hd = p.head_dim;\n"
"    uint q_dim = p.n_heads * hd;\n"
"    uint kv_len = p.start_pos + t + 1;\n"
"    ulong kv_base = ((ulong)p.layer_idx * p.n_kv_heads + kh) * p.max_seq * hd;\n"
"    device const float *q_ptr = q + (ulong)t * q_dim + (ulong)hi * hd;\n"
"    device float *out_ptr     = out + (ulong)t * q_dim + (ulong)hi * hd;\n"
"\n"
"    if (hd <= 128) {\n"
"        uint c0 = lane;\n"
"        uint c1 = lane + 32;\n"
"        uint c2 = lane + 64;\n"
"        uint c3 = lane + 96;\n"
"        float q0 = (c0 < hd) ? q_ptr[c0] : 0.0f;\n"
"        float q1 = (c1 < hd) ? q_ptr[c1] : 0.0f;\n"
"        float q2 = (c2 < hd) ? q_ptr[c2] : 0.0f;\n"
"        float q3 = (c3 < hd) ? q_ptr[c3] : 0.0f;\n"
"        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n"
"        float m = -INFINITY;\n"
"        float l = 0.0f;\n"
"        for (uint pos = 0; pos < kv_len; ++pos) {\n"
"            device const float *k_ptr = kv_k + kv_base + (ulong)pos * hd;\n"
"            device const float *v_ptr = kv_v + kv_base + (ulong)pos * hd;\n"
"            float dot = 0.0f;\n"
"            if (c0 < hd) dot = fma(q0, k_ptr[c0], dot);\n"
"            if (c1 < hd) dot = fma(q1, k_ptr[c1], dot);\n"
"            if (c2 < hd) dot = fma(q2, k_ptr[c2], dot);\n"
"            if (c3 < hd) dot = fma(q3, k_ptr[c3], dot);\n"
"            float sc = simd_sum(dot) * p.attn_scale;\n"
"            float m_new = (pos == 0) ? sc : max(m, sc);\n"
"            float alpha = (pos == 0) ? 0.0f : exp(m - m_new);\n"
"            float beta  = exp(sc - m_new);\n"
"            l = l * alpha + beta;\n"
"            m = m_new;\n"
"            if (c0 < hd) o0 = fma(beta, v_ptr[c0], o0 * alpha);\n"
"            if (c1 < hd) o1 = fma(beta, v_ptr[c1], o1 * alpha);\n"
"            if (c2 < hd) o2 = fma(beta, v_ptr[c2], o2 * alpha);\n"
"            if (c3 < hd) o3 = fma(beta, v_ptr[c3], o3 * alpha);\n"
"        }\n"
"        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;\n"
"        if (c0 < hd) out_ptr[c0] = o0 * inv_l;\n"
"        if (c1 < hd) out_ptr[c1] = o1 * inv_l;\n"
"        if (c2 < hd) out_ptr[c2] = o2 * inv_l;\n"
"        if (c3 < hd) out_ptr[c3] = o3 * inv_l;\n"
"    } else {\n"
"        for (uint c = lane; c < hd; c += 32) out_ptr[c] = 0.0f;\n"
"        float m = -INFINITY;\n"
"        float l = 0.0f;\n"
"        for (uint pos = 0; pos < kv_len; ++pos) {\n"
"            device const float *k_ptr = kv_k + kv_base + (ulong)pos * hd;\n"
"            device const float *v_ptr = kv_v + kv_base + (ulong)pos * hd;\n"
"            float dot = 0.0f;\n"
"            for (uint c = lane; c < hd; c += 32) dot = fma(q_ptr[c], k_ptr[c], dot);\n"
"            float sc = simd_sum(dot) * p.attn_scale;\n"
"            float m_new = (pos == 0) ? sc : max(m, sc);\n"
"            float alpha = (pos == 0) ? 0.0f : exp(m - m_new);\n"
"            float beta  = exp(sc - m_new);\n"
"            l = l * alpha + beta;\n"
"            m = m_new;\n"
"            for (uint c = lane; c < hd; c += 32) out_ptr[c] = fma(beta, v_ptr[c], out_ptr[c] * alpha);\n"
"        }\n"
"        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;\n"
"        for (uint c = lane; c < hd; c += 32) out_ptr[c] *= inv_l;\n"
"    }\n"
"}\n";

typedef struct {
    id device;
    id queue;
    id lib;
    id pso_q8_0;
    id pso_q8_0_r4;
    id pso_q8_0_b4;
    id pso_q8_0_b8;
    id pso_q8_0_mm64_h16;
    id pso_q4_k;
    id pso_q4_k_r4;
    id pso_q4_k_b4;
    id pso_q4_k_b8;
    id pso_q4_k_mm64_h16;
    id pso_q4_0;
    id pso_q4_0_r4;
    id pso_q4_0_b4;
    id pso_q4_0_mm64_h16;
    id pso_q5_0;
    id pso_q5_0_r4;
    id pso_q5_0_b4;
    id pso_q5_0_mm64_h16;
    id pso_tzf_int4;
    id pso_tzf_int4_b4;
    id pso_tzf_int4_mm64_h16;
    id pso_conv1d_k1;
    id pso_conv1d_dw;
    id pso_conv_tr1d;
    id pso_snake1d;
    id pso_silu_mul;
    id pso_gelu_mul;
    id pso_add;
    id pso_rms_norm;
    id pso_rope;
    id pso_bidir_attn;
    id pso_causal_rope_kv;
    id pso_causal_attn;
    // Reusable shared scratch buffers
    id buf_x;     size_t cap_x;
    id buf_bias;  size_t cap_bias;
    id buf_out;   size_t cap_out;
    id buf_out2;  size_t cap_out2;
    id buf_out3;  size_t cap_out3;
    id buf_w_tmp; size_t cap_w_tmp;
    id buf_w2;    size_t cap_w2;
    id buf_b2;    size_t cap_b2;
    id buf_a0;    size_t cap_a0;
    id buf_a1;    size_t cap_a1;
    // Dedicated full-stack transformer scratch buffers
    id buf_st_norm;  size_t cap_st_norm;
    id buf_st_q;     size_t cap_st_q;
    id buf_st_k;     size_t cap_st_k;
    id buf_st_v;     size_t cap_st_v;
    id buf_st_attn;  size_t cap_st_attn;
    id buf_st_proj;  size_t cap_st_proj;
    id buf_st_gate;  size_t cap_st_gate;
    id buf_st_up;    size_t cap_st_up;
    id buf_st_norms; size_t cap_st_norms;
    id buf_st_cos;   size_t cap_st_cos;
    id buf_st_sin;   size_t cap_st_sin;
    // Bound mmap weight buffer (zero-copy)
    id buf_weights;
    const void *weights_ptr;
    size_t weights_len;
    // Cached selectors
    SEL sel_newBufWithLen;
    SEL sel_newBufNoCopy;
    SEL sel_newBufWithBytes;
    SEL sel_contents;
    SEL sel_cmdBuf;
    SEL sel_computeEnc;
    SEL sel_setPso;
    SEL sel_setBuf;
    SEL sel_setBytes;
    SEL sel_dispatchTG;
    SEL sel_dispatchT;
    SEL sel_endEnc;
    SEL sel_commit;
    SEL sel_wait;
    SEL sel_status;
    SEL sel_release;
    pthread_mutex_t mu;
} ZtbMetalCtx;

#define MSG0_U(r, s) ((size_t (*)(id, SEL))objc_msgSend)((r), (s))

static id make_nsstring(const char *s) {
    Class cls = objc_getClass("NSString");
    SEL sel = sel_registerName("stringWithUTF8String:");
    return ((id (*)(Class, SEL, const char *))objc_msgSend)(cls, sel, s);
}

static id make_pso(ZtbMetalCtx *ctx, const char *fn_name) {
    id name = make_nsstring(fn_name);
    id fn = MSG1_P(ctx->lib, sel_registerName("newFunctionWithName:"), name);
    if (!fn) {
        fprintf(stderr, "ztb_metal: missing function %s\n", fn_name);
        return NULL;
    }
    id err = NULL;
    id pso = MSG2_PP(ctx->device, sel_registerName("newComputePipelineStateWithFunction:error:"), fn, &err);
    MSG0_V(fn, ctx->sel_release);
    if (!pso) {
        fprintf(stderr, "ztb_metal: pipeline failed for %s\n", fn_name);
        return NULL;
    }
    return pso;
}

static int ensure_buf(ZtbMetalCtx *ctx, id *buf, size_t *cap, size_t need) {
    if (need < 4096) need = 4096;
    if (*buf && *cap >= need) return 1;
    if (*buf) {
        MSG0_V(*buf, ctx->sel_release);
        *buf = NULL;
        *cap = 0;
    }
    size_t alloc_sz = (need + 16383) & ~(size_t)16383;
    id nb = MSG2_UU(ctx->device, ctx->sel_newBufWithLen, alloc_sz, 0); // MTLResourceStorageModeShared = 0
    if (!nb) return 0;
    *buf = nb;
    *cap = alloc_sz;
    return 1;
}

#define REL_OBJ(c, o) do { if ((o)) { MSG0_V((o), (c)->sel_release); (o) = NULL; } } while (0)

void ztb_metal_destroy(uint64_t ctx_h) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx) return;
    pthread_mutex_lock(&ctx->mu);
    REL_OBJ(ctx, ctx->buf_weights);
    REL_OBJ(ctx, ctx->buf_x);
    REL_OBJ(ctx, ctx->buf_bias);
    REL_OBJ(ctx, ctx->buf_out);
    REL_OBJ(ctx, ctx->buf_out2);
    REL_OBJ(ctx, ctx->buf_out3);
    REL_OBJ(ctx, ctx->buf_w_tmp);
    REL_OBJ(ctx, ctx->buf_w2);
    REL_OBJ(ctx, ctx->buf_b2);
    REL_OBJ(ctx, ctx->buf_a0);
    REL_OBJ(ctx, ctx->buf_a1);
    REL_OBJ(ctx, ctx->buf_st_norm);
    REL_OBJ(ctx, ctx->buf_st_q);
    REL_OBJ(ctx, ctx->buf_st_k);
    REL_OBJ(ctx, ctx->buf_st_v);
    REL_OBJ(ctx, ctx->buf_st_attn);
    REL_OBJ(ctx, ctx->buf_st_proj);
    REL_OBJ(ctx, ctx->buf_st_gate);
    REL_OBJ(ctx, ctx->buf_st_up);
    REL_OBJ(ctx, ctx->buf_st_norms);
    REL_OBJ(ctx, ctx->buf_st_cos);
    REL_OBJ(ctx, ctx->buf_st_sin);
    REL_OBJ(ctx, ctx->pso_q8_0);
    REL_OBJ(ctx, ctx->pso_q8_0_r4);
    REL_OBJ(ctx, ctx->pso_q8_0_b4);
    REL_OBJ(ctx, ctx->pso_q8_0_b8);
    REL_OBJ(ctx, ctx->pso_q8_0_mm64_h16);
    REL_OBJ(ctx, ctx->pso_q4_k);
    REL_OBJ(ctx, ctx->pso_q4_k_r4);
    REL_OBJ(ctx, ctx->pso_q4_k_b4);
    REL_OBJ(ctx, ctx->pso_q4_k_b8);
    REL_OBJ(ctx, ctx->pso_q4_k_mm64_h16);
    REL_OBJ(ctx, ctx->pso_q4_0);
    REL_OBJ(ctx, ctx->pso_q4_0_r4);
    REL_OBJ(ctx, ctx->pso_q4_0_b4);
    REL_OBJ(ctx, ctx->pso_q4_0_mm64_h16);
    REL_OBJ(ctx, ctx->pso_q5_0);
    REL_OBJ(ctx, ctx->pso_q5_0_r4);
    REL_OBJ(ctx, ctx->pso_q5_0_b4);
    REL_OBJ(ctx, ctx->pso_q5_0_mm64_h16);
    REL_OBJ(ctx, ctx->pso_tzf_int4);
    REL_OBJ(ctx, ctx->pso_tzf_int4_b4);
    REL_OBJ(ctx, ctx->pso_tzf_int4_mm64_h16);
    REL_OBJ(ctx, ctx->pso_conv1d_k1);
    REL_OBJ(ctx, ctx->pso_conv1d_dw);
    REL_OBJ(ctx, ctx->pso_conv_tr1d);
    REL_OBJ(ctx, ctx->pso_snake1d);
    REL_OBJ(ctx, ctx->pso_silu_mul);
    REL_OBJ(ctx, ctx->pso_gelu_mul);
    REL_OBJ(ctx, ctx->pso_add);
    REL_OBJ(ctx, ctx->pso_rms_norm);
    REL_OBJ(ctx, ctx->pso_rope);
    REL_OBJ(ctx, ctx->pso_bidir_attn);
    REL_OBJ(ctx, ctx->pso_causal_rope_kv);
    REL_OBJ(ctx, ctx->pso_causal_attn);
    REL_OBJ(ctx, ctx->lib);
    REL_OBJ(ctx, ctx->queue);
    REL_OBJ(ctx, ctx->device);
    pthread_mutex_unlock(&ctx->mu);
    pthread_mutex_destroy(&ctx->mu);
    free(ctx);
}

uint64_t ztb_metal_init(void) {
    void *pool = objc_autoreleasePoolPush();
    id dev = (id)MTLCreateSystemDefaultDevice();
    if (!dev) { objc_autoreleasePoolPop(pool); return 0; }

    ZtbMetalCtx *ctx = (ZtbMetalCtx *)calloc(1, sizeof(ZtbMetalCtx));
    if (!ctx) { objc_autoreleasePoolPop(pool); return 0; }
    pthread_mutex_init(&ctx->mu, NULL);
    ctx->device = dev;
    ctx->sel_newBufWithLen   = sel_registerName("newBufferWithLength:options:");
    ctx->sel_newBufNoCopy    = sel_registerName("newBufferWithBytesNoCopy:length:options:deallocator:");
    ctx->sel_newBufWithBytes = sel_registerName("newBufferWithBytes:length:options:");
    ctx->sel_contents        = sel_registerName("contents");
    ctx->sel_cmdBuf          = sel_registerName("commandBuffer");
    ctx->sel_computeEnc      = sel_registerName("computeCommandEncoder");
    ctx->sel_setPso          = sel_registerName("setComputePipelineState:");
    ctx->sel_setBuf          = sel_registerName("setBuffer:offset:atIndex:");
    ctx->sel_setBytes        = sel_registerName("setBytes:length:atIndex:");
    ctx->sel_dispatchTG      = sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:");
    ctx->sel_dispatchT       = sel_registerName("dispatchThreads:threadsPerThreadgroup:");
    ctx->sel_endEnc          = sel_registerName("endEncoding");
    ctx->sel_commit          = sel_registerName("commit");
    ctx->sel_wait            = sel_registerName("waitUntilCompleted");
    ctx->sel_status          = sel_registerName("status");
    ctx->sel_release         = sel_registerName("release");

    ctx->queue = MSG0(dev, sel_registerName("newCommandQueue"));
    if (!ctx->queue) { free(ctx); objc_autoreleasePoolPop(pool); return 0; }

    id src = make_nsstring(ZTB_MSL_SRC);
    id err = NULL;
    ctx->lib = MSG3_PPP(dev, sel_registerName("newLibraryWithSource:options:error:"), src, NULL, &err);
    if (!ctx->lib) {
        if (err) {
            id desc = MSG0(err, sel_registerName("localizedDescription"));
            const char *cstr = ((const char *(*)(id, SEL))objc_msgSend)(desc, sel_registerName("UTF8String"));
            fprintf(stderr, "ztb_metal: shader compile error: %s\n", cstr ? cstr : "unknown");
        }
        free(ctx);
        objc_autoreleasePoolPop(pool);
        return 0;
    }

    ctx->pso_q8_0           = make_pso(ctx, "q8_0_matmul");
    ctx->pso_q8_0_r4        = make_pso(ctx, "q8_0_matvec_r4");
    ctx->pso_q8_0_b4        = make_pso(ctx, "q8_0_matmul_b4");
    ctx->pso_q8_0_b8        = make_pso(ctx, "q8_0_matmul_b8");
    ctx->pso_q8_0_mm64_h16  = make_pso(ctx, "q8_0_matmul_mm64_h16");
    ctx->pso_q4_k           = make_pso(ctx, "q4_k_matmul");
    ctx->pso_q4_k_r4        = make_pso(ctx, "q4_k_matvec_r4");
    ctx->pso_q4_k_b4        = make_pso(ctx, "q4_k_matmul_b4");
    ctx->pso_q4_k_b8        = make_pso(ctx, "q4_k_matmul_b8");
    ctx->pso_q4_k_mm64_h16    = make_pso(ctx, "q4_k_matmul_mm64_h16");
    ctx->pso_q4_0             = make_pso(ctx, "q4_0_matmul");
    ctx->pso_q4_0_r4          = make_pso(ctx, "q4_0_matvec_r4");
    ctx->pso_q4_0_b4          = make_pso(ctx, "q4_0_matmul_b4");
    ctx->pso_q4_0_mm64_h16    = make_pso(ctx, "q4_0_matmul_mm64_h16");
    ctx->pso_q5_0             = make_pso(ctx, "q5_0_matmul");
    ctx->pso_q5_0_r4          = make_pso(ctx, "q5_0_matvec_r4");
    ctx->pso_q5_0_b4          = make_pso(ctx, "q5_0_matmul_b4");
    ctx->pso_q5_0_mm64_h16    = make_pso(ctx, "q5_0_matmul_mm64_h16");
    ctx->pso_tzf_int4         = make_pso(ctx, "tzf_int4_matmul");
    ctx->pso_tzf_int4_b4      = make_pso(ctx, "tzf_int4_matmul_b4");
    ctx->pso_tzf_int4_mm64_h16 = make_pso(ctx, "tzf_int4_matmul_mm64_h16");
    ctx->pso_conv1d_k1        = make_pso(ctx, "vae_conv1d_k1");
    ctx->pso_conv1d_dw        = make_pso(ctx, "vae_conv1d_dw");
    ctx->pso_conv_tr1d        = make_pso(ctx, "vae_conv_transpose1d");
    ctx->pso_snake1d          = make_pso(ctx, "vae_snake1d");
    ctx->pso_silu_mul         = make_pso(ctx, "silu_mul_in_place");
    ctx->pso_gelu_mul         = make_pso(ctx, "gelu_tanh_mul_in_place");
    ctx->pso_add              = make_pso(ctx, "add_in_place");
    ctx->pso_rms_norm         = make_pso(ctx, "rms_norm_batch");
    ctx->pso_rope             = make_pso(ctx, "apply_rope_batch");
    ctx->pso_bidir_attn       = make_pso(ctx, "bidir_gqa_attn");
    ctx->pso_causal_rope_kv   = make_pso(ctx, "causal_rope_kv_write");
    ctx->pso_causal_attn      = make_pso(ctx, "causal_gqa_attn");
    objc_autoreleasePoolPop(pool);

    if (!ctx->pso_q8_0 || !ctx->pso_q8_0_r4
        || !ctx->pso_q8_0_b4 || !ctx->pso_q8_0_b8 || !ctx->pso_q8_0_mm64_h16
        || !ctx->pso_q4_k || !ctx->pso_q4_k_r4 || !ctx->pso_q4_k_b4 || !ctx->pso_q4_k_b8 || !ctx->pso_q4_k_mm64_h16
        || !ctx->pso_q4_0 || !ctx->pso_q4_0_r4 || !ctx->pso_q4_0_b4 || !ctx->pso_q4_0_mm64_h16
        || !ctx->pso_q5_0 || !ctx->pso_q5_0_r4 || !ctx->pso_q5_0_b4 || !ctx->pso_q5_0_mm64_h16
        || !ctx->pso_tzf_int4 || !ctx->pso_tzf_int4_b4 || !ctx->pso_tzf_int4_mm64_h16
        || !ctx->pso_conv1d_k1 || !ctx->pso_conv1d_dw || !ctx->pso_conv_tr1d
        || !ctx->pso_snake1d || !ctx->pso_silu_mul || !ctx->pso_gelu_mul || !ctx->pso_add
        || !ctx->pso_rms_norm || !ctx->pso_rope || !ctx->pso_bidir_attn
        || !ctx->pso_causal_rope_kv || !ctx->pso_causal_attn) {
        free(ctx);
        return 0;
    }
    return (uint64_t)(uintptr_t)ctx;
}

uint32_t ztb_metal_bind_weights(uint64_t ctx_h, const uint8_t *ptr, size_t len) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !ptr || len == 0) return 0;
    if (ctx->buf_weights && ctx->weights_ptr == ptr && ctx->weights_len == len) return 1;
    if (ctx->buf_weights) {
        MSG0_V(ctx->buf_weights, ctx->sel_release);
        ctx->buf_weights = NULL;
    }
    // Page-aligned mmap (>= 1 page) can be bound zero-copy on Apple Silicon unified memory
    size_t aligned_len = (len + 16383) & ~(size_t)16383;
    if (len >= 16384 && ((uintptr_t)ptr & 16383) == 0) {
        ctx->buf_weights = MSG4_PUUP(ctx->device, ctx->sel_newBufNoCopy, (void *)ptr, aligned_len, 0, NULL);
    }
    if (!ctx->buf_weights) {
        ctx->buf_weights = MSG3_PUU(ctx->device, ctx->sel_newBufWithBytes, ptr, len, 0);
    }
    if (!ctx->buf_weights) return 0;
    ctx->weights_ptr = ptr;
    ctx->weights_len = len;
    return 1;
}

void ztb_metal_unbind_weights(uint64_t ctx_h) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx) return;
    if (ctx->buf_weights) {
        MSG0_V(ctx->buf_weights, ctx->sel_release);
        ctx->buf_weights = NULL;
    }
    ctx->weights_ptr = NULL;
    ctx->weights_len = 0;
}

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t batch;
    uint32_t has_bias;
} CMatmulParams;

static inline int is_supported_quant(uint32_t dt) {
    return dt == 2 || dt == 6 || dt == 8 || dt == 12;
}

static inline id pick_mm64_pso(ZtbMetalCtx *ctx, uint32_t dt) {
    if (dt == 8)  return ctx->pso_q8_0_mm64_h16;
    if (dt == 12) return ctx->pso_q4_k_mm64_h16;
    if (dt == 6)  return ctx->pso_q5_0_mm64_h16;
    if (dt == 2)  return ctx->pso_q4_0_mm64_h16;
    return NULL;
}

static inline id pick_b8_pso(ZtbMetalCtx *ctx, uint32_t dt) {
    if (dt == 8)  return ctx->pso_q8_0_b8;
    if (dt == 12) return ctx->pso_q4_k_b8;
    return NULL;
}

static inline id pick_b4_pso(ZtbMetalCtx *ctx, uint32_t dt) {
    if (dt == 8)  return ctx->pso_q8_0_b4;
    if (dt == 12) return ctx->pso_q4_k_b4;
    if (dt == 6)  return ctx->pso_q5_0_b4;
    if (dt == 2)  return ctx->pso_q4_0_b4;
    return NULL;
}

static inline id pick_r4_pso(ZtbMetalCtx *ctx, uint32_t dt) {
    if (dt == 8)  return ctx->pso_q8_0_r4;
    if (dt == 12) return ctx->pso_q4_k_r4;
    if (dt == 6)  return ctx->pso_q5_0_r4;
    if (dt == 2)  return ctx->pso_q4_0_r4;
    return NULL;
}

static inline id pick_1way_pso(ZtbMetalCtx *ctx, uint32_t dt) {
    if (dt == 8)  return ctx->pso_q8_0;
    if (dt == 12) return ctx->pso_q4_k;
    if (dt == 6)  return ctx->pso_q5_0;
    if (dt == 2)  return ctx->pso_q4_0;
    return NULL;
}

// Empirically tuned Apple M1 dispatch policy across Q8_0 (8), Q4_K (12), Q5_0 (6), Q4_0 (2):
static void encode_quant_matmul(
    ZtbMetalCtx *ctx,
    id enc,
    uint32_t dtype,
    uint64_t w_off,
    id buf_in,
    id buf_bias,
    id buf_out,
    uint32_t batch, uint32_t rows, uint32_t cols,
    uint32_t has_bias
) {
    CMatmulParams mp = { rows, cols, batch, has_bias };
    if (batch > 8 && (w_off & 1) == 0) {
        id pso = pick_mm64_pso(ctx, dtype);
        MSG1_V(enc, ctx->sel_setPso, pso);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)w_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_in, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_bias, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_out, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &mp, sizeof(mp), 4);
        MTLSize grid = { (batch + 31) / 32, (rows + 63) / 64, 1 };
        MTLSize tg   = { 256, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    } else if (batch >= 5 && (dtype == 8 || dtype == 12)) {
        id pso = pick_b8_pso(ctx, dtype);
        MSG1_V(enc, ctx->sel_setPso, pso);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)w_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_in, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_bias, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_out, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &mp, sizeof(mp), 4);
        MTLSize grid = { (batch + 7) / 8, (rows + 3) / 4, 1 };
        MTLSize tg   = { 128, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    } else if (batch >= 2) {
        id pso = pick_b4_pso(ctx, dtype);
        MSG1_V(enc, ctx->sel_setPso, pso);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)w_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_in, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_bias, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_out, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &mp, sizeof(mp), 4);
        MTLSize grid = { (batch + 3) / 4, (rows + 3) / 4, 1 };
        MTLSize tg   = { 128, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    } else if (batch == 1 && (w_off & 1) == 0) {
        id pso = pick_r4_pso(ctx, dtype);
        MSG1_V(enc, ctx->sel_setPso, pso);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)w_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_in, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_bias, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_out, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &mp, sizeof(mp), 4);
        MTLSize grid = { (rows + 7) / 8, 1, 1 };
        MTLSize tg   = { 64, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    } else {
        id pso = pick_1way_pso(ctx, dtype);
        MSG1_V(enc, ctx->sel_setPso, pso);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)w_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_in, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_bias, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, buf_out, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &mp, sizeof(mp), 4);
        MTLSize grid = { rows, batch, 1 };
        MTLSize tg   = { 32, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    }
}

static uint32_t run_quant_matmul(
    uint64_t ctx_h,
    uint32_t dtype,
    uint64_t w_off,
    const float *x, size_t x_len,
    const float *bias, size_t bias_len,
    float *out, size_t out_len,
    uint32_t batch, uint32_t rows, uint32_t cols
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !ctx->buf_weights || !x || !out || !is_supported_quant(dtype)) return 0;
    if (batch == 0 || rows == 0 || cols == 0) return 0;
    if (dtype == 12 && (cols % 256) != 0) return 0;
    if (dtype != 12 && (cols % 32) != 0) return 0;
    size_t x_bytes = (size_t)batch * cols * sizeof(float);
    size_t o_bytes = (size_t)batch * rows * sizeof(float);
    if (x_len < (size_t)batch * cols || out_len < (size_t)batch * rows) return 0;

    ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, x_bytes);
    ensure_buf(ctx, &ctx->buf_out, &ctx->cap_out, o_bytes);
    size_t b_bytes = (bias && bias_len >= rows) ? (size_t)rows * sizeof(float) : 16;
    ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, b_bytes);

    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, x_bytes);
    uint32_t has_b = 0;
    if (bias && bias_len >= rows) {
        memcpy(MSG0_P(ctx->buf_bias, ctx->sel_contents), bias, b_bytes);
        has_b = 1;
    }

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);
    encode_quant_matmul(ctx, enc, dtype, w_off, ctx->buf_x, ctx->buf_bias, ctx->buf_out, batch, rows, cols, has_b);
    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    size_t st = MSG0_U(cmd, ctx->sel_status);
    objc_autoreleasePoolPop(pool);
    if (st != 4) return 0; // MTLCommandBufferStatusCompleted == 4

    memcpy(out, MSG0_P(ctx->buf_out, ctx->sel_contents), o_bytes);
    return 1;
}

uint32_t ztb_metal_q8_0_matmul(
    uint64_t ctx_h, uint64_t w_off,
    const float *x, size_t x_len,
    const float *bias, size_t bias_len,
    float *out, size_t out_len,
    uint32_t batch, uint32_t rows, uint32_t cols
) {
    return run_quant_matmul(ctx_h, 8, w_off, x, x_len, bias, bias_len, out, out_len, batch, rows, cols);
}

uint32_t ztb_metal_q4_k_matmul(
    uint64_t ctx_h, uint64_t w_off,
    const float *x, size_t x_len,
    const float *bias, size_t bias_len,
    float *out, size_t out_len,
    uint32_t batch, uint32_t rows, uint32_t cols
) {
    return run_quant_matmul(ctx_h, 12, w_off, x, x_len, bias, bias_len, out, out_len, batch, rows, cols);
}

uint32_t ztb_metal_quant_matmul(
    uint64_t ctx_h, uint32_t dtype, uint64_t w_off,
    const float *x, size_t x_len,
    const float *bias, size_t bias_len,
    float *out, size_t out_len,
    uint32_t batch, uint32_t rows, uint32_t cols
) {
    return run_quant_matmul(ctx_h, dtype, w_off, x, x_len, bias, bias_len, out, out_len, batch, rows, cols);
}

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t batch;
    uint32_t group;
    uint32_t row_padded;
    uint32_t scale_is_f16;
    uint32_t has_bias;
} CTzfInt4Params;

uint32_t ztb_metal_tzf_int4_matmul(
    uint64_t ctx_h,
    uint64_t raw_off,
    uint64_t scale_off,
    uint32_t scale_is_f16,
    uint32_t group,
    uint32_t row_padded,
    const float *x, size_t x_len,
    const float *bias, size_t bias_len,
    float *out, size_t out_len,
    uint32_t batch, uint32_t rows, uint32_t cols
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !ctx->buf_weights || !x || !out) return 0;
    if (batch == 0 || rows == 0 || cols == 0 || group == 0 || row_padded < cols) return 0;
    if (x_len < (size_t)batch * cols || out_len < (size_t)batch * rows) return 0;

    size_t xb = (size_t)batch * cols * sizeof(float);
    size_t ob = (size_t)batch * rows * sizeof(float);
    size_t bb = (bias && bias_len >= rows) ? (size_t)rows * sizeof(float) : 16;
    ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, xb);
    ensure_buf(ctx, &ctx->buf_out, &ctx->cap_out, ob);
    ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, bb);

    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);
    uint32_t has_b = 0;
    if (bias && bias_len >= rows) {
        memcpy(MSG0_P(ctx->buf_bias, ctx->sel_contents), bias, bb);
        has_b = 1;
    }

    CTzfInt4Params tp = { rows, cols, batch, group, row_padded, scale_is_f16, has_b };

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);
    if (batch > 8) {
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_int4_mm64_h16);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)raw_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)scale_off, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_bias, 0, 3);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 4);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &tp, sizeof(tp), 5);
        MTLSize grid = { (batch + 31) / 32, (rows + 63) / 64, 1 };
        MTLSize tg   = { 256, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    } else if (batch >= 2) {
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_int4_b4);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)raw_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)scale_off, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_bias, 0, 3);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 4);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &tp, sizeof(tp), 5);
        MTLSize grid = { (batch + 3) / 4, (rows + 3) / 4, 1 };
        MTLSize tg   = { 128, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    } else {
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_int4);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)raw_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)scale_off, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_bias, 0, 3);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 4);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &tp, sizeof(tp), 5);
        MTLSize grid = { rows, batch, 1 };
        MTLSize tg   = { 32, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    }
    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    size_t st = MSG0_U(cmd, ctx->sel_status);
    objc_autoreleasePoolPop(pool);
    if (st != 4) return 0;

    memcpy(out, MSG0_P(ctx->buf_out, ctx->sel_contents), ob);
    return 1;
}

typedef struct {
    uint32_t in_c;
    uint32_t out_c;
    uint32_t seq_len;
    uint32_t k_size;
    uint32_t dilation;
    uint32_t stride;
} CConv1dParams;

static uint32_t run_vae_conv(
    uint64_t ctx_h, id pso,
    const float *x, size_t x_len,
    const float *w, size_t w_len,
    const float *b, size_t b_len,
    float *out, size_t out_len,
    CConv1dParams cp, uint32_t out_seq
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !x || !w || !b || !out) return 0;
    if (cp.in_c == 0 || cp.out_c == 0 || cp.seq_len == 0 || cp.k_size == 0 || cp.stride == 0 || out_seq == 0) return 0;
    size_t xb = x_len * sizeof(float);
    size_t wb = w_len * sizeof(float);
    size_t bb = b_len * sizeof(float);
    size_t ob = out_len * sizeof(float);
    pthread_mutex_lock(&ctx->mu);
    if (!ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, xb) ||
        !ensure_buf(ctx, &ctx->buf_w_tmp, &ctx->cap_w_tmp, wb) ||
        !ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, bb) ||
        !ensure_buf(ctx, &ctx->buf_out, &ctx->cap_out, ob)) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }

    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);
    memcpy(MSG0_P(ctx->buf_w_tmp, ctx->sel_contents), w, wb);
    memcpy(MSG0_P(ctx->buf_bias, ctx->sel_contents), b, bb);

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);
    MSG1_V(enc, ctx->sel_setPso, pso);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_w_tmp, 0, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_bias, 0, 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &cp, sizeof(cp), 4);

    MTLSize grid = { out_seq, cp.out_c, 1 };
    MTLSize tg   = { 16, 16, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, grid, tg);
    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    size_t st = MSG0_U(cmd, ctx->sel_status);
    objc_autoreleasePoolPop(pool);
    if (st != 4) { pthread_mutex_unlock(&ctx->mu); return 0; }

    memcpy(out, MSG0_P(ctx->buf_out, ctx->sel_contents), ob);
    pthread_mutex_unlock(&ctx->mu);
    return 1;
}

uint32_t ztb_metal_vae_conv1d_k1(
    uint64_t ctx_h,
    const float *x, size_t x_len,
    const float *w, size_t w_len,
    const float *b, size_t b_len,
    float *out, size_t out_len,
    uint32_t in_c, uint32_t out_c, uint32_t seq_len
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx) return 0;
    CConv1dParams cp = { in_c, out_c, seq_len, 1, 1, 1 };
    return run_vae_conv(ctx_h, ctx->pso_conv1d_k1, x, x_len, w, w_len, b, b_len, out, out_len, cp, seq_len);
}

uint32_t ztb_metal_vae_conv1d_dw(
    uint64_t ctx_h,
    const float *x, size_t x_len,
    const float *w, size_t w_len,
    const float *b, size_t b_len,
    float *out, size_t out_len,
    uint32_t ch, uint32_t seq_len, uint32_t k_size, uint32_t dilation
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx) return 0;
    CConv1dParams cp = { ch, ch, seq_len, k_size, dilation, 1 };
    return run_vae_conv(ctx_h, ctx->pso_conv1d_dw, x, x_len, w, w_len, b, b_len, out, out_len, cp, seq_len);
}

uint32_t ztb_metal_vae_conv_transpose1d(
    uint64_t ctx_h,
    const float *x, size_t x_len,
    const float *w, size_t w_len,
    const float *b, size_t b_len,
    float *out, size_t out_len,
    uint32_t in_c, uint32_t out_c, uint32_t in_len, uint32_t k_size, uint32_t stride
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx) return 0;
    CConv1dParams cp = { in_c, out_c, in_len, k_size, 1, stride };
    return run_vae_conv(ctx_h, ctx->pso_conv_tr1d, x, x_len, w, w_len, b, b_len, out, out_len, cp, in_len * stride);
}

uint32_t ztb_metal_vae_snake1d(
    uint64_t ctx_h,
    float *x, size_t x_len,
    const float *alpha, size_t alpha_len,
    uint32_t ch, uint32_t seq_len
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !x || !alpha || ch == 0 || seq_len == 0) return 0;
    if (x_len < (size_t)ch * seq_len || alpha_len < (size_t)ch) return 0;
    size_t xb = x_len * sizeof(float);
    size_t ab = alpha_len * sizeof(float);
    pthread_mutex_lock(&ctx->mu);
    if (!ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, xb) ||
        !ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, ab)) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }
    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);
    memcpy(MSG0_P(ctx->buf_bias, ctx->sel_contents), alpha, ab);

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_snake1d);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_bias, 0, 1);
    CConv1dParams cp = { ch, ch, seq_len, 1, 1, 1 };
    MSG3_VCPUU(enc, ctx->sel_setBytes, &cp, sizeof(cp), 2);
    MTLSize grid = { seq_len, ch, 1 };
    MTLSize tg   = { 16, 16, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, grid, tg);
    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    size_t st = MSG0_U(cmd, ctx->sel_status);
    objc_autoreleasePoolPop(pool);
    if (st != 4) { pthread_mutex_unlock(&ctx->mu); return 0; }

    memcpy(x, MSG0_P(ctx->buf_x, ctx->sel_contents), xb);
    pthread_mutex_unlock(&ctx->mu);
    return 1;
}

// Fused Q, K, V projection in ONE command buffer (1 memcpy in, 1 waitUntilCompleted)
uint32_t ztb_metal_qkv_proj(
    uint64_t ctx_h,
    uint32_t dtype,
    uint64_t wq_off, uint32_t q_rows,
    uint64_t wk_off, uint32_t k_rows,
    uint64_t wv_off, uint32_t v_rows,
    const float *x, size_t x_len,
    float *q_out, size_t q_len,
    float *k_out, size_t k_len,
    float *v_out, size_t v_len,
    uint32_t batch, uint32_t cols
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !ctx->buf_weights || !is_supported_quant(dtype) || batch == 0) return 0;
    size_t xb = (size_t)batch * cols * sizeof(float);
    size_t qb = (size_t)batch * q_rows * sizeof(float);
    size_t kb = (size_t)batch * k_rows * sizeof(float);
    size_t vb = (size_t)batch * v_rows * sizeof(float);
    if (x_len < (size_t)batch * cols || q_len < (size_t)batch * q_rows || k_len < (size_t)batch * k_rows || v_len < (size_t)batch * v_rows) return 0;

    ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, xb);
    ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, 16);
    ensure_buf(ctx, &ctx->buf_out, &ctx->cap_out, qb);
    ensure_buf(ctx, &ctx->buf_out2, &ctx->cap_out2, kb);
    ensure_buf(ctx, &ctx->buf_out3, &ctx->cap_out3, vb);
    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);
    encode_quant_matmul(ctx, enc, dtype, wq_off, ctx->buf_x, ctx->buf_bias, ctx->buf_out,  batch, q_rows, cols, 0);
    encode_quant_matmul(ctx, enc, dtype, wk_off, ctx->buf_x, ctx->buf_bias, ctx->buf_out2, batch, k_rows, cols, 0);
    encode_quant_matmul(ctx, enc, dtype, wv_off, ctx->buf_x, ctx->buf_bias, ctx->buf_out3, batch, v_rows, cols, 0);
    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    objc_autoreleasePoolPop(pool);

    memcpy(q_out, MSG0_P(ctx->buf_out, ctx->sel_contents), qb);
    memcpy(k_out, MSG0_P(ctx->buf_out2, ctx->sel_contents), kb);
    memcpy(v_out, MSG0_P(ctx->buf_out3, ctx->sel_contents), vb);
    return 1;
}

// Fused SwiGLU FFN: down(silu(gate(x)) * up(x)) in ONE command buffer!
uint32_t ztb_metal_ffn_swiglu(
    uint64_t ctx_h,
    uint32_t dtype,
    uint64_t wgate_off, uint64_t wup_off, uint64_t wdown_off,
    const float *x, size_t x_len,
    float *out, size_t out_len,
    uint32_t batch, uint32_t d_model, uint32_t ffn_dim
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !ctx->buf_weights || !is_supported_quant(dtype) || batch == 0) return 0;
    size_t xb = (size_t)batch * d_model * sizeof(float);
    size_t fb = (size_t)batch * ffn_dim * sizeof(float);
    if (x_len < (size_t)batch * d_model || out_len < (size_t)batch * d_model) return 0;

    ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, xb);
    ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, 16);
    ensure_buf(ctx, &ctx->buf_out, &ctx->cap_out, fb);   // gate
    ensure_buf(ctx, &ctx->buf_out2, &ctx->cap_out2, fb); // up
    ensure_buf(ctx, &ctx->buf_out3, &ctx->cap_out3, xb); // down
    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);

    encode_quant_matmul(ctx, enc, dtype, wgate_off, ctx->buf_x, ctx->buf_bias, ctx->buf_out,  batch, ffn_dim, d_model, 0);
    encode_quant_matmul(ctx, enc, dtype, wup_off,   ctx->buf_x, ctx->buf_bias, ctx->buf_out2, batch, ffn_dim, d_model, 0);

    uint32_t n_ffn = batch * ffn_dim;
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_silu_mul);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out2, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &n_ffn, sizeof(n_ffn), 2);
    MTLSize gs = { n_ffn, 1, 1 };
    MTLSize ts = { 256, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, gs, ts);

    encode_quant_matmul(ctx, enc, dtype, wdown_off, ctx->buf_out, ctx->buf_bias, ctx->buf_out3, batch, d_model, ffn_dim, 0);

    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    size_t st = MSG0_U(cmd, ctx->sel_status);
    objc_autoreleasePoolPop(pool);
    if (st != 4) return 0;

    memcpy(out, MSG0_P(ctx->buf_out3, ctx->sel_contents), xb);
    return 1;
}

// Fused GeGLU FFN: down(gelu_tanh(gate(x)) * up(x)) in ONE command buffer (EmbeddingGemma / Gemma4)!
uint32_t ztb_metal_ffn_geglu(
    uint64_t ctx_h,
    uint32_t dtype_gate, uint64_t wgate_off,
    uint32_t dtype_up,   uint64_t wup_off,
    uint32_t dtype_down, uint64_t wdown_off,
    const float *x, size_t x_len,
    float *out, size_t out_len,
    uint32_t batch, uint32_t d_model, uint32_t ffn_dim
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !ctx->buf_weights || batch == 0) return 0;
    if (!is_supported_quant(dtype_gate) || !is_supported_quant(dtype_up) || !is_supported_quant(dtype_down)) return 0;
    size_t xb = (size_t)batch * d_model * sizeof(float);
    size_t fb = (size_t)batch * ffn_dim * sizeof(float);
    if (x_len < (size_t)batch * d_model || out_len < (size_t)batch * d_model) return 0;

    ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, xb);
    ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, 16);
    ensure_buf(ctx, &ctx->buf_out, &ctx->cap_out, fb);   // gate
    ensure_buf(ctx, &ctx->buf_out2, &ctx->cap_out2, fb); // up
    ensure_buf(ctx, &ctx->buf_out3, &ctx->cap_out3, xb); // down
    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);

    encode_quant_matmul(ctx, enc, dtype_gate, wgate_off, ctx->buf_x, ctx->buf_bias, ctx->buf_out,  batch, ffn_dim, d_model, 0);
    encode_quant_matmul(ctx, enc, dtype_up,   wup_off,   ctx->buf_x, ctx->buf_bias, ctx->buf_out2, batch, ffn_dim, d_model, 0);

    uint32_t n_ffn = batch * ffn_dim;
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_gelu_mul);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out2, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &n_ffn, sizeof(n_ffn), 2);
    MTLSize gs = { n_ffn, 1, 1 };
    MTLSize ts = { 256, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, gs, ts);

    encode_quant_matmul(ctx, enc, dtype_down, wdown_off, ctx->buf_out, ctx->buf_bias, ctx->buf_out3, batch, d_model, ffn_dim, 0);

    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    size_t st = MSG0_U(cmd, ctx->sel_status);
    objc_autoreleasePoolPop(pool);
    if (st != 4) return 0;

    memcpy(out, MSG0_P(ctx->buf_out3, ctx->sel_contents), xb);
    return 1;
}

// Fused AudioVAE V2 ResidualUnit on GPU in ONE command buffer:
// tmp1 = snake1d(x, a0) -> tmp2 = dw_conv7(tmp1) -> snake1d(tmp2, a1) -> tmp1 = pw_conv1(tmp2) -> x += tmp1
uint32_t ztb_metal_vae_res_unit(
    uint64_t ctx_h,
    float *x, size_t x_len,
    const float *a0, size_t a0_len,
    const float *dw_w, size_t dw_w_len,
    const float *dw_b, size_t dw_b_len,
    const float *a1, size_t a1_len,
    const float *pw_w, size_t pw_w_len,
    const float *pw_b, size_t pw_b_len,
    uint32_t ch, uint32_t seq_len, uint32_t dilation
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !x) return 0;
    size_t xb = (size_t)ch * seq_len * sizeof(float);
    if (x_len < (size_t)ch * seq_len) return 0;

    ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, xb);
    ensure_buf(ctx, &ctx->buf_out, &ctx->cap_out, xb);   // tmp1
    ensure_buf(ctx, &ctx->buf_out2, &ctx->cap_out2, xb); // tmp2
    ensure_buf(ctx, &ctx->buf_a0, &ctx->cap_a0, a0_len * sizeof(float));
    ensure_buf(ctx, &ctx->buf_a1, &ctx->cap_a1, a1_len * sizeof(float));
    ensure_buf(ctx, &ctx->buf_w_tmp, &ctx->cap_w_tmp, dw_w_len * sizeof(float));
    ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, dw_b_len * sizeof(float));
    ensure_buf(ctx, &ctx->buf_w2, &ctx->cap_w2, pw_w_len * sizeof(float));
    ensure_buf(ctx, &ctx->buf_b2, &ctx->cap_b2, pw_b_len * sizeof(float));

    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);
    memcpy(MSG0_P(ctx->buf_out, ctx->sel_contents), x, xb);
    memcpy(MSG0_P(ctx->buf_a0, ctx->sel_contents), a0, a0_len * sizeof(float));
    memcpy(MSG0_P(ctx->buf_a1, ctx->sel_contents), a1, a1_len * sizeof(float));
    memcpy(MSG0_P(ctx->buf_w_tmp, ctx->sel_contents), dw_w, dw_w_len * sizeof(float));
    memcpy(MSG0_P(ctx->buf_bias, ctx->sel_contents), dw_b, dw_b_len * sizeof(float));
    memcpy(MSG0_P(ctx->buf_w2, ctx->sel_contents), pw_w, pw_w_len * sizeof(float));
    memcpy(MSG0_P(ctx->buf_b2, ctx->sel_contents), pw_b, pw_b_len * sizeof(float));

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);
    MTLSize grid2 = { seq_len, ch, 1 };
    MTLSize tg2   = { 16, 16, 1 };
    CConv1dParams cp_dw = { ch, ch, seq_len, 7, dilation, 1 };
    CConv1dParams cp_pw = { ch, ch, seq_len, 1, 1, 1 };

    // 1. snake1d(tmp1, a0)
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_snake1d);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_a0, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &cp_pw, sizeof(cp_pw), 2);
    MSG2_VSIZE(enc, ctx->sel_dispatchT, grid2, tg2);

    // 2. dw_conv7(tmp1 -> tmp2)
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_conv1d_dw);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_w_tmp, 0, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_bias, 0, 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out2, 0, 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &cp_dw, sizeof(cp_dw), 4);
    MSG2_VSIZE(enc, ctx->sel_dispatchT, grid2, tg2);

    // 3. snake1d(tmp2, a1)
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_snake1d);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out2, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_a1, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &cp_pw, sizeof(cp_pw), 2);
    MSG2_VSIZE(enc, ctx->sel_dispatchT, grid2, tg2);

    // 4. pw_conv1(tmp2 -> tmp1)
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_conv1d_k1);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out2, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_w2, 0, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_b2, 0, 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &cp_pw, sizeof(cp_pw), 4);
    MSG2_VSIZE(enc, ctx->sel_dispatchT, grid2, tg2);

    // 5. x += tmp1
    uint32_t total = ch * seq_len;
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_add);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &total, sizeof(total), 2);
    MTLSize g1 = { total, 1, 1 };
    MTLSize t1 = { 256, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, g1, t1);

    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    objc_autoreleasePoolPop(pool);

    memcpy(x, MSG0_P(ctx->buf_x, ctx->sel_contents), xb);
    return 1;
}

typedef struct {
    uint32_t batch;
    uint32_t d_model;
    float eps;
} CRmsNormParams;

typedef struct {
    uint32_t batch;
    uint32_t seq_len;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
} CRopeParams;

typedef struct {
    uint32_t n_seqs;
    uint32_t seq_len;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float attn_scale;
} CBidirAttnParams;

// Full-stack bidirectional MiniCPM-4 transformer (ALL layers + final output_norm)
// inside ONE single MTLCommandBuffer: 1 memcpy in, 1 commit+waitUntilCompleted, 1 memcpy out!
uint32_t ztb_metal_bidir_stack(
    uint64_t ctx_h,
    float *x, size_t x_len,
    const float *norms, size_t norms_len,
    const float *cos_all, size_t cos_len,
    const float *sin_all, size_t sin_len,
    const uint64_t *w_offs, size_t w_offs_len,
    const uint32_t *w_dtypes, size_t w_dtypes_len,
    uint32_t n_layers,
    uint32_t n_seqs,
    uint32_t seq_len,
    uint32_t d_model,
    uint32_t ffn_dim,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float rms_eps,
    uint32_t use_rope
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !ctx->buf_weights || !x || !norms || !w_offs || !w_dtypes) return 0;
    if (n_layers == 0 || n_seqs == 0 || seq_len == 0 || d_model == 0 || ffn_dim == 0) return 0;
    if (n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || (n_heads % n_kv_heads) != 0) return 0;

    uint32_t batch  = n_seqs * seq_len;
    uint32_t q_dim  = n_heads * head_dim;
    uint32_t kv_dim = n_kv_heads * head_dim;
    uint32_t half_d = head_dim / 2;

    if (x_len < (size_t)batch * d_model) return 0;
    if (norms_len < (size_t)(2 * n_layers + 1) * d_model) return 0;
    if (w_offs_len < (size_t)n_layers * 7 || w_dtypes_len < (size_t)n_layers * 7) return 0;
    if (use_rope != 0) {
        if (!cos_all || !sin_all || half_d == 0) return 0;
        if (cos_len < (size_t)seq_len * half_d || sin_len < (size_t)seq_len * half_d) return 0;
    }

    for (uint32_t i = 0; i < n_layers * 7; ++i) {
        if (!is_supported_quant(w_dtypes[i])) return 0;
    }

    size_t xb     = (size_t)batch * d_model * sizeof(float);
    size_t qb     = (size_t)batch * q_dim   * sizeof(float);
    size_t kvb    = (size_t)batch * kv_dim  * sizeof(float);
    size_t fb     = (size_t)batch * ffn_dim * sizeof(float);
    size_t normsb = (size_t)(2 * n_layers + 1) * d_model * sizeof(float);
    size_t ropeb  = (use_rope != 0) ? ((size_t)seq_len * half_d * sizeof(float)) : 16;

    ensure_buf(ctx, &ctx->buf_x,        &ctx->cap_x,        xb);
    ensure_buf(ctx, &ctx->buf_bias,     &ctx->cap_bias,     16);
    ensure_buf(ctx, &ctx->buf_st_norm,  &ctx->cap_st_norm,  xb);
    ensure_buf(ctx, &ctx->buf_st_q,     &ctx->cap_st_q,     qb);
    ensure_buf(ctx, &ctx->buf_st_k,     &ctx->cap_st_k,     kvb);
    ensure_buf(ctx, &ctx->buf_st_v,     &ctx->cap_st_v,     kvb);
    ensure_buf(ctx, &ctx->buf_st_attn,  &ctx->cap_st_attn,  qb);
    ensure_buf(ctx, &ctx->buf_st_proj,  &ctx->cap_st_proj,  xb);
    ensure_buf(ctx, &ctx->buf_st_gate,  &ctx->cap_st_gate,  fb);
    ensure_buf(ctx, &ctx->buf_st_up,    &ctx->cap_st_up,    fb);
    ensure_buf(ctx, &ctx->buf_st_norms, &ctx->cap_st_norms, normsb);
    ensure_buf(ctx, &ctx->buf_st_cos,   &ctx->cap_st_cos,   ropeb);
    ensure_buf(ctx, &ctx->buf_st_sin,   &ctx->cap_st_sin,   ropeb);

    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);
    memcpy(MSG0_P(ctx->buf_st_norms, ctx->sel_contents), norms, normsb);
    if (use_rope != 0) {
        memcpy(MSG0_P(ctx->buf_st_cos, ctx->sel_contents), cos_all, ropeb);
        memcpy(MSG0_P(ctx->buf_st_sin, ctx->sel_contents), sin_all, ropeb);
    }

    CRmsNormParams rn_p = { batch, d_model, rms_eps };
    CRopeParams rope_p  = { batch, seq_len, n_heads, n_kv_heads, head_dim };
    float attn_scale = 1.0f / __builtin_sqrtf((float)head_dim);
    CBidirAttnParams attn_p = { n_seqs, seq_len, n_heads, n_kv_heads, head_dim, attn_scale };

    uint32_t n_bd  = batch * d_model;
    uint32_t n_ffn = batch * ffn_dim;
    MTLSize rn_grid   = { batch, 1, 1 };
    MTLSize rn_tg     = { 256, 1, 1 };
    MTLSize rope_grid = { half_d, n_heads + n_kv_heads, batch };
    MTLSize rope_tg   = { (half_d < 32) ? half_d : 32, 1, 1 };
    MTLSize attn_grid = { n_heads, seq_len, n_seqs };
    MTLSize attn_tg   = { 32, 1, 1 };
    MTLSize bd_grid   = { n_bd, 1, 1 };
    MTLSize ffn_grid  = { n_ffn, 1, 1 };
    MTLSize t256      = { 256, 1, 1 };

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);

    for (uint32_t l = 0; l < n_layers; ++l) {
        size_t attn_norm_off = (size_t)(2 * l)     * d_model * sizeof(float);
        size_t ffn_norm_off  = (size_t)(2 * l + 1) * d_model * sizeof(float);
        uint32_t wb = l * 7;

        // 1. Attn RMSNorm: buf_x -> buf_st_norm
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_rms_norm);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norms, attn_norm_off, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norm, 0, 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &rn_p, sizeof(rn_p), 3);
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, rn_grid, rn_tg);

        // 2. Q, K, V projections
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 0], w_offs[wb + 0], ctx->buf_st_norm, ctx->buf_bias, ctx->buf_st_q, batch, q_dim,  d_model, 0);
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 1], w_offs[wb + 1], ctx->buf_st_norm, ctx->buf_bias, ctx->buf_st_k, batch, kv_dim, d_model, 0);
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 2], w_offs[wb + 2], ctx->buf_st_norm, ctx->buf_bias, ctx->buf_st_v, batch, kv_dim, d_model, 0);

        // 3. RoPE on Q and K in-place
        if (use_rope != 0) {
            MSG1_V(enc, ctx->sel_setPso, ctx->pso_rope);
            MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_q, 0, 0);
            MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_k, 0, 1);
            MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_cos, 0, 2);
            MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_sin, 0, 3);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &rope_p, sizeof(rope_p), 4);
            MSG2_VSIZE(enc, ctx->sel_dispatchT, rope_grid, rope_tg);
        }

        // 4. Bidirectional GQA Attention: (q, k, v) -> buf_st_attn
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_bidir_attn);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_q, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_k, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_v, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_attn, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &attn_p, sizeof(attn_p), 4);
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, attn_grid, attn_tg);

        // 5. Wo projection + residual add into buf_x
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 3], w_offs[wb + 3], ctx->buf_st_attn, ctx->buf_bias, ctx->buf_st_proj, batch, d_model, q_dim, 0);
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_add);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_proj, 0, 1);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &n_bd, sizeof(n_bd), 2);
        MSG2_VSIZE(enc, ctx->sel_dispatchT, bd_grid, t256);

        // 6. FFN RMSNorm: buf_x -> buf_st_norm
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_rms_norm);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norms, ffn_norm_off, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norm, 0, 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &rn_p, sizeof(rn_p), 3);
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, rn_grid, rn_tg);

        // 7. SwiGLU FFN: gate, up, silu_mul, down + residual add into buf_x
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 4], w_offs[wb + 4], ctx->buf_st_norm, ctx->buf_bias, ctx->buf_st_gate, batch, ffn_dim, d_model, 0);
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 5], w_offs[wb + 5], ctx->buf_st_norm, ctx->buf_bias, ctx->buf_st_up,   batch, ffn_dim, d_model, 0);
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_silu_mul);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_gate, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_up,   0, 1);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &n_ffn, sizeof(n_ffn), 2);
        MSG2_VSIZE(enc, ctx->sel_dispatchT, ffn_grid, t256);

        encode_quant_matmul(ctx, enc, w_dtypes[wb + 6], w_offs[wb + 6], ctx->buf_st_gate, ctx->buf_bias, ctx->buf_st_proj, batch, d_model, ffn_dim, 0);
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_add);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_proj, 0, 1);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &n_bd, sizeof(n_bd), 2);
        MSG2_VSIZE(enc, ctx->sel_dispatchT, bd_grid, t256);
    }

    // Final output_norm: buf_x -> buf_st_norm
    size_t out_norm_off = (size_t)(2 * n_layers) * d_model * sizeof(float);
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_rms_norm);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norms, out_norm_off, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norm, 0, 2);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &rn_p, sizeof(rn_p), 3);
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, rn_grid, rn_tg);

    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    size_t st = MSG0_U(cmd, ctx->sel_status);
    objc_autoreleasePoolPop(pool);
    if (st != 4) return 0;

    memcpy(x, MSG0_P(ctx->buf_st_norm, ctx->sel_contents), xb);
    return 1;
}

typedef struct {
    id buf_k;
    id buf_v;
    uint32_t n_layers;
    uint32_t n_kv_heads;
    uint32_t max_seq;
    uint32_t head_dim;
    SEL sel_release;
} ZtbMetalKv;

uint64_t ztb_metal_kv_alloc(
    uint64_t ctx_h,
    uint32_t n_layers,
    uint32_t n_kv_heads,
    uint32_t max_seq,
    uint32_t head_dim
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || n_layers == 0 || n_kv_heads == 0 || max_seq == 0 || head_dim == 0) return 0;
    size_t total_bytes = (size_t)n_layers * n_kv_heads * max_seq * head_dim * sizeof(float);
    size_t alloc_sz = (total_bytes + 16383) & ~(size_t)16383;
    ZtbMetalKv *kv = (ZtbMetalKv *)calloc(1, sizeof(ZtbMetalKv));
    if (!kv) return 0;
    // MTLResourceStorageModePrivate = 0x20 (GPU-resident KV-cache, zero CPU copies)
    kv->buf_k = MSG2_UU(ctx->device, ctx->sel_newBufWithLen, alloc_sz, 0x20);
    kv->buf_v = MSG2_UU(ctx->device, ctx->sel_newBufWithLen, alloc_sz, 0x20);
    if (!kv->buf_k || !kv->buf_v) {
        if (kv->buf_k) MSG0_V(kv->buf_k, ctx->sel_release);
        if (kv->buf_v) MSG0_V(kv->buf_v, ctx->sel_release);
        free(kv);
        return 0;
    }
    kv->n_layers    = n_layers;
    kv->n_kv_heads  = n_kv_heads;
    kv->max_seq     = max_seq;
    kv->head_dim    = head_dim;
    kv->sel_release = ctx->sel_release;
    return (uint64_t)(uintptr_t)kv;
}

void ztb_metal_kv_free(uint64_t kv_h) {
    ZtbMetalKv *kv = (ZtbMetalKv *)(uintptr_t)kv_h;
    if (!kv) return;
    if (kv->buf_k) MSG0_V(kv->buf_k, kv->sel_release);
    if (kv->buf_v) MSG0_V(kv->buf_v, kv->sel_release);
    free(kv);
}

typedef struct {
    uint32_t n_toks;
    uint32_t start_pos;
    uint32_t layer_idx;
    uint32_t max_seq;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t use_rope;
} CCausalRopeKvParams;

typedef struct {
    uint32_t n_toks;
    uint32_t start_pos;
    uint32_t layer_idx;
    uint32_t max_seq;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float attn_scale;
} CCausalAttnParams;

// Full-stack causal MiniCPM-4 transformer (ALL layers of TSLM 28L or RALM 8L + final output_norm)
// with persistent GPU-resident KV-cache inside ONE single MTLCommandBuffer!
uint32_t ztb_metal_causal_stack(
    uint64_t ctx_h,
    uint64_t kv_h,
    float *x, size_t x_len,
    const float *norms, size_t norms_len,
    const float *cos_all, size_t cos_len,
    const float *sin_all, size_t sin_len,
    const uint64_t *w_offs, size_t w_offs_len,
    const uint32_t *w_dtypes, size_t w_dtypes_len,
    uint32_t n_layers,
    uint32_t n_toks,
    uint32_t start_pos,
    uint32_t d_model,
    uint32_t ffn_dim,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float rms_eps,
    uint32_t use_rope
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    ZtbMetalKv *kv   = (ZtbMetalKv *)(uintptr_t)kv_h;
    if (!ctx || !ctx->buf_weights || !kv || !kv->buf_k || !kv->buf_v) return 0;
    if (!x || !norms || !w_offs || !w_dtypes) return 0;
    if (n_layers == 0 || n_toks == 0 || d_model == 0 || ffn_dim == 0) return 0;
    if (n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || (n_heads % n_kv_heads) != 0) return 0;
    if (n_layers != kv->n_layers || n_kv_heads != kv->n_kv_heads || head_dim != kv->head_dim) return 0;
    if (start_pos + n_toks > kv->max_seq) return 0;

    uint32_t q_dim  = n_heads * head_dim;
    uint32_t kv_dim = n_kv_heads * head_dim;
    uint32_t half_d = head_dim / 2;

    if (x_len < (size_t)n_toks * d_model) return 0;
    if (norms_len < (size_t)(2 * n_layers + 1) * d_model) return 0;
    if (w_offs_len < (size_t)n_layers * 7 || w_dtypes_len < (size_t)n_layers * 7) return 0;
    if (use_rope != 0) {
        if (!cos_all || !sin_all || half_d == 0) return 0;
        if (cos_len < (size_t)n_toks * half_d || sin_len < (size_t)n_toks * half_d) return 0;
    }
    for (uint32_t i = 0; i < n_layers * 7; ++i) {
        if (!is_supported_quant(w_dtypes[i])) return 0;
    }

    size_t xb     = (size_t)n_toks * d_model * sizeof(float);
    size_t qb     = (size_t)n_toks * q_dim   * sizeof(float);
    size_t kvb    = (size_t)n_toks * kv_dim  * sizeof(float);
    size_t fb     = (size_t)n_toks * ffn_dim * sizeof(float);
    size_t normsb = (size_t)(2 * n_layers + 1) * d_model * sizeof(float);
    size_t ropeb  = (use_rope != 0) ? ((size_t)n_toks * half_d * sizeof(float)) : 16;

    ensure_buf(ctx, &ctx->buf_x,        &ctx->cap_x,        xb);
    ensure_buf(ctx, &ctx->buf_bias,     &ctx->cap_bias,     16);
    ensure_buf(ctx, &ctx->buf_st_norm,  &ctx->cap_st_norm,  xb);
    ensure_buf(ctx, &ctx->buf_st_q,     &ctx->cap_st_q,     qb);
    ensure_buf(ctx, &ctx->buf_st_k,     &ctx->cap_st_k,     kvb);
    ensure_buf(ctx, &ctx->buf_st_v,     &ctx->cap_st_v,     kvb);
    ensure_buf(ctx, &ctx->buf_st_attn,  &ctx->cap_st_attn,  qb);
    ensure_buf(ctx, &ctx->buf_st_proj,  &ctx->cap_st_proj,  xb);
    ensure_buf(ctx, &ctx->buf_st_gate,  &ctx->cap_st_gate,  fb);
    ensure_buf(ctx, &ctx->buf_st_up,    &ctx->cap_st_up,    fb);
    ensure_buf(ctx, &ctx->buf_st_norms, &ctx->cap_st_norms, normsb);
    ensure_buf(ctx, &ctx->buf_st_cos,   &ctx->cap_st_cos,   ropeb);
    ensure_buf(ctx, &ctx->buf_st_sin,   &ctx->cap_st_sin,   ropeb);

    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);
    memcpy(MSG0_P(ctx->buf_st_norms, ctx->sel_contents), norms, normsb);
    if (use_rope != 0) {
        memcpy(MSG0_P(ctx->buf_st_cos, ctx->sel_contents), cos_all, ropeb);
        memcpy(MSG0_P(ctx->buf_st_sin, ctx->sel_contents), sin_all, ropeb);
    }

    CRmsNormParams rn_p = { n_toks, d_model, rms_eps };
    float attn_scale = 1.0f / __builtin_sqrtf((float)head_dim);

    uint32_t n_bd  = n_toks * d_model;
    uint32_t n_ffn = n_toks * ffn_dim;
    MTLSize rn_grid   = { n_toks, 1, 1 };
    MTLSize rn_tg     = { 256, 1, 1 };
    MTLSize rkv_grid  = { half_d, n_heads + n_kv_heads, n_toks };
    MTLSize rkv_tg    = { (half_d < 32) ? half_d : 32, 1, 1 };
    MTLSize attn_grid = { n_heads, n_toks, 1 };
    MTLSize attn_tg   = { 32, 1, 1 };
    MTLSize bd_grid   = { n_bd, 1, 1 };
    MTLSize ffn_grid  = { n_ffn, 1, 1 };
    MTLSize t256      = { 256, 1, 1 };

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);

    for (uint32_t l = 0; l < n_layers; ++l) {
        size_t attn_norm_off = (size_t)(2 * l)     * d_model * sizeof(float);
        size_t ffn_norm_off  = (size_t)(2 * l + 1) * d_model * sizeof(float);
        uint32_t wb = l * 7;

        // 1. Attn RMSNorm: buf_x -> buf_st_norm
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_rms_norm);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norms, attn_norm_off, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norm, 0, 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &rn_p, sizeof(rn_p), 3);
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, rn_grid, rn_tg);

        // 2. Q, K, V projections
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 0], w_offs[wb + 0], ctx->buf_st_norm, ctx->buf_bias, ctx->buf_st_q, n_toks, q_dim,  d_model, 0);
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 1], w_offs[wb + 1], ctx->buf_st_norm, ctx->buf_bias, ctx->buf_st_k, n_toks, kv_dim, d_model, 0);
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 2], w_offs[wb + 2], ctx->buf_st_norm, ctx->buf_bias, ctx->buf_st_v, n_toks, kv_dim, d_model, 0);

        // 3. Fused LongRoPE (Q & K) + write K, V into GPU-resident KV-cache
        CCausalRopeKvParams rkv_p = { n_toks, start_pos, l, kv->max_seq, n_heads, n_kv_heads, head_dim, use_rope };
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_causal_rope_kv);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_q, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_k, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_v, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, kv->buf_k, 0, 3);
        MSG3_VPUU(enc, ctx->sel_setBuf, kv->buf_v, 0, 4);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_cos, 0, 5);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_sin, 0, 6);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &rkv_p, sizeof(rkv_p), 7);
        MSG2_VSIZE(enc, ctx->sel_dispatchT, rkv_grid, rkv_tg);

        // 4. Causal GQA Attention over GPU KV-cache
        CCausalAttnParams ca_p = { n_toks, start_pos, l, kv->max_seq, n_heads, n_kv_heads, head_dim, attn_scale };
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_causal_attn);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_q, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, kv->buf_k, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, kv->buf_v, 0, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_attn, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &ca_p, sizeof(ca_p), 4);
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, attn_grid, attn_tg);

        // 5. Wo projection + residual add into buf_x
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 3], w_offs[wb + 3], ctx->buf_st_attn, ctx->buf_bias, ctx->buf_st_proj, n_toks, d_model, q_dim, 0);
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_add);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_proj, 0, 1);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &n_bd, sizeof(n_bd), 2);
        MSG2_VSIZE(enc, ctx->sel_dispatchT, bd_grid, t256);

        // 6. FFN RMSNorm: buf_x -> buf_st_norm
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_rms_norm);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norms, ffn_norm_off, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norm, 0, 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &rn_p, sizeof(rn_p), 3);
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, rn_grid, rn_tg);

        // 7. SwiGLU FFN: gate, up, silu_mul, down + residual add into buf_x
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 4], w_offs[wb + 4], ctx->buf_st_norm, ctx->buf_bias, ctx->buf_st_gate, n_toks, ffn_dim, d_model, 0);
        encode_quant_matmul(ctx, enc, w_dtypes[wb + 5], w_offs[wb + 5], ctx->buf_st_norm, ctx->buf_bias, ctx->buf_st_up,   n_toks, ffn_dim, d_model, 0);
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_silu_mul);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_gate, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_up,   0, 1);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &n_ffn, sizeof(n_ffn), 2);
        MSG2_VSIZE(enc, ctx->sel_dispatchT, ffn_grid, t256);

        encode_quant_matmul(ctx, enc, w_dtypes[wb + 6], w_offs[wb + 6], ctx->buf_st_gate, ctx->buf_bias, ctx->buf_st_proj, n_toks, d_model, ffn_dim, 0);
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_add);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_proj, 0, 1);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &n_bd, sizeof(n_bd), 2);
        MSG2_VSIZE(enc, ctx->sel_dispatchT, bd_grid, t256);
    }

    // Final output_norm: buf_x -> buf_st_norm
    size_t out_norm_off = (size_t)(2 * n_layers) * d_model * sizeof(float);
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_rms_norm);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norms, out_norm_off, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_st_norm, 0, 2);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &rn_p, sizeof(rn_p), 3);
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, rn_grid, rn_tg);

    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    size_t st = MSG0_U(cmd, ctx->sel_status);
    objc_autoreleasePoolPop(pool);
    if (st != 4) return 0;

    memcpy(x, MSG0_P(ctx->buf_st_norm, ctx->sel_contents), xb);
    return 1;
}
