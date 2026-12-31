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
"    uint accum;\n"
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
"        ulong oi = (ulong)b * p.rows + r;\n"
"        if (p.accum != 0) out[oi] += sum; else out[oi] = sum;\n"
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
"        if (p.accum != 0) {\n"
"            out[(ulong)b0 * p.rows + r] += s0 + bv;\n"
"            if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] += s1 + bv;\n"
"            if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] += s2 + bv;\n"
"            if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] += s3 + bv;\n"
"        } else {\n"
"            out[(ulong)b0 * p.rows + r] = s0 + bv;\n"
"            if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] = s1 + bv;\n"
"            if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] = s2 + bv;\n"
"            if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] = s3 + bv;\n"
"        }\n"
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
"        uint g = (p.group == 64) ? (kb >> 1) : (c_ok ? (c / p.group) : 0);\n"
"        device const half *sc_h = (device const half *)scale_buf;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r = r_base + a_row + i;\n"
"            half wv = half(0.0f);\n"
"            if (r < p.rows && c_ok) {\n"
"                ulong idx = (ulong)r * p.row_padded + c;\n"
"                uchar byte = raw_buf[idx >> 1];\n"
"                uint nib = ((idx & 1) == 0) ? (byte & 0x0Fu) : (byte >> 4);\n"
"                half sc = (p.scale_is_f16 != 0) ? sc_h[(ulong)r * gpr + g] : half(read_tzf_scale(scale_buf, (ulong)r * gpr + g, 0));\n"
"                wv = half(int(nib) - 8) * sc;\n"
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
"                ulong oi = (ulong)b * p.rows + r;\n"
"                if (p.accum != 0) out[oi] += val; else out[oi] = val;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_int4_matmul_mm64_h64(\n"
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
"    uint b_base = tgid.x * 64;\n"
"    uint r_base = tgid.y * 64;\n"
"    if (r_base >= p.rows || b_base >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_kblocks = (cols + 31) / 32;\n"
"    uint gpr = p.row_padded / p.group;\n"
"    uint n_valid = min(64u, p.batch - b_base);\n"
"    threadgroup half smem[8192];\n"
"    threadgroup half *sa = smem;\n"
"    threadgroup half *sb = smem + 2048;\n"
"    uint sg_m = sgid >> 1;\n"
"    uint sg_n = sgid & 1;\n"
"    uint a_row = sg_m * 16;\n"
"    uint b_col = sg_n * 32;\n"
"    uint load_row = sgid * 8;\n"
"    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    bool do_c0 = (n_valid > b_col);\n"
"    bool do_c1 = (n_valid > b_col + 8);\n"
"    bool do_c2 = (n_valid > b_col + 16);\n"
"    bool do_c3 = (n_valid > b_col + 24);\n"
"    uint n_load = min(64u, (n_valid + 7u) & ~7u);\n"
"    for (uint kb = 0; kb < n_kblocks; ++kb) {\n"
"        uint c = kb * 32 + lane;\n"
"        bool c_ok = (c < cols);\n"
"        uint g = (p.group == 64) ? (kb >> 1) : (c_ok ? (c / p.group) : 0);\n"
"        device const half *sc_h = (device const half *)scale_buf;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r = r_base + load_row + i;\n"
"            half wv = half(0.0f);\n"
"            if (r < p.rows && c_ok) {\n"
"                ulong idx = (ulong)r * p.row_padded + c;\n"
"                uchar byte = raw_buf[idx >> 1];\n"
"                uint nib = ((idx & 1) == 0) ? (byte & 0x0Fu) : (byte >> 4);\n"
"                half sc = (p.scale_is_f16 != 0) ? sc_h[(ulong)r * gpr + g] : half(read_tzf_scale(scale_buf, (ulong)r * gpr + g, 0));\n"
"                wv = half(int(nib) - 8) * sc;\n"
"            }\n"
"            sa[(load_row + i) * 32 + lane] = wv;\n"
"        }\n"
"        for (uint n_loc = sgid; n_loc < n_load; n_loc += 8) {\n"
"            sb[n_loc * 32 + lane] = (n_loc < n_valid && c_ok) ? half(x[(ulong)(b_base + n_loc) * cols + c]) : half(0.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint kk = 0; kk < 32; kk += 8) {\n"
"            simdgroup_half8x8 ma0, ma1, mb;\n"
"            simdgroup_load(ma0, sa + a_row * 32 + kk, 32);\n"
"            simdgroup_load(ma1, sa + (a_row + 8) * 32 + kk, 32);\n"
"            if (do_c0) {\n"
"                simdgroup_load(mb, sb + b_col * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c00, ma0, mb, c00);\n"
"                simdgroup_multiply_accumulate(c10, ma1, mb, c10);\n"
"            }\n"
"            if (do_c1) {\n"
"                simdgroup_load(mb, sb + (b_col + 8) * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c01, ma0, mb, c01);\n"
"                simdgroup_multiply_accumulate(c11, ma1, mb, c11);\n"
"            }\n"
"            if (do_c2) {\n"
"                simdgroup_load(mb, sb + (b_col + 16) * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c02, ma0, mb, c02);\n"
"                simdgroup_multiply_accumulate(c12, ma1, mb, c12);\n"
"            }\n"
"            if (do_c3) {\n"
"                simdgroup_load(mb, sb + (b_col + 24) * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c03, ma0, mb, c03);\n"
"                simdgroup_multiply_accumulate(c13, ma1, mb, c13);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    threadgroup float *sc = (threadgroup float *)smem;\n"
"    if (do_c0) { simdgroup_store(c00, sc + a_row * 64 + b_col, 64);      simdgroup_store(c10, sc + (a_row + 8) * 64 + b_col, 64); }\n"
"    if (do_c1) { simdgroup_store(c01, sc + a_row * 64 + b_col + 8, 64);  simdgroup_store(c11, sc + (a_row + 8) * 64 + b_col + 8, 64); }\n"
"    if (do_c2) { simdgroup_store(c02, sc + a_row * 64 + b_col + 16, 64); simdgroup_store(c12, sc + (a_row + 8) * 64 + b_col + 16, 64); }\n"
"    if (do_c3) { simdgroup_store(c03, sc + a_row * 64 + b_col + 24, 64); simdgroup_store(c13, sc + (a_row + 8) * 64 + b_col + 24, 64); }\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (b_col + lane < n_valid) {\n"
"        uint b = b_base + b_col + lane;\n"
"        for (uint i = 0; i < 16; ++i) {\n"
"            uint r_loc = a_row + i;\n"
"            uint r = r_base + r_loc;\n"
"            if (r < p.rows) {\n"
"                float val = sc[r_loc * 64 + b_col + lane];\n"
"                if (p.has_bias != 0) val += bias[r];\n"
"                ulong oi = (ulong)b * p.rows + r;\n"
"                if (p.accum != 0) out[oi] += val; else out[oi] = val;\n"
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
"}\n"
"\n"
"// ============================================================================\n"
"// Zipformer2 + TDT Full-Graph Metal Kernels (TinyASR)\n"
"// ============================================================================\n"
"\n"
"kernel void tzf_int8_matmul(\n"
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
"        char q = as_type<char>(raw_buf[idx]);\n"
"        float sc = read_tzf_scale(scale_buf, (ulong)r * gpr + (c / p.group), p.scale_is_f16);\n"
"        acc = fma(float(q) * sc, x_row[c], acc);\n"
"    }\n"
"    float sum = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        if (p.has_bias != 0) sum += bias[r];\n"
"        ulong oi = (ulong)b * p.rows + r;\n"
"        if (p.accum != 0) out[oi] += sum; else out[oi] = sum;\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_int8_matmul_b4(\n"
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
"        char q = as_type<char>(raw_buf[idx]);\n"
"        float sc = read_tzf_scale(scale_buf, (ulong)r * gpr + (c / p.group), p.scale_is_f16);\n"
"        float w = float(q) * sc;\n"
"        a0 = fma(w, xb[c],      a0);\n"
"        a1 = fma(w, xb[c + o1], a1);\n"
"        a2 = fma(w, xb[c + o2], a2);\n"
"        a3 = fma(w, xb[c + o3], a3);\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        float bv = (p.has_bias != 0) ? bias[r] : 0.0f;\n"
"        if (p.accum != 0) {\n"
"            out[(ulong)b0 * p.rows + r] += s0 + bv;\n"
"            if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] += s1 + bv;\n"
"            if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] += s2 + bv;\n"
"            if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] += s3 + bv;\n"
"        } else {\n"
"            out[(ulong)b0 * p.rows + r] = s0 + bv;\n"
"            if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] = s1 + bv;\n"
"            if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] = s2 + bv;\n"
"            if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] = s3 + bv;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_int8_matmul_mm64_h16(\n"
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
"                char q = as_type<char>(raw_buf[idx]);\n"
"                float sc = read_tzf_scale(scale_buf, (ulong)r * gpr + g, p.scale_is_f16);\n"
"                wv = half(float(q) * sc);\n"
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
"                ulong oi = (ulong)b * p.rows + r;\n"
"                if (p.accum != 0) out[oi] += val; else out[oi] = val;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_int8_matmul_mm64_h64(\n"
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
"    uint b_base = tgid.x * 64;\n"
"    uint r_base = tgid.y * 64;\n"
"    if (r_base >= p.rows || b_base >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_kblocks = (cols + 31) / 32;\n"
"    uint gpr = p.row_padded / p.group;\n"
"    uint n_valid = min(64u, p.batch - b_base);\n"
"    threadgroup half smem[8192];\n"
"    threadgroup half *sa = smem;\n"
"    threadgroup half *sb = smem + 2048;\n"
"    uint sg_m = sgid >> 1;\n"
"    uint sg_n = sgid & 1;\n"
"    uint a_row = sg_m * 16;\n"
"    uint b_col = sg_n * 32;\n"
"    uint load_row = sgid * 8;\n"
"    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    bool do_c0 = (n_valid > b_col);\n"
"    bool do_c1 = (n_valid > b_col + 8);\n"
"    bool do_c2 = (n_valid > b_col + 16);\n"
"    bool do_c3 = (n_valid > b_col + 24);\n"
"    uint n_load = min(64u, (n_valid + 7u) & ~7u);\n"
"    for (uint kb = 0; kb < n_kblocks; ++kb) {\n"
"        uint c = kb * 32 + lane;\n"
"        bool c_ok = (c < cols);\n"
"        uint g = c_ok ? (c / p.group) : 0;\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r = r_base + load_row + i;\n"
"            half wv = half(0.0f);\n"
"            if (r < p.rows && c_ok) {\n"
"                ulong idx = (ulong)r * p.row_padded + c;\n"
"                char q = as_type<char>(raw_buf[idx]);\n"
"                float sc = read_tzf_scale(scale_buf, (ulong)r * gpr + g, p.scale_is_f16);\n"
"                wv = half(float(q) * sc);\n"
"            }\n"
"            sa[(load_row + i) * 32 + lane] = wv;\n"
"        }\n"
"        for (uint n_loc = sgid; n_loc < n_load; n_loc += 8) {\n"
"            sb[n_loc * 32 + lane] = (n_loc < n_valid && c_ok) ? half(x[(ulong)(b_base + n_loc) * cols + c]) : half(0.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint kk = 0; kk < 32; kk += 8) {\n"
"            simdgroup_half8x8 ma0, ma1, mb;\n"
"            simdgroup_load(ma0, sa + a_row * 32 + kk, 32);\n"
"            simdgroup_load(ma1, sa + (a_row + 8) * 32 + kk, 32);\n"
"            if (do_c0) {\n"
"                simdgroup_load(mb, sb + b_col * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c00, ma0, mb, c00);\n"
"                simdgroup_multiply_accumulate(c10, ma1, mb, c10);\n"
"            }\n"
"            if (do_c1) {\n"
"                simdgroup_load(mb, sb + (b_col + 8) * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c01, ma0, mb, c01);\n"
"                simdgroup_multiply_accumulate(c11, ma1, mb, c11);\n"
"            }\n"
"            if (do_c2) {\n"
"                simdgroup_load(mb, sb + (b_col + 16) * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c02, ma0, mb, c02);\n"
"                simdgroup_multiply_accumulate(c12, ma1, mb, c12);\n"
"            }\n"
"            if (do_c3) {\n"
"                simdgroup_load(mb, sb + (b_col + 24) * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c03, ma0, mb, c03);\n"
"                simdgroup_multiply_accumulate(c13, ma1, mb, c13);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    threadgroup float *sc = (threadgroup float *)smem;\n"
"    if (do_c0) { simdgroup_store(c00, sc + a_row * 64 + b_col, 64);      simdgroup_store(c10, sc + (a_row + 8) * 64 + b_col, 64); }\n"
"    if (do_c1) { simdgroup_store(c01, sc + a_row * 64 + b_col + 8, 64);  simdgroup_store(c11, sc + (a_row + 8) * 64 + b_col + 8, 64); }\n"
"    if (do_c2) { simdgroup_store(c02, sc + a_row * 64 + b_col + 16, 64); simdgroup_store(c12, sc + (a_row + 8) * 64 + b_col + 16, 64); }\n"
"    if (do_c3) { simdgroup_store(c03, sc + a_row * 64 + b_col + 24, 64); simdgroup_store(c13, sc + (a_row + 8) * 64 + b_col + 24, 64); }\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (b_col + lane < n_valid) {\n"
"        uint b = b_base + b_col + lane;\n"
"        for (uint i = 0; i < 16; ++i) {\n"
"            uint r_loc = a_row + i;\n"
"            uint r = r_base + r_loc;\n"
"            if (r < p.rows) {\n"
"                float val = sc[r_loc * 64 + b_col + lane];\n"
"                if (p.has_bias != 0) val += bias[r];\n"
"                ulong oi = (ulong)b * p.rows + r;\n"
"                if (p.accum != 0) out[oi] += val; else out[oi] = val;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_f32_matmul(\n"
"    device const float *w     [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant TzfInt4Params &p [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]]\n"
") {\n"
"    uint r = tgid.x;\n"
"    uint b = tgid.y;\n"
"    if (r >= p.rows || b >= p.batch) return;\n"
"    device const float *w_row = w + (ulong)r * p.cols;\n"
"    device const float *x_row = x + (ulong)b * p.cols;\n"
"    float acc = 0.0f;\n"
"    for (uint c = lane; c < p.cols; c += 32) {\n"
"        acc = fma(w_row[c], x_row[c], acc);\n"
"    }\n"
"    float sum = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        if (p.has_bias != 0) sum += bias[r];\n"
"        ulong oi = (ulong)b * p.rows + r;\n"
"        if (p.accum != 0) out[oi] += sum; else out[oi] = sum;\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_f32_matmul_b4(\n"
"    device const float *w     [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant TzfInt4Params &p [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b0 = tgid.x * 4;\n"
"    uint r  = tgid.y * 4 + sgid;\n"
"    if (r >= p.rows || b0 >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    device const float *wr = w + (ulong)r * cols;\n"
"    device const float *xb = x + (ulong)b0 * cols;\n"
"    uint o1 = (b0 + 1 < p.batch) ? cols : 0;\n"
"    uint o2 = (b0 + 2 < p.batch) ? (cols * 2) : 0;\n"
"    uint o3 = (b0 + 3 < p.batch) ? (cols * 3) : 0;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    for (uint c = lane; c < cols; c += 32) {\n"
"        float wv = wr[c];\n"
"        a0 = fma(wv, xb[c],      a0);\n"
"        a1 = fma(wv, xb[c + o1], a1);\n"
"        a2 = fma(wv, xb[c + o2], a2);\n"
"        a3 = fma(wv, xb[c + o3], a3);\n"
"    }\n"
"    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);\n"
"    if (lane == 0) {\n"
"        float bv = (p.has_bias != 0) ? bias[r] : 0.0f;\n"
"        if (p.accum != 0) {\n"
"            out[(ulong)b0 * p.rows + r] += s0 + bv;\n"
"            if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] += s1 + bv;\n"
"            if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] += s2 + bv;\n"
"            if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] += s3 + bv;\n"
"        } else {\n"
"            out[(ulong)b0 * p.rows + r] = s0 + bv;\n"
"            if (b0 + 1 < p.batch) out[(ulong)(b0 + 1) * p.rows + r] = s1 + bv;\n"
"            if (b0 + 2 < p.batch) out[(ulong)(b0 + 2) * p.rows + r] = s2 + bv;\n"
"            if (b0 + 3 < p.batch) out[(ulong)(b0 + 3) * p.rows + r] = s3 + bv;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_f32_matmul_mm64_h16(\n"
"    device const float *w     [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant TzfInt4Params &p [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b_base = tgid.x * 32;\n"
"    uint r_base = tgid.y * 64;\n"
"    if (r_base >= p.rows || b_base >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_kblocks = (cols + 31) / 32;\n"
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
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r = r_base + a_row + i;\n"
"            sa[(a_row + i) * 32 + lane] = (r < p.rows && c_ok) ? half(w[(ulong)r * cols + c]) : half(0.0f);\n"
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
"                ulong oi = (ulong)b * p.rows + r;\n"
"                if (p.accum != 0) out[oi] += val; else out[oi] = val;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_f32_matmul_mm64_h64(\n"
"    device const float *w     [[buffer(0)]],\n"
"    device const float *x     [[buffer(1)]],\n"
"    device const float *bias  [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant TzfInt4Params &p [[buffer(4)]],\n"
"    uint3 tgid                [[threadgroup_position_in_grid]],\n"
"    uint lane                 [[thread_index_in_simdgroup]],\n"
"    uint sgid                 [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b_base = tgid.x * 64;\n"
"    uint r_base = tgid.y * 64;\n"
"    if (r_base >= p.rows || b_base >= p.batch) return;\n"
"    uint cols = p.cols;\n"
"    uint n_kblocks = (cols + 31) / 32;\n"
"    uint n_valid = min(64u, p.batch - b_base);\n"
"    threadgroup half smem[8192];\n"
"    threadgroup half *sa = smem;\n"
"    threadgroup half *sb = smem + 2048;\n"
"    uint sg_m = sgid >> 1;\n"
"    uint sg_n = sgid & 1;\n"
"    uint a_row = sg_m * 16;\n"
"    uint b_col = sg_n * 32;\n"
"    uint load_row = sgid * 8;\n"
"    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    bool do_c0 = (n_valid > b_col);\n"
"    bool do_c1 = (n_valid > b_col + 8);\n"
"    bool do_c2 = (n_valid > b_col + 16);\n"
"    bool do_c3 = (n_valid > b_col + 24);\n"
"    uint n_load = min(64u, (n_valid + 7u) & ~7u);\n"
"    for (uint kb = 0; kb < n_kblocks; ++kb) {\n"
"        uint c = kb * 32 + lane;\n"
"        bool c_ok = (c < cols);\n"
"        for (uint i = 0; i < 8; ++i) {\n"
"            uint r = r_base + load_row + i;\n"
"            sa[(load_row + i) * 32 + lane] = (r < p.rows && c_ok) ? half(w[(ulong)r * cols + c]) : half(0.0f);\n"
"        }\n"
"        for (uint n_loc = sgid; n_loc < n_load; n_loc += 8) {\n"
"            sb[n_loc * 32 + lane] = (n_loc < n_valid && c_ok) ? half(x[(ulong)(b_base + n_loc) * cols + c]) : half(0.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint kk = 0; kk < 32; kk += 8) {\n"
"            simdgroup_half8x8 ma0, ma1, mb;\n"
"            simdgroup_load(ma0, sa + a_row * 32 + kk, 32);\n"
"            simdgroup_load(ma1, sa + (a_row + 8) * 32 + kk, 32);\n"
"            if (do_c0) {\n"
"                simdgroup_load(mb, sb + b_col * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c00, ma0, mb, c00);\n"
"                simdgroup_multiply_accumulate(c10, ma1, mb, c10);\n"
"            }\n"
"            if (do_c1) {\n"
"                simdgroup_load(mb, sb + (b_col + 8) * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c01, ma0, mb, c01);\n"
"                simdgroup_multiply_accumulate(c11, ma1, mb, c11);\n"
"            }\n"
"            if (do_c2) {\n"
"                simdgroup_load(mb, sb + (b_col + 16) * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c02, ma0, mb, c02);\n"
"                simdgroup_multiply_accumulate(c12, ma1, mb, c12);\n"
"            }\n"
"            if (do_c3) {\n"
"                simdgroup_load(mb, sb + (b_col + 24) * 32 + kk, 32, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(c03, ma0, mb, c03);\n"
"                simdgroup_multiply_accumulate(c13, ma1, mb, c13);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    threadgroup float *sc = (threadgroup float *)smem;\n"
"    if (do_c0) { simdgroup_store(c00, sc + a_row * 64 + b_col, 64);      simdgroup_store(c10, sc + (a_row + 8) * 64 + b_col, 64); }\n"
"    if (do_c1) { simdgroup_store(c01, sc + a_row * 64 + b_col + 8, 64);  simdgroup_store(c11, sc + (a_row + 8) * 64 + b_col + 8, 64); }\n"
"    if (do_c2) { simdgroup_store(c02, sc + a_row * 64 + b_col + 16, 64); simdgroup_store(c12, sc + (a_row + 8) * 64 + b_col + 16, 64); }\n"
"    if (do_c3) { simdgroup_store(c03, sc + a_row * 64 + b_col + 24, 64); simdgroup_store(c13, sc + (a_row + 8) * 64 + b_col + 24, 64); }\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (b_col + lane < n_valid) {\n"
"        uint b = b_base + b_col + lane;\n"
"        for (uint i = 0; i < 16; ++i) {\n"
"            uint r_loc = a_row + i;\n"
"            uint r = r_base + r_loc;\n"
"            if (r < p.rows) {\n"
"                float val = sc[r_loc * 64 + b_col + lane];\n"
"                if (p.has_bias != 0) val += bias[r];\n"
"                ulong oi = (ulong)b * p.rows + r;\n"
"                if (p.accum != 0) out[oi] += val; else out[oi] = val;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"inline float tzf_swoosh_r_fn(float x) {\n"
"    float xm1 = x - 1.0f;\n"
"    float sp = (xm1 > 20.0f) ? xm1 : ((xm1 < -20.0f) ? 0.0f : log(1.0f + exp(xm1)));\n"
"    return sp - 0.08f * x - 0.31326166f;\n"
"}\n"
"\n"
"inline float tzf_swoosh_l_fn(float x) {\n"
"    float xm4 = x - 4.0f;\n"
"    float sp = (xm4 > 20.0f) ? xm4 : ((xm4 < -20.0f) ? 0.0f : log(1.0f + exp(xm4)));\n"
"    return sp - 0.08f * x - 0.035f;\n"
"}\n"
"\n"
"kernel void tzf_conv3_c0_swoosh(\n"
"    device const float *x [[buffer(0)]],\n"
"    device const float *w [[buffer(1)]],\n"
"    device const float *b [[buffer(2)]],\n"
"    device float *out     [[buffer(3)]],\n"
"    constant uint &to     [[buffer(4)]],\n"
"    uint3 gid             [[thread_position_in_grid]]\n"
") {\n"
"    uint j = gid.x;\n"
"    uint i = gid.y;\n"
"    uint oc = gid.z;\n"
"    if (j >= 80 || i >= to || oc >= 8) return;\n"
"    float sum = b[oc];\n"
"    device const float *wo = w + oc * 9;\n"
"    for (uint a = 0; a < 3; ++a) {\n"
"        for (uint bb = 0; bb < 3; ++bb) {\n"
"            int ff = int(j) + int(bb) - 1;\n"
"            if (ff >= 0 && ff < 80) {\n"
"                sum = fma(wo[a * 3 + bb], x[(ulong)(i + a) * 80 + uint(ff)], sum);\n"
"            }\n"
"        }\n"
"    }\n"
"    out[((ulong)i * 80 + j) * 8 + oc] = tzf_swoosh_r_fn(sum);\n"
"}\n"
"\n"
"struct TzfIm2ColParams {\n"
"    uint t;\n"
"    uint f;\n"
"    uint cin;\n"
"    uint st;\n"
"    uint sf;\n"
"    uint pf;\n"
"    uint to;\n"
"    uint fo;\n"
"};\n"
"\n"
"kernel void tzf_im2col3(\n"
"    device const float *x        [[buffer(0)]],\n"
"    device float *col            [[buffer(1)]],\n"
"    constant TzfIm2ColParams &p  [[buffer(2)]],\n"
"    uint3 gid                    [[thread_position_in_grid]]\n"
") {\n"
"    uint kk = 9 * p.cin;\n"
"    uint q  = gid.x;\n"
"    uint j  = gid.y;\n"
"    uint i  = gid.z;\n"
"    if (q >= kk || j >= p.fo || i >= p.to) return;\n"
"    uint tap = q / p.cin;\n"
"    uint ci  = q % p.cin;\n"
"    uint a   = tap / 3;\n"
"    uint bb  = tap % 3;\n"
"    uint tt  = i * p.st + a;\n"
"    int ff   = int(j * p.sf + bb) - int(p.pf);\n"
"    float v  = (ff >= 0 && uint(ff) < p.f) ? x[((ulong)tt * p.f + uint(ff)) * p.cin + ci] : 0.0f;\n"
"    col[((ulong)(i * p.fo + j)) * kk + q] = v;\n"
"}\n"
"\n"
"kernel void tzf_swoosh_r_in_place(\n"
"    device float *x  [[buffer(0)]],\n"
"    constant uint &n [[buffer(1)]],\n"
"    uint gid         [[thread_position_in_grid]]\n"
") {\n"
"    if (gid >= n) return;\n"
"    x[gid] = tzf_swoosh_r_fn(x[gid]);\n"
"}\n"
"\n"
"kernel void tzf_pad_swoosh_r(\n"
"    device const float *src [[buffer(0)]],\n"
"    device float *dst       [[buffer(1)]],\n"
"    constant uint &tc       [[buffer(2)]],\n"
"    constant uint &row_sz   [[buffer(3)]],\n"
"    constant uint &pad_t    [[buffer(4)]],\n"
"    uint2 gid               [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint i = gid.y;\n"
"    if (c >= row_sz || i >= tc + 2 * pad_t) return;\n"
"    if (i < pad_t || i >= tc + pad_t) {\n"
"        dst[(ulong)i * row_sz + c] = 0.0f;\n"
"    } else {\n"
"        dst[(ulong)i * row_sz + c] = tzf_swoosh_r_fn(src[(ulong)(i - pad_t) * row_sz + c]);\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_dw7x7(\n"
"    device const float *rows [[buffer(0)]],\n"
"    device const float *dw_w [[buffer(1)]],\n"
"    device const float *dw_b [[buffer(2)]],\n"
"    device float *y          [[buffer(3)]],\n"
"    constant uint &tc        [[buffer(4)]],\n"
"    uint3 gid                [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint f = gid.y;\n"
"    uint i = gid.z;\n"
"    if (c >= 128 || f >= 19 || i >= tc) return;\n"
"    float sum = dw_b[c];\n"
"    for (uint dt = 0; dt < 7; ++dt) {\n"
"        for (uint df = 0; df < 7; ++df) {\n"
"            int ff = int(f) + int(df) - 3;\n"
"            if (ff >= 0 && ff < 19) {\n"
"                sum = fma(dw_w[(dt * 7 + df) * 128 + c], rows[((ulong)(i + dt) * 19 + uint(ff)) * 128 + c], sum);\n"
"            }\n"
"        }\n"
"    }\n"
"    y[((ulong)i * 19 + f) * 128 + c] = sum;\n"
"}\n"
"\n"
"kernel void tzf_swoosh_l_in_place(\n"
"    device float *x  [[buffer(0)]],\n"
"    constant uint &n [[buffer(1)]],\n"
"    uint gid         [[thread_position_in_grid]]\n"
") {\n"
"    if (gid >= n) return;\n"
"    x[gid] = tzf_swoosh_l_fn(x[gid]);\n"
"}\n"
"\n"
"kernel void tzf_add_row(\n"
"    device float *x        [[buffer(0)]],\n"
"    device const float *rv [[buffer(1)]],\n"
"    constant uint &t       [[buffer(2)]],\n"
"    constant uint &d       [[buffer(3)]],\n"
"    uint2 gid              [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint i = gid.y;\n"
"    if (c >= d || i >= t) return;\n"
"    x[(ulong)i * d + c] += rv[c];\n"
"}\n"
"\n"
"kernel void tzf_biasnorm(\n"
"    device float *x             [[buffer(0)]],\n"
"    device const float *bn_data [[buffer(1)]],\n"
"    constant uint &t            [[buffer(2)]],\n"
"    constant uint &d            [[buffer(3)]],\n"
"    uint tgid                   [[threadgroup_position_in_grid]],\n"
"    uint tid                    [[thread_index_in_threadgroup]],\n"
"    uint tgsz                   [[threads_per_threadgroup]],\n"
"    uint lane                   [[thread_index_in_simdgroup]],\n"
"    uint sgid                   [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint b = tgid;\n"
"    if (b >= t) return;\n"
"    device float *xr = x + (ulong)b * d;\n"
"    float partial = 0.0f;\n"
"    for (uint c = tid; c < d; c += tgsz) {\n"
"        float diff = xr[c] - bn_data[c];\n"
"        partial = fma(diff, diff, partial);\n"
"    }\n"
"    partial = simd_sum(partial);\n"
"    threadgroup float sg_sums[8];\n"
"    if (lane == 0) sg_sums[sgid] = partial;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint n_sg = (tgsz + 31) / 32;\n"
"    if (sgid == 0) {\n"
"        float val = (lane < n_sg) ? sg_sums[lane] : 0.0f;\n"
"        float total = simd_sum(val);\n"
"        if (lane == 0) sg_sums[0] = bn_data[d] * rsqrt(total / float(d) + 1.0e-12f);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float s = sg_sums[0];\n"
"    for (uint c = tid; c < d; c += tgsz) {\n"
"        xr[c] *= s;\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_rel_pe(\n"
"    device float *pe       [[buffer(0)]],\n"
"    constant uint &t       [[buffer(1)]],\n"
"    constant uint &pos_dim [[buffer(2)]],\n"
"    uint2 gid              [[thread_position_in_grid]]\n"
") {\n"
"    uint c   = gid.x;\n"
"    uint p_i = gid.y;\n"
"    uint np  = 2 * t - 1;\n"
"    if (c >= pos_dim || p_i >= np) return;\n"
"    if (c == pos_dim - 1) {\n"
"        pe[(ulong)p_i * pos_dim + c] = 1.0f;\n"
"        return;\n"
"    }\n"
"    uint f = c >> 1;\n"
"    float v   = float(int(p_i) - int(t - 1));\n"
"    float cl  = sqrt(float(pos_dim));\n"
"    float sgn = (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);\n"
"    float xc  = cl * sgn * (log(abs(v) + cl) - log(cl));\n"
"    float ls  = float(pos_dim) / 6.283185307179586f;\n"
"    float a   = atan(xc / ls);\n"
"    float ang = a * float(f + 1);\n"
"    pe[(ulong)p_i * pos_dim + c] = ((c & 1) == 0) ? cos(ang) : sin(ang);\n"
"}\n"
"\n"
"struct TzfAttnScoreParams {\n"
"    uint t;\n"
"    uint h;\n"
"    uint qd;\n"
"    uint pd;\n"
"    uint w_col;\n"
"};\n"
"\n"
"kernel void tzf_attn_scores(\n"
"    device const float *y          [[buffer(0)]],\n"
"    device const float *p          [[buffer(1)]],\n"
"    device float *wts              [[buffer(2)]],\n"
"    constant TzfAttnScoreParams &a [[buffer(3)]],\n"
"    uint3 tgid                     [[threadgroup_position_in_grid]],\n"
"    uint tid                       [[thread_index_in_threadgroup]],\n"
"    uint3 tgsz_v                   [[threads_per_threadgroup]],\n"
"    uint lane                      [[thread_index_in_simdgroup]],\n"
"    uint sgid                      [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint tgsz = tgsz_v.x;\n"
"    uint i  = tgid.x;\n"
"    uint hh = tgid.y;\n"
"    uint t  = a.t;\n"
"    if (i >= t || hh >= a.h) return;\n"
"    threadgroup float tg_q[64];\n"
"    threadgroup float tg_pq[16];\n"
"    threadgroup float tg_red[8];\n"
"    uint qdim = a.h * a.qd;\n"
"    uint h_pd = a.h * a.pd;\n"
"    device const float *yi = y + (ulong)i * a.w_col;\n"
"    if (tid < a.qd) tg_q[tid] = yi[hh * a.qd + tid];\n"
"    if (tid < a.pd) tg_pq[tid] = yi[2 * qdim + hh * a.pd + tid];\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    uint n0 = t - 1 - i;\n"
"    uint k_base = qdim + hh * a.qd;\n"
"    uint p_hh = hh * a.pd;\n"
"    ulong w_row = ((ulong)hh * t + i) * t;\n"
"    float lmax = -INFINITY;\n"
"    for (uint j = tid; j < t; j += tgsz) {\n"
"        device const float *kj = y + (ulong)j * a.w_col + k_base;\n"
"        device const float *pj = p + (ulong)(n0 + j) * h_pd + p_hh;\n"
"        float sc = 0.0f;\n"
"        for (uint c = 0; c < a.qd; ++c) sc = fma(tg_q[c], kj[c], sc);\n"
"        for (uint c = 0; c < a.pd; ++c) sc = fma(tg_pq[c], pj[c], sc);\n"
"        wts[w_row + j] = sc;\n"
"        lmax = max(lmax, sc);\n"
"    }\n"
"    lmax = simd_max(lmax);\n"
"    if (lane == 0) tg_red[sgid] = lmax;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint n_sg = (tgsz + 31) / 32;\n"
"    if (sgid == 0) {\n"
"        float v = (lane < n_sg) ? tg_red[lane] : -INFINITY;\n"
"        float rmax = simd_max(v);\n"
"        if (lane == 0) tg_red[0] = rmax;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float row_max = tg_red[0];\n"
"\n"
"    float lsum = 0.0f;\n"
"    for (uint j = tid; j < t; j += tgsz) {\n"
"        float e = exp(wts[w_row + j] - row_max);\n"
"        wts[w_row + j] = e;\n"
"        lsum += e;\n"
"    }\n"
"    lsum = simd_sum(lsum);\n"
"    if (lane == 0) tg_red[sgid] = lsum;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sgid == 0) {\n"
"        float v = (lane < n_sg) ? tg_red[lane] : 0.0f;\n"
"        float rsum = simd_sum(v);\n"
"        if (lane == 0) tg_red[0] = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv_s = tg_red[0];\n"
"    for (uint j = tid; j < t; j += tgsz) {\n"
"        wts[w_row + j] *= inv_s;\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_attn_scores_mma(\n"
"    device const float *y          [[buffer(0)]],\n"
"    device const float *p          [[buffer(1)]],\n"
"    device float *wts              [[buffer(2)]],\n"
"    constant TzfAttnScoreParams &a [[buffer(3)]],\n"
"    uint3 tgid                     [[threadgroup_position_in_grid]],\n"
"    uint tid                       [[thread_index_in_threadgroup]],\n"
"    uint lane                      [[thread_index_in_simdgroup]],\n"
"    uint sgid                      [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint j_base = tgid.x * 32;\n"
"    uint i_base = tgid.y * 64;\n"
"    uint hh     = tgid.z;\n"
"    uint t      = a.t;\n"
"    if (i_base >= t || j_base >= t || hh >= a.h) return;\n"
"    threadgroup half  tg_q[64 * 32];\n"
"    threadgroup half  tg_k[32 * 32];\n"
"    threadgroup float tg_pq[64 * 4];\n"
"    threadgroup float tg_p[96 * 4];\n"
"    threadgroup float tg_sc[64 * 32];\n"
"\n"
"    uint qdim = a.h * 32;\n"
"    uint h_pd = a.h * 4;\n"
"    uint r0 = tid >> 5;\n"
"    uint c0 = tid & 31;\n"
"    for (uint k = 0; k < 8; ++k) {\n"
"        uint r = r0 + k * 8;\n"
"        uint i = i_base + r;\n"
"        tg_q[r * 32 + c0] = (i < t) ? half(y[(ulong)i * a.w_col + hh * 32 + c0]) : half(0.0f);\n"
"    }\n"
"    for (uint k = 0; k < 4; ++k) {\n"
"        uint r = r0 + k * 8;\n"
"        uint j = j_base + r;\n"
"        tg_k[r * 32 + c0] = (j < t) ? half(y[(ulong)j * a.w_col + qdim + hh * 32 + c0]) : half(0.0f);\n"
"    }\n"
"    {\n"
"        uint pr = tid >> 2;\n"
"        uint pc = tid & 3;\n"
"        uint i = i_base + pr;\n"
"        tg_pq[pr * 4 + pc] = (i < t) ? y[(ulong)i * a.w_col + 2 * qdim + hh * 4 + pc] : 0.0f;\n"
"        int p_idx = int(t - 1) - int(i_base + 63) + int(j_base) + int(pr);\n"
"        tg_p[pr * 4 + pc] = (p_idx >= 0 && uint(p_idx) < 2 * t - 1) ? p[(ulong)p_idx * h_pd + hh * 4 + pc] : 0.0f;\n"
"        if (tid < 128) {\n"
"            uint pr2 = pr + 64;\n"
"            int p_idx2 = int(t - 1) - int(i_base + 63) + int(j_base) + int(pr2);\n"
"            tg_p[pr2 * 4 + pc] = (p_idx2 >= 0 && uint(p_idx2) < 2 * t - 1) ? p[(ulong)p_idx2 * h_pd + hh * 4 + pc] : 0.0f;\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    simdgroup_float8x8 c_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    uint a_row = sgid * 8;\n"
"    uint j_valid = min(32u, t - j_base);\n"
"    bool do1 = (j_valid > 8), do2 = (j_valid > 16), do3 = (j_valid > 24);\n"
"    for (uint kk = 0; kk < 32; kk += 8) {\n"
"        simdgroup_half8x8 ma, mb;\n"
"        simdgroup_load(ma, tg_q + a_row * 32 + kk, 32);\n"
"        simdgroup_load(mb, tg_k + 0 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c_0, ma, mb, c_0);\n"
"        if (do1) { simdgroup_load(mb, tg_k + 8 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c_1, ma, mb, c_1); }\n"
"        if (do2) { simdgroup_load(mb, tg_k + 16 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c_2, ma, mb, c_2); }\n"
"        if (do3) { simdgroup_load(mb, tg_k + 24 * 32 + kk, 32, ulong2(0), true); simdgroup_multiply_accumulate(c_3, ma, mb, c_3); }\n"
"    }\n"
"    simdgroup_store(c_0, tg_sc + a_row * 32 + 0, 32);\n"
"    if (do1) simdgroup_store(c_1, tg_sc + a_row * 32 + 8, 32);\n"
"    if (do2) simdgroup_store(c_2, tg_sc + a_row * 32 + 16, 32);\n"
"    if (do3) simdgroup_store(c_3, tg_sc + a_row * 32 + 24, 32);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    uint j_loc = lane;\n"
"    uint j = j_base + j_loc;\n"
"    if (j < t) {\n"
"        for (uint k = 0; k < 8; ++k) {\n"
"            uint i_loc = sgid + k * 8;\n"
"            uint i = i_base + i_loc;\n"
"            if (i < t) {\n"
"                uint p_row = (63 - i_loc) + j_loc;\n"
"                float pq_dot = tg_pq[i_loc * 4 + 0] * tg_p[p_row * 4 + 0]\n"
"                             + tg_pq[i_loc * 4 + 1] * tg_p[p_row * 4 + 1]\n"
"                             + tg_pq[i_loc * 4 + 2] * tg_p[p_row * 4 + 2]\n"
"                             + tg_pq[i_loc * 4 + 3] * tg_p[p_row * 4 + 3];\n"
"                wts[((ulong)hh * t + i) * t + j] = tg_sc[i_loc * 32 + j_loc] + pq_dot;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_softmax_rows(\n"
"    device float *wts    [[buffer(0)]],\n"
"    constant uint &t     [[buffer(1)]],\n"
"    constant uint &h     [[buffer(2)]],\n"
"    uint3 tgid           [[threadgroup_position_in_grid]],\n"
"    uint tid             [[thread_index_in_threadgroup]],\n"
"    uint3 tgsz_v         [[threads_per_threadgroup]],\n"
"    uint lane            [[thread_index_in_simdgroup]],\n"
"    uint sgid            [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint tgsz = tgsz_v.x;\n"
"    uint i  = tgid.x;\n"
"    uint hh = tgid.y;\n"
"    if (i >= t || hh >= h) return;\n"
"    threadgroup float tg_red[8];\n"
"    ulong w_row = ((ulong)hh * t + i) * t;\n"
"    float lmax = -INFINITY;\n"
"    for (uint j = tid; j < t; j += tgsz) {\n"
"        lmax = max(lmax, wts[w_row + j]);\n"
"    }\n"
"    lmax = simd_max(lmax);\n"
"    if (lane == 0) tg_red[sgid] = lmax;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint n_sg = (tgsz + 31) / 32;\n"
"    if (sgid == 0) {\n"
"        float v = (lane < n_sg) ? tg_red[lane] : -INFINITY;\n"
"        float rm = simd_max(v);\n"
"        if (lane == 0) tg_red[0] = rm;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float row_max = tg_red[0];\n"
"    float lsum = 0.0f;\n"
"    for (uint j = tid; j < t; j += tgsz) {\n"
"        float e = exp(wts[w_row + j] - row_max);\n"
"        wts[w_row + j] = e;\n"
"        lsum += e;\n"
"    }\n"
"    lsum = simd_sum(lsum);\n"
"    if (lane == 0) tg_red[sgid] = lsum;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (sgid == 0) {\n"
"        float v = (lane < n_sg) ? tg_red[lane] : 0.0f;\n"
"        float rs = simd_sum(v);\n"
"        if (lane == 0) tg_red[0] = (rs > 0.0f) ? (1.0f / rs) : 0.0f;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv_s = tg_red[0];\n"
"    for (uint j = tid; j < t; j += tgsz) {\n"
"        wts[w_row + j] *= inv_s;\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_attn_apply_mma(\n"
"    device const float *wts [[buffer(0)]],\n"
"    device const float *v   [[buffer(1)]],\n"
"    device float *out       [[buffer(2)]],\n"
"    constant uint &heads    [[buffer(3)]],\n"
"    constant uint &t        [[buffer(4)]],\n"
"    constant uint &d        [[buffer(5)]],\n"
"    uint3 tgid              [[threadgroup_position_in_grid]],\n"
"    uint tid                [[thread_index_in_threadgroup]],\n"
"    uint lane               [[thread_index_in_simdgroup]],\n"
"    uint sgid               [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    uint c_base = tgid.x * 32;\n"
"    uint i_base = tgid.y * 64;\n"
"    uint hh     = tgid.z;\n"
"    if (c_base >= d || i_base >= t || hh >= heads) return;\n"
"    threadgroup half  tg_a[64 * 32];\n"
"    threadgroup half  tg_b[32 * 32];\n"
"    threadgroup float tg_sc[64 * 32];\n"
"    uint vd = heads * d;\n"
"    uint c_valid = min(32u, d - c_base);\n"
"    bool do1 = (c_valid > 8), do2 = (c_valid > 16), do3 = (c_valid > 24);\n"
"    simdgroup_float8x8 c_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c_2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_float8x8 c_3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    uint r0 = tid >> 5;\n"
"    uint l0 = tid & 31;\n"
"    uint a_row = sgid * 8;\n"
"    for (uint j_base = 0; j_base < t; j_base += 32) {\n"
"        uint j = j_base + l0;\n"
"        for (uint k = 0; k < 8; ++k) {\n"
"            uint r = r0 + k * 8;\n"
"            uint i = i_base + r;\n"
"            tg_a[r * 32 + l0] = (i < t && j < t) ? half(wts[((ulong)hh * t + i) * t + j]) : half(0.0f);\n"
"        }\n"
"        uint cc = c_base + l0;\n"
"        for (uint k = 0; k < 4; ++k) {\n"
"            uint r = r0 + k * 8;\n"
"            uint jv = j_base + r;\n"
"            tg_b[r * 32 + l0] = (jv < t && cc < d) ? half(v[(ulong)jv * vd + hh * d + cc]) : half(0.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint kk = 0; kk < 32; kk += 8) {\n"
"            simdgroup_half8x8 ma, mb;\n"
"            simdgroup_load(ma, tg_a + a_row * 32 + kk, 32);\n"
"            simdgroup_load(mb, tg_b + kk * 32 + 0, 32); simdgroup_multiply_accumulate(c_0, ma, mb, c_0);\n"
"            if (do1) { simdgroup_load(mb, tg_b + kk * 32 + 8, 32); simdgroup_multiply_accumulate(c_1, ma, mb, c_1); }\n"
"            if (do2) { simdgroup_load(mb, tg_b + kk * 32 + 16, 32); simdgroup_multiply_accumulate(c_2, ma, mb, c_2); }\n"
"            if (do3) { simdgroup_load(mb, tg_b + kk * 32 + 24, 32); simdgroup_multiply_accumulate(c_3, ma, mb, c_3); }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    simdgroup_store(c_0, tg_sc + a_row * 32 + 0, 32);\n"
"    if (do1) simdgroup_store(c_1, tg_sc + a_row * 32 + 8, 32);\n"
"    if (do2) simdgroup_store(c_2, tg_sc + a_row * 32 + 16, 32);\n"
"    if (do3) simdgroup_store(c_3, tg_sc + a_row * 32 + 24, 32);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint c_loc = lane;\n"
"    uint cc = c_base + c_loc;\n"
"    if (cc < d) {\n"
"        for (uint k = 0; k < 8; ++k) {\n"
"            uint i_loc = sgid + k * 8;\n"
"            uint i = i_base + i_loc;\n"
"            if (i < t) {\n"
"                out[(ulong)i * vd + hh * d + cc] = tg_sc[i_loc * 32 + c_loc];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void tzf_attn_apply(\n"
"    device const float *wts [[buffer(0)]],\n"
"    device const float *v   [[buffer(1)]],\n"
"    device float *out       [[buffer(2)]],\n"
"    constant uint &heads    [[buffer(3)]],\n"
"    constant uint &t        [[buffer(4)]],\n"
"    constant uint &d        [[buffer(5)]],\n"
"    uint3 gid               [[thread_position_in_grid]]\n"
") {\n"
"    uint c  = gid.x;\n"
"    uint i  = gid.y;\n"
"    uint hh = gid.z;\n"
"    if (c >= d || i >= t || hh >= heads) return;\n"
"    uint vd = heads * d;\n"
"    ulong w_row = ((ulong)hh * t + i) * t;\n"
"    uint vc = hh * d + c;\n"
"    float sum = 0.0f;\n"
"    uint j = 0;\n"
"    for (; j + 4 <= t; j += 4) {\n"
"        sum = fma(wts[w_row + j + 0], v[(ulong)(j + 0) * vd + vc], sum);\n"
"        sum = fma(wts[w_row + j + 1], v[(ulong)(j + 1) * vd + vc], sum);\n"
"        sum = fma(wts[w_row + j + 2], v[(ulong)(j + 2) * vd + vc], sum);\n"
"        sum = fma(wts[w_row + j + 3], v[(ulong)(j + 3) * vd + vc], sum);\n"
"    }\n"
"    for (; j < t; ++j) {\n"
"        sum = fma(wts[w_row + j], v[(ulong)j * vd + vc], sum);\n"
"    }\n"
"    out[(ulong)i * vd + vc] = sum;\n"
"}\n"
"\n"
"kernel void tzf_nl_gate(\n"
"    device const float *z [[buffer(0)]],\n"
"    device float *xs      [[buffer(1)]],\n"
"    constant uint &t      [[buffer(2)]],\n"
"    constant uint &hid    [[buffer(3)]],\n"
"    uint2 gid             [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint i = gid.y;\n"
"    if (c >= hid || i >= t) return;\n"
"    ulong zb = (ulong)i * 3 * hid;\n"
"    float tv = tanh(clamp(z[zb + c], -15.0f, 15.0f));\n"
"    xs[(ulong)i * hid + c] = z[zb + hid + c] * tv;\n"
"}\n"
"\n"
"kernel void tzf_nl_mul(\n"
"    device float *o       [[buffer(0)]],\n"
"    device const float *z [[buffer(1)]],\n"
"    constant uint &t      [[buffer(2)]],\n"
"    constant uint &hid    [[buffer(3)]],\n"
"    uint2 gid             [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint i = gid.y;\n"
"    if (c >= hid || i >= t) return;\n"
"    o[(ulong)i * hid + c] *= z[(ulong)i * 3 * hid + 2 * hid + c];\n"
"}\n"
"\n"
"kernel void tzf_glu(\n"
"    device const float *z [[buffer(0)]],\n"
"    device float *g       [[buffer(1)]],\n"
"    constant uint &t      [[buffer(2)]],\n"
"    constant uint &d      [[buffer(3)]],\n"
"    uint2 gid             [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint i = gid.y;\n"
"    if (c >= d || i >= t) return;\n"
"    ulong zb = (ulong)i * 2 * d;\n"
"    float gv = z[zb + d + c];\n"
"    float sig = 1.0f / (1.0f + exp(-clamp(gv, -40.0f, 40.0f)));\n"
"    g[(ulong)i * d + c] = z[zb + c] * sig;\n"
"}\n"
"\n"
"kernel void tzf_conv_dw(\n"
"    device const float *g        [[buffer(0)]],\n"
"    device const float *causal_w [[buffer(1)]],\n"
"    device const float *causal_b [[buffer(2)]],\n"
"    device const float *chunk_w  [[buffer(3)]],\n"
"    device const float *chunk_b  [[buffer(4)]],\n"
"    device const float *scale    [[buffer(5)]],\n"
"    device float *yo             [[buffer(6)]],\n"
"    constant uint &t             [[buffer(7)]],\n"
"    constant uint &d             [[buffer(8)]],\n"
"    constant uint &k             [[buffer(9)]],\n"
"    uint2 gid                    [[thread_position_in_grid]]\n"
") {\n"
"    uint c     = gid.x;\n"
"    uint row_i = gid.y;\n"
"    if (c >= d || row_i >= t) return;\n"
"    uint lp   = k / 2;\n"
"    uint half_k = lp + 1;\n"
"    float csum = causal_b[c];\n"
"    for (uint u = 0; u < half_k; ++u) {\n"
"        int si = int(row_i) + int(u) - int(lp);\n"
"        if (si >= 0 && uint(si) < t) {\n"
"            csum = fma(causal_w[(ulong)u * d + c], g[(ulong)si * d + c], csum);\n"
"        }\n"
"    }\n"
"    float ksum = chunk_b[c];\n"
"    for (uint u = 0; u < k; ++u) {\n"
"        int si = int(row_i) + int(u) - int(lp);\n"
"        if (si >= 0 && uint(si) < t) {\n"
"            ksum = fma(chunk_w[(ulong)u * d + c], g[(ulong)si * d + c], ksum);\n"
"        }\n"
"    }\n"
"    float sc = 1.0f;\n"
"    if (row_i < k) sc += scale[(ulong)row_i * d + c];\n"
"    if (t < k || row_i >= t - k) {\n"
"        uint rj = (t < k) ? (k - t + row_i) : (row_i - (t - k));\n"
"        sc += scale[(ulong)(k + rj) * d + c];\n"
"    }\n"
"    yo[(ulong)row_i * d + c] = tzf_swoosh_r_fn(csum + ksum * sc);\n"
"}\n"
"\n"
"kernel void tzf_bypass(\n"
"    device const float *orig  [[buffer(0)]],\n"
"    device float *x           [[buffer(1)]],\n"
"    device const float *scale [[buffer(2)]],\n"
"    constant uint &t          [[buffer(3)]],\n"
"    constant uint &d          [[buffer(4)]],\n"
"    uint2 gid                 [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint i = gid.y;\n"
"    if (c >= d || i >= t) return;\n"
"    ulong idx = (ulong)i * d + c;\n"
"    float o = orig[idx];\n"
"    x[idx] = o + (x[idx] - o) * scale[c];\n"
"}\n"
"\n"
"kernel void tzf_downsample(\n"
"    device const float *x [[buffer(0)]],\n"
"    device const float *w [[buffer(1)]],\n"
"    device float *out     [[buffer(2)]],\n"
"    constant uint &t      [[buffer(3)]],\n"
"    constant uint &d      [[buffer(4)]],\n"
"    constant uint &ds     [[buffer(5)]],\n"
"    constant uint &dt     [[buffer(6)]],\n"
"    uint2 gid             [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint i = gid.y;\n"
"    if (c >= d || i >= dt) return;\n"
"    float sum = 0.0f;\n"
"    for (uint k = 0; k < ds; ++k) {\n"
"        uint s = min(i * ds + k, t - 1);\n"
"        sum = fma(w[k], x[(ulong)s * d + c], sum);\n"
"    }\n"
"    out[(ulong)i * d + c] = sum;\n"
"}\n"
"\n"
"kernel void tzf_upsample_bypass(\n"
"    device const float *orig  [[buffer(0)]],\n"
"    device const float *y     [[buffer(1)]],\n"
"    device const float *scale [[buffer(2)]],\n"
"    device float *out         [[buffer(3)]],\n"
"    constant uint &tc         [[buffer(4)]],\n"
"    constant uint &d          [[buffer(5)]],\n"
"    constant uint &ds         [[buffer(6)]],\n"
"    uint2 gid                 [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint i = gid.y;\n"
"    if (c >= d || i >= tc) return;\n"
"    uint src_r = i / ds;\n"
"    float o = orig[(ulong)i * d + c];\n"
"    float u = y[(ulong)src_r * d + c];\n"
"    out[(ulong)i * d + c] = o + (u - o) * scale[c];\n"
"}\n"
"\n"
"kernel void tzf_copy_cols(\n"
"    device const float *src [[buffer(0)]],\n"
"    device float *dst       [[buffer(1)]],\n"
"    constant uint &t        [[buffer(2)]],\n"
"    constant uint &src_d    [[buffer(3)]],\n"
"    constant uint &dst_d    [[buffer(4)]],\n"
"    uint2 gid               [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint i = gid.y;\n"
"    if (c >= dst_d || i >= t) return;\n"
"    dst[(ulong)i * dst_d + c] = (c < src_d) ? src[(ulong)i * src_d + c] : 0.0f;\n"
"}\n"
"\n"
"kernel void tzf_combine_stacks(\n"
"    device const float *s5 [[buffer(0)]],\n"
"    device const float *s4 [[buffer(1)]],\n"
"    device const float *s3 [[buffer(2)]],\n"
"    device float *full     [[buffer(3)]],\n"
"    constant uint &tc      [[buffer(4)]],\n"
"    uint2 gid              [[thread_position_in_grid]]\n"
") {\n"
"    uint c = gid.x;\n"
"    uint i = gid.y;\n"
"    if (c >= 512 || i >= tc) return;\n"
"    float v;\n"
"    if (c < 256)      v = s5[(ulong)i * 256 + c];\n"
"    else if (c < 384) v = s4[(ulong)i * 384 + c];\n"
"    else              v = s3[(ulong)i * 512 + c];\n"
"    full[(ulong)i * 512 + c] = v;\n"
"}\n"
"\n"
"kernel void tzf_copy_f32(\n"
"    device const float *src [[buffer(0)]],\n"
"    device float *dst       [[buffer(1)]],\n"
"    constant uint &n        [[buffer(2)]],\n"
"    uint gid                [[thread_position_in_grid]]\n"
") {\n"
"    if (gid >= n) return;\n"
"    dst[gid] = src[gid];\n"
"}\n"
"\n"
"struct TzfTdtFastParams {\n"
"    uint te;\n"
"    uint lang;\n"
"    uint dec_dim;\n"
"    uint joiner_dim;\n"
"    uint vocab;\n"
"    uint shared_toks;\n"
"    uint lang_size;\n"
"    uint lstm_hidden;\n"
"    uint dec_conv_off;\n"
"    uint lstm_gate_off;\n"
"    uint max_toks;\n"
"    uint off_dec_emb;\n"
"    uint off_lstm_ih;\n"
"    uint off_lstm_hh;\n"
"    uint off_lstm_proj;\n"
"    uint off_joiner_dec;\n"
"    uint off_joiner_out;\n"
"    uint off_joiner_dur;\n"
"    uint bias_lstm_ih;\n"
"    uint has_b_lstm_ih;\n"
"    uint bias_j_dec;\n"
"    uint has_b_j_dec;\n"
"    uint bias_j_out;\n"
"    uint has_b_j_out;\n"
"    uint bias_j_dur;\n"
"    uint has_b_j_dur;\n"
"    uint pad0;\n"
"    uint pad1;\n"
"};\n"
"\n"
"// Fast 1024-thread (32-simdgroup) half4 register-cached greedy TDT + LSTM decoder on GPU\n"
"kernel void tzf_greedy_tdt(\n"
"    device const half *tdt_f16   [[buffer(0)]],\n"
"    device const float *f32_blob [[buffer(1)]],\n"
"    device const float *ep       [[buffer(2)]],\n"
"    device uint *tok_out         [[buffer(3)]],\n"
"    device uint *n_toks_out      [[buffer(4)]],\n"
"    constant TzfTdtFastParams &p [[buffer(5)]],\n"
"    uint tid                     [[thread_index_in_threadgroup]],\n"
"    uint lane                    [[thread_index_in_simdgroup]],\n"
"    uint sgid                    [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    threadgroup half  tg_emb0[512];\n"
"    threadgroup half  tg_emb1[512];\n"
"    threadgroup float tg_dec_out[512];\n"
"    threadgroup float tg_h[512];\n"
"    threadgroup float tg_c[512];\n"
"    threadgroup half  tg_shared_h[512];\n"
"    threadgroup float tg_lstm_g[2048];\n"
"    threadgroup float tg_best_v[32];\n"
"    threadgroup uint  tg_best_id[32];\n"
"    threadgroup float tg_dl[8];\n"
"    threadgroup uint  tg_ctx0;\n"
"    threadgroup uint  tg_ctx1;\n"
"    threadgroup uint  tg_i;\n"
"    threadgroup uint  tg_n_toks;\n"
"    threadgroup uint  tg_run_zero;\n"
"\n"
"    uint d = p.dec_dim;\n"
"    uint hn = p.lstm_hidden;\n"
"    uint jd = p.joiner_dim;\n"
"    uint d4 = d >> 2;\n"
"    uint hn4 = hn >> 2;\n"
"    uint jd4 = jd >> 2;\n"
"    if (tid < 512) {\n"
"        tg_h[tid] = 0.0f;\n"
"        tg_c[tid] = 0.0f;\n"
"    }\n"
"    if (tid == 0) {\n"
"        tg_ctx0 = 0; tg_ctx1 = 0; tg_i = 0; tg_n_toks = 0; tg_run_zero = 0;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    device const float *dec_conv = f32_blob + p.dec_conv_off;\n"
"    float lstm_gate = f32_blob[p.lstm_gate_off];\n"
"\n"
"    if (tid < d) {\n"
"        tg_emb0[tid] = tdt_f16[p.off_dec_emb + (ulong)tg_ctx0 * d + tid];\n"
"        tg_emb1[tid] = tdt_f16[p.off_dec_emb + (ulong)tg_ctx1 * d + tid];\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < d) {\n"
"        uint g = tid >> 2;\n"
"        float a = 0.0f;\n"
"        for (uint ii = 0; ii < 4; ++ii) {\n"
"            a = fma(dec_conv[(tid * 4 + ii) * 2 + 0], float(tg_emb0[g * 4 + ii]), a);\n"
"            a = fma(dec_conv[(tid * 4 + ii) * 2 + 1], float(tg_emb1[g * 4 + ii]), a);\n"
"        }\n"
"        tg_shared_h[tid] = half((a > 0.0f) ? a : 0.0f);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    threadgroup const half4 *sh4 = (threadgroup const half4 *)tg_shared_h;\n"
"    for (uint r = sgid; r < jd; r += 32) {\n"
"        device const half4 *w4 = (device const half4 *)(tdt_f16 + p.off_joiner_dec + (ulong)r * d);\n"
"        half4 acc4 = half4(0.0h);\n"
"        for (uint c4 = lane; c4 < d4; c4 += 32) {\n"
"            acc4 = fma(w4[c4], sh4[c4], acc4);\n"
"        }\n"
"        float sum = simd_sum(float(acc4.x) + float(acc4.y) + float(acc4.z) + float(acc4.w));\n"
"        if (lane == 0) {\n"
"            if (p.has_b_j_dec != 0) sum += f32_blob[p.bias_j_dec + r];\n"
"            tg_dec_out[r] = sum;\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    uint en_hi = p.shared_toks + p.lang_size;\n"
"    uint lang_lo = p.shared_toks + p.lang * p.lang_size;\n"
"    uint lang_hi = lang_lo + p.lang_size;\n"
"    uint max_v = min(p.vocab, max(en_hi, lang_hi));\n"
"\n"
"    while (tg_i < p.te) {\n"
"        uint i = tg_i;\n"
"        device const float *ep_i = ep + (ulong)i * jd;\n"
"        if (tid < jd) {\n"
"            tg_shared_h[tid] = half(tanh(clamp(ep_i[tid] + tg_dec_out[tid], -15.0f, 15.0f)));\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        half4 xr0 = (lane < jd4) ? sh4[lane] : half4(0.0h);\n"
"        half4 xr1 = (lane + 32 < jd4) ? sh4[lane + 32] : half4(0.0h);\n"
"        half4 xr2 = (lane + 64 < jd4) ? sh4[lane + 64] : half4(0.0h);\n"
"        half4 xr3 = (lane + 96 < jd4) ? sh4[lane + 96] : half4(0.0h);\n"
"        float my_best_v = -INFINITY;\n"
"        uint  my_best_id = 0;\n"
"        for (uint v = sgid; v < max_v; v += 32) {\n"
"            if (v >= en_hi && (v < lang_lo || v >= lang_hi)) continue;\n"
"            device const half4 *w4 = (device const half4 *)(tdt_f16 + p.off_joiner_out + (ulong)v * jd);\n"
"            half4 acc4;\n"
"            if (jd4 == 128) {\n"
"                acc4 = fma(w4[lane], xr0, fma(w4[lane + 32], xr1, fma(w4[lane + 64], xr2, w4[lane + 96] * xr3)));\n"
"            } else {\n"
"                acc4 = half4(0.0h);\n"
"                for (uint c4 = lane; c4 < jd4; c4 += 32) acc4 = fma(w4[c4], sh4[c4], acc4);\n"
"            }\n"
"            float sc = simd_sum(float(acc4.x) + float(acc4.y) + float(acc4.z) + float(acc4.w));\n"
"            if (lane == 0) {\n"
"                if (p.has_b_j_out != 0) sc += f32_blob[p.bias_j_out + v];\n"
"                if (sc > my_best_v || (sc == my_best_v && v < my_best_id)) {\n"
"                    my_best_v = sc;\n"
"                    my_best_id = v;\n"
"                }\n"
"            }\n"
"        }\n"
"        if (lane == 0) {\n"
"            tg_best_v[sgid] = my_best_v;\n"
"            tg_best_id[sgid] = my_best_id;\n"
"        }\n"
"        if (sgid < 5) {\n"
"            device const half4 *dw4 = (device const half4 *)(tdt_f16 + p.off_joiner_dur + (ulong)sgid * jd);\n"
"            half4 d4 = (jd4 == 128)\n"
"                ? fma(dw4[lane], xr0, fma(dw4[lane + 32], xr1, fma(dw4[lane + 64], xr2, dw4[lane + 96] * xr3)))\n"
"                : half4(0.0h);\n"
"            if (jd4 != 128) {\n"
"                for (uint c4 = lane; c4 < jd4; c4 += 32) d4 = fma(dw4[c4], sh4[c4], d4);\n"
"            }\n"
"            float d_sc = simd_sum(float(d4.x) + float(d4.y) + float(d4.z) + float(d4.w));\n"
"            if (lane == 0) {\n"
"                if (p.has_b_j_dur != 0) d_sc += f32_blob[p.bias_j_dur + sgid];\n"
"                tg_dl[sgid] = d_sc;\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        if (tid == 0) {\n"
"            float bv = tg_best_v[0];\n"
"            uint bid = tg_best_id[0];\n"
"            for (uint s = 1; s < 32; ++s) {\n"
"                if (tg_best_v[s] > bv || (tg_best_v[s] == bv && tg_best_id[s] < bid)) {\n"
"                    bv = tg_best_v[s];\n"
"                    bid = tg_best_id[s];\n"
"                }\n"
"            }\n"
"            tg_best_id[0] = bid;\n"
"            uint dur = 1;\n"
"            if (bid == 0) {\n"
"                uint bd = 1; float bdv = tg_dl[1];\n"
"                for (uint di = 2; di < 5; ++di) if (tg_dl[di] > bdv) { bdv = tg_dl[di]; bd = di; }\n"
"                dur = bd; tg_run_zero = 0;\n"
"            } else {\n"
"                uint bd = 0; float bdv = tg_dl[0];\n"
"                for (uint di = 1; di < 5; ++di) if (tg_dl[di] > bdv) { bdv = tg_dl[di]; bd = di; }\n"
"                dur = bd;\n"
"                uint nt = tg_n_toks;\n"
"                if (nt < p.max_toks) { tok_out[nt] = bid; tg_n_toks = nt + 1; }\n"
"                tg_ctx0 = tg_ctx1; tg_ctx1 = bid;\n"
"                if (dur == 0) { tg_run_zero += 1; if (tg_run_zero >= 10) { dur = 1; tg_run_zero = 0; } }\n"
"                else { tg_run_zero = 0; }\n"
"            }\n"
"            tg_i = i + dur;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        uint emitted = tg_best_id[0];\n"
"        if (emitted != 0) {\n"
"            if (tid < d) tg_emb0[tid] = tdt_f16[p.off_dec_emb + (ulong)emitted * d + tid];\n"
"            if (tid < hn) tg_shared_h[tid] = half(tg_h[tid]);\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            threadgroup const half4 *e04 = (threadgroup const half4 *)tg_emb0;\n"
"            uint four_hn = 4 * hn;\n"
"            for (uint r = sgid; r < four_hn; r += 32) {\n"
"                device const half4 *wi4 = (device const half4 *)(tdt_f16 + p.off_lstm_ih + (ulong)r * d);\n"
"                device const half4 *wh4 = (device const half4 *)(tdt_f16 + p.off_lstm_hh + (ulong)r * hn);\n"
"                half4 ai = half4(0.0h), ah = half4(0.0h);\n"
"                for (uint c4 = lane; c4 < d4; c4 += 32) ai = fma(wi4[c4], e04[c4], ai);\n"
"                for (uint c4 = lane; c4 < hn4; c4 += 32) ah = fma(wh4[c4], sh4[c4], ah);\n"
"                float si = simd_sum(float(ai.x) + float(ai.y) + float(ai.z) + float(ai.w));\n"
"                float sh = simd_sum(float(ah.x) + float(ah.y) + float(ah.z) + float(ah.w));\n"
"                if (lane == 0) {\n"
"                    float bv = (p.has_b_lstm_ih != 0) ? f32_blob[p.bias_lstm_ih + r] : 0.0f;\n"
"                    tg_lstm_g[r] = si + sh + bv;\n"
"                }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (tid < hn) {\n"
"                float ig = 1.0f / (1.0f + exp(-clamp(tg_lstm_g[tid], -40.0f, 40.0f)));\n"
"                float fg = 1.0f / (1.0f + exp(-clamp(tg_lstm_g[hn + tid], -40.0f, 40.0f)));\n"
"                float gg = tanh(clamp(tg_lstm_g[2 * hn + tid], -15.0f, 15.0f));\n"
"                float og = 1.0f / (1.0f + exp(-clamp(tg_lstm_g[3 * hn + tid], -40.0f, 40.0f)));\n"
"                float cj = fg * tg_c[tid] + ig * gg;\n"
"                tg_c[tid] = cj;\n"
"                tg_h[tid] = og * tanh(clamp(cj, -15.0f, 15.0f));\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"            if (tid < d) {\n"
"                tg_emb0[tid] = tdt_f16[p.off_dec_emb + (ulong)tg_ctx0 * d + tid];\n"
"                tg_emb1[tid] = tdt_f16[p.off_dec_emb + (ulong)tg_ctx1 * d + tid];\n"
"            }\n"
"            if (tid < hn) tg_shared_h[tid] = half(tg_h[tid]);\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            for (uint r = sgid; r < d; r += 32) {\n"
"                device const half4 *wp4 = (device const half4 *)(tdt_f16 + p.off_lstm_proj + (ulong)r * hn);\n"
"                half4 ap = half4(0.0h);\n"
"                for (uint c4 = lane; c4 < hn4; c4 += 32) ap = fma(wp4[c4], sh4[c4], ap);\n"
"                float sp = simd_sum(float(ap.x) + float(ap.y) + float(ap.z) + float(ap.w));\n"
"                if (lane == 0) tg_lstm_g[r] = lstm_gate * sp;\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            if (tid < d) {\n"
"                uint g = tid >> 2;\n"
"                float a = 0.0f;\n"
"                for (uint ii = 0; ii < 4; ++ii) {\n"
"                    a = fma(dec_conv[(tid * 4 + ii) * 2 + 0], float(tg_emb0[g * 4 + ii]), a);\n"
"                    a = fma(dec_conv[(tid * 4 + ii) * 2 + 1], float(tg_emb1[g * 4 + ii]), a);\n"
"                }\n"
"                tg_shared_h[tid] = half(((a > 0.0f) ? a : 0.0f) + tg_lstm_g[tid]);\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            for (uint r = sgid; r < jd; r += 32) {\n"
"                device const half4 *wd4 = (device const half4 *)(tdt_f16 + p.off_joiner_dec + (ulong)r * d);\n"
"                half4 ad = half4(0.0h);\n"
"                for (uint c4 = lane; c4 < d4; c4 += 32) ad = fma(wd4[c4], sh4[c4], ad);\n"
"                float sd = simd_sum(float(ad.x) + float(ad.y) + float(ad.z) + float(ad.w));\n"
"                if (lane == 0) {\n"
"                    if (p.has_b_j_dec != 0) sd += f32_blob[p.bias_j_dec + r];\n"
"                    tg_dec_out[r] = sd;\n"
"                }\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"    }\n"
"    if (tid == 0) n_toks_out[0] = tg_n_toks;\n"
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
    id pso_tzf_int4_mm64_h64;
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
    id pso_tzf_int8;
    id pso_tzf_int8_b4;
    id pso_tzf_int8_mm64_h16;
    id pso_tzf_int8_mm64_h64;
    id pso_tzf_f32;
    id pso_tzf_f32_b4;
    id pso_tzf_f32_mm64_h16;
    id pso_tzf_f32_mm64_h64;
    id pso_tzf_conv3_c0;
    id pso_tzf_im2col3;
    id pso_tzf_swoosh_r;
    id pso_tzf_pad_swoosh_r;
    id pso_tzf_dw7x7;
    id pso_tzf_swoosh_l;
    id pso_tzf_add_row;
    id pso_tzf_biasnorm;
    id pso_tzf_rel_pe;
    id pso_tzf_attn_scores;
    id pso_tzf_attn_scores_mma;
    id pso_tzf_softmax_rows;
    id pso_tzf_attn_apply;
    id pso_tzf_attn_apply_mma;
    id pso_tzf_nl_gate;
    id pso_tzf_nl_mul;
    id pso_tzf_glu;
    id pso_tzf_conv_dw;
    id pso_tzf_bypass;
    id pso_tzf_downsample;
    id pso_tzf_upsample_bypass;
    id pso_tzf_copy_cols;
    id pso_tzf_combine_stacks;
    id pso_tzf_copy_f32;
    id pso_tzf_greedy_tdt;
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
    SEL sel_blitEnc;
    SEL sel_copyBuf;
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
    REL_OBJ(ctx, ctx->pso_tzf_int4_mm64_h64);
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
    REL_OBJ(ctx, ctx->pso_tzf_int8);
    REL_OBJ(ctx, ctx->pso_tzf_int8_b4);
    REL_OBJ(ctx, ctx->pso_tzf_int8_mm64_h16);
    REL_OBJ(ctx, ctx->pso_tzf_int8_mm64_h64);
    REL_OBJ(ctx, ctx->pso_tzf_f32);
    REL_OBJ(ctx, ctx->pso_tzf_f32_b4);
    REL_OBJ(ctx, ctx->pso_tzf_f32_mm64_h16);
    REL_OBJ(ctx, ctx->pso_tzf_f32_mm64_h64);
    REL_OBJ(ctx, ctx->pso_tzf_conv3_c0);
    REL_OBJ(ctx, ctx->pso_tzf_im2col3);
    REL_OBJ(ctx, ctx->pso_tzf_swoosh_r);
    REL_OBJ(ctx, ctx->pso_tzf_pad_swoosh_r);
    REL_OBJ(ctx, ctx->pso_tzf_dw7x7);
    REL_OBJ(ctx, ctx->pso_tzf_swoosh_l);
    REL_OBJ(ctx, ctx->pso_tzf_add_row);
    REL_OBJ(ctx, ctx->pso_tzf_biasnorm);
    REL_OBJ(ctx, ctx->pso_tzf_rel_pe);
    REL_OBJ(ctx, ctx->pso_tzf_attn_scores);
    REL_OBJ(ctx, ctx->pso_tzf_attn_scores_mma);
    REL_OBJ(ctx, ctx->pso_tzf_softmax_rows);
    REL_OBJ(ctx, ctx->pso_tzf_attn_apply);
    REL_OBJ(ctx, ctx->pso_tzf_attn_apply_mma);
    REL_OBJ(ctx, ctx->pso_tzf_nl_gate);
    REL_OBJ(ctx, ctx->pso_tzf_nl_mul);
    REL_OBJ(ctx, ctx->pso_tzf_glu);
    REL_OBJ(ctx, ctx->pso_tzf_conv_dw);
    REL_OBJ(ctx, ctx->pso_tzf_bypass);
    REL_OBJ(ctx, ctx->pso_tzf_downsample);
    REL_OBJ(ctx, ctx->pso_tzf_upsample_bypass);
    REL_OBJ(ctx, ctx->pso_tzf_copy_cols);
    REL_OBJ(ctx, ctx->pso_tzf_combine_stacks);
    REL_OBJ(ctx, ctx->pso_tzf_copy_f32);
    REL_OBJ(ctx, ctx->pso_tzf_greedy_tdt);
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
    ctx->sel_blitEnc         = sel_registerName("blitCommandEncoder");
    ctx->sel_copyBuf         = sel_registerName("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:");

    ctx->queue = MSG0(dev, sel_registerName("newCommandQueue"));
    if (!ctx->queue) {
        objc_autoreleasePoolPop(pool);
        ztb_metal_destroy((uint64_t)(uintptr_t)ctx);
        return 0;
    }

    id src = make_nsstring(ZTB_MSL_SRC);
    id err = NULL;
    ctx->lib = MSG3_PPP(dev, sel_registerName("newLibraryWithSource:options:error:"), src, NULL, &err);
    if (!ctx->lib) {
        if (err) {
            id desc = MSG0(err, sel_registerName("localizedDescription"));
            const char *cstr = ((const char *(*)(id, SEL))objc_msgSend)(desc, sel_registerName("UTF8String"));
            fprintf(stderr, "ztb_metal: shader compile error: %s\n", cstr ? cstr : "unknown");
        }
        objc_autoreleasePoolPop(pool);
        ztb_metal_destroy((uint64_t)(uintptr_t)ctx);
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
    ctx->pso_tzf_int4_mm64_h64 = make_pso(ctx, "tzf_int4_matmul_mm64_h64");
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
    ctx->pso_tzf_int8           = make_pso(ctx, "tzf_int8_matmul");
    ctx->pso_tzf_int8_b4        = make_pso(ctx, "tzf_int8_matmul_b4");
    ctx->pso_tzf_int8_mm64_h16  = make_pso(ctx, "tzf_int8_matmul_mm64_h16");
    ctx->pso_tzf_int8_mm64_h64  = make_pso(ctx, "tzf_int8_matmul_mm64_h64");
    ctx->pso_tzf_f32            = make_pso(ctx, "tzf_f32_matmul");
    ctx->pso_tzf_f32_b4         = make_pso(ctx, "tzf_f32_matmul_b4");
    ctx->pso_tzf_f32_mm64_h16   = make_pso(ctx, "tzf_f32_matmul_mm64_h16");
    ctx->pso_tzf_f32_mm64_h64   = make_pso(ctx, "tzf_f32_matmul_mm64_h64");
    ctx->pso_tzf_conv3_c0       = make_pso(ctx, "tzf_conv3_c0_swoosh");
    ctx->pso_tzf_im2col3        = make_pso(ctx, "tzf_im2col3");
    ctx->pso_tzf_swoosh_r       = make_pso(ctx, "tzf_swoosh_r_in_place");
    ctx->pso_tzf_pad_swoosh_r   = make_pso(ctx, "tzf_pad_swoosh_r");
    ctx->pso_tzf_dw7x7          = make_pso(ctx, "tzf_dw7x7");
    ctx->pso_tzf_swoosh_l       = make_pso(ctx, "tzf_swoosh_l_in_place");
    ctx->pso_tzf_add_row        = make_pso(ctx, "tzf_add_row");
    ctx->pso_tzf_biasnorm       = make_pso(ctx, "tzf_biasnorm");
    ctx->pso_tzf_rel_pe         = make_pso(ctx, "tzf_rel_pe");
    ctx->pso_tzf_attn_scores    = make_pso(ctx, "tzf_attn_scores");
    ctx->pso_tzf_attn_scores_mma = make_pso(ctx, "tzf_attn_scores_mma");
    ctx->pso_tzf_softmax_rows   = make_pso(ctx, "tzf_softmax_rows");
    ctx->pso_tzf_attn_apply     = make_pso(ctx, "tzf_attn_apply");
    ctx->pso_tzf_attn_apply_mma = make_pso(ctx, "tzf_attn_apply_mma");
    ctx->pso_tzf_nl_gate        = make_pso(ctx, "tzf_nl_gate");
    ctx->pso_tzf_nl_mul         = make_pso(ctx, "tzf_nl_mul");
    ctx->pso_tzf_glu            = make_pso(ctx, "tzf_glu");
    ctx->pso_tzf_conv_dw        = make_pso(ctx, "tzf_conv_dw");
    ctx->pso_tzf_bypass         = make_pso(ctx, "tzf_bypass");
    ctx->pso_tzf_downsample     = make_pso(ctx, "tzf_downsample");
    ctx->pso_tzf_upsample_bypass= make_pso(ctx, "tzf_upsample_bypass");
    ctx->pso_tzf_copy_cols      = make_pso(ctx, "tzf_copy_cols");
    ctx->pso_tzf_combine_stacks = make_pso(ctx, "tzf_combine_stacks");
    ctx->pso_tzf_copy_f32       = make_pso(ctx, "tzf_copy_f32");
    ctx->pso_tzf_greedy_tdt     = make_pso(ctx, "tzf_greedy_tdt");
    objc_autoreleasePoolPop(pool);

    if (!ctx->pso_q8_0 || !ctx->pso_q8_0_r4
        || !ctx->pso_q8_0_b4 || !ctx->pso_q8_0_b8 || !ctx->pso_q8_0_mm64_h16
        || !ctx->pso_q4_k || !ctx->pso_q4_k_r4 || !ctx->pso_q4_k_b4 || !ctx->pso_q4_k_b8 || !ctx->pso_q4_k_mm64_h16
        || !ctx->pso_q4_0 || !ctx->pso_q4_0_r4 || !ctx->pso_q4_0_b4 || !ctx->pso_q4_0_mm64_h16
        || !ctx->pso_q5_0 || !ctx->pso_q5_0_r4 || !ctx->pso_q5_0_b4 || !ctx->pso_q5_0_mm64_h16
        || !ctx->pso_tzf_int4 || !ctx->pso_tzf_int4_b4 || !ctx->pso_tzf_int4_mm64_h16 || !ctx->pso_tzf_int4_mm64_h64
        || !ctx->pso_conv1d_k1 || !ctx->pso_conv1d_dw || !ctx->pso_conv_tr1d
        || !ctx->pso_snake1d || !ctx->pso_silu_mul || !ctx->pso_gelu_mul || !ctx->pso_add
        || !ctx->pso_rms_norm || !ctx->pso_rope || !ctx->pso_bidir_attn
        || !ctx->pso_causal_rope_kv || !ctx->pso_causal_attn
        || !ctx->pso_tzf_int8 || !ctx->pso_tzf_int8_b4 || !ctx->pso_tzf_int8_mm64_h16 || !ctx->pso_tzf_int8_mm64_h64
        || !ctx->pso_tzf_f32 || !ctx->pso_tzf_f32_b4 || !ctx->pso_tzf_f32_mm64_h16 || !ctx->pso_tzf_f32_mm64_h64
        || !ctx->pso_tzf_conv3_c0 || !ctx->pso_tzf_im2col3 || !ctx->pso_tzf_swoosh_r
        || !ctx->pso_tzf_pad_swoosh_r || !ctx->pso_tzf_dw7x7 || !ctx->pso_tzf_swoosh_l
        || !ctx->pso_tzf_add_row || !ctx->pso_tzf_biasnorm || !ctx->pso_tzf_rel_pe
        || !ctx->pso_tzf_attn_scores || !ctx->pso_tzf_attn_scores_mma || !ctx->pso_tzf_softmax_rows
        || !ctx->pso_tzf_attn_apply || !ctx->pso_tzf_attn_apply_mma || !ctx->pso_tzf_nl_gate
        || !ctx->pso_tzf_nl_mul || !ctx->pso_tzf_glu || !ctx->pso_tzf_conv_dw
        || !ctx->pso_tzf_bypass || !ctx->pso_tzf_downsample || !ctx->pso_tzf_upsample_bypass
        || !ctx->pso_tzf_copy_cols || !ctx->pso_tzf_combine_stacks || !ctx->pso_tzf_copy_f32
        || !ctx->pso_tzf_greedy_tdt) {
        ztb_metal_destroy((uint64_t)(uintptr_t)ctx);
        return 0;
    }
    return (uint64_t)(uintptr_t)ctx;
}

uint32_t ztb_metal_bind_weights(uint64_t ctx_h, const uint8_t *ptr, size_t len) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !ptr || len == 0) return 0;
    pthread_mutex_lock(&ctx->mu);
    if (ctx->buf_weights && ctx->weights_ptr == ptr && ctx->weights_len == len) {
        pthread_mutex_unlock(&ctx->mu);
        return 1;
    }
    if (ctx->buf_weights) {
        MSG0_V(ctx->buf_weights, ctx->sel_release);
        ctx->buf_weights = NULL;
        ctx->weights_ptr = NULL;
        ctx->weights_len = 0;
    }
    // Page-aligned mmap (>= 1 page) can be bound zero-copy on Apple Silicon unified memory
    size_t aligned_len = (len + 16383) & ~(size_t)16383;
    if (len >= 16384 && ((uintptr_t)ptr & 16383) == 0) {
        ctx->buf_weights = MSG4_PUUP(ctx->device, ctx->sel_newBufNoCopy, (void *)ptr, aligned_len, 0, NULL);
    }
    if (!ctx->buf_weights) {
        ctx->buf_weights = MSG3_PUU(ctx->device, ctx->sel_newBufWithBytes, ptr, len, 0);
    }
    if (!ctx->buf_weights) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }
    ctx->weights_ptr = ptr;
    ctx->weights_len = len;
    pthread_mutex_unlock(&ctx->mu);
    return 1;
}

void ztb_metal_unbind_weights(uint64_t ctx_h) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx) return;
    pthread_mutex_lock(&ctx->mu);
    if (ctx->buf_weights) {
        MSG0_V(ctx->buf_weights, ctx->sel_release);
        ctx->buf_weights = NULL;
    }
    ctx->weights_ptr = NULL;
    ctx->weights_len = 0;
    pthread_mutex_unlock(&ctx->mu);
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
    uint32_t accum;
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

    CTzfInt4Params tp = { rows, cols, batch, group, row_padded, scale_is_f16, has_b, 0 };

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

// ============================================================================
// Zipformer2 + TDT Full-Graph Host Driver (Single MTLCommandBuffer)
// ============================================================================

typedef struct {
    uint64_t raw_off;
    uint64_t scale_off;
    uint32_t rows;
    uint32_t cols;
    uint32_t row_padded;
    uint32_t group;
    uint32_t bits;
    uint32_t scale_is_f16;
    uint32_t bias_f32_off;
    uint32_t has_bias;
} CTzfLinGpuDesc;

typedef struct {
    uint32_t t;
    uint32_t f;
    uint32_t cin;
    uint32_t st;
    uint32_t sf;
    uint32_t pf;
    uint32_t to;
    uint32_t fo;
} CTzfIm2ColParams;

typedef struct {
    uint32_t t;
    uint32_t h;
    uint32_t qd;
    uint32_t pd;
    uint32_t w_col;
} CTzfAttnScoreParams;

typedef struct {
    uint32_t te;
    uint32_t lang;
    uint32_t dec_dim;
    uint32_t joiner_dim;
    uint32_t vocab;
    uint32_t shared_toks;
    uint32_t lang_size;
    uint32_t lstm_hidden;
    uint32_t dec_conv_off;
    uint32_t lstm_gate_off;
    uint32_t max_toks;
    uint32_t off_dec_emb;
    uint32_t off_lstm_ih;
    uint32_t off_lstm_hh;
    uint32_t off_lstm_proj;
    uint32_t off_joiner_dec;
    uint32_t off_joiner_out;
    uint32_t off_joiner_dur;
    uint32_t bias_lstm_ih;
    uint32_t has_b_lstm_ih;
    uint32_t bias_j_dec;
    uint32_t has_b_j_dec;
    uint32_t bias_j_out;
    uint32_t has_b_j_out;
    uint32_t bias_j_dur;
    uint32_t has_b_j_dur;
    uint32_t pad0;
    uint32_t pad1;
} CTzfTdtFastParams;

typedef struct {
    uint32_t n_layers;
    uint32_t dim;
    uint32_t ds;
    uint32_t heads;
    uint32_t kern;
    uint32_t down_off;
    uint32_t combine_off;
} CTzfStackMeta;

typedef struct {
    uint32_t conv1_cw_off;
    uint32_t conv1_cb_off;
    uint32_t conv1_kw_off;
    uint32_t conv1_kb_off;
    uint32_t conv1_sc_off;
    uint32_t conv2_cw_off;
    uint32_t conv2_cb_off;
    uint32_t conv2_kw_off;
    uint32_t conv2_kb_off;
    uint32_t conv2_sc_off;
    uint32_t norm_off;
    uint32_t bypass_off;
    uint32_t bypass_mid_off;
} CTzfLayerMeta;

typedef struct {
    id buf_f32;
    size_t f32_len;
    id buf_tdt_f16;
    uint32_t tdt_off[7];
    CTzfLinGpuDesc *lins;
    uint32_t n_lins;
    CTzfStackMeta stacks[16];
    uint32_t n_stacks;
    CTzfLayerMeta *layers;
    uint32_t total_layers;
    uint32_t pos_dim;
    uint32_t dec_dim;
    uint32_t joiner_dim;
    uint32_t vocab;
    uint32_t shared_toks;
    uint32_t lang_size;
    uint32_t lstm_hidden;
    uint32_t c0_w_off;
    uint32_t c0_b_off;
    uint32_t c1_w_off;
    uint32_t c1_b_off;
    uint32_t c2_w_off;
    uint32_t c2_b_off;
    uint32_t dw_w_off;
    uint32_t dw_b_off;
    uint32_t out_w_off;
    uint32_t out_b_off;
    uint32_t emb_norm_off;
    uint32_t lang_embed_off;
    uint32_t n_langs;
    uint32_t out_down_off;
    uint32_t out_down_ds;
    uint32_t dec_conv_off;
    uint32_t lstm_gate_off;
    uint32_t qd;
    uint32_t pd;
    uint32_t max_tmp_cols;
    // Shared host<->GPU I/O buffers
    id buf_feats;    size_t cap_feats;
    id buf_enc_out;  size_t cap_enc_out;
    id buf_tok_out;  size_t cap_tok_out;
    id buf_n_toks;   size_t cap_n_toks;
    // Private GPU scratch buffers (0 CPU cache snooping)
    id buf_s0;         size_t cap_s0;
    id buf_s1;         size_t cap_s1;
    id buf_orig;       size_t cap_orig;
    id buf_stack_orig; size_t cap_stack_orig;
    id buf_out_s3;     size_t cap_out_s3;
    id buf_out_s4;     size_t cap_out_s4;
    id buf_out_s5;     size_t cap_out_s5;
    id buf_wts;        size_t cap_wts;
    id buf_pe;         size_t cap_pe;
    id buf_tmp1;       size_t cap_tmp1;
    id buf_tmp2;       size_t cap_tmp2;
    id buf_tmp3;       size_t cap_tmp3;
    id buf_enc_priv;   size_t cap_enc_priv;
    id buf_ep;         size_t cap_ep;
    SEL sel_release;
} ZtbTzfGraph;

static int ensure_priv_buf(ZtbMetalCtx *ctx, id *buf, size_t *cap, size_t need) {
    if (need < 4096) need = 4096;
    if (*buf && *cap >= need) return 1;
    if (*buf) {
        MSG0_V(*buf, ctx->sel_release);
        *buf = NULL;
        *cap = 0;
    }
    size_t alloc_sz = (need + 16383) & ~(size_t)16383;
    id nb = MSG2_UU(ctx->device, ctx->sel_newBufWithLen, alloc_sz, 0x20); // MTLResourceStorageModePrivate
    if (!nb) return 0;
    *buf = nb;
    *cap = alloc_sz;
    return 1;
}

static int check_f32_range(size_t f32_len, size_t off, size_t count) {
    return off <= f32_len && count <= f32_len - off;
}

void ztb_metal_tzf_free(uint64_t tzf_h);

static uint64_t ztb_metal_tzf_alloc_locked(
    ZtbMetalCtx *ctx,
    const float *f32_blob, size_t f32_len,
    const uint64_t *lin_raw_offs, size_t lin_raw_len,
    const uint64_t *lin_scale_offs, size_t lin_scale_len,
    const uint32_t *lin_u32, size_t lin_u32_len,
    const uint32_t *meta_u32, size_t meta_u32_len
) {
    if (!ctx->buf_weights || !ctx->weights_ptr || ctx->weights_len == 0) return 0;
    if (meta_u32_len < 28) return 0;

    uint32_t n_stacks = meta_u32[0];
    if (n_stacks != 6) return 0;
    if (meta_u32_len < (size_t)(28 + n_stacks * 7)) return 0;

    uint32_t total_layers = 0;
    for (uint32_t s = 0; s < n_stacks; ++s) {
        uint32_t nl = meta_u32[28 + s * 7 + 0];
        if (nl == 0 || nl > 64 - total_layers) return 0;
        total_layers += nl;
    }
    if (total_layers == 0 || total_layers > 64) return 0;

    uint32_t n_lins = 10 + total_layers * 18;
    if (lin_raw_len != n_lins || lin_scale_len != n_lins || lin_u32_len != (size_t)n_lins * 8) return 0;
    if (meta_u32_len < (size_t)(28 + n_stacks * 7 + total_layers * 13)) return 0;

    ZtbTzfGraph *g = (ZtbTzfGraph *)calloc(1, sizeof(ZtbTzfGraph));
    if (!g) return 0;
    g->sel_release = ctx->sel_release;
    g->f32_len = f32_len;
    g->max_tmp_cols = 7296;
    if (f32_len > SIZE_MAX / sizeof(float)) { free(g); return 0; }
    g->buf_f32 = MSG3_PUU(ctx->device, ctx->sel_newBufWithBytes, f32_blob, f32_len * sizeof(float), 0);
    g->lins = (CTzfLinGpuDesc *)calloc(n_lins, sizeof(CTzfLinGpuDesc));
    g->layers = (CTzfLayerMeta *)calloc(total_layers, sizeof(CTzfLayerMeta));
    if (!g->buf_f32 || !g->lins || !g->layers) {
        if (g->buf_f32) MSG0_V(g->buf_f32, ctx->sel_release);
        free(g->lins);
        free(g->layers);
        free(g);
        return 0;
    }

    g->n_lins       = n_lins;
    g->n_stacks     = n_stacks;
    g->total_layers = total_layers;
    g->pos_dim      = meta_u32[1];
    g->dec_dim      = meta_u32[2];
    g->joiner_dim   = meta_u32[3];
    g->vocab        = meta_u32[4];
    g->shared_toks  = meta_u32[5];
    g->lang_size    = meta_u32[6];
    g->lstm_hidden  = meta_u32[7];
    g->c0_w_off     = meta_u32[8];
    g->c0_b_off     = meta_u32[9];
    g->c1_w_off     = meta_u32[10];
    g->c1_b_off     = meta_u32[11];
    g->c2_w_off     = meta_u32[12];
    g->c2_b_off     = meta_u32[13];
    g->dw_w_off     = meta_u32[14];
    g->dw_b_off     = meta_u32[15];
    g->out_w_off    = meta_u32[16];
    g->out_b_off    = meta_u32[17];
    g->emb_norm_off = meta_u32[18];
    g->lang_embed_off = meta_u32[19];
    g->n_langs      = meta_u32[20];
    g->out_down_off = meta_u32[21];
    g->out_down_ds  = meta_u32[22];
    g->dec_conv_off = meta_u32[23];
    g->lstm_gate_off= meta_u32[24];
    g->qd           = meta_u32[25];
    g->pd           = meta_u32[26];

    if (g->pos_dim == 0 || g->pos_dim > 4096 ||
        g->n_langs == 0 || g->n_langs > 65536 ||
        g->out_down_ds == 0 || g->out_down_ds > 64 ||
        g->dec_dim == 0 || g->dec_dim > 512 || (g->dec_dim % 4) != 0 ||
        g->joiner_dim == 0 || g->joiner_dim > 512 || (g->joiner_dim % 4) != 0 ||
        g->lstm_hidden == 0 || g->lstm_hidden > 512 || (g->lstm_hidden % 4) != 0 ||
        g->vocab == 0 || g->vocab > 1048576 ||
        g->qd == 0 || g->qd > 64 || g->pd == 0 || g->pd > 16 ||
        !check_f32_range(f32_len, g->c0_w_off, 72) || !check_f32_range(f32_len, g->c0_b_off, 8) ||
        !check_f32_range(f32_len, g->c1_w_off, 2304) || !check_f32_range(f32_len, g->c1_b_off, 32) ||
        !check_f32_range(f32_len, g->c2_w_off, 36864) || !check_f32_range(f32_len, g->c2_b_off, 128) ||
        !check_f32_range(f32_len, g->dw_w_off, 6272) || !check_f32_range(f32_len, g->dw_b_off, 128) ||
        !check_f32_range(f32_len, g->out_w_off, (size_t)192 * 2432) || !check_f32_range(f32_len, g->out_b_off, 192) ||
        !check_f32_range(f32_len, g->emb_norm_off, 193) ||
        !check_f32_range(f32_len, g->lang_embed_off, (size_t)g->n_langs * 192) ||
        !check_f32_range(f32_len, g->out_down_off, g->out_down_ds) ||
        !check_f32_range(f32_len, g->dec_conv_off, (size_t)g->dec_dim * 8) ||
        !check_f32_range(f32_len, g->lstm_gate_off, 1)) {
        ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
        return 0;
    }

    for (uint32_t i = 0; i < n_lins; ++i) {
        const uint32_t *u = lin_u32 + (size_t)i * 8;
        CTzfLinGpuDesc *d = &g->lins[i];
        d->raw_off      = lin_raw_offs[i];
        d->scale_off    = lin_scale_offs[i];
        d->rows         = u[0];
        d->cols         = u[1];
        d->row_padded   = u[2];
        d->group        = u[3];
        d->bits         = u[4];
        d->scale_is_f16 = u[5];
        d->bias_f32_off = u[6];
        d->has_bias     = u[7];
        if (d->rows == 0 || d->cols == 0 || d->rows > 1048576 || d->cols > 65536) {
            ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
            return 0;
        }
        if (d->bits != 4 && d->bits != 8 && d->bits != 32) {
            ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
            return 0;
        }
        if (d->bits == 32) {
            if ((d->raw_off & 3u) != 0) {
                ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
                return 0;
            }
            size_t need_r = (size_t)d->rows * (size_t)d->cols * 4;
            if ((size_t)d->raw_off > ctx->weights_len || need_r > ctx->weights_len - (size_t)d->raw_off) {
                ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
                return 0;
            }
        } else {
            if (d->group == 0 || d->row_padded < d->cols || (d->row_padded % d->group) != 0 || d->row_padded > 131072) {
                ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
                return 0;
            }
            uint32_t gpr = d->row_padded / d->group;
            size_t tot_rp = (size_t)d->rows * (size_t)d->row_padded;
            size_t rlen = (d->bits == 8) ? tot_rp : ((tot_rp + 1) / 2);
            size_t slen = (size_t)d->rows * (size_t)gpr * (d->scale_is_f16 ? 2 : 4);
            if ((d->scale_is_f16 != 0 && (d->scale_off & 1u) != 0) ||
                (size_t)d->raw_off > ctx->weights_len || rlen > ctx->weights_len - (size_t)d->raw_off ||
                (size_t)d->scale_off > ctx->weights_len || slen > ctx->weights_len - (size_t)d->scale_off) {
                ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
                return 0;
            }
        }
        if (d->has_bias != 0 && !check_f32_range(f32_len, d->bias_f32_off, d->rows)) {
            ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
            return 0;
        }
    }

    // Track worst-case temporary buffer width across convnext pw1 and all encoder layers
    {
        uint32_t pw1_tmp = g->lins[0].rows * 19;
        if (g->lins[0].rows <= 65536 && pw1_tmp > g->max_tmp_cols) g->max_tmp_cols = pw1_tmp;
        else if (g->lins[0].rows > 65536) { ztb_metal_tzf_free((uint64_t)(uintptr_t)g); return 0; }
    }

    uint32_t sm_off = 28;
    for (uint32_t s = 0; s < n_stacks; ++s) {
        const uint32_t *sp = meta_u32 + sm_off + s * 7;
        g->stacks[s].n_layers    = sp[0];
        g->stacks[s].dim         = sp[1];
        g->stacks[s].ds          = sp[2];
        g->stacks[s].heads       = sp[3];
        g->stacks[s].kern        = sp[4];
        g->stacks[s].down_off    = sp[5];
        g->stacks[s].combine_off = sp[6];
        if (sp[1] == 0 || sp[1] > 4096 || sp[2] == 0 || sp[2] > 64 ||
            sp[3] == 0 || sp[3] > 64 || (sp[1] % sp[3]) != 0 ||
            sp[4] == 0 || sp[4] > 1024) {
            ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
            return 0;
        }
        if (sp[2] > 1) {
            if (!check_f32_range(f32_len, sp[5], sp[2]) || !check_f32_range(f32_len, sp[6], sp[1])) {
                ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
                return 0;
            }
        }
    }
    if (g->stacks[3].dim < 512 || g->stacks[4].dim < 384 || g->stacks[5].dim < 256) {
        ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
        return 0;
    }

    // Validate fixed TDT / embed linear shapes
    if (g->lins[0].cols != 128 || g->lins[1].rows != 128 || g->lins[1].cols != g->lins[0].rows ||
        g->lins[2].rows != 4 * g->lstm_hidden || g->lins[2].cols != g->dec_dim ||
        g->lins[3].rows != 4 * g->lstm_hidden || g->lins[3].cols != g->lstm_hidden ||
        g->lins[4].rows != g->dec_dim || g->lins[4].cols != g->lstm_hidden ||
        g->lins[5].rows != g->joiner_dim || g->lins[5].cols != 512 ||
        g->lins[6].rows != g->joiner_dim || g->lins[6].cols != g->dec_dim ||
        g->lins[7].rows != g->vocab || g->lins[7].cols != g->joiner_dim ||
        g->lins[8].rows != 5 || g->lins[8].cols != g->joiner_dim ||
        g->lins[9].rows != g->vocab || g->lins[9].cols != g->dec_dim) {
        ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
        return 0;
    }

    uint32_t lm_off = 28 + n_stacks * 7;
    uint32_t li = 0;
    for (uint32_t s = 0; s < n_stacks; ++s) {
        uint32_t dim   = g->stacks[s].dim;
        uint32_t heads = g->stacks[s].heads;
        uint32_t kern  = g->stacks[s].kern;
        uint32_t half_k = kern / 2 + 1;
        for (uint32_t l = 0; l < g->stacks[s].n_layers; ++l) {
            const uint32_t *lp = meta_u32 + lm_off + li * 13;
            CTzfLayerMeta *m = &g->layers[li];
            m->conv1_cw_off   = lp[0];
            m->conv1_cb_off   = lp[1];
            m->conv1_kw_off   = lp[2];
            m->conv1_kb_off   = lp[3];
            m->conv1_sc_off   = lp[4];
            m->conv2_cw_off   = lp[5];
            m->conv2_cb_off   = lp[6];
            m->conv2_kw_off   = lp[7];
            m->conv2_kb_off   = lp[8];
            m->conv2_sc_off   = lp[9];
            m->norm_off       = lp[10];
            m->bypass_off     = lp[11];
            m->bypass_mid_off = lp[12];
            if (!check_f32_range(f32_len, m->conv1_cw_off, (size_t)half_k * dim) ||
                !check_f32_range(f32_len, m->conv1_cb_off, dim) ||
                !check_f32_range(f32_len, m->conv1_kw_off, (size_t)kern * dim) ||
                !check_f32_range(f32_len, m->conv1_kb_off, dim) ||
                !check_f32_range(f32_len, m->conv1_sc_off, (size_t)2 * kern * dim) ||
                !check_f32_range(f32_len, m->conv2_cw_off, (size_t)half_k * dim) ||
                !check_f32_range(f32_len, m->conv2_cb_off, dim) ||
                !check_f32_range(f32_len, m->conv2_kw_off, (size_t)kern * dim) ||
                !check_f32_range(f32_len, m->conv2_kb_off, dim) ||
                !check_f32_range(f32_len, m->conv2_sc_off, (size_t)2 * kern * dim) ||
                !check_f32_range(f32_len, m->norm_off, (size_t)dim + 1) ||
                !check_f32_range(f32_len, m->bypass_off, dim) ||
                !check_f32_range(f32_len, m->bypass_mid_off, dim)) {
                ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
                return 0;
            }
            uint32_t lb = 10 + li * 18;
            uint32_t attn_proj_rows = (2 * g->qd + g->pd) * heads;
            if (g->lins[lb + 0].rows != attn_proj_rows || g->lins[lb + 0].cols != dim ||
                g->lins[lb + 1].rows != heads * g->pd || g->lins[lb + 1].cols != g->pos_dim ||
                g->lins[lb + 2].cols != dim || g->lins[lb + 3].rows != dim || g->lins[lb + 3].cols != g->lins[lb + 2].rows ||
                g->lins[lb + 4].cols != dim || (g->lins[lb + 4].rows % 3) != 0 ||
                g->lins[lb + 5].rows != dim || g->lins[lb + 5].cols != g->lins[lb + 4].rows / 3 ||
                g->lins[lb + 6].cols != dim || (g->lins[lb + 6].rows % heads) != 0 ||
                g->lins[lb + 7].rows != dim || g->lins[lb + 7].cols != g->lins[lb + 6].rows ||
                g->lins[lb + 8].rows != 2 * dim || g->lins[lb + 8].cols != dim ||
                g->lins[lb + 9].rows != dim || g->lins[lb + 9].cols != dim ||
                g->lins[lb + 10].cols != dim || g->lins[lb + 11].rows != dim || g->lins[lb + 11].cols != g->lins[lb + 10].rows ||
                g->lins[lb + 12].cols != dim || (g->lins[lb + 12].rows % heads) != 0 ||
                g->lins[lb + 13].rows != dim || g->lins[lb + 13].cols != g->lins[lb + 12].rows ||
                g->lins[lb + 14].rows != 2 * dim || g->lins[lb + 14].cols != dim ||
                g->lins[lb + 15].rows != dim || g->lins[lb + 15].cols != dim ||
                g->lins[lb + 16].cols != dim || g->lins[lb + 17].rows != dim || g->lins[lb + 17].cols != g->lins[lb + 16].rows) {
                ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
                return 0;
            }
            for (uint32_t j = 0; j < 18; ++j) {
                if (g->lins[lb + j].rows > g->max_tmp_cols) g->max_tmp_cols = g->lins[lb + j].rows;
            }
            li++;
        }
    }

    // Pre-dequantize the 7 small TDT/LSTM matrices (dec_emb, ih, hh, proj, j_dec, j_out, j_dur) into FP16
    static const uint32_t tdt_lin_ids[7] = { 9, 2, 3, 4, 6, 7, 8 };
    size_t total_h = 0;
    for (int k = 0; k < 7; ++k) {
        const CTzfLinGpuDesc *d = &g->lins[tdt_lin_ids[k]];
        if ((d->cols % 4) != 0) {
            ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
            return 0;
        }
        size_t elem_cnt = (size_t)d->rows * (size_t)d->cols;
        if (elem_cnt > (size_t)UINT32_MAX - total_h) {
            ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
            return 0;
        }
        total_h += elem_cnt;
    }
    _Float16 *hbuf = (_Float16 *)calloc(total_h ? total_h : 1, sizeof(_Float16));
    if (!hbuf) {
        ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
        return 0;
    }
    const uint8_t *wb = (const uint8_t *)ctx->weights_ptr;
    size_t cur_h = 0;
    for (int k = 0; k < 7; ++k) {
        const CTzfLinGpuDesc *d = &g->lins[tdt_lin_ids[k]];
        g->tdt_off[k] = (uint32_t)cur_h;
        uint32_t gpr = (d->bits == 32) ? 1 : (d->row_padded / d->group);
        if (d->bits == 32) {
            const float *fp = (const float *)(wb + d->raw_off);
            for (size_t idx = 0; idx < (size_t)d->rows * d->cols; ++idx) hbuf[cur_h + idx] = (_Float16)fp[idx];
        } else {
            const uint8_t *rb = wb + d->raw_off;
            const uint8_t *sb = wb + d->scale_off;
            for (uint32_t r = 0; r < d->rows; ++r) {
                for (uint32_t c = 0; c < d->cols; ++c) {
                    size_t sc_i = (size_t)r * gpr + (c / d->group);
                    float sc;
                    if (d->scale_is_f16) {
                        uint16_t hb; memcpy(&hb, sb + sc_i * 2, 2);
                        _Float16 fh; memcpy(&fh, &hb, 2);
                        sc = (float)fh;
                    } else {
                        memcpy(&sc, sb + sc_i * 4, 4);
                    }
                    size_t idx = (size_t)r * d->row_padded + c;
                    float qf;
                    if (d->bits == 8) {
                        qf = (float)(int8_t)rb[idx];
                    } else {
                        uint8_t byte = rb[idx >> 1];
                        uint32_t nib = ((idx & 1) == 0) ? (byte & 0x0Fu) : (byte >> 4);
                        qf = (float)((int)nib - 8);
                    }
                    hbuf[cur_h + (size_t)r * d->cols + c] = (_Float16)(qf * sc);
                }
            }
        }
        cur_h += (size_t)d->rows * d->cols;
    }
    size_t f16_bytes = (total_h ? total_h : 1) * sizeof(_Float16);
    size_t f16_alloc = (f16_bytes + 16383) & ~(size_t)16383;
    id stg = MSG3_PUU(ctx->device, ctx->sel_newBufWithBytes, hbuf, f16_bytes, 0);
    free(hbuf);
    g->buf_tdt_f16 = MSG2_UU(ctx->device, ctx->sel_newBufWithLen, f16_alloc, 0x20);
    if (!stg || !g->buf_tdt_f16) {
        if (stg) MSG0_V(stg, ctx->sel_release);
        ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
        return 0;
    }
    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id blit = cmd ? MSG0(cmd, ctx->sel_blitEnc) : NULL;
    size_t st = 0;
    if (cmd && blit) {
        ((void (*)(id, SEL, id, size_t, id, size_t, size_t))objc_msgSend)(blit, ctx->sel_copyBuf, stg, 0, g->buf_tdt_f16, 0, f16_bytes);
        MSG0_V(blit, ctx->sel_endEnc);
        MSG0_V(cmd, ctx->sel_commit);
        MSG0_V(cmd, ctx->sel_wait);
        st = MSG0_U(cmd, ctx->sel_status);
    }
    objc_autoreleasePoolPop(pool);
    MSG0_V(stg, ctx->sel_release);
    if (st != 4) {
        ztb_metal_tzf_free((uint64_t)(uintptr_t)g);
        return 0;
    }
    return (uint64_t)(uintptr_t)g;
}

uint64_t ztb_metal_tzf_alloc(
    uint64_t ctx_h,
    const float *f32_blob, size_t f32_len,
    const uint64_t *lin_raw_offs, size_t lin_raw_len,
    const uint64_t *lin_scale_offs, size_t lin_scale_len,
    const uint32_t *lin_u32, size_t lin_u32_len,
    const uint32_t *meta_u32, size_t meta_u32_len
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !f32_blob || f32_len == 0 || !lin_raw_offs || !lin_scale_offs || !lin_u32 || !meta_u32) return 0;
    pthread_mutex_lock(&ctx->mu);
    uint64_t res = ztb_metal_tzf_alloc_locked(
        ctx, f32_blob, f32_len,
        lin_raw_offs, lin_raw_len,
        lin_scale_offs, lin_scale_len,
        lin_u32, lin_u32_len,
        meta_u32, meta_u32_len
    );
    pthread_mutex_unlock(&ctx->mu);
    return res;
}

void ztb_metal_tzf_free(uint64_t tzf_h) {
    ZtbTzfGraph *g = (ZtbTzfGraph *)(uintptr_t)tzf_h;
    if (!g) return;
    if (g->buf_f32)        MSG0_V(g->buf_f32, g->sel_release);
    if (g->buf_tdt_f16)    MSG0_V(g->buf_tdt_f16, g->sel_release);
    if (g->buf_feats)      MSG0_V(g->buf_feats, g->sel_release);
    if (g->buf_enc_out)    MSG0_V(g->buf_enc_out, g->sel_release);
    if (g->buf_tok_out)    MSG0_V(g->buf_tok_out, g->sel_release);
    if (g->buf_n_toks)     MSG0_V(g->buf_n_toks, g->sel_release);
    if (g->buf_s0)         MSG0_V(g->buf_s0, g->sel_release);
    if (g->buf_s1)         MSG0_V(g->buf_s1, g->sel_release);
    if (g->buf_orig)       MSG0_V(g->buf_orig, g->sel_release);
    if (g->buf_stack_orig) MSG0_V(g->buf_stack_orig, g->sel_release);
    if (g->buf_out_s3)     MSG0_V(g->buf_out_s3, g->sel_release);
    if (g->buf_out_s4)     MSG0_V(g->buf_out_s4, g->sel_release);
    if (g->buf_out_s5)     MSG0_V(g->buf_out_s5, g->sel_release);
    if (g->buf_wts)        MSG0_V(g->buf_wts, g->sel_release);
    if (g->buf_pe)         MSG0_V(g->buf_pe, g->sel_release);
    if (g->buf_tmp1)       MSG0_V(g->buf_tmp1, g->sel_release);
    if (g->buf_tmp2)       MSG0_V(g->buf_tmp2, g->sel_release);
    if (g->buf_tmp3)       MSG0_V(g->buf_tmp3, g->sel_release);
    if (g->buf_enc_priv)   MSG0_V(g->buf_enc_priv, g->sel_release);
    if (g->buf_ep)         MSG0_V(g->buf_ep, g->sel_release);
    free(g->lins);
    free(g->layers);
    free(g);
}

static void encode_tzf_f32_mat(
    ZtbMetalCtx *ctx, id enc,
    id w_buf, size_t w_off,
    id b_buf, size_t b_off, uint32_t has_bias,
    id x_buf, id out_buf,
    uint32_t batch, uint32_t rows, uint32_t cols, uint32_t accum
) {
    CTzfInt4Params mp = { rows, cols, batch, 0, 0, 0, has_bias, accum };
    if (batch > 32) {
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_f32_mm64_h64);
        MSG3_VPUU(enc, ctx->sel_setBuf, w_buf, w_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, x_buf, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, b_buf, b_off, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, out_buf, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &mp, sizeof(mp), 4);
        MTLSize grid = { (batch + 63) / 64, (rows + 63) / 64, 1 };
        MTLSize tg   = { 256, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    } else if (batch > 8) {
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_f32_mm64_h16);
        MSG3_VPUU(enc, ctx->sel_setBuf, w_buf, w_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, x_buf, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, b_buf, b_off, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, out_buf, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &mp, sizeof(mp), 4);
        MTLSize grid = { (batch + 31) / 32, (rows + 63) / 64, 1 };
        MTLSize tg   = { 256, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    } else if (batch >= 2) {
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_f32_b4);
        MSG3_VPUU(enc, ctx->sel_setBuf, w_buf, w_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, x_buf, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, b_buf, b_off, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, out_buf, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &mp, sizeof(mp), 4);
        MTLSize grid = { (batch + 3) / 4, (rows + 3) / 4, 1 };
        MTLSize tg   = { 128, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    } else {
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_f32);
        MSG3_VPUU(enc, ctx->sel_setBuf, w_buf, w_off, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, x_buf, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, b_buf, b_off, 2);
        MSG3_VPUU(enc, ctx->sel_setBuf, out_buf, 0, 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &mp, sizeof(mp), 4);
        MTLSize grid = { rows, batch, 1 };
        MTLSize tg   = { 32, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    }
}

static void encode_tzf_linear_ex(
    ZtbMetalCtx *ctx, ZtbTzfGraph *g, id enc,
    uint32_t lin_idx, id x_buf, id out_buf, uint32_t batch, uint32_t accum
) {
    const CTzfLinGpuDesc *d = &g->lins[lin_idx];
    size_t b_off = (d->has_bias != 0) ? ((size_t)d->bias_f32_off * sizeof(float)) : 0;
    if (d->bits == 32) {
        encode_tzf_f32_mat(ctx, enc, ctx->buf_weights, (size_t)d->raw_off, g->buf_f32, b_off, d->has_bias, x_buf, out_buf, batch, d->rows, d->cols, accum);
        return;
    }
    CTzfInt4Params tp = { d->rows, d->cols, batch, d->group, d->row_padded, d->scale_is_f16, d->has_bias, accum };
    id pso;
    MTLSize grid, tg;
    if (batch > 32) {
        pso = (d->bits == 8) ? ctx->pso_tzf_int8_mm64_h64 : ctx->pso_tzf_int4_mm64_h64;
        grid = (MTLSize){ (batch + 63) / 64, (d->rows + 63) / 64, 1 };
        tg   = (MTLSize){ 256, 1, 1 };
    } else if (batch > 8) {
        pso = (d->bits == 8) ? ctx->pso_tzf_int8_mm64_h16 : ctx->pso_tzf_int4_mm64_h16;
        grid = (MTLSize){ (batch + 31) / 32, (d->rows + 63) / 64, 1 };
        tg   = (MTLSize){ 256, 1, 1 };
    } else if (batch >= 2) {
        pso = (d->bits == 8) ? ctx->pso_tzf_int8_b4 : ctx->pso_tzf_int4_b4;
        grid = (MTLSize){ (batch + 3) / 4, (d->rows + 3) / 4, 1 };
        tg   = (MTLSize){ 128, 1, 1 };
    } else {
        pso = (d->bits == 8) ? ctx->pso_tzf_int8 : ctx->pso_tzf_int4;
        grid = (MTLSize){ d->rows, batch, 1 };
        tg   = (MTLSize){ 32, 1, 1 };
    }
    MSG1_V(enc, ctx->sel_setPso, pso);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)d->raw_off, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)d->scale_off, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, x_buf, 0, 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, b_off, 3);
    MSG3_VPUU(enc, ctx->sel_setBuf, out_buf, 0, 4);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &tp, sizeof(tp), 5);
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
}

static void encode_tzf_linear(
    ZtbMetalCtx *ctx, ZtbTzfGraph *g, id enc,
    uint32_t lin_idx, id x_buf, id out_buf, uint32_t batch
) {
    encode_tzf_linear_ex(ctx, g, enc, lin_idx, x_buf, out_buf, batch, 0);
}

static void encode_tzf_copy(ZtbMetalCtx *ctx, id enc, id src, id dst, uint32_t n) {
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_copy_f32);
    MSG3_VPUU(enc, ctx->sel_setBuf, src, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, dst, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &n, sizeof(n), 2);
    MTLSize g = { n, 1, 1 }, tg = { 256, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, g, tg);
}

static void encode_tzf_add_ff(
    ZtbMetalCtx *ctx, ZtbTzfGraph *g, id enc,
    id x_buf, uint32_t lin_inp, uint32_t lin_out, uint32_t t, uint32_t dim
) {
    uint32_t ffn_dim = g->lins[lin_inp].rows;
    uint32_t n_ff = t * ffn_dim;
    MTLSize t256 = { 256, 1, 1 };
    (void)dim;

    encode_tzf_linear_ex(ctx, g, enc, lin_inp, x_buf, g->buf_tmp1, t, 0);

    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_swoosh_l);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 0);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &n_ff, sizeof(n_ff), 1);
    MTLSize fg = { n_ff, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, fg, t256);

    encode_tzf_linear_ex(ctx, g, enc, lin_out, g->buf_tmp1, x_buf, t, 1);
}

static void encode_tzf_add_sa(
    ZtbMetalCtx *ctx, ZtbTzfGraph *g, id enc,
    id x_buf, uint32_t lin_inp, uint32_t lin_out, uint32_t t, uint32_t dim, uint32_t heads
) {
    uint32_t d = g->lins[lin_inp].rows / heads;
    (void)dim;

    encode_tzf_linear_ex(ctx, g, enc, lin_inp, x_buf, g->buf_tmp1, t, 0);

    if (t >= 8) {
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_attn_apply_mma);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_wts, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &heads, sizeof(heads), 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 4);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &d, sizeof(d), 5);
        MTLSize ag = { (d + 31) / 32, (t + 63) / 64, heads }, atg = { 256, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, ag, atg);
    } else {
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_attn_apply);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_wts, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &heads, sizeof(heads), 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 4);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &d, sizeof(d), 5);
        MTLSize ag = { d, t, heads }, atg = { 16, 16, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchT, ag, atg);
    }

    encode_tzf_linear_ex(ctx, g, enc, lin_out, g->buf_tmp2, x_buf, t, 1);
}

static void encode_tzf_add_conv(
    ZtbMetalCtx *ctx, ZtbTzfGraph *g, id enc,
    id x_buf, uint32_t lin_inp, uint32_t lin_out,
    uint32_t cw_off, uint32_t cb_off, uint32_t kw_off, uint32_t kb_off, uint32_t sc_off,
    uint32_t t, uint32_t dim, uint32_t kern
) {
    MTLSize tg16 = { 16, 16, 1 };

    encode_tzf_linear_ex(ctx, g, enc, lin_inp, x_buf, g->buf_tmp1, t, 0);

    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_glu);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 2);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &dim, sizeof(dim), 3);
    MTLSize gg = { dim, t, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, gg, tg16);

    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_conv_dw);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)cw_off * sizeof(float), 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)cb_off * sizeof(float), 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)kw_off * sizeof(float), 3);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)kb_off * sizeof(float), 4);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)sc_off * sizeof(float), 5);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 6);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 7);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &dim, sizeof(dim), 8);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &kern, sizeof(kern), 9);
    MSG2_VSIZE(enc, ctx->sel_dispatchT, gg, tg16);

    encode_tzf_linear_ex(ctx, g, enc, lin_out, g->buf_tmp1, x_buf, t, 1);
}

static void encode_tzf_stack_layers(
    ZtbMetalCtx *ctx, ZtbTzfGraph *g, id enc,
    id x_buf, uint32_t t, uint32_t dim, uint32_t heads, uint32_t kern,
    uint32_t n_layers, uint32_t layer_base
) {
    uint32_t np = 2 * t - 1;
    MTLSize pe_g = { g->pos_dim, np, 1 }, tg16 = { 16, 16, 1 }, t256 = { 256, 1, 1 };
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_rel_pe);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_pe, 0, 0);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &g->pos_dim, sizeof(g->pos_dim), 2);
    MSG2_VSIZE(enc, ctx->sel_dispatchT, pe_g, tg16);

    uint32_t n_xd = t * dim;
    for (uint32_t li = 0; li < n_layers; ++li) {
        uint32_t l = layer_base + li;
        uint32_t lb = 10 + l * 18;
        const CTzfLayerMeta *m = &g->layers[l];

        encode_tzf_copy(ctx, enc, x_buf, g->buf_orig, n_xd);

        // 1. Attention weights
        encode_tzf_linear(ctx, g, enc, lb + 0, x_buf, g->buf_tmp1, t);
        encode_tzf_linear(ctx, g, enc, lb + 1, g->buf_pe, g->buf_tmp2, np);
        CTzfAttnScoreParams ap = { t, heads, g->qd, g->pd, g->lins[lb + 0].rows };
        if (g->qd == 32 && g->pd == 4 && t >= 8) {
            MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_attn_scores_mma);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 0);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 1);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_wts, 0, 2);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &ap, sizeof(ap), 3);
            MTLSize mma_g = { (t + 31) / 32, (t + 63) / 64, heads };
            MSG2_VSIZE(enc, ctx->sel_dispatchTG, mma_g, t256);

            MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_softmax_rows);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_wts, 0, 0);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 1);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &heads, sizeof(heads), 2);
            MTLSize sm_g = { t, heads, 1 };
            MSG2_VSIZE(enc, ctx->sel_dispatchTG, sm_g, t256);
        } else {
            MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_attn_scores);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 0);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 1);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_wts, 0, 2);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &ap, sizeof(ap), 3);
            MTLSize as_g = { t, heads, 1 };
            MSG2_VSIZE(enc, ctx->sel_dispatchTG, as_g, t256);
        }

        // 2. FF1
        encode_tzf_add_ff(ctx, g, enc, x_buf, lb + 2, lb + 3, t, dim);

        // 3. Nonlinear attention
        uint32_t hid = g->lins[lb + 4].rows / 3;
        encode_tzf_linear(ctx, g, enc, lb + 4, x_buf, g->buf_tmp1, t);
        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_nl_gate);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 1);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &hid, sizeof(hid), 3);
        MTLSize nlg = { hid, t, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchT, nlg, tg16);

        uint32_t h1 = 1;
        if (t >= 8) {
            MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_attn_apply_mma);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_wts, 0, 0);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 1);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp3, 0, 2);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &h1, sizeof(h1), 3);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 4);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &hid, sizeof(hid), 5);
            MTLSize nla_g = { (hid + 31) / 32, (t + 63) / 64, 1 };
            MSG2_VSIZE(enc, ctx->sel_dispatchTG, nla_g, t256);
        } else {
            MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_attn_apply);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_wts, 0, 0);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 1);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp3, 0, 2);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &h1, sizeof(h1), 3);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 4);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &hid, sizeof(hid), 5);
            MTLSize nla = { hid, t, 1 };
            MSG2_VSIZE(enc, ctx->sel_dispatchT, nla, tg16);
        }

        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_nl_mul);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp3, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 1);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &hid, sizeof(hid), 3);
        MSG2_VSIZE(enc, ctx->sel_dispatchT, nlg, tg16);

        encode_tzf_linear_ex(ctx, g, enc, lb + 5, g->buf_tmp3, x_buf, t, 1);

        // 4. SA1, Conv1, FF2, bypass_mid
        encode_tzf_add_sa(ctx, g, enc, x_buf, lb + 6, lb + 7, t, dim, heads);
        encode_tzf_add_conv(ctx, g, enc, x_buf, lb + 8, lb + 9, m->conv1_cw_off, m->conv1_cb_off, m->conv1_kw_off, m->conv1_kb_off, m->conv1_sc_off, t, dim, kern);
        encode_tzf_add_ff(ctx, g, enc, x_buf, lb + 10, lb + 11, t, dim);

        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_bypass);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_orig, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, x_buf, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)m->bypass_mid_off * sizeof(float), 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &dim, sizeof(dim), 4);
        MTLSize bg = { dim, t, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchT, bg, tg16);

        // 5. SA2, Conv2, FF3, BiasNorm, bypass
        encode_tzf_add_sa(ctx, g, enc, x_buf, lb + 12, lb + 13, t, dim, heads);
        encode_tzf_add_conv(ctx, g, enc, x_buf, lb + 14, lb + 15, m->conv2_cw_off, m->conv2_cb_off, m->conv2_kw_off, m->conv2_kb_off, m->conv2_sc_off, t, dim, kern);
        encode_tzf_add_ff(ctx, g, enc, x_buf, lb + 16, lb + 17, t, dim);

        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_biasnorm);
        MSG3_VPUU(enc, ctx->sel_setBuf, x_buf, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)m->norm_off * sizeof(float), 1);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &dim, sizeof(dim), 3);
        MTLSize bng = { t, 1, 1 };
        MSG2_VSIZE(enc, ctx->sel_dispatchTG, bng, t256);

        MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_bypass);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_orig, 0, 0);
        MSG3_VPUU(enc, ctx->sel_setBuf, x_buf, 0, 1);
        MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)m->bypass_off * sizeof(float), 2);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &t, sizeof(t), 3);
        MSG3_VCPUU(enc, ctx->sel_setBytes, &dim, sizeof(dim), 4);
        MSG2_VSIZE(enc, ctx->sel_dispatchT, bg, tg16);
    }
}

static int prepare_zipformer_buffers(
    ZtbMetalCtx *ctx, ZtbTzfGraph *g,
    const float *feats, uint32_t t_frames, uint32_t *out_tc, uint32_t *out_te
) {
    if (t_frames < 16 || t_frames > 1048576u) return 0;
    uint32_t t0 = t_frames - 2;
    uint32_t t1 = (t0 - 3) / 2 + 1;
    uint32_t tc = t1 - 2;
    uint32_t te = (tc + g->out_down_ds - 1) / g->out_down_ds;
    if (tc == 0 || te == 0) return 0;

    size_t max_dim = 192;
    size_t max_wts = (size_t)4 * tc * tc;
    size_t max_tmp = (size_t)tc * g->max_tmp_cols;
    if ((size_t)t0 * 640 > max_tmp) max_tmp = (size_t)t0 * 640;
    if ((size_t)tc * 5472 > max_tmp) max_tmp = (size_t)tc * 5472;
    for (uint32_t s = 0; s < g->n_stacks; ++s) {
        if (g->stacks[s].dim > max_dim) max_dim = g->stacks[s].dim;
        size_t st_t = (tc + g->stacks[s].ds - 1) / g->stacks[s].ds;
        size_t w_sz = (size_t)g->stacks[s].heads * st_t * st_t;
        if (w_sz > max_wts) max_wts = w_sz;
    }
    if ((size_t)(tc + 6) * 2432 > max_tmp) max_tmp = (size_t)(tc + 6) * 2432;

    size_t feat_b = (size_t)t_frames * 80 * sizeof(float);
    size_t sb     = (size_t)tc * max_dim * sizeof(float);
    size_t s3b    = (size_t)tc * g->stacks[3].dim * sizeof(float);
    size_t s4b    = (size_t)tc * g->stacks[4].dim * sizeof(float);
    size_t s5b    = (size_t)tc * g->stacks[5].dim * sizeof(float);
    size_t wtsb   = max_wts * sizeof(float);
    size_t peb    = (size_t)(2 * tc - 1) * g->pos_dim * sizeof(float);
    size_t tmpb   = max_tmp * sizeof(float);
    size_t encb   = (size_t)te * 512 * sizeof(float);

    if (!ensure_buf(ctx, &g->buf_feats, &g->cap_feats, feat_b) ||
        !ensure_priv_buf(ctx, &g->buf_s0, &g->cap_s0, sb) ||
        !ensure_priv_buf(ctx, &g->buf_s1, &g->cap_s1, sb) ||
        !ensure_priv_buf(ctx, &g->buf_orig, &g->cap_orig, sb) ||
        !ensure_priv_buf(ctx, &g->buf_stack_orig, &g->cap_stack_orig, sb) ||
        !ensure_priv_buf(ctx, &g->buf_out_s3, &g->cap_out_s3, s3b) ||
        !ensure_priv_buf(ctx, &g->buf_out_s4, &g->cap_out_s4, s4b) ||
        !ensure_priv_buf(ctx, &g->buf_out_s5, &g->cap_out_s5, s5b) ||
        !ensure_priv_buf(ctx, &g->buf_wts, &g->cap_wts, wtsb) ||
        !ensure_priv_buf(ctx, &g->buf_pe, &g->cap_pe, peb) ||
        !ensure_priv_buf(ctx, &g->buf_tmp1, &g->cap_tmp1, tmpb) ||
        !ensure_priv_buf(ctx, &g->buf_tmp2, &g->cap_tmp2, tmpb) ||
        !ensure_priv_buf(ctx, &g->buf_tmp3, &g->cap_tmp3, tmpb) ||
        !ensure_priv_buf(ctx, &g->buf_enc_priv, &g->cap_enc_priv, encb)) {
        return 0;
    }

    memcpy(MSG0_P(g->buf_feats, ctx->sel_contents), feats, feat_b);
    *out_tc = tc;
    *out_te = te;
    return 1;
}

static void encode_zipformer_graph(
    ZtbMetalCtx *ctx, ZtbTzfGraph *g, id enc,
    uint32_t t_frames, uint32_t lang, uint32_t tc, uint32_t te, id buf_enc_dest
) {
    uint32_t t0 = t_frames - 2;
    uint32_t t1 = (t0 - 3) / 2 + 1;
    MTLSize tg16 = { 16, 16, 1 }, t256 = { 256, 1, 1 };

    // 1. Conv2dSubsampling + ConvNeXt embed
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_conv3_c0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_feats, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)g->c0_w_off * sizeof(float), 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)g->c0_b_off * sizeof(float), 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &t0, sizeof(t0), 4);
    MTLSize c0g = { 80, t0, 8 }, c0tg = { 8, 8, 4 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, c0g, c0tg);

    // c1
    CTzfIm2ColParams p1 = { t0, 80, 8, 2, 2, 0, t1, 39 };
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_im2col3);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &p1, sizeof(p1), 2);
    MTLSize im1_g = { 72, 39, t1 }, im_tg = { 8, 8, 4 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, im1_g, im_tg);

    encode_tzf_f32_mat(ctx, enc, g->buf_f32, (size_t)g->c1_w_off * sizeof(float), g->buf_f32, (size_t)g->c1_b_off * sizeof(float), 1, g->buf_tmp2, g->buf_tmp1, t1 * 39, 32, 72, 0);

    uint32_t n_c1 = t1 * 39 * 32;
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_swoosh_r);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 0);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &n_c1, sizeof(n_c1), 1);
    MTLSize c1sg = { n_c1, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, c1sg, t256);

    // c2
    CTzfIm2ColParams p2 = { t1, 39, 32, 1, 2, 0, tc, 19 };
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_im2col3);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &p2, sizeof(p2), 2);
    MTLSize im2_g = { 288, 19, tc };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, im2_g, im_tg);

    encode_tzf_f32_mat(ctx, enc, g->buf_f32, (size_t)g->c2_w_off * sizeof(float), g->buf_f32, (size_t)g->c2_b_off * sizeof(float), 1, g->buf_tmp2, g->buf_tmp1, tc * 19, 128, 288, 0);

    uint32_t row_sz = 19 * 128;
    uint32_t pad_t = 3;
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_pad_swoosh_r);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp3, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &tc, sizeof(tc), 2);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &row_sz, sizeof(row_sz), 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &pad_t, sizeof(pad_t), 4);
    MTLSize pad_g = { row_sz, tc + 6, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, pad_g, tg16);

    // ConvNeXt: dw7x7 -> pw1 -> swoosh_l -> pw2 + residual
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_dw7x7);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp3, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)g->dw_w_off * sizeof(float), 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)g->dw_b_off * sizeof(float), 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &tc, sizeof(tc), 4);
    MTLSize dw_g = { 128, 19, tc }, dw_tg = { 32, 8, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, dw_g, dw_tg);

    encode_tzf_linear(ctx, g, enc, 0, g->buf_tmp1, g->buf_tmp2, tc * 19);

    uint32_t n_pw1 = tc * 19 * g->lins[0].rows;
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_swoosh_l);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp2, 0, 0);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &n_pw1, sizeof(n_pw1), 1);
    MTLSize pw1_g = { n_pw1, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, pw1_g, t256);

    encode_tzf_linear(ctx, g, enc, 1, g->buf_tmp2, g->buf_tmp1, tc * 19);

    uint32_t n_emb_res = tc * row_sz;
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_add);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp1, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tmp3, (size_t)(3 * row_sz) * sizeof(float), 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &n_emb_res, sizeof(n_emb_res), 2);
    MTLSize res_g = { n_emb_res, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, res_g, t256);

    encode_tzf_f32_mat(ctx, enc, g->buf_f32, (size_t)g->out_w_off * sizeof(float), g->buf_f32, (size_t)g->out_b_off * sizeof(float), 1, g->buf_tmp1, g->buf_s0, tc, 192, 2432, 0);

    uint32_t d192 = 192;
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_biasnorm);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_s0, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)g->emb_norm_off * sizeof(float), 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &tc, sizeof(tc), 2);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &d192, sizeof(d192), 3);
    MTLSize ebng = { tc, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, ebng, t256);

    size_t lv_off = (size_t)(g->lang_embed_off + lang * 192) * sizeof(float);
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_add_row);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_s0, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, lv_off, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &tc, sizeof(tc), 2);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &d192, sizeof(d192), 3);
    MTLSize arg = { 192, tc, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, arg, tg16);

    // 2. 6 Zipformer2 Stacks
    uint32_t cd = 192;
    uint32_t layer_base = 0;
    for (uint32_t s = 0; s < g->n_stacks; ++s) {
        const CTzfStackMeta *st = &g->stacks[s];
        if (st->dim != cd) {
            MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_copy_cols);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_s0, 0, 0);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_s1, 0, 1);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &tc, sizeof(tc), 2);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &cd, sizeof(cd), 3);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &st->dim, sizeof(st->dim), 4);
            MTLSize ccg = { st->dim, tc, 1 };
            MSG2_VSIZE(enc, ctx->sel_dispatchT, ccg, tg16);
            encode_tzf_copy(ctx, enc, g->buf_s1, g->buf_s0, tc * st->dim);
            cd = st->dim;
        }
        if (st->ds == 1) {
            encode_tzf_stack_layers(ctx, g, enc, g->buf_s0, tc, st->dim, st->heads, st->kern, st->n_layers, layer_base);
        } else {
            encode_tzf_copy(ctx, enc, g->buf_s0, g->buf_stack_orig, tc * st->dim);
            uint32_t dt = (tc + st->ds - 1) / st->ds;
            MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_downsample);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_s0, 0, 0);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)st->down_off * sizeof(float), 1);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_s1, 0, 2);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &tc, sizeof(tc), 3);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &st->dim, sizeof(st->dim), 4);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &st->ds, sizeof(st->ds), 5);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &dt, sizeof(dt), 6);
            MTLSize dsg = { st->dim, dt, 1 };
            MSG2_VSIZE(enc, ctx->sel_dispatchT, dsg, tg16);

            encode_tzf_stack_layers(ctx, g, enc, g->buf_s1, dt, st->dim, st->heads, st->kern, st->n_layers, layer_base);

            MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_upsample_bypass);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_stack_orig, 0, 0);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_s1, 0, 1);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)st->combine_off * sizeof(float), 2);
            MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_s0, 0, 3);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &tc, sizeof(tc), 4);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &st->dim, sizeof(st->dim), 5);
            MSG3_VCPUU(enc, ctx->sel_setBytes, &st->ds, sizeof(st->ds), 6);
            MTLSize upg = { st->dim, tc, 1 };
            MSG2_VSIZE(enc, ctx->sel_dispatchT, upg, tg16);
        }
        if (s == 3) encode_tzf_copy(ctx, enc, g->buf_s0, g->buf_out_s3, tc * st->dim);
        if (s == 4) encode_tzf_copy(ctx, enc, g->buf_s0, g->buf_out_s4, tc * st->dim);
        if (s == 5) encode_tzf_copy(ctx, enc, g->buf_s0, g->buf_out_s5, tc * st->dim);
        layer_base += st->n_layers;
    }

    // 3. Combine stacks 5/4/3 -> out_down -> buf_enc_dest [te, 512]
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_combine_stacks);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_out_s5, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_out_s4, 0, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_out_s3, 0, 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_s0, 0, 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &tc, sizeof(tc), 4);
    MTLSize cbg = { 512, tc, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, cbg, tg16);

    uint32_t d512 = 512;
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_downsample);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_s0, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, (size_t)g->out_down_off * sizeof(float), 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, buf_enc_dest, 0, 2);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &tc, sizeof(tc), 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &d512, sizeof(d512), 4);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &g->out_down_ds, sizeof(g->out_down_ds), 5);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &te, sizeof(te), 6);
    MTLSize odg = { 512, te, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, odg, tg16);
}

uint32_t ztb_metal_tzf_encode(
    uint64_t ctx_h,
    uint64_t tzf_h,
    const float *feats, size_t feats_len,
    uint32_t t_frames,
    uint32_t lang,
    float *enc_out, size_t enc_out_len
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    ZtbTzfGraph *g   = (ZtbTzfGraph *)(uintptr_t)tzf_h;
    if (!ctx || !g || !feats || !enc_out) return 0;
    if (t_frames < 16 || lang >= g->n_langs) return 0;
    if (feats_len < (size_t)t_frames * 80) return 0;

    pthread_mutex_lock(&ctx->mu);
    if (!ctx->buf_weights) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }
    uint32_t tc = 0, te = 0;
    if (!prepare_zipformer_buffers(ctx, g, feats, t_frames, &tc, &te)) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }
    size_t encb = (size_t)te * 512 * sizeof(float);
    if (enc_out_len < (size_t)te * 512 || !ensure_buf(ctx, &g->buf_enc_out, &g->cap_enc_out, encb)) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);
    encode_zipformer_graph(ctx, g, enc, t_frames, lang, tc, te, g->buf_enc_priv);
    MSG0_V(enc, ctx->sel_endEnc);

    id blit = MSG0(cmd, ctx->sel_blitEnc);
    ((void (*)(id, SEL, id, size_t, id, size_t, size_t))objc_msgSend)(blit, ctx->sel_copyBuf, g->buf_enc_priv, 0, g->buf_enc_out, 0, encb);
    MSG0_V(blit, ctx->sel_endEnc);

    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    size_t st = MSG0_U(cmd, ctx->sel_status);
    objc_autoreleasePoolPop(pool);
    if (st != 4) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }
    memcpy(enc_out, MSG0_P(g->buf_enc_out, ctx->sel_contents), encb);
    pthread_mutex_unlock(&ctx->mu);
    return 1;
}

uint32_t ztb_metal_tzf_transcribe(
    uint64_t ctx_h,
    uint64_t tzf_h,
    const float *feats, size_t feats_len,
    uint32_t t_frames,
    uint32_t lang,
    uint32_t *tok_out, size_t tok_out_len,
    uint32_t *n_toks_out, size_t n_toks_len
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    ZtbTzfGraph *g   = (ZtbTzfGraph *)(uintptr_t)tzf_h;
    if (!ctx || !g || !feats || !tok_out || !n_toks_out) return 0;
    if (t_frames < 16 || lang >= g->n_langs || n_toks_len < 1 || tok_out_len == 0) return 0;
    if (feats_len < (size_t)t_frames * 80) return 0;

    pthread_mutex_lock(&ctx->mu);
    if (!ctx->buf_weights) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }
    uint32_t tc = 0, te = 0;
    if (!prepare_zipformer_buffers(ctx, g, feats, t_frames, &tc, &te)) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }
    size_t epb  = (size_t)te * g->joiner_dim * sizeof(float);
    size_t tokb = tok_out_len * sizeof(uint32_t);
    if (!ensure_priv_buf(ctx, &g->buf_ep, &g->cap_ep, epb) ||
        !ensure_buf(ctx, &g->buf_tok_out, &g->cap_tok_out, tokb) ||
        !ensure_buf(ctx, &g->buf_n_toks, &g->cap_n_toks, 16)) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }

    uint32_t max_toks = (tok_out_len > 0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)tok_out_len;
    CTzfTdtFastParams tp = {
        te, lang, g->dec_dim, g->joiner_dim, g->vocab, g->shared_toks,
        g->lang_size, g->lstm_hidden, g->dec_conv_off, g->lstm_gate_off, max_toks,
        g->tdt_off[0], g->tdt_off[1], g->tdt_off[2], g->tdt_off[3],
        g->tdt_off[4], g->tdt_off[5], g->tdt_off[6],
        g->lins[2].bias_f32_off, g->lins[2].has_bias,
        g->lins[6].bias_f32_off, g->lins[6].has_bias,
        g->lins[7].bias_f32_off, g->lins[7].has_bias,
        g->lins[8].bias_f32_off, g->lins[8].has_bias,
        0, 0
    };

    void *pool = objc_autoreleasePoolPush();
    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);

    // 1. Full 6-stack Zipformer2 encoder (Private GPU buffers)
    encode_zipformer_graph(ctx, g, enc, t_frames, lang, tc, te, g->buf_enc_priv);

    // 2. Joiner encoder projection: enc_priv [te, 512] -> buf_ep [te, 512]
    encode_tzf_linear(ctx, g, enc, 5, g->buf_enc_priv, g->buf_ep, te);

    // 3. Greedy TDT + hybrid Stateless/LSTM decoder (1024-thread half4, 0 CPU roundtrips)
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_tzf_greedy_tdt);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tdt_f16, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_f32, 0, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_ep, 0, 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_tok_out, 0, 3);
    MSG3_VPUU(enc, ctx->sel_setBuf, g->buf_n_toks, 0, 4);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &tp, sizeof(tp), 5);
    MTLSize tdt_g = { 1, 1, 1 }, tdt_tg = { 1024, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, tdt_g, tdt_tg);

    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);
    size_t st = MSG0_U(cmd, ctx->sel_status);
    objc_autoreleasePoolPop(pool);
    if (st != 4) {
        pthread_mutex_unlock(&ctx->mu);
        return 0;
    }

    uint32_t nt = *(const uint32_t *)MSG0_P(g->buf_n_toks, ctx->sel_contents);
    if (nt > max_toks) nt = max_toks;
    n_toks_out[0] = nt;
    if (nt > 0) {
        memcpy(tok_out, MSG0_P(g->buf_tok_out, ctx->sel_contents), (size_t)nt * sizeof(uint32_t));
    }
    pthread_mutex_unlock(&ctx->mu);
    return 1;
}
