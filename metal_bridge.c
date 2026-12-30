// Apple Metal GPU Compute Bridge for ztb-inferer (macOS arm64/x86_64)
// Pure C11 + Objective-C runtime (<objc/message.h>) + Metal.framework.
// Provides zero-copy mmap weight binding and unified-memory GPU shaders for:
//   - Q8_0 & Q4_K batched GEMM / MatVec (32-thread simdgroup reduction)
//   - AudioVAE V2: CausalConv1d (k=1 pointwise & k=7 depthwise), CausalConvTranspose1d, Snake1d
//   - Fused MiniCPM-4 transformer ops (RMSNorm, RoPE, SiLU*Up, Residual Add)

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <objc/runtime.h>
#include <objc/message.h>

extern void *MTLCreateSystemDefaultDevice(void);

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
"        acc += (d * float(q)) * x_row[blk * 32 + tid];\n"
"    }\n"
"    float sum = simd_sum(acc);\n"
"    if (tid == 0) {\n"
"        if (p.has_bias != 0) sum += bias[r];\n"
"        out[(ulong)b * p.rows + r] = sum;\n"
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
"            acc += w0 * x_row[xbase + ch * 64 + tid] + w1 * x_row[xbase + ch * 64 + 32 + tid];\n"
"        }\n"
"    }\n"
"    float sum = simd_sum(acc);\n"
"    if (tid == 0) {\n"
"        if (p.has_bias != 0) sum += bias[r];\n"
"        out[(ulong)b * p.rows + r] = sum;\n"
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
"// where it * stride + k == ot  =>  k = ot - it * stride\n"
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
"    // k_size == 2 * stride, so at most 2 input positions contribute to ot!\n"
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
"kernel void add_in_place(\n"
"    device float *dst        [[buffer(0)]],\n"
"    device const float *src  [[buffer(1)]],\n"
"    constant uint &n         [[buffer(2)]],\n"
"    uint gid                 [[thread_position_in_grid]]\n"
") {\n"
"    if (gid >= n) return;\n"
"    dst[gid] += src[gid];\n"
"}\n";

typedef struct {
    id device;
    id queue;
    id lib;
    id pso_q8_0;
    id pso_q4_k;
    id pso_conv1d_k1;
    id pso_conv1d_dw;
    id pso_conv_tr1d;
    id pso_snake1d;
    id pso_silu_mul;
    id pso_add;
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
    SEL sel_release;
} ZtbMetalCtx;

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

static void ensure_buf(ZtbMetalCtx *ctx, id *buf, size_t *cap, size_t need) {
    if (need < 4096) need = 4096;
    if (*buf && *cap >= need) return;
    if (*buf) MSG0_V(*buf, ctx->sel_release);
    size_t alloc_sz = (need + 16383) & ~(size_t)16383;
    *buf = MSG2_UU(ctx->device, ctx->sel_newBufWithLen, alloc_sz, 0); // MTLResourceStorageModeShared = 0
    *cap = alloc_sz;
}

uint64_t ztb_metal_init(void) {
    id dev = (id)MTLCreateSystemDefaultDevice();
    if (!dev) return 0;

    ZtbMetalCtx *ctx = (ZtbMetalCtx *)calloc(1, sizeof(ZtbMetalCtx));
    if (!ctx) return 0;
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
    ctx->sel_release         = sel_registerName("release");

    ctx->queue = MSG0(dev, sel_registerName("newCommandQueue"));
    if (!ctx->queue) { free(ctx); return 0; }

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
        return 0;
    }

    ctx->pso_q8_0      = make_pso(ctx, "q8_0_matmul");
    ctx->pso_q4_k      = make_pso(ctx, "q4_k_matmul");
    ctx->pso_conv1d_k1 = make_pso(ctx, "vae_conv1d_k1");
    ctx->pso_conv1d_dw = make_pso(ctx, "vae_conv1d_dw");
    ctx->pso_conv_tr1d = make_pso(ctx, "vae_conv_transpose1d");
    ctx->pso_snake1d   = make_pso(ctx, "vae_snake1d");
    ctx->pso_silu_mul  = make_pso(ctx, "silu_mul_in_place");
    ctx->pso_add       = make_pso(ctx, "add_in_place");
    if (!ctx->pso_q8_0 || !ctx->pso_q4_k || !ctx->pso_conv1d_k1 || !ctx->pso_conv1d_dw || !ctx->pso_conv_tr1d || !ctx->pso_snake1d || !ctx->pso_silu_mul || !ctx->pso_add) {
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
    // Page-aligned mmap can be bound zero-copy on Apple Silicon unified memory
    size_t aligned_len = (len + 16383) & ~(size_t)16383;
    if (((uintptr_t)ptr & 16383) == 0) {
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

static uint32_t run_quant_matmul(
    uint64_t ctx_h,
    id pso,
    uint64_t w_off,
    const float *x, size_t x_len,
    const float *bias, size_t bias_len,
    float *out, size_t out_len,
    uint32_t batch, uint32_t rows, uint32_t cols
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx || !ctx->buf_weights || !x || !out) return 0;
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

    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);
    MSG1_V(enc, ctx->sel_setPso, pso);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)w_off, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_bias, 0, 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 3);
    CMatmulParams mp = { rows, cols, batch, has_b };
    MSG3_VCPUU(enc, ctx->sel_setBytes, &mp, sizeof(mp), 4);

    MTLSize grid = { rows, batch, 1 };
    MTLSize tg   = { 32, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, grid, tg);
    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);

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
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx) return 0;
    return run_quant_matmul(ctx_h, ctx->pso_q8_0, w_off, x, x_len, bias, bias_len, out, out_len, batch, rows, cols);
}

uint32_t ztb_metal_q4_k_matmul(
    uint64_t ctx_h, uint64_t w_off,
    const float *x, size_t x_len,
    const float *bias, size_t bias_len,
    float *out, size_t out_len,
    uint32_t batch, uint32_t rows, uint32_t cols
) {
    ZtbMetalCtx *ctx = (ZtbMetalCtx *)(uintptr_t)ctx_h;
    if (!ctx) return 0;
    return run_quant_matmul(ctx_h, ctx->pso_q4_k, w_off, x, x_len, bias, bias_len, out, out_len, batch, rows, cols);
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
    size_t xb = x_len * sizeof(float);
    size_t wb = w_len * sizeof(float);
    size_t bb = b_len * sizeof(float);
    size_t ob = out_len * sizeof(float);
    ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, xb);
    ensure_buf(ctx, &ctx->buf_w_tmp, &ctx->cap_w_tmp, wb);
    ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, bb);
    ensure_buf(ctx, &ctx->buf_out, &ctx->cap_out, ob);

    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);
    memcpy(MSG0_P(ctx->buf_w_tmp, ctx->sel_contents), w, wb);
    memcpy(MSG0_P(ctx->buf_bias, ctx->sel_contents), b, bb);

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

    memcpy(out, MSG0_P(ctx->buf_out, ctx->sel_contents), ob);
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
    if (!ctx || !x || !alpha) return 0;
    size_t xb = x_len * sizeof(float);
    size_t ab = alpha_len * sizeof(float);
    ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, xb);
    ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, ab);
    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);
    memcpy(MSG0_P(ctx->buf_bias, ctx->sel_contents), alpha, ab);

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

    memcpy(x, MSG0_P(ctx->buf_x, ctx->sel_contents), xb);
    return 1;
}

static id pick_quant_pso(ZtbMetalCtx *ctx, uint32_t dtype) {
    if (dtype == 8) return ctx->pso_q8_0;
    if (dtype == 12) return ctx->pso_q4_k;
    return NULL;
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
    if (!ctx || !ctx->buf_weights) return 0;
    id pso = pick_quant_pso(ctx, dtype);
    if (!pso) return 0;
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

    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);
    MSG1_V(enc, ctx->sel_setPso, pso);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_bias, 0, 2);
    MTLSize tg = { 32, 1, 1 };

    // Q
    CMatmulParams mpq = { q_rows, cols, batch, 0 };
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)wq_off, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &mpq, sizeof(mpq), 4);
    MTLSize gq = { q_rows, batch, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, gq, tg);

    // K
    CMatmulParams mpk = { k_rows, cols, batch, 0 };
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)wk_off, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out2, 0, 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &mpk, sizeof(mpk), 4);
    MTLSize gk = { k_rows, batch, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, gk, tg);

    // V
    CMatmulParams mpv = { v_rows, cols, batch, 0 };
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)wv_off, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out3, 0, 3);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &mpv, sizeof(mpv), 4);
    MTLSize gv = { v_rows, batch, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, gv, tg);

    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);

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
    if (!ctx || !ctx->buf_weights) return 0;
    id pso = pick_quant_pso(ctx, dtype);
    if (!pso) return 0;
    size_t xb = (size_t)batch * d_model * sizeof(float);
    size_t fb = (size_t)batch * ffn_dim * sizeof(float);
    if (x_len < (size_t)batch * d_model || out_len < (size_t)batch * d_model) return 0;

    ensure_buf(ctx, &ctx->buf_x, &ctx->cap_x, xb);
    ensure_buf(ctx, &ctx->buf_bias, &ctx->cap_bias, 16);
    ensure_buf(ctx, &ctx->buf_out, &ctx->cap_out, fb);   // gate
    ensure_buf(ctx, &ctx->buf_out2, &ctx->cap_out2, fb); // up
    ensure_buf(ctx, &ctx->buf_out3, &ctx->cap_out3, xb); // down
    memcpy(MSG0_P(ctx->buf_x, ctx->sel_contents), x, xb);

    id cmd = MSG0(ctx->queue, ctx->sel_cmdBuf);
    id enc = MSG0(cmd, ctx->sel_computeEnc);
    MTLSize tg = { 32, 1, 1 };

    // 1. Gate
    MSG1_V(enc, ctx->sel_setPso, pso);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)wgate_off, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_x, 0, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_bias, 0, 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 3);
    CMatmulParams mpg = { ffn_dim, d_model, batch, 0 };
    MSG3_VCPUU(enc, ctx->sel_setBytes, &mpg, sizeof(mpg), 4);
    MTLSize gg = { ffn_dim, batch, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, gg, tg);

    // 2. Up
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)wup_off, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out2, 0, 3);
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, gg, tg);

    // 3. SiLU(gate) * up in-place into buf_out
    uint32_t n_ffn = batch * ffn_dim;
    MSG1_V(enc, ctx->sel_setPso, ctx->pso_silu_mul);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out2, 0, 1);
    MSG3_VCPUU(enc, ctx->sel_setBytes, &n_ffn, sizeof(n_ffn), 2);
    MTLSize gs = { n_ffn, 1, 1 };
    MTLSize ts = { 256, 1, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchT, gs, ts);

    // 4. Down
    MSG1_V(enc, ctx->sel_setPso, pso);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_weights, (size_t)wdown_off, 0);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out, 0, 1);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_bias, 0, 2);
    MSG3_VPUU(enc, ctx->sel_setBuf, ctx->buf_out3, 0, 3);
    CMatmulParams mpd = { d_model, ffn_dim, batch, 0 };
    MSG3_VCPUU(enc, ctx->sel_setBytes, &mpd, sizeof(mpd), 4);
    MTLSize gd = { d_model, batch, 1 };
    MSG2_VSIZE(enc, ctx->sel_dispatchTG, gd, tg);

    MSG0_V(enc, ctx->sel_endEnc);
    MSG0_V(cmd, ctx->sel_commit);
    MSG0_V(cmd, ctx->sel_wait);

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

    memcpy(x, MSG0_P(ctx->buf_x, ctx->sel_contents), xb);
    return 1;
}
