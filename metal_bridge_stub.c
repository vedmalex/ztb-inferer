// Non-macOS (Linux / Windows) stub for ztb_metal_* FFI symbols.
// Returns 0 (unavailable) so ztb-inferer seamlessly falls back to CPU SIMD kernels.

#include <stdint.h>
#include <stddef.h>

uint64_t ztb_metal_init(void) { return 0; }
void ztb_metal_destroy(uint64_t ctx) { (void)ctx; }
uint32_t ztb_metal_bind_weights(uint64_t ctx, const uint8_t *p, size_t n) { (void)ctx; (void)p; (void)n; return 0; }
void ztb_metal_unbind_weights(uint64_t ctx) { (void)ctx; }

uint32_t ztb_metal_q8_0_matmul(uint64_t ctx, uint64_t off, const float *x, size_t xl, const float *b, size_t bl, float *o, size_t ol, uint32_t batch, uint32_t r, uint32_t c) {
    (void)ctx; (void)off; (void)x; (void)xl; (void)b; (void)bl; (void)o; (void)ol; (void)batch; (void)r; (void)c; return 0;
}
uint32_t ztb_metal_q4_k_matmul(uint64_t ctx, uint64_t off, const float *x, size_t xl, const float *b, size_t bl, float *o, size_t ol, uint32_t batch, uint32_t r, uint32_t c) {
    (void)ctx; (void)off; (void)x; (void)xl; (void)b; (void)bl; (void)o; (void)ol; (void)batch; (void)r; (void)c; return 0;
}
uint32_t ztb_metal_quant_matmul(uint64_t ctx, uint32_t dt, uint64_t off, const float *x, size_t xl, const float *b, size_t bl, float *o, size_t ol, uint32_t batch, uint32_t r, uint32_t c) {
    (void)ctx; (void)dt; (void)off; (void)x; (void)xl; (void)b; (void)bl; (void)o; (void)ol; (void)batch; (void)r; (void)c; return 0;
}
uint32_t ztb_metal_tzf_int4_matmul(uint64_t ctx, uint64_t ro, uint64_t so, uint32_t sf16, uint32_t grp, uint32_t rp, const float *x, size_t xl, const float *b, size_t bl, float *o, size_t ol, uint32_t batch, uint32_t r, uint32_t c) {
    (void)ctx; (void)ro; (void)so; (void)sf16; (void)grp; (void)rp; (void)x; (void)xl; (void)b; (void)bl; (void)o; (void)ol; (void)batch; (void)r; (void)c; return 0;
}
uint32_t ztb_metal_ffn_geglu(uint64_t ctx, uint32_t dg, uint64_t wg, uint32_t du, uint64_t wu, uint32_t dd, uint64_t wd, const float *x, size_t xl, float *o, size_t ol, uint32_t batch, uint32_t dm, uint32_t ff) {
    (void)ctx; (void)dg; (void)wg; (void)du; (void)wu; (void)dd; (void)wd; (void)x; (void)xl; (void)o; (void)ol; (void)batch; (void)dm; (void)ff; return 0;
}
uint32_t ztb_metal_vae_conv1d_k1(uint64_t ctx, const float *x, size_t xl, const float *w, size_t wl, const float *b, size_t bl, float *o, size_t ol, uint32_t ic, uint32_t oc, uint32_t sl) {
    (void)ctx; (void)x; (void)xl; (void)w; (void)wl; (void)b; (void)bl; (void)o; (void)ol; (void)ic; (void)oc; (void)sl; return 0;
}
uint32_t ztb_metal_vae_conv1d_dw(uint64_t ctx, const float *x, size_t xl, const float *w, size_t wl, const float *b, size_t bl, float *o, size_t ol, uint32_t ch, uint32_t sl, uint32_t ks, uint32_t dil) {
    (void)ctx; (void)x; (void)xl; (void)w; (void)wl; (void)b; (void)bl; (void)o; (void)ol; (void)ch; (void)sl; (void)ks; (void)dil; return 0;
}
uint32_t ztb_metal_vae_conv_transpose1d(uint64_t ctx, const float *x, size_t xl, const float *w, size_t wl, const float *b, size_t bl, float *o, size_t ol, uint32_t ic, uint32_t oc, uint32_t il, uint32_t ks, uint32_t st) {
    (void)ctx; (void)x; (void)xl; (void)w; (void)wl; (void)b; (void)bl; (void)o; (void)ol; (void)ic; (void)oc; (void)il; (void)ks; (void)st; return 0;
}
uint32_t ztb_metal_vae_snake1d(uint64_t ctx, float *x, size_t xl, const float *a, size_t al, uint32_t ch, uint32_t sl) {
    (void)ctx; (void)x; (void)xl; (void)a; (void)al; (void)ch; (void)sl; return 0;
}
uint32_t ztb_metal_qkv_proj(uint64_t ctx, uint32_t dt, uint64_t wq, uint32_t qr, uint64_t wk, uint32_t kr, uint64_t wv, uint32_t vr, const float *x, size_t xl, float *qo, size_t ql, float *ko, size_t kl, float *vo, size_t vl, uint32_t batch, uint32_t c) {
    (void)ctx; (void)dt; (void)wq; (void)qr; (void)wk; (void)kr; (void)wv; (void)vr; (void)x; (void)xl; (void)qo; (void)ql; (void)ko; (void)kl; (void)vo; (void)vl; (void)batch; (void)c; return 0;
}
uint32_t ztb_metal_ffn_swiglu(uint64_t ctx, uint32_t dt, uint64_t wg, uint64_t wu, uint64_t wd, const float *x, size_t xl, float *o, size_t ol, uint32_t batch, uint32_t dm, uint32_t ff) {
    (void)ctx; (void)dt; (void)wg; (void)wu; (void)wd; (void)x; (void)xl; (void)o; (void)ol; (void)batch; (void)dm; (void)ff; return 0;
}
uint32_t ztb_metal_vae_res_unit(uint64_t ctx, float *x, size_t xl, const float *a0, size_t a0l, const float *dw, size_t dwl, const float *db, size_t dbl, const float *a1, size_t a1l, const float *pw, size_t pwl, const float *pb, size_t pbl, uint32_t ch, uint32_t sl, uint32_t dil) {
    (void)ctx; (void)x; (void)xl; (void)a0; (void)a0l; (void)dw; (void)dwl; (void)db; (void)dbl; (void)a1; (void)a1l; (void)pw; (void)pwl; (void)pb; (void)pbl; (void)ch; (void)sl; (void)dil; return 0;
}
uint32_t ztb_metal_bidir_stack(uint64_t ctx, uint32_t nl, uint32_t dm, uint32_t ff, uint32_t nh, uint32_t nkv, uint32_t hd, float eps, uint32_t ur, uint32_t ns, uint32_t sl, float *x, size_t xl, const float *nm, size_t nml, const float *cs, size_t csl, const float *sn, size_t snl, const uint64_t *wo, size_t wol, const uint32_t *wd, size_t wdl) {
    (void)ctx; (void)nl; (void)dm; (void)ff; (void)nh; (void)nkv; (void)hd; (void)eps; (void)ur; (void)ns; (void)sl; (void)x; (void)xl; (void)nm; (void)nml; (void)cs; (void)csl; (void)sn; (void)snl; (void)wo; (void)wol; (void)wd; (void)wdl; return 0;
}
uint64_t ztb_metal_kv_alloc(uint64_t ctx, uint32_t nl, uint32_t nkv, uint32_t ms, uint32_t hd) {
    (void)ctx; (void)nl; (void)nkv; (void)ms; (void)hd; return 0;
}
void ztb_metal_kv_free(uint64_t kv_h) { (void)kv_h; }
uint32_t ztb_metal_causal_stack(uint64_t ctx, uint64_t kv_h, uint32_t nl, uint32_t dm, uint32_t ff, uint32_t nh, uint32_t nkv, uint32_t hd, float eps, uint32_t ur, uint32_t sp, uint32_t nt, float *x, size_t xl, const float *nm, size_t nml, const float *cs, size_t csl, const float *sn, size_t snl, const uint64_t *wo, size_t wol, const uint32_t *wd, size_t wdl) {
    (void)ctx; (void)kv_h; (void)nl; (void)dm; (void)ff; (void)nh; (void)nkv; (void)hd; (void)eps; (void)ur; (void)sp; (void)nt; (void)x; (void)xl; (void)nm; (void)nml; (void)cs; (void)csl; (void)sn; (void)snl; (void)wo; (void)wol; (void)wd; (void)wdl; return 0;
}
uint64_t ztb_metal_tzf_alloc(uint64_t ctx, const float *f32, size_t f32l, const uint64_t *ro, size_t rol, const uint64_t *so, size_t sol, const uint32_t *lu, size_t lul, const uint32_t *mu, size_t mul) {
    (void)ctx; (void)f32; (void)f32l; (void)ro; (void)rol; (void)so; (void)sol; (void)lu; (void)lul; (void)mu; (void)mul; return 0;
}
void ztb_metal_tzf_free(uint64_t tzf_h) { (void)tzf_h; }
uint32_t ztb_metal_tzf_encode(uint64_t ctx, uint64_t tzf_h, const float *feats, size_t fl, uint32_t tf, uint32_t lang, float *enc, size_t el) {
    (void)ctx; (void)tzf_h; (void)feats; (void)fl; (void)tf; (void)lang; (void)enc; (void)el; return 0;
}
uint32_t ztb_metal_tzf_transcribe(uint64_t ctx, uint64_t tzf_h, const float *feats, size_t fl, uint32_t tf, uint32_t lang, uint32_t *tok, size_t tl, uint32_t *nt, size_t ntl) {
    (void)ctx; (void)tzf_h; (void)feats; (void)fl; (void)tf; (void)lang; (void)tok; (void)tl; (void)nt; (void)ntl; return 0;
}
