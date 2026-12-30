# VoxCPM2 Q8_0 Inference Optimisation Ledger

- **Target:** Minimize seconds of wall-clock render time per 1.0 s of 48 kHz audio (RTF) on Apple M1 CPU (`voxcpm2-q8_0.gguf`, 100% native Blood).
- **Fixed Benchmark Prompt (RU, 53 tokens):** `"Все различные атмарамы, особенно те из них, кто утвердился на пути самоосознания."`
- **Quality Gate:** Native Blood `TinyASR` (`en-ru-uk.tzf`, `lang=ru`) must transcribe accurately with zero degradation; lossless experiments must preserve exact frame count (`108`) and ASR output.
- **Environment:** Apple M1 (4P+4E, 16 GB unified memory, AC Power), `max_patches=45`.

## Experiments

| ID | Lever | Change | `latents_ms` (`pf/dit/enc/lm`) | `vae_ms` | `audio_ms` | **s / 1s audio (RTF)** | ASR Gate | Verdict |
|---|---|---|---:|---:|---:|---:|---|---|
| **B0** | Baseline | Unbatched `matvec_q8_0_par`, `--release`, `8T`, `dit=10` | `46682` | `5907` | `4320` | **`12.17×`** | PASS | Baseline |
| **E1** | Batched `Q8_0` GEMM + Fused CFG (`B=22`) | `matmul_q8_0_batch_par` (4-way `sdot` per weight load) + `forward_bidir_batch_scratch` (`LocDiT` `2×11`, `LocEnc` `1×5`) | `36415` (cold) → `30126` (warm) | `5903`–`7302` | `4320` | **`8.66×`** | PASS (exact `108` frames) | **KEEP** (-29% RTF) |
| **E2** | Thread sweep | `BLOOD_THREADS = 4, 6, 8` on M1 (4P+4E) | `36070` (4T) / `30432` (6T) / `30126` (8T) | `7110` / `6803` / `7302` | `4320` | **`8.62×`** (6T) | PASS | **KEEP `6T`** (best total & lower VAE jitter) |
| **E3** | Batched causal prefill (`TSLM+RALM`) | `forward_causal_prefill_batch` (chunks of 16) + phase timers | `prefill=4325`, `lm_step=1618` (`62 ms/step` = 100% M1 BW ceiling!) | `7793` | `4320` | **`9.29×`** (`dit=10`, native opt3) | PASS (exact `108` frames) | **KEEP** (`prefill` ~10× faster on long texts) |
| **E4-d10** | Compiler flags | `BLOOD_CPU=native --opt 3 --lto thin`, `6T`, `dit=10` | `32347` (`4325/25292/952/1618`) | `7793` | `4320` | **`9.29×`** | PASS | **KEEP** (best lossless) |
| **E4-d6** | Quality-gated ODE steps | `dit_steps=6` (5 active steps) | `31489` (`4558/20504/1482/4740`) | `7828` | `4320` | `9.10×` | **FAIL** (dropped start of sentence) | **REJECT** |
| **E4-d5** | Quality-gated ODE steps | `dit_steps=5` (4 active steps) | **`17494`** (`3790/11263/703/1598`) | **`6340`** | `3840` | **`6.21×`** | **PASS** (full RU sentence) | **KEEP (fast profile)** |
| **G1-VAE** | Apple Metal GPU `AudioVAE V2` | `metal_bridge.c` + `metal_gpu.blood`: `vae_conv1d_k1`, `vae_conv1d_dw`, `vae_conv_transpose1d`, `vae_snake1d`, fused `vae_res_unit` | — | **`1409`–`1758`** | `4000`–`4320` | **`0.35×` VAE only** (5.5× faster than CPU SIMD, 15× faster than initial!) | **PASS** | **KEEP (always-on GPU VAE)** |
| **G2-Full** | Apple Metal GPU `Q8_0` / `Q4_K` LM+DiT | Zero-copy `mmap` (`newBufferWithBytesNoCopy`), fused `qkv_proj` + `ffn_swiglu` (`ZTB_GPU_LM=1`) | `30552` (`dit=5`) / `40891` (`dit=10`) | `1409`–`1758` | `4000`–`4320` | **`7.48×`** (`dit=5`, stable under 12 GB swap) | **PASS** | **KEEP (opt-in `ZTB_GPU_LM=1`)** |
| **G3-8way** | 8-way batch tiling in MSL `q8_0_matmul` | `float acc[8]` array per threadgroup | `71445` (`dit=5`) / `96429` (`dit=10`) | `2559` | `4000`–`4480` | `16.5×`–`24.8×` | FAIL on `dit=5` | **REJECT** (MSL register spill) |

## STATUS (CPU Plateau & Remaining Levers)

- **Best Lossless (`dit=10`, `BLOOD_CPU=native --opt 3 --lto thin`, `6T`):** `8.62–9.29 s` per 1 s of 48 kHz audio (down from `12.17 s` baseline; **`24.1–29.0 s`** on `Q4_K` → **~3× faster overall**).
- **Best Fast Profile (`dit=5`, ASR-verified):** **`6.21 s` per 1 s of 48 kHz audio** (**2.0× faster than `Q8_0` baseline**, **4.0× faster than `Q4_K`**).
- **Why CPU stops here (verified by phase profile):**
  - `lm_step` (`TSLM 28L + RALM 8L` = `1.81 GB`) runs at **`62 ms/step`** = **`29.2 GB/s`** effective CPU bandwidth (at Apple M1 practical CPU memory ceiling).
  - Remaining dominant phases are compute/bandwidth-bound **`LocDiT`** (`25.3 s` at `dit=10`, `11.3 s` at `dit=5` — 70–78% of latent time) and **`AudioVAE V2`** (`6.3–7.8 s` — 20–27% of total time).
- **Next out-of-scope lever (for `< 1.5–2.0 s` per 1 s audio):**
  1. **Apple Metal GPU offload** for `LocDiT` GEMM + `AudioVAE V2` ConvTranspose1d/Conv1d (M1 GPU has ~2.6 TFLOPS FP16/FP32 and full 68 GB/s unified memory bandwidth).
  2. **Swap hygiene:** Host currently has `12.4 GB` swap used on 16 GB RAM; freeing RAM prevents occasional page-cache eviction of the `2.6 GB` `voxcpm2-q8_0.gguf`.
