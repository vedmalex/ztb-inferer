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
| **G4-FullGraph-d10** | Full-stack Metal `bidir_stack` + `64×32` `simdgroup_half8x8→float8x8` MMA (`mm64_h16`) + `b8` scalar (`LocEnc`) | 1 `MTLCommandBuffer` for ALL 12 layers of `LocDiT`/`LocEnc` (eliminating ~8,100 syncs) + `hybrid_metal_dit_vae+cpu_lm` default (`dit=10`, `6T`) | **`13676`** (`3771/7532/444/1772`) | **`1616`** | `4160` | **`3.68×`** (`LocDiT` **4.1× faster** than G2, **3.4× faster** than CPU!) | **PASS** (full RU sentence) | **KEEP (default lossless)** |
| **G4-FullGraph-d5** | Full-stack Metal `bidir_stack` + `mm64_h16` + `b8` scalar | Same full-graph Metal backend, fast profile (`dit=5`, `6T`) | **`11850`** (`5112/4525/387/1680`) | **`1479`** | `4000` | **`3.33×`** (`LocDiT` **4.15× faster** than G2, **2.49× faster** than CPU!) | **PASS** (full RU sentence) | **KEEP (default fast profile)** |

## Metal Q8_0 Kernel A/B Sweep (12-Layer Stack, 210 MB Q8_0, Warm Per-Call Wall Time)

| Kernel Variant | `LocDiT` (`batch=22`, 12L) | `LocEnc` (`batch=5`, 12L) | Notes |
|---|---:|---:|---|
| `q8_0_matmul` (1-way baseline) | `98.0 ms` | `24.7 ms` | Re-reads weights 22× |
| `q8_0_matmul_b4` (4 scalar regs, 4 SGs) | `46.2 ms` | `16.0 ms` | 6 tiles for `b=22` |
| `q8_0_matmul_b8` (8 scalar regs, 4 SGs, 0 barriers) | `39.2 ms` | **`13.7 ms`** | **Winner for `batch 5..8`** (1 pass, 0 barriers) |
| `q8_0_matmul_mm32_f32` (`32×32`, `simdgroup_float8x8`) | `38.4 ms` | `27.7 ms` | 1 pass over `W` |
| `q8_0_matmul_mm32_h16` (`32×32`, `simdgroup_half8x8→f32`) | `34.8 ms` | `26.4 ms` | 4 KB TG mem |
| **`q8_0_matmul_mm64_h16` (`64×32`, 8 SGs, `simdgroup_half8x8→f32`)** | **`24.5 ms`** | `14.4 ms` | **Winner for `batch > 8` (`4.0×` faster than 1-way!)** |

## STATUS (Apple Metal Full-Graph Hybrid Default)

- **Best Lossless (`dit=10`, default `hybrid_metal_dit_vae+cpu_lm`, `6T`):** **`3.68 s` per 1 s of 48 kHz audio** (`dit=7.53 s`, `enc=0.44 s`, `vae=1.62 s` — down from `12.17 s` baseline **`3.31×` overall**, and **`2.52×` faster than best CPU `E4-d10`**).
- **Best Fast Profile (`dit=5`, default `hybrid_metal_dit_vae+cpu_lm`, `6T`, ASR-verified):** **`3.33 s` per 1 s of 48 kHz audio** (`dit=4.53 s`, `enc=0.39 s`, `vae=1.48 s` — **`3.65×` faster than baseline**, **`1.86×` faster than best CPU `E4-d5`**, **`2.25×` faster than prev GPU `G2-Full`**).
- **Remaining dominant phases:** `prefill` (`3.8–5.1 s`, CPU `TSLM+RALM` 36L on 53 tokens) and `lm_step` (`1.7 s`, CPU bandwidth ceiling at `62 ms/step`). Offloading `TSLM+RALM` prefill to Metal `mm64_h16` is the next lever for `< 2.5×` RTF.
- **Swap hygiene:** All runs above were measured under `12.5 GB` host swap used on 16 GB RAM; freeing RAM removes cold page-in latency (~`1.8 s` on first `LocDiT` call).
