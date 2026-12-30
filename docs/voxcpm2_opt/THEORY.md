# VoxCPM2 Q8_0 Theoretical Ceilings (Apple M1)

## Hardware Profile
- **SoC:** Apple M1 (4 Performance cores + 4 Efficiency cores, 8 logical CPUs)
- **Memory:** 16 GB Unified LPDDR4X (~68 GB/s peak hardware bandwidth, ~40–55 GB/s practical multi-core CPU read bandwidth)
- **Power:** AC Power attached
- **Model:** `models/voxcpm2/voxcpm2-q8_0.gguf` (2.6 GB, 433 Q8_0 tensors, 455 F32 tensors, 4 F16 tensors)
- **Audio rate:** 1 patch = 4 frames = 0.16 s of 48 kHz mono PCM (6.25 patches/sec)

## Active Weight Bytes per Component
| Component | Layers | Weight Size (Q8_0) | Calls per Patch (`dit=10`, 9 active steps) |
|---|---:|---:|---|
| `TSLM` | 28 | 1,404.25 MB | 1 token (autoregressive) |
| `RALM` | 8 | 401.22 MB | 1 token (autoregressive) |
| `LocEnc` | 12 | 220.77 MB | 1 call × `seq=5` |
| `LocDiT` | 12 | 225.39 MB | 9 active steps × `2` (CFG) × `seq=11` = `198` vectors |
| `Proj + FSQ + Stop` | — | 36.09 MB | 1× per patch |
| `AudioVAE V2` | 6 stages | 376.86 MB | 1× at end of utterance |

## Traffic & Ceiling Arithmetic (per 1 patch = 0.16 s audio, `dit_steps=10`)

### Baseline (current unbatched matvec)
- `LocDiT`: `225.39 MB × 22 × 9 = 44.63 GB` (**93.9% of all weight traffic**)
- `LocEnc`: `220.77 MB × 5 = 1.10 GB`
- `TSLM + RALM`: `1.81 GB`
- **Total weight reads / patch:** `47.54 GB` → `297.1 GB` per 1 s of audio
- **Measured baseline:** `10.8 s` latents + `1.4 s` VAE = **`12.2 s` per 1 s of audio** (effective BW ≈ `27.5 GB/s`)

### Practical Ceiling with Batched Q8_0 GEMM (Lossless)
- `LocDiT` (fused CFG batch `B=22`): `225.39 MB × 9 = 2.03 GB` (**22× traffic reduction**)
- `LocEnc` (batched `B=5`): `0.22 GB` (**5× traffic reduction**)
- `TSLM + RALM` (decode `B=1`): `1.81 GB`
- **Total weight reads / patch:** `4.06 GB` (**11.7× traffic reduction** → `25.4 GB` per 1 s of audio)
- **Bandwidth floor (45 GB/s CPU):** `0.56 s` latents / 1 s audio
- **Compute floor (M1 4P+4E `sdot` practical ~250–400 GIOP/s):** `~1.2–2.0 s` latents / 1 s audio
- **AudioVAE V2 floor (parallel SIMD ConvTranspose1d + Conv1d):** `~1.0–1.4 s` / 1 s audio
- **Combined CPU practical ceiling (`dit=10`, lossless):** **`~2.2–3.4 s` per 1 s of audio** (~4–5× faster than baseline `12.2 s`)
- **With `dit_steps=6` (5 active steps, quality-gated):** **`~1.8–2.5 s` per 1 s of audio**
