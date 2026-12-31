# Wave 9 Plan — Full-Graph Metal GPU Zipformer2 + TDT for TinyASR

**Goal:** Accelerate `ztb-inferer` TinyASR (`en-ru-uk.tzf`) from ~10× realtime to **~150–200× realtime** on Apple Silicon Metal GPU (inspired by Apache-2.0 `mahimairaja/tinyasr.blood`), while keeping our fast ~100 ms cold load and full EN/RU/UK + C-ABI (`Giga Pisar`) + HTTP (`serve`) support.

## Why `mahimairaja/tinyasr.blood` is ~18× faster on long audio
- Currently `tinyasr_zipformer.blood` dispatches only `tzf_int4_matmul` to Metal GPU one call at a time (per-op `MTLCommandBuffer` submit + CPU round-trips for attention, depthwise conv, BiasNorm, downsample/upsample, and TDT joiner).
- Moving the **entire 6-stack Zipformer2 encoder + TDT greedy joiner** into a single `MTLCommandBuffer` eliminates ~600 CPU↔GPU sync barriers per utterance.

## Kernel Set to Add in `metal_bridge.c` (Single Command Buffer)
1. **Conv2dSubsampling (`embed`):** `conv3`, `dw7` / `dw7x4`, `im2col3`, `add_row`.
2. **Zipformer2 Layer:** `attn_scores`, `softmax_rows`, `attn_apply`, `nl_gate`, `nl_mul`, `glu`, `conv_dw`, `biasnorm`, `bypass`, `bmm16`.
3. **Stack Downsample/Upsample:** `downsample`, `upsample_bypass`, `copy_cols`.
4. **TDT Greedy Joiner:** `greedy_rnnt` on GPU (or batched encoder output readback + existing Blood TDT joiner).

## Acceptance Criteria
- Exact transcript parity with CPU `transcribe_pcm_16k` on 4 s RU (`blood_metal_allgpu_q8_0_dit10_ru.wav`) and 30 s EN (`mns-1.mp4`).
- `blood check` + `40/40 blood test --release` PASS.
- `30 s` EN audio < **300 ms** (>100× realtime), `4 s` RU audio < **100 ms** warm.
- Rebuild `lib/libztb_inferer.dylib` and verify `Giga Pisar.app` + `ztb_inferer serve`.
