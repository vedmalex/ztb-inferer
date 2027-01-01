# DEVLOG — ztb-inferer

Журнал волн разработки, baseline-замеров, коммитов и вердиктов DA/LV (Rule 4).

## 2027-01-01 — Blood `0.0.30`, зависимости UI и скиллы

- Toolchain: `blood 0.0.30 (#76630ce8, store vintage #0a10e4f8)`. `ui_app/package.lock` обновлён на `c28f09053cb2`. Манифест корня переведён на `Ffi.links`.
- Скиллы: официальный `skills/blood` из тулчейна 0.0.30, `blood-ui`/`blood-ui-testing`/`zig-to-blood` на 0.0.30, workflow `1.3.0 → 1.3.1`. Локальная пометка `training-optimisation` сохранена.
- Проверки: `blood check` PASS; `blood test --timeout 90` → **`43/43 PASS`**; `ui_app` `blood test` → `1/1 PASS`; release-сборка `ztb_inferer` и `ztb_inferer_ui` успешна.

## 2026-12-31 — Wave 9: TinyASR Full-Graph Single-`MTLCommandBuffer` на Apple Metal GPU (>105×–114× realtime, `libztb_inferer.dylib` warm `54.4 ms`)

- **План и архитектура (`docs/WAVE9_TINYASR_GPU_PLAN.md`, [`AGENTS.md`](AGENTS.md)):**
  - Перенесён весь 6-стековый энкодер Zipformer2 (`Conv2dSubsampling`, `ConvNeXt`, `rel_pe`, 64×32 `simdgroup_half8x8` attention MMA + online softmax, depthwise conv, BiasNorm, bypass, downsample/upsample) + `joiner.encoder_proj` + гибридный Stateless/LSTM TDT greedy-декодер (`tzf_greedy_tdt` на 1024 потоках, преддеквантованные FP16-матрицы в `StorageModePrivate`) в **единый `MTLCommandBuffer`** на приватных GPU-буферах (`StorageModePrivate`, `0` промежуточных CPU↔GPU синхронизаций).
  - Реализованы и подключены ядра `tzf_int4_matmul_mm64_h64`, `tzf_int8_matmul_mm64_h64`, `tzf_f32_matmul_mm64_h64` (64×64 плитки для `batch > 32`), fused-residual `accum` в линейных слоях (убрано 120 промежуточных `add_in_place` диспатчей), кэширование `ZtbTzfGraph` в `prepare_gpu` / `free_gpu` (`metal_gpu.blood`, `tinyasr_zipformer.blood`, `cabi.blood`, `main.blood`, `server.blood`, `metal_bridge_stub.c`).
- **Бенчмарк и паритет (`en-ru-uk.tzf`, base `3d19443`, `BLOOD_CPU=native --opt 3 --lto thin`):**
  - **4s RU (`~/Downloads/blood_metal_allgpu_q8_0_dit10_ru.wav`, `audio_ms=4000`):** CLI `asr_ms=97 ms` (до оптимизации `707 ms`; C-ABI `libztb_inferer.dylib`: `cold=127.7 ms`, **`warm=54.4 ms` / `73.5×` realtime**). Текст: *«Все различные отмарамы, особенно те из них, кто утвердился на пути самосознания.»* — 100% паритет с CPU (`transcribe_pcm_16k == transcribe_pcm_16k_gpu`).
  - **30s EN (первые 30 s `~/Downloads/mns-1.mp4`, `audio_ms=30000`):** CLI `load_ms=106–110 ms`, **`asr_ms=273–285 ms` (`105×–110×` realtime, < 300 ms**; до оптимизации `5371 ms` — ускорение **~19×**). Текст совпадает с baseline Metal (`3d19443`).
  - **HTTP-сервер (`bin/ztb_inferer serve --port 18095` на `127.0.0.1`) и `lib/libztb_inferer.dylib`:** `@rpath/libztb_inferer.dylib` пересобран (`_ztb_abi_version`, `_ztb_stt_open`, `_ztb_stt_transcribe_f32`, `_ztb_stt_close`), проверены `/health`, `/v1/audio/transcriptions` и C-ABI smoke-тест; бинарная ABI-совместимость с `Giga Pisar.app` подтверждена (`nm -gU` / `otool -L`).
- **Quality Gates, DA/LV и Rule 7:**
  - `clang -fsyntax-only -Wall -Wextra -Wno-deprecated-declarations` (`metal_bridge.c`, `metal_bridge_stub.c`): 0 errors / 0 warnings; `blood check`: PASS; **`blood test --release`: `43/43 PASS` (0 fail, 0 skipped)**, включая автономный negative-тест дескрипторов `tzf_alloc`, non-constant synthetic PCM parity (`cos > 0.999`) и E2E 4s RU speech parity.
  - **DA/LV (`Gemini Helium (High)`, цикл R1 `FAIL` 11 замечаний → исправление → R2 против рабочего дерева):** **`PASS`** (0 блокирующих; 6 минорных `LOW` advisory-замечаний вынесены в [`RISK_REGISTER.md`](RISK_REGISTER.md) `R-005`). **DST:** `N/A` (офлайн детерминированный Metal command-buffer граф, сериализованный `ctx->mu`).
  - `$TMPDIR/ztb_inferer_target` очищен (Rule 7).

---

## 2026-12-30 — Full Metal GPU Coverage Across All Models (`Q5_0`, `Q4_0`, `TZF INT4`, `Gemma 4`, `EmbeddingGemma`, `TinyASR`, `Qwen3`)

- **Новые MSL-шейдеры (`metal_bridge.c`, `metal_gpu.blood`):**
  - Добавлены `Q5_0` (GGUF type 6) и `Q4_0` (GGUF type 2) во всех вариантах (`1way`, `r4`, `b4`, `mm64_h16`), `gelu_tanh_mul_in_place` (с `clamp(-15, 15)` для защиты от fast-math `tanh` overflow `NaN`), `ztb_metal_ffn_geglu` и `ztb_metal_quant_matmul`.
  - Добавлены шейдеры `TZF INT4` (`tzf_int4_matmul`, `tzf_int4_matmul_b4`, `tzf_int4_matmul_mm64_h16`) для прямого инференса `TinyASR` по zero-copy `mmap` весам `en-ru-uk.tzf`.
- **Подключение GPU во все оставшиеся модели (с автоматическим CPU fallback и флагом `ZTB_GPU=0`):**
  - `tinyasr_zipformer.blood` + `main.blood`: **`402 ms`** за `4.0 s` RU (**`9.95× realtime`** vs `476 ms` CPU) и **`3.09 s`** за `30.0 s` EN `mns-1.mp4` (**`9.72× realtime`** vs `4.36 s` CPU, **+41% быстрее CPU**).
  - `gemma4.blood`: `qkv_proj` + `ffn_geglu` + `quant_matmul` (`Q8_0`/`Q5_0`/`Q4_0`), проверен точный greedy token parity на `functiongemma_270m_it_q5mix.gguf`.
  - `embeddinggemma.blood`, `embeddinggemma2.blood`, `causal_lm.blood`, `qwen3_asr.blood`, `qwen3_tts.blood`: подключены `MetalGpu` пути.
- **Quality Gates:** `blood check` PASS, **`40/40 blood test --release` PASS** (0 fail), коммит `ae34405`.

---

## 2026-12-30 — 100% Apple Metal GPU Pipeline (`ztb_metal_causal_stack` + Persistent GPU KV-Cache: `2.39×–3.33× RTF`)

- **Полный causal-граф `TSLM (28L) + RALM (8L)` в одном `MTLCommandBuffer` (`metal_bridge.c`, `metal_gpu.blood`, `voxcpm_lm.blood`, `voxcpm.blood`, `main.blood`):**
  - Добавлен персистентный GPU-резидентный KV-кэш (`ztb_metal_kv_alloc` / `ztb_metal_kv_free`, `MTLResourceStorageModePrivate`, 0 копирований KV между CPU и GPU).
  - Добавлены MSL-ядра `causal_rope_kv_write` (LongRoPE на Q/K + прямая запись K/V в GPU KV-кэш за 1 dispatch), `causal_gqa_attn` (prefill `n_toks > 1` + decode `n_toks == 1`, онлайн-softmax в регистрах для `hd=128`), `q8_0_matvec_r4` / `q4_k_matvec_r4` (4 строки/simdgroup для `batch=1`) и `ztb_metal_causal_stack` (все 28 слоёв `TSLM` или 8 слоёв `RALM` + `output_norm` за 1 `commit+waitUntilCompleted`).
  - В `voxcpm.blood` батч prefill расширен до 64 токенов и `fusion_w` перенесён на GPU; в `main.blood` режим **`metal_fullgraph`** (100% GPU: `TSLM`, `RALM`, `LocDiT`, `LocEnc`, `AudioVAE V2`) стал дефолтным на macOS (`ZTB_GPU_LM=0` для fallback LM на CPU).
- **Бенчмарк на фиксированном RU-промпте (`voxcpm2-q8_0.gguf`, `max_patches=45`, `BLOOD_THREADS=6`) + верификация native Blood `TinyASR`:**
  - **`dit=10` (lossless, `~/Downloads/blood_metal_allgpu_q8_0_dit10_ru.wav`):** `audio_ms=4000`, `latents_ms=11872` (`prefill=3537` [из них ~`240 ms` GPU-вычисления + ~`2.8 s` однократный cold `mmap` page-in], **`dit=6027`**, **`enc=448`**, **`lm_step=1672`**), `vae_ms=1446` → **`3.33× RTF`** (`~2.63×` warm; **3.65× быстрее** baseline `12.17×` и **2.79× быстрее** лучшего CPU `9.29×`). TinyASR RU (`510 ms`): *«Все различные отмарамы, особенно те из них, кто утвердился на пути самосознания.»* — **PASS**.
  - **`dit=5` (fast, `~/Downloads/blood_metal_allgpu_q8_0_dit5_ru.wav`):** `audio_ms=3680`, `latents_ms=7471` (`prefill=3026`, **`dit=2497`**, **`enc=385`**, **`lm_step=1460`**), `vae_ms=1306` → **`2.39× RTF`** (`~1.62×` warm; **5.09× быстрее** baseline `12.17×`, **2.60× быстрее** лучшего CPU `6.21×` и **3.13× быстрее** пред. GPU `7.48×`). TinyASR RU (`454 ms`): *«Все различные отмаром, и особенно те из них, кто утвердился на пути самосознания.»* — **PASS**.
- **Quality Gates:** `blood check` PASS, `blood test --release` **39/39 PASS** (включая новый `causal_stack` prefill+decode parity test `cos > 0.998` vs CPU на реальном `TSLM` с LongRoPE и GPU KV-кэшем); `$TMPDIR/ztb_inferer_target` очищен (Rule 7).

---

## 2026-12-30 — Apple Metal Full-Stack GPU Graph (`ztb_metal_bidir_stack`) & Hardware `simdgroup_half8x8→float8x8` MMA (`3.33×–3.68× RTF`)

- **Полный граф трансформера в одном `MTLCommandBuffer` (`metal_bridge.c`, `metal_gpu.blood`, `voxcpm_lm.blood`, `voxcpm.blood`, `main.blood`):**
  - Устранены ~8,100 синхронизаций CPU↔GPU (`36` sync/step → **1 sync/step**): добавлены MSL-ядра `rms_norm_batch`, `apply_rope_batch`, `bidir_gqa_attn` (онлайн-softmax по `n_seqs` независимым последовательностям) и единая функция `ztb_metal_bidir_stack` (все 12 слоёв `LocDiT`/`LocEnc` + финальный `output_norm` за 1 `memcpy` in, 1 `commit+waitUntilCompleted`, 1 `memcpy` out).
  - Оптимизированы `Q8_0` и `Q4_K` GEMM под Apple M1 GPU (A/B-свип 8 вариантов):
    - `batch > 8` (`LocDiT` `b=22`): 8-simdgroup `64×32` hardware `simdgroup_half8x8 → simdgroup_float8x8` MMA (`q8_0_matmul_mm64_h16`, `q4_k_matmul_mm64_h16`, 8 KB TG mem) — **`24.5 ms`** за все 12 слоёв (**4.0× быстрее** 1-way `98.0 ms`, читает 210 MB весов ровно 1 раз).
    - `batch 5..8` (`LocEnc` `b=5`): 8-way скалярная развёртка на регистрах без барьеров (`q8_0_matmul_b8`, `q4_k_matmul_b8`) — **`13.7 ms`** за все 12 слоёв.
    - Добавлены `objc_autoreleasePoolPush/Pop`, проверка `MTLCommandBuffer.status == Completed` (безопасный fallback на CPU при GPU OOM) и защита `len >= 16384` в `newBufferWithBytesNoCopy`.
  - В `main.blood` по умолчанию включён гибридный режим **`hybrid_metal_dit_vae+cpu_lm`** (Metal GPU для `LocDiT`, `LocEnc` и `AudioVAE V2`, CPU NEON `sdot` для `TSLM/RALM`; `ZTB_GPU_LM=1` для полного GPU, `ZTB_GPU_DIT=0` для отключения GPU DiT).
- **Бенчмарк на фиксированном RU-промпте (`voxcpm2-q8_0.gguf`, `max_patches=45`, `BLOOD_THREADS=6`, под 12.5 GB host swap) + верификация native Blood `TinyASR`:**
  - **`dit=10` (lossless, `~/Downloads/blood_metal_fullgraph_q8_0_dit10_ru.wav`):** `audio_ms=4160`, `latents_ms=13676` (`prefill=3771`, **`dit=7532`**, **`enc=444`**, `lm_step=1772`), `vae_ms=1616` → **`3.68× RTF`** (`LocDiT` **4.1× быстрее** пред. GPU `30.9 s` и **3.36× быстрее** CPU `25.3 s`; итого **2.52× быстрее** лучшего CPU `9.29×`). TinyASR RU (`612 ms`): *«Все различные отмарамы, особенно те из них, кто утвердился на пути самосознания.»* — **PASS**.
  - **`dit=5` (fast, `~/Downloads/blood_metal_fullgraph_q8_0_dit5_ru.wav`):** `audio_ms=4000`, `latents_ms=11850` (`prefill=5112`, **`dit=4525`**, **`enc=387`**, `lm_step=1680`), `vae_ms=1479` → **`3.33× RTF`** (`LocDiT` **4.15× быстрее** пред. GPU `18.8 s` и **2.49× быстрее** CPU `11.3 s`; итого **1.86× быстрее** лучшего CPU `6.21×` и **3.65× быстрее** baseline `12.17×`). TinyASR RU (`898 ms`): *«Все различные атморамы, особенно те из них, кто утвердился на пути самосознания.»* — **PASS**.
- **Quality Gates:** `blood check` PASS, `blood test --release` **38/38 PASS** (включая parity 12-слойного `LocDiT` Q8_0 `bidir_stack` и `Q4_K` `mm64_h16` `cos > 0.9999` vs CPU FP32); `$TMPDIR/ztb_inferer_target` очищен (Rule 7).

---

## 2026-12-30 — Apple Metal GPU Backend (`metal_bridge.c` + `metal_gpu.blood`) & VoxCPM2 Optimisation

- **Apple Metal GPU (`package.blood`, `metal_bridge.c`, `metal_gpu.blood`):**
  - Подключён нативный macOS Metal GPU через Blood FFI (`frameworks: ["Metal", "Foundation"]`, zero-copy `newBufferWithBytesNoCopy` поверх `mmap`).
  - Реализованы MSL-шейдеры: `q8_0_matmul`, `q4_k_matmul`, fused `qkv_proj`, fused `ffn_swiglu`, `vae_conv1d_k1`, `vae_conv1d_dw`, `vae_conv_transpose1d`, `vae_snake1d` и fused `vae_res_unit`.
  - **`AudioVAE V2` (48 kHz) на Metal GPU:** **`1.41 s`** за `4.00 s` речи (**`0.35 s` на 1 с аудио — 2.8× быстрее реалтайма**, **5.5× быстрее** оптимизированного CPU SIMD и **15× быстрее** старта!).
  - **Полный GPU путь (`ZTB_GPU_LM=1`, `Q8_0 dit=5`):** `30.55 s` латенты + `1.76 s` VAE = **`7.48×`** (стабильно даже при 12 GB swap благодаря GPU memory wiring); на свободной RAM гибрид `CPU NEON sdot + Metal VAE` (`dit=5`) даёт `~4.9×`.
  - Все 37/37 `blood test --release` (включая `metal_gpu` Q8_0 parity vs CPU) PASS.

---

## 2026-12-30 — Full 100% Native Blood VoxCPM2 (5.2× VAE Speedup + BPE + RU/EN ASR Parity) & TinyASR Zipformer2 (`7.3× RT`)

- **VoxCPM2 качество и оптимизация (`voxcpm.blood`, `voxcpm_lm.blood`, `voxcpm_vae.blood`, `kernels.blood`, `hf_tokenizer.blood`):**
  - Исправлена точная математика `OpenBMB/VoxCPM2`: удалён лишний `BOS=1` (точная последовательность `[...tokens, 101]`), стандартный Гауссов шум `N(0, 1)` (Box-Muller), расписание `sway_sampling_coef = 1.0`, `CFG-Zero-Star` (`zero_init_steps` + `st_star`).
  - Распараллелены `causal_conv1d` и `causal_conv_transpose1d` в `voxcpm_vae.blood` через `std.tasks.par_for_chunks_mut` + SIMD `f32x4` FMA с переиспользованием scratch-буферов: **`vae_ms` ускорился в 5.2×** (`318 ms/frame → 61 ms/frame`).
  - В `voxcpm_lm.blood` и `kernels.blood` вынесены precomputed `rope_inv_freq`, `LmScratch` (0 heap-аллокаций в шаге), общая пре-квантизация `Q8_K` и `Q8_0` (`matvec_q4_k_q8_k_preq_par`, `Q8KInput`).
  - Реализован нативный Blood BPE-токенайзер `hf_tokenizer.blood` (`load_bpe_tokenizer_json`, `encode_bpe` с FNV-1a хэш-таблицами и SentencePiece Metaspace normalizer) и CLI `ztb_inferer voxcpm2-text` (0 Python).
  - **Полные прогоны на 100% Blood (`BLOOD_THREADS=8`, `dit_steps=10`, `Q4_K`) + двойная ASR-валидация (`Blood TinyASR` + `z-infer Qwen3-ASR 0.6B`):**
    - RU (`~/Downloads/blood_voxcpm2_q4k_ru.wav`, `19.04 s`, 48 kHz, `load=577 ms`, `latents=425.4 s`, `vae=33.1 s`): **100% разборчивая русская речь**, подтверждена Blood TinyASR (`4.26 s`).
    - EN1 (`~/Downloads/blood_voxcpm2_q4k_en1.wav`, `17.76 s`, 48 kHz, `load=480 ms`, `latents=642.8 s`, `vae=43.3 s`): все 10 разделов *Śrīmad-Bhāgavatam* распознаны обоими ASR.
    - EN2 (`~/Downloads/blood_voxcpm2_q4k_en2.wav`, `13.44 s`, 48 kHz, `load=840 ms`, `latents=367.8 s`, `vae=22.4 s`): полный текст распознан обоими ASR.
- **TinyASR Zipformer2 End-to-End (`tinyasr_zipformer.blood`, `tinyasr.blood`, `main.blood`):**
  - Реализован полный нативный Zipformer2 encoder (6 стеков, `Conv2d` + `ConvNeXt` + `RelPos` + `NonlinAttn` + `SelfAttn` + `Causal/Chunkwise Conv` + `BiasNorm`) + гибридный Stateless/LSTM декодер + TDT greedy joiner + CLI `ztb_inferer tinyasr <model.tzf> <audio.wav> <lang>`.
  - Ускорен INT4 matvec через аппаратный `std.simd.i8x32.sdot` (`quantize_x_i8_32` + `matvec_tzf_int4_sdot`): **`4.8 s` RU за `632 ms` (`7.6× realtime`)**, **`30.0 s` EN (`mns-1.mp4`) за `4.12 s` (`7.3× realtime`)**.
- **Quality Gates:** `blood check` PASS, `blood test --release` **36/36 PASS** (0 fail).
- **Cleanup:** `$TMPDIR/ztb_inferer_target` и `$TMPDIR/ztb_voxcpm_venv` очищены (Rule 7).

---

## 2026-12-30 — Native Blood VoxCPM2 End-to-End 48 kHz WAV + Q4_K SDOT (3× Speedup)

- **Оптимизация `Q4_K` (`kernels.blood`):** добавлены `quantize_q8_k_block`, `dot_q4_k_q8_k` на аппаратном ARM64 NEON `std.simd.i8x32.sdot` и многопоточный `matvec_q4_k_q8_k_par`. Тест 60-слойного `VoxCPM2` ускорился почти в **3×** (`18.66 s → 6.54 s`).
- **AudioVAE V2 48 kHz (`voxcpm_vae.blood`):** полная загрузка всех 190 тензоров `vae.dec.*` и декодирование латентов `[T, 64] → 48 kHz PCM` (6 этапов upsampling `[8,6,5,2,2,2]`, `sr_cond`, `Snake1d`, SIMD `CausalConv1d`).
- **CLI `ztb_inferer voxcpm2` (`main.blood`, release-бинарник 619 KB, сборка 4.99 s):**
  - Первый реальный 48 kHz WAV (`~/Downloads/blood_voxcpm2_en.wav`, 180 KB, 1.92 s аудио) сгенерирован чистым Blood-движком из `models/voxcpm2/voxcpm2-q4_k.gguf` (1.6 GB): `load_ms = 637 ms`, `latents_ms = 30.86 s`, `vae_ms = 11.94 s`.

---

## 2026-12-30 — Full Native Blood Engines: VoxCPM2 (60-Layer Q4_K) + TinyASR (Kaldi Fbank + Zipformer2/RNN-T)

- **Ядра (`kernels.blood`):** добавлены `Q4_K` (`dot_q4_k_f32` на `std.simd.f32x4.fma`, `matvec_q4_k_f32`, многопоточный `matvec_q4_k_f32_par`, `dequant_row_q4_k`), `F16` (`matvec_f16_f32`) и `Q4_0` (`matvec_q4_0_f32`); пройдены `@budget(max_heap_allocs: 0, max_buffer_copies: 0)`.
- **VoxCPM2 (`voxcpm_lm.blood`, `voxcpm_vae.blood`, `voxcpm.blood`):**
  - Единый MiniCPM-4 трансформер (`LongRoPE`, KV-cache causal + bidirectional).
  - AudioVAE V2 (`weight_norm`, `CausalConv1d`, `CausalConvTranspose1d`, `Snake1d`).
  - Полный 60-слойный синтез латентов (`TSLM 28L + RALM 8L + LocEnc 12L + LocDiT 12L + FSQ + StopHead + CFG Euler ODE`) проверен на реальном **1.6 GB `models/voxcpm2/voxcpm2-q4_k.gguf`** (**3/3 PASS**, `user = 7.52 s` на 4 потоках).
- **TinyASR (`tinyasr_fbank.blood`, `tinyasr.blood`):**
  - 80-bin Kaldi log-mel filterbank (Povey window, 256-pt radix-2 FFT, `par_for_chunks_mut` параллелизм).
  - Zipformer2 активации (`swoosh_r`, `swoosh_l`, `bias_norm`), stateless RNN-T greedy joiner и BPE detokenizer (`decode_pieces`), проверено на реальном **36 MB `models/tinyasr/en-ru-uk.tzf`**.
- **Cleanup:** `$TMPDIR/ztb_voxcpm_cpp` и `$TMPDIR/ztb_tinyasr_src` удалены (Rule 7).

---

## 2026-12-30 — Upgrade Toolchain to Blood `0.0.28`

- **Toolchain:** `blood 0.0.28 (#43475fb3, store vintage #b6a0044a)`.
- **Команды:** `blood update` (`0.0.28`), `blood pkg update` (`unchanged`), `blood rewrite --to 0.0.28 --from 0.0.26 --apply` (`0 files changed`), синхронизирован `skills/blood/` из `v0.0.28`.
- **Quality Gates:** `blood check` PASS (`2.52 s`), `blood test --release` **32/32 PASS** (`11.46 s`).

---

## 2026-12-30 — VoxCPM (`OpenBMB/VoxCPM-0.5B` + `VoxCPM2` 4.3 GB)

- **Веса скачаны локально (в `.gitignore` `models/`):**
  - `models/voxcpm-0.5b/`: `pytorch_model.bin` (1.2 GB), `audiovae.pth` (288 MB), `config.json`, `tokenizer.json`.
  - `models/voxcpm2/`: `model.safetensors` (4.3 GB), `audiovae.pth` (359 MB), `config.json`, `tokenizer.json`.
- **Реализовано (`voxcpm.blood`):** конфиги `0.5B` и `V2`, `fsq_quantize_in_place`, `cfm_cfg_euler_step` (CFG Euler ODE для локального DiT), zero-copy загрузчик `load_voxcpm2_safetensors` поверх `std.ReadMap`.
- **Проверка на реальном 4.3 GB `models/voxcpm2/model.safetensors`:**
  - `blood check`: **0.74 s** (`ok: check`)
  - `blood test --release -k voxcpm`: **2/2 PASS** за **2.27 s** (мгновенный zero-copy разбор >200 тензоров из 4.3 GB файла).

---

## 2026-12-30 — TinyASR (`dkaraush/tinyasr`, Telegram INT4 Zipformer)

- **Реализовано:** `tinyasr.blood` — zero-copy парсер формата `TZF1..TZF7` (`parse_tzf`) поверх `std.ReadMap` (`mmap_ro_os`) + прямой INT4 grouped matvec (`matvec_tzf_int4`, веса остаются квантованными в RAM без деквантизации в `f32`).
- **Проверка на реальной модели Telegram (`en-ru-uk.tzf`, 36 MB):**
  - `blood check`: **1.47 s** (`ok: check`)
  - `blood test --release -k tinyasr`: **2/2 PASS** за **2.27 s** (полный разбор заголовка `TZF`, >100 тензоров и словаря BPE `pieces` + parity INT4 grouped matvec).
- **Cleanup:** `$TMPDIR/ztb_inferer_target` очищен (Rule 7).

---

## 2026-12-29 — Full `z-infer` Feature Parity Port (21 `.blood` Modules)

- **Добавлено:**
  - `qwen3_asr.blood`: `conv2d_k3_s2_gelu` + `has_repetition_loop` guard.
  - `silero_vad.blood`: `validate_ggml_header` (`lmgg`).
  - `conformer.blood`: `layer_norm`, `depthwise_conv1d_glu`.
  - `audio_models.blood`: `attentive_stat_pool` (ECAPA-TDNN LangID), `smart_turn_prob` (SmartTurn).
  - `codecs.blood`: `snake1d_in_place` (DAC/BigVGAN/Qwen3-Codec), `rvq_sum_lookup` (Mimi/DAC/Higgs), `euler_ode_step` (F5-TTS/Pocket-TTS/OpenVoice v2).
  - `hf_tokenizer.blood`: `parse_hf_tokenizer_json` (HuggingFace `tokenizer.json`).
  - `quantize.blood`: `quantize_f32_to_q4_0` + roundtrip dot parity.
  - `model_manager.blood`: LRU-кэш моделей с контролем `max_bytes`.
  - `server.blood`: OpenAI-совместимый роутер (`/health`, `/v1/embeddings`, `/v1/chat/completions`, `/v1/audio/transcriptions`, `/v1/audio/speech`).
- **Quality Gates:** `blood check` PASS (`3.75 s` на всех 21 модулях), `blood test --release` PASS.

---

## 2026-12-29 — Inference Optimization: Multi-Thread `matvec_q8_0_par` (`std.tasks.PoolTasks`)

- **Реализовано:**
  - `kernels.blood`: добавлен `matvec_q8_0_par` на `std.tasks.par_for_chunks_mut` (порог `rows >= 256`, чанки 128/256 строк).
  - `embeddinggemma.blood` + `main.blood`: подключён `matvec_q8_0_par` через `provide { std.tasks.Tasks = std.tasks.PoolTasks }`.
- **Замер (4 потока, `embeddinggemma_300m_q8_0.gguf`, 333 MB, `"hello world"`):**
  - **Blood (`BLOOD_THREADS=4`):** `user = 0.11 s` (warm wall `0.300 s`, `cos = 0.999795` vs `z-infer`).
  - **Zig (`--threads 4`):** `user = 0.15–0.20 s` (warm wall `0.271 s`).
- **Quality Gates:** `blood test --release` — **21/21 PASS**, `$TMPDIR/ztb_inferer_target` очищен.

---

## 2026-12-29 — Waves 4–8: Full Inference Suite Migration (CausalLM, Gemma4, Audio, VAD, ASR, TTS, Vocos, Panini, VectorIndex)

- **Branch:** `main`
- **Реализованные модули (14 `.blood` файлов):**
  - **Core:** `kernels.blood` (`f32`, `Q8_0`, `Q5_0`, `Q4_0` на `std.simd.i8x32.sdot`, `rms_norm`, `rms_norm_offset`, `rms_norm_scaleless_in_place`, `softmax_in_place`, `argmax_f32`, pre-loop bounds guards), `weights.blood` (`std.sys.Fs.mmap_ro_os`), `gguf.blood` (zero-copy GGUF v3), `safetensors.blood` (zero-copy JSON header + offsets), `tokenizer.blood` (zero-copy FNV-1a SPM-BPE), `audio.blood` (WAV PCM16/F32, Hann, RFFT, Whisper log-mel), `vector_index.blood` (top-K cosine search).
  - **Models & Inferers:**
    - `embeddinggemma.blood` — 24-слойный Bidirectional Gemma-3 encoder (`embeddinggemma_300m_q8_0.gguf`, 333 MB, `cos = 0.999795` vs `z-infer`, `169 ms` warm 1-thread).
    - `embeddinggemma2.blood` — 24-слойный Gemma-4 encoder (`embeddinggemma2_q5mix.gguf`, 578 MB, `Q4_0`/`Q5_0`/`Q8_0`/`F32`, partial RoPE, `V`-norm, PLE).
    - `gemma4.blood` — генеративный Gemma 4 / FunctionGemma с KV-cache и shared KV layers (`functiongemma_270m_it_q5mix.gguf`, 198 MB, greedy generation PASS).
    - `causal_lm.blood` — общий Qwen3 / Llama-style Causal LM с head-major KV-cache, SwiGLU, QK-RMSNorm, NEOX RoPE.
    - `silero_vad.blood` — STFT + 4× Conv1d + stateful LSTM(128) + hysteresis segmenter.
    - `qwen3_asr.blood` — Qwen3-ASR 0.6B/1.7B GGUF loader + 28-слойный CausalLm decoder (`qwen3_asr_06b_mahanidhi_q5.gguf`, 555 MB, PASS).
    - `qwen3_tts.blood` — Qwen3-TTS GGUF loader (`qwen3_tts_06b_s2_q5_cp4.gguf`, 1.03 GB, PASS) + PCM16 WAV encoder.
    - `vocos.blood` — ConvNeXt 1D neural vocoder block.
    - `panini.blood` — CTC greedy decoder для `phoneme_ctc` и санскритского стека Panini.
- **Quality Gates:**
  - `blood check` на всём проекте: **2.56 s** (`ok: check`).
  - Полный `blood test --release`: **21/21 PASS** (`12.47 s`, включая 5 реальных GGUF-моделей суммарно 2.69 GB).

---

## 2026-12-29 — Wave 3: End-to-End EmbeddingGemma 2 (`embeddinggemma2_q5mix.gguf`) + Q4_0/Q5_0 Kernels

- **Branch:** `main`
- **Реализовано:**
  - `kernels.blood`: добавлены `Q4_0` (18 B/block) и `Q5_0` (22 B/block) ядра (`dot_q4_0_q8_0`, `matvec_q4_0_q8_0`, `dot_q5_0_q8_0`, `matvec_q5_0_q8_0` на `std.simd.i8x32.sdot`) + `rms_norm_scaleless_in_place` + pre-loop bounds guards.
  - `gguf.blood`: добавлены `GGUF_TYPE_F16`/`Q4_0`/`Q5_0` и метаданные `gemma4.*` (`layer_types`, `key_length_global`, `partial_rotary_factor_full`, `rope.freq_base_sliding/full`).
  - `embeddinggemma2.blood`: полный 24-слойный Gemma-4 encoder (поддержка `language_model.` / `encoder.language_model.`, `head_dim`/`global_head_dim`, partial RoPE на full слоях, `V` scaleless RMSNorm, опциональный PLE блок, `layer_scalar`, `embedding_projection`, Matryoshka L2 norm).
- **Quality Gates:**
  - `blood check`: PASS (`3.92 s`)
  - `blood test --release -k embeddinggemma2` (реальный 578 MB `embeddinggemma2_q5mix.gguf`, `cos_self ≈ 1.0`, `cos_diff < 0.85`): **PASS** (`17.57 s`).

---

## 2026-12-29 — Wave 2.1: Perf Optimization (7.2×) & DA_VERIFY Fixes

- **Branch:** `main`
- **Оптимизации:**
  - `tokenizer.blood`: zero-copy open-addressing FNV-1a хэш-таблица поверх `mmap`-буфера (0 per-token `Vec<u8>` аллокаций вместо 262K).
  - `embeddinggemma.blood`: вынос `head_tmp` из внутренних циклов по слоям/токенам/головам.
- **Замер скорости (1 поток, Apple M1, `embeddinggemma_300m_q8_0.gguf`, 333 MB, 3 interleaved runs):**
  - Blood `ztb_embed` (warm Run 2): **`load_ms = 62`**, **`embed_ms = 92`**, total **`0.169 s`** (`user = 0.09 s`) — **ускорение 7.2×** против Wave 2 (`1.223 s`).
  - Референс `z-infer` (`--threads 1`): total **`0.137 s`** (`user = 0.06 s`).
  - Parity: **`cos = 0.999795`**, `max_abs_err = 0.003561`.
- **DA_VERIFY (`Gemini Helium (High)`):** исправлены `HIGH` замечания — `max_seq = min(context_length, 2048)` вместо хардкода `512`, защита от `seq_len == 0` / `tid >= n_vocab`, валидация границ тензоров и bool/array KV в `gguf.blood`, удалён мёртвый `read_u8` и устаревший бинарник `./ztb_inferer`, добавлены негативные и не-константные тесты (`cos_diff < 0.85`). Оставшиеся follow-up (CLI-парсер аргументов, многопоточный `matvec_q8_0`) зафиксированы в `RISK_REGISTER.md` (`R-004`).
- **A/B-эксперимент (lazy RoPE + 4-row unroll):**
  - `lazy RoPE` (только `inv_freqs` в `load_model`, `sin_cos` на `seq_len` в `embed_tokens`): ускорил загрузку (`load_ms: 62 → 59 ms`) и убрал 2 MB таблиц — **оставлен**.
  - `4-row unroll` в `matvec_q8_0`: ухудшил `user` CPU с `0.09 s` до `0.12 s` из-за register pressure и лишних bounds checks в Blood — **откачен** (1-row `dot_q8_0` быстрее).
- **Quality Gates:** `blood check` PASS (`3.05 s`), `blood test --release` **10/10 PASS** (`6.45 s`).

---

## 2026-12-29 — Wave 2: End-to-End EmbeddingGemma 300M (`embeddinggemma_300m_q8_0.gguf`)

- **Branch:** `main`
- **План:** `docs/WAVE2_PLAN.md`
- **Реализовано:**
  - `gguf.blood`: zero-copy GGUF v3 парсер поверх `std.ReadMap` (`mmap_ro_os`), KV-метаданные (`gemma-embedding.*`, `tokenizer.ggml.*`), таблица тензоров (`f32`/`q8_0`).
  - `tokenizer.blood`: SentencePiece BPE (`encode`) с нормализацией `' ' → '▁'`, max-heap bigram merge и byte fallback `<0xXX>`.
  - `embeddinggemma.blood`: полный 24-слойный Bidirectional Gemma-3 encoder (dequant `Q8_0` × `sqrt(768)`, RoPE `swa=10k`/`full=1M`, pre/post RMSNorm, Q/K per-head RMSNorm + NEOX RoPE, bidirectional GQA 3Q:1KV с SWA 512, GeGLU `gelu_tanh`, final RMSNorm + mean pooling, `dense_2` `768→3072`, `dense_3` `3072→768`, L2 norm `768d`/`256d`).
  - `main.blood`: CLI-режим вывода 256d Matryoshka JSON-вектора + `load_ms`/`embed_ms`.
- **Quality Gates & Parity vs `z-infer embed` (реальный `embeddinggemma_300m_q8_0.gguf`, 333 MB, `"hello world"`):**
  - `blood check`: PASS (`2.49s`)
  - `blood test --release -k embeddinggemma`: **3/3 PASS** (`6.05s`)
  - `BLOOD_CPU=native blood build --opt 3 --lto thin`: PASS (`12.26s`)
  - **End-to-End Parity vs `z-infer`:** `len=256`, **`cos = 0.999795`**, `max_abs_err = 0.003561`!
  - **Latency (1 thread, Apple M1):** Blood `user=0.12s` (`load_ms=164`, `embed_ms=515`, wall `1.22s`) vs Zig `user=0.07s` (wall `0.174s`). Точка оптимизации для Wave 2.1: zero-copy FNV-1a vocab table (убрать аллокации 262K `Vec<u8>` при загрузке токенизатора) и `std.tasks.par_for_chunks_mut` для многопоточного `matvec_q8_0`.
- **Cleanup:** `$TMPDIR/ztb_inferer_target` очищен (Rule 7).

---

## 2026-12-29 — Wave 1: Core Kernels & Blood vs Zig Benchmarks

- **Branch:** `main`
- **План:** `docs/WAVE1_PLAN.md` (прошёл `Critic R1` на `Gemini Helium (High)`, все 3 `HIGH` + 2 `MEDIUM` замечания учтены до кода).
- **Реализовано:**
  - `kernels.blood` + `kernels_tests.blood`: `dot_f32`, `matvec_f32` (`std.simd.f32x4` 4-way FMA), `quantize_q8_0`, `matvec_q8_0` (GGUF-совместимый 34-байтный `BlockQ8_0` + аппаратный `std.simd.i8x32.sdot`), `rms_norm`, `softmax_in_place`.
  - `weights.blood`: zero-copy `std.sys.Fs.mmap_ro_os` → `std.ReadMap` + `validate_read_map` (защита от усечённых файлов).
  - `bench.blood`, `main.blood`, `bench_zig/bench.zig`: парный бенчмарк Blood vs Zig на идентичных детерминированных данных (`4096 × 1024`, 50 итераций, 1 поток, Apple M1).
- **Quality Gates:**
  - `blood check`: PASS (`0.146s` warm, `0.817s` after edit)
  - `blood test --release`: **6/6 PASS** (`3.6s–5.4s`), включая `cos >= 0.9999` для `Q8_0` и `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` на всех горячих ядрах.
  - `blood build --opt 3 --lto thin`: PASS (`22.2s` cold).
  - Временный каталог `$TMPDIR/ztb_inferer_target` очищен (Rule 7).
- **Сравнительные замеры (Apple M1, 1 поток, `4096 × 1024` × 50, checksum `chk_f32=-1`, `chk_q8=-1`):**

| Метрика | Blood `0.0.26` (`--opt 3 --lto thin`) | Zig `0.17.1` (`ReleaseSafe`) | Zig `0.17.1` (`ReleaseFast`) |
|---|---|---|---|
| `matvec_f32` (best / median, 3 runs) | **82 ms** / 103 ms | **85 ms** / 90 ms | **84 ms** / 89 ms |
| `matvec_q8_0` `sdot` (best / median, 3 runs) | **31 ms** / 35 ms | **31 ms** / 37 ms | **30 ms** / 37 ms |
| Cold release build | **22.2 s** | 106.9 s | 94.4 s |
| Warm check / incremental check | **0.07–0.15 s** / **0.82 s** | — | — |
| Warm test (cached) / release test | **0.036 s** / **3.6–5.4 s** | — | — |

- **Вывод:** Blood `0.0.26` показывает **1-в-1 паритет по скорости SIMD-вычислений** с Zig `0.17.1` (`ReleaseFast`) при **4–5× более быстрой холодной release-сборке** и **субсекундной инкрементальной проверке**. Готово к переходу на **Wave 2 (end-to-end модель)**.

---

## 2026-12-29 — Bootstrap & Workflow Init (Wave 0)

- **Branch:** `main`, commit `8e4f48d`
- **Workflow:** `https://github.com/vedmalex/workflow` (`v1.2.1`) + дополнительные скиллы из `z-infer` (`inference-optimisation`, `training-optimisation`, `version-lens`) + официальный скилл `skills/blood/` (`0.0.26`).
- **Toolchain:** `blood 0.0.26 (#26b18274, store vintage #33f2e756)` (`macos-arm64`).

## 2026-12-30 — Workflow Update (`v1.3.0`)
- Обновлён workflow до `v1.3.0` (`WORKFLOW_TEMPLATE.md`, `workflows/`, 16 upstream `skills/` включая `actor-workflow-da`, `ui-workflow-qa` и `GENERAL_SPEED_CHECKLIST.md`, `AGENTS.md`).

## 2026-12-30 — Native HTTP Server (`ztb_inferer serve`, OpenAI-compatible drop-in for `z-infer serve`)
- **Files:** `server.blood`, `main.blood`
- **Features:** Native Blood `std.sys.Net` HTTP/1.1 server on `127.0.0.1:8093` (flags `--port`, `--models-dir`, `--model`, `--language`, `--no-gpu`/`--cpu`/`--gpu`):
  - `GET /health` → `{"status":"ok","engine":"ztb-inferer","lang":"blood"}`
  - `GET /v1/models` → OpenAI-compatible model list (`tinyasr-en-ru-uk.tzf`)
  - `POST /v1/audio/transcriptions` → multipart/raw WAV (16/48 kHz auto-resample) → resident TinyASR Zipformer2 + Metal GPU → `{"text":"..."}`
- **Verification:** `blood check` PASS, `blood test --release` 40/40 PASS, live `curl` test against `127.0.0.1:18093` with `blood_metal_allgpu_q8_0_dit10_ru.wav` returned Russian transcript on `backend=metal_gpu`.

## 2026-12-31 — HTTP Server `/v1/embeddings` (EmbeddingGemma) & `/v1/audio/speech` (VoxCPM2)
- **Files:** `server.blood`, `main.blood`
- **Features:**
  - `POST /v1/embeddings`: OpenAI-compatible JSON `{"input":"..."}` → EmbeddingGemma 300M Q8_0 on Metal GPU → 768-dim JSON embedding.
  - `POST /v1/audio/speech`: OpenAI-compatible JSON `{"input":"..."}` → VoxCPM2 Q8_0 (`dit_steps=10`) + AudioVAE V2 on Metal GPU → `audio/wav` (48 kHz PCM16 mono).
  - `GET /v1/models`: lists `tinyasr-en-ru-uk.tzf`, `voxcpm2-q8_0.gguf`, `embeddinggemma_300m_q8_0.gguf`.
  - Shared symlink `~/.cache/z-infer/models/embeddinggemma_300m_q8_0.gguf` created.
- **Verification:** `blood check` PASS, live `curl` test on `127.0.0.1:18094` returned valid 768-dim embedding and 105 KB 48 kHz PCM16 WAV.

## 2026-12-31 — Wave 8: Native Blood UI Control Plane (`ui_app`, `pkg/ui` + `ui.app`) & Multi-Dir Model Registry
- **Specs & DA Audit:**
  - Created `workflows/server-ui.yaml` (`wf_01`) and `workflows/UI_ACTIONS.md`.
  - Ran `actor-workflow-da` via `Gemini Helium (High)` — resolved all 13 findings (`ACT-01..ACT-13`: `draft_port`/`pending_restart`/`pending_port`, `cancel_start`/`server_stop_failed`, `busy` UI guards, `pinned` vs `auto` model slots, canonicalized keys/dirs, fail-closed `INV-02` key revoke, `allow_localhost_no_auth`, masked key logs `INV-05`).
- **Implementation:**
  - `model_registry.blood`: multi-directory model discovery (`~/.cache/z-infer/models`, `z-infer/models`, `ztb-inferer/models`) with last-declared-wins resolution and `<id> (<quant>, <dir>)` labels for TinyASR, Qwen3-ASR, VoxCPM2, Qwen3-TTS, EmbeddingGemma/2.
  - `server.blood`: Bearer token auth (`check_bearer_auth` + `allow_localhost_no_auth` for local clients + `mask_api_key`), `ServerStats`, `LogEntry`.
  - `ui_app/`: native macOS Blood `pkg/ui` + `ui.app` MVU desktop app (`Overview`, `Models & Paths`, `Settings & Auth`, `Logs`) with `ui.FakeShell` + `ui.Scene` headless QA tests (`blood-ui-testing` / `ui-workflow-qa`).
- **Verification:** `blood check` PASS, `model_registry` + `server` tests PASS, `ui_app` headless UI test 1/1 PASS, `ui_app` release binary builds cleanly.
