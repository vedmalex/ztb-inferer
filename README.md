# ztb-inferer

**ztb-inferer** — 100% нативный [Blood](https://blood-lang.org/) (`0.0.28`) + Apple Metal GPU inference-движок для локального запуска нейросетей (эмбеддинги, LLM, VAD, ASR, TTS, вокодеры), портированный с авторского Zig-движка [`z-infer`](https://github.com/vedmalex) с сохранением всех ключевых инженерных принципов:
- **100% нативный Blood + Apple Metal GPU:** переносимый CPU-бэкенд на `std.simd` (ARM64 NEON `FMA` / `SDOT`, AVX2, Wasm SIMD128) + нативный Apple Metal GPU-бэкенд (`metal_bridge.c` + `metal_gpu.blood`), включённый по умолчанию на macOS. 0 Python, 0 inline `asm`.
- **Zero-copy загрузка весов:** `std.sys.Fs.mmap_ro_os` (`std.ReadMap`) для GGUF v3, Safetensors и TZF (`INT4`).
- **Zero-alloc / Zero-copy гарантии:** проверяются на уровне компилятора/тестов через `@budget(max_heap_allocs: 0, max_buffer_copies: 0)`.
- **DST-first:** встроенные typed effects (`needs` / `provide`) и `blood test --seed / --fuzz / --replay`.

---

## Apple Metal GPU Backend

На macOS Metal GPU-бэкенд (`metal_bridge.c` + `metal_gpu.blood`, эффект `ztb_inferer.metal_gpu.MetalGpu`) **включён по умолчанию** для всех ключевых моделей:
- **VoxCPM2** (`Q8_0` / `Q4_K`): LM + DiT + `AudioVAE V2` (48 kHz)
- **TinyASR** (`TZF INT4`): Zipformer2 (EN/RU/UK)
- **Gemma 4** (`Q5_0` / `Q4_0` / `Q8_0`)
- **EmbeddingGemma / EmbeddingGemma 2**
- **CausalLM**, **Qwen3-ASR**, **Qwen3-TTS**

Управление через переменные окружения:
| Переменная | Назначение |
|---|---|
| `ZTB_GPU=0` | Отключить Metal GPU (принудительный CPU `std.simd` / `sdot` для TinyASR, EmbeddingGemma и др.) |
| `ZTB_GPU_LM=0` | Отключить Metal GPU для LM в VoxCPM2 (гибридный режим: Metal DiT/VAE + CPU LM) |
| `ZTB_GPU_DIT=0` | Отключить Metal GPU для DiT в VoxCPM2 |
| `BLOOD_THREADS=6` | Число рабочих потоков `PoolTasks` для CPU-этапов |

---

## CLI-режимы (`main.blood`)

```bash
# 1. По умолчанию: EmbeddingGemma 300M (256-dim L2-normalized JSON + тайминги в stderr)
./ztb_inferer

# 2. VoxCPM2 TTS из готовых токенов (48 kHz WAV, dit_steps по умолчанию 10)
./ztb_inferer voxcpm2 <model.gguf> <out.wav> <max_patches> <dit_steps> <tok_csv>

# 3. VoxCPM2 TTS из текста (100% нативный Blood BPE + dit_steps=10 по умолчанию)
./ztb_inferer voxcpm2-text <model.gguf> <tokenizer.json> <out.wav> <max_patches> <dit_steps> "<text>"

# 4. TinyASR транскрибация (TZF INT4, языки: en | ru | uk, авто-ресемплинг в 16 kHz)
./ztb_inferer tinyasr <model.tzf> <audio.wav> <lang:en|ru|uk>
```

---

## Верифицированные замеры (Apple M1, macOS arm64)

### 1. End-to-End TTS и ASR (Metal GPU, Blood `0.0.28`)
| Модель / Задача | Конфигурация | Результат (Apple M1) |
|---|---|---|
| **VoxCPM2** (`Q8_0`, 48 kHz, RU/EN) | `dit_steps=10`, Metal full-graph | **`3.33×` RTF** cold CLI (**`~2.63×`** warm) |
| **VoxCPM2 `AudioVAE V2`** (48 kHz) | `4.0 s` аудио, Metal GPU | **`1.41 s`** (`0.35×` RTF = **`2.8×` realtime**) |
| **TinyASR** (`TZF INT4`, RU) | `4.0 s` аудио, Metal GPU | **`402 ms`** (**`9.95×` realtime**) |
| **TinyASR** (`TZF INT4`, EN) | `30.0 s` аудио, Metal GPU | **`3.09 s`** (**`9.72×` realtime**) |

### 2. Quality Gates (HEAD `5d0d63b`, Blood `0.0.28`)
- `blood check` — **PASS** (0 ошибок)
- `blood test --release` — **40/40 PASS** (включая `@budget` zero-alloc и реальные веса)

### 3. SIMD-ядра и `EmbeddingGemma 300M` (CPU `std.simd` vs Zig `0.17.1`)
- `matvec_f32` (`4096 × 1024` × 50, 1 поток): Blood **`82 ms`** vs Zig `ReleaseFast` `84 ms`
- `matvec_q8_0` (`4096 × 1024` × 50, 1 поток, `sdot`): Blood **`31 ms`** vs Zig `ReleaseFast` `30 ms`
- `EmbeddingGemma 300M` (`Q8_0`, 333 MB): parity vs `z-infer` **`cos = 0.999795`** (`max_abs_err = 0.003561`)

---

## Архитектура (33 `.blood` модуля + `metal_bridge.c`)

- **Ядро и GPU:** `kernels.blood` (`f32`/`Q8_0`/`Q5_0`/`Q4_0`/`Q4_K`, `sdot`, `rms_norm`, `softmax_in_place`), `metal_gpu.blood` + `metal_bridge.c` (Apple Metal GPU), `weights.blood` (`mmap_ro`), `gguf.blood`, `safetensors.blood`, `tokenizer.blood` (FNV-1a SPM-BPE), `hf_tokenizer.blood` (100% нативный Blood BPE), `audio.blood` (WAV, RFFT, log-mel), `vector_index.blood`, `quantize.blood`.
- **Модели:** `voxcpm.blood`, `voxcpm_lm.blood`, `voxcpm_vae.blood` (VoxCPM2 + AudioVAE V2), `tinyasr.blood`, `tinyasr_fbank.blood`, `tinyasr_zipformer.blood` (TinyASR TZF INT4), `embeddinggemma.blood`, `embeddinggemma2.blood`, `gemma4.blood` (KV-cache + shared KV layers), `causal_lm.blood`, `qwen3_asr.blood`, `qwen3_tts.blood`, `silero_vad.blood`, `conformer.blood`, `audio_models.blood` (ECAPA-TDNN, SmartTurn), `codecs.blood` (Snake1d, RVQ, Euler ODE), `vocos.blood`, `panini.blood` (CTC).
- **Сервис и тесты:** `model_manager.blood` (LRU-кэш с `max_bytes`), `server.blood` (OpenAI-совместимый роутер), `main.blood`, `kernels_tests.blood`, `bench.blood`.

---

## Быстрый старт

```bash
# Установка Blood (macOS ARM64 / Linux)
curl -fsSL https://blood-lang.org/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"

# Проверка типов, владения и эффектов
blood check

# Полный прогон тестов в release-режиме (40/40 тестов)
blood test --release

# Статистические бенчмарки ядер (-O3)
blood bench --samples 10

# Сборка release-бинарника под локальный CPU + Metal GPU
BLOOD_CPU=native blood build --opt 3 --lto thin
```

Для ИИ-агентов и разработчиков см. [AGENTS.md](AGENTS.md), [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) и практический гайд [docs/ZIG_TO_BLOOD_GUIDE.md](docs/ZIG_TO_BLOOD_GUIDE.md).
