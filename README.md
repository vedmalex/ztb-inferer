# ztb-inferer

**ztb-inferer** — pure-[Blood](https://blood-lang.org/) (`0.0.26`) inference-движок для локального запуска нейросетей (эмбеддинги, LLM, VAD, ASR, TTS, вокодеры), портированный с авторского Zig-движка [`z-infer`](https://github.com/vedmalex) с сохранением всех ключевых инженерных принципов:
- **0 C/C++, 0 Python, 0 inline `asm`** — только переносимый `std.simd` (LLVM генерирует ARM64 NEON `FMA` / `SDOT`, AVX2, Wasm SIMD128).
- **Zero-copy загрузка весов** — `std.sys.Fs.mmap_ro_os` (`std.ReadMap`) для GGUF v3 и Safetensors.
- **Zero-alloc / Zero-copy гарантии** — проверяются на уровне компилятора/тестов через `@budget(max_heap_allocs: 0, max_buffer_copies: 0)`.
- **DST-first** — встроенные typed effects (`needs` / `provide`) и `blood test --seed / --fuzz / --replay`.

---

## Результаты замеров: Blood `0.0.26` vs Zig `0.17.1` (`z-infer`)

*(Apple M1, 8 cores, macOS arm64, одинаковые детерминированные входы и сверка checksum / cosine similarity)*

### 1. Цикл разработки (Compile / Check / Test)
| Операция | Blood `0.0.26` (`ztb-inferer`) | Zig `0.17.1` (`z-infer`) |
|---|---|---|
| Холодная release-сборка (`--opt 3 --lto thin`) | **12–22 s** | 94–107 s |
| Warm `blood check` / инкрементальный `check` | **0.07–0.82 s** | — |
| Полный `blood check` (все 21 модуль) | **3.75 s** | — |
| Warm `blood test` (cached) | **0.036 s** | — |
| Полный `blood test --release` (28 тестов, 5 реальных GGUF = 2.69 GB) | **18.90 s** | — |

### 2. Производительность SIMD-ядер (`4096 × 1024` × 50, 1 поток)
| Ядро | Blood `0.0.26` (`--opt 3`) | Zig `ReleaseSafe` | Zig `ReleaseFast` |
|---|---|---|---|
| `matvec_f32` (`std.simd.f32x4` FMA, best) | **82 ms** | 85 ms | 84 ms |
| `matvec_q8_0` (34 B GGUF `BlockQ8_0`, `sdot`, best) | **31 ms** | 31 ms | 30 ms |

Встроенный `blood bench --samples 10` (`-O3`, 1 поток):
- `bench_matvec_f32_1024` (`1024 × 1024`): **0.31 ms/iter** (~13.5 GB/s на 1 ядре, peak RSS `5.5 MiB`)
- `bench_matvec_q8_0_4096x1024` (`4096 × 1024`): **1.51 ms/iter** (peak RSS `21.8 MiB`)

### 3. End-to-End `EmbeddingGemma 300M` (`embeddinggemma_300m_q8_0.gguf`, 333 MB)
- **Parity vs `z-infer`:** **`cos = 0.999795`** (`max_abs_err = 0.003561`)
- **1 поток (warm):** Blood **`169 ms`** (`load=62 ms`, `embed=92 ms`, `user=0.09 s`) vs Zig `ReleaseFast` **`137 ms`** (`user=0.06 s`)
- **4 потока (warm):** Blood **`300 ms`** (`user=0.11 s`) vs Zig **`271 ms`** (`user=0.15–0.20 s`)

---

## Недостатки и причины задержки (~25–30 ms vs Zig `ReleaseFast`)

1. **Bounds checks в release-сборке:** В Blood `0.0.26` нет глобального флага отключения bounds checks (как `-O ReleaseFast` в Zig) — язык сохраняет compile-time memory safety по умолчанию. Даже с `@overflow(wrap)` и pre-loop guards часть проверок границ срезов остаётся в горячих циклах, что даёт разницу ~25–30 ms на end-to-end.
2. **Pre-alpha статус тулчейна (`0.0.26`):** Синтаксис и API `std` активно развиваются; необходимо фиксировать точную версию `blood` в `DEVLOG.md`.
3. **Нет нативного Metal GPU-бэкенда:** В отличие от `z-infer` (где есть `metal_gguf.zig`), `ztb-inferer` сейчас работает на CPU (`std.simd` + `std.tasks.PoolTasks`); подключение Metal потребует локального FFI.

---

## Архитектура (21 `.blood` модуль)

- **Ядро:** `kernels.blood` (`f32`/`Q8_0`/`Q5_0`/`Q4_0`, `matvec_q8_0_par`, `rms_norm`, `softmax_in_place`, `argmax_f32`), `weights.blood` (`mmap_ro`), `gguf.blood`, `safetensors.blood`, `tokenizer.blood` (zero-copy FNV-1a SPM-BPE), `hf_tokenizer.blood`, `audio.blood` (WAV, RFFT, Whisper log-mel), `vector_index.blood`, `quantize.blood`.
- **Модели:** `embeddinggemma.blood`, `embeddinggemma2.blood`, `gemma4.blood` (KV-cache + shared KV layers), `causal_lm.blood`, `silero_vad.blood`, `qwen3_asr.blood`, `qwen3_tts.blood`, `conformer.blood`, `audio_models.blood` (ECAPA-TDNN, SmartTurn), `codecs.blood` (Snake1d, RVQ, Euler ODE), `vocos.blood`, `panini.blood` (CTC).
- **Сервис:** `model_manager.blood` (LRU-кэш с `max_bytes`), `server.blood` (OpenAI-совместимый роутер), `main.blood`.

---

## Быстрый старт

```bash
# Установка Blood (macOS ARM64 / Linux)
curl -fsSL https://blood-lang.org/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"

# Проверка типов и владения
blood check

# Полный прогон тестов в release-режиме (28 тестов)
blood test --release

# Статистические бенчмарки ядер (-O3)
blood bench --samples 10

# Сборка release-бинарника под локальный CPU
BLOOD_CPU=native blood build --opt 3 --lto thin
```

Для ИИ-агентов и разработчиков см. [AGENTS.md](AGENTS.md), [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) и практический гайд [docs/ZIG_TO_BLOOD_GUIDE.md](docs/ZIG_TO_BLOOD_GUIDE.md).
