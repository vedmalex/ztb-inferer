# Agent Guide — ztb-inferer

Краткое руководство для ИИ-агентов, работающих с `ztb-inferer` (**Blood `0.0.28`** + Apple Metal GPU).

## Quality Gates и команды
- `blood check` — проверка типов, владения и эффектов (PASS).
- `blood test --release` — полный прогон всех **40/40** тестов в `-O3` (включая `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` и интеграционные тесты).
- `blood bench --samples 10` — статистический бенчмарк ядер (`bench_*` без `needs`/`fails`).
- `BLOOD_CPU=native blood build --opt 3 --lto thin` — сборка release-бинарника (с автоматической линковкой `metal_bridge.c` на macOS).
- `blood lint` — аудит неиспользуемых экспортов, слабых ассертов и проглоченных `try`.

## CLI-режимы (`main.blood`)
- По умолчанию (без аргументов): `EmbeddingGemma` (`embeddinggemma_300m_q8_0.gguf`, выводит 256-dim JSON-вектор в stdout и `backend=... load_ms=... embed_ms=...` в stderr).
- `voxcpm2 <model.gguf> <out.wav> <max_patches> <dit_steps> <tok_csv>` — синтез 48 kHz WAV из CSV-токенов (`dit_steps` по умолчанию `10`).
- `voxcpm2-text <model.gguf> <tokenizer.json> <out.wav> <max_patches> <dit_steps> <text>` — синтез из текста (100% нативный Blood BPE через `hf_tokenizer.blood`, `dit_steps=10` по умолчанию).
- `tinyasr <model.tzf> <audio.wav> <lang:en|ru|uk>` — распознавание речи `TZF INT4` (авто-ресемплинг в 16 kHz, статистика в stderr, текст в stdout).

## Apple Metal GPU и переменные окружения
Metal-бэкенд (`metal_bridge.c` + `metal_gpu.blood`, эффект `ztb_inferer.metal_gpu.MetalGpu`) **включён по умолчанию на macOS** для VoxCPM2 (`Q8_0`/`Q4_K`), TinyASR (`TZF INT4`), Gemma 4 (`Q5_0`/`Q4_0`/`Q8_0`), EmbeddingGemma/2, CausalLM, Qwen3-ASR/TTS.

- `ZTB_GPU=0` — отключить Metal GPU целиком (fallback на CPU `std.simd`/`sdot`).
- `ZTB_GPU_LM=0` — отключить Metal GPU для LM в VoxCPM2.
- `ZTB_GPU_DIT=0` — отключить Metal GPU для DiT в VoxCPM2.
- `BLOOD_THREADS=6` — задать число потоков `PoolTasks` для CPU-операций.

## Эталонные метрики (Apple M1, HEAD `5d0d63b`)
- **VoxCPM2 `Q8_0`** (48 kHz, RU/EN, `dit=10`): `3.33×` RTF cold CLI (`~2.63×` warm); `AudioVAE V2` — `1.41 s` на `4.0 s` аудио (`0.35×` = `2.8×` realtime).
- **TinyASR `INT4`** (EN/RU/UK): `402 ms` на `4.0 s` RU (`9.95×` realtime), `3.09 s` на `30.0 s` EN (`9.72×` realtime).

## Инженерные правила (Blood 0.0.28)
- Локальные переменные мутабельны по умолчанию (`let x = ...`, без `let mut`).
- Для горячих циклов использовать `@overflow(wrap)` и pre-loop проверки длины слайсов для выноса bounds checks.
- Для `Q8_0`/`Q5_0`/`Q4_0` на CPU использовать `std.simd.i8x32.sdot` и `std.simd.i32x8.reduce_add`.
- Для параллельных матричных умножений использовать `std.tasks.par_for_chunks_mut` (первый аргумент замыкания — `chunk_idx`, смещение строки = `chunk_idx * chunk`) с `provide { std.tasks.Tasks = std.tasks.PoolTasks }`.
- Для GPU-операций передавать эффект `ztb_inferer.metal_gpu.MetalGpu`, вызывать `bind_weights` после `mmap_ro` и гарантировать `unbind_weights` перед `map.close()`.
- Для чтения весов — `std.sys.Fs.mmap_ro_os` → `std.ReadMap` с обязательным `close()`.
- Процесс разработки, Plan Gate и матрица моделей зафиксированы в [AGENTS.md](../AGENTS.md).
