---
workflow_state:
  workflow: wave-coding
  wave: 1
  state: IN_PROGRESS
  plan_gate: APPROVED
  critic_r1: ADDRESSED
  model_matrix: confirmed (repo AGENTS.md §3; DA/LV = Gemini Helium High)
---

# Wave 1 Plan — ztb-inferer Core Kernels & Benchmarks vs z-infer

- **Цель:** реализовать базовое вычислительное ядро инференса на Blood (`0.0.26`) и получить честные, воспроизводимые эмпирические замеры скорости компиляции, перекомпиляции, тестирования и inference-производительности по сравнению с `z-infer` (Zig `0.17.1` на `/opt/homebrew/bin/zig`).
- **Связанные риски:** `R-001` (pre-alpha toolchain), `R-002` (SIMD/mmap parity vs Zig), `R-003` (DST-харнесс под Blood).
- **Принципы:** Parity-first, Optimization-by-Design (`std.simd`, zero-alloc + zero-copy `@budget(max_heap_allocs: 0, max_buffer_copies: 0)`, `std.sys.Fs.mmap_ro_os`, `std.tasks.par_for_chunks_mut`), DST-first (`blood test --seeds 0:64` + `MemFs`).

## 1. Порядок треков, файловые локи и замороженный API

Порядок выполнения: **`W1-A` → `W1-B` → `W1-C`** (последовательная интеграция без гонок по API).

| Трек | Файлы (lock) | Зона ответственности |
|---|---|---|
| **W1-A: Compute Kernels** | `kernels.blood`, `kernels_tests.blood` | `dot_f32`, `matvec_f32` (`std.simd.f32x4` / `f32x8`), `matvec_q8_0_q8_0` (GGUF-совместимый `BlockQ8_0`: **34 B = `f16` scale + `[32]i8`**, с `std.simd.i8x32.sdot` + `std.simd.f16x4.to_f32`), `quantize_q8_0`, `rms_norm` (`eps: f32`), `softmax_in_place` (с `fast_exp` / `f32.exp`). Unit/parity тесты (`f64` ref), edge cases (`n = 0, 1, 7, 15, 31, 32, 33`, zero-vec, `[-100, 100]`, all-equal), негативные тесты и `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` обёртки. |
| **W1-B: Weights, CLI & Zig Driver** | `weights.blood`, `bench.blood`, `main.blood`, `bench_zig/bench.zig` (координатор: `package.blood`) | `weights.blood`: zero-copy `std.sys.Fs.mmap_ro_os` → `std.ReadMap` с явным `close(move m)`, проверкой границ/усечённых файлов и тестами на `MemFs`/`Fs.Empty`. `bench.blood`: чистые single-thread `bench_*` под `blood bench` (без `needs`/`fails`). `main.blood`: CLI-бенчмарк (single-thread + `std.tasks.par_for_chunks_mut` + `mmap_ro_os`) с `x.black_box()` и детерминированным stdout checksum. `bench_zig/bench.zig`: отдельный Zig-драйвер, вызывающий те же операции (`z-infer` `kernels.zig` логика) на тех же детерминированных данных с идентичным stdout checksum (без загрязнения git-дерева `z-infer`). |
| **W1-C: Verification & Comparison** | `DEVLOG.md`, `RISK_REGISTER.md` | Замеры цикла разработки и inference (Blood vs Zig), `blood test --release`, `blood test --seeds 0:64`, `blood lint`, `DA_VERIFY` на `Gemini Helium (High)`, очистка `$TMPDIR/ztb_inferer_target/*` (Rule 7). |

### Замороженные сигнатуры `kernels.blood`
- `pub fn dot_f32(a: [f32], b: [f32]) -> f32`
- `pub fn matvec_f32(w: [f32], x: [f32], mut out: [f32], rows: u64, cols: u64)`
- `pub fn quantize_q8_0(x: [f32], mut out_blocks: [u8])` (34 B/block: 2 B little-endian `f16` scale + 32 B `i8`)
- `pub fn matvec_q8_0(w_blocks: [u8], x_blocks: [u8], mut out: [f32], rows: u64, cols: u64)` (Q8_0 × Q8_0 через `std.simd.i8x32.sdot`)
- `pub fn rms_norm(x: [f32], weight: [f32], mut out: [f32], eps: f32)`
- `pub fn softmax_in_place(mut x: [f32])`

## 2. Методика замеров (Rule 1, Rule 7)

Все временные каталоги и изолированные `--db` / `.zig-cache` размещаются строго в `$TMPDIR/ztb_inferer_target/<track>` с обязательной очисткой в W1-C.

1. **Цикл разработки (Compile / Edit / Test):**
   - **Cold:** изолированный `--db $TMPDIR/ztb_inferer_target/cold_db` с `BLOOD_OBJ_CACHE=0 BLOOD_NO_VERDICT_CACHE=1` для `blood check`, `blood test`, `blood build --opt 3`.
   - **Warm (cached):** повторный прогон без изменений.
   - **1-line edit:** 1-строчная правка тела функции в `kernels.blood` (`blood check` + `blood test` + `blood build`) vs аналогичная 1-строчная правка в копии `bench_zig/` (`/opt/homebrew/bin/zig build-exe` / `zig test`).
2. **Производительность инференса (Inference Speed):**
   - Единые размеры: `matvec_f32` (`4096 x 1024`, `1024 x 1024`), `matvec_q8_0` (`4096 x 1024`), `rms_norm` (`4096`), `softmax` (`4096`).
   - Единые детерминированные входы + обязательная сверка идентичного stdout checksum + анти-DCE (`x.black_box()` / `std.mem.doNotOptimizeAway`).
   - Сборки (Apple M1, 8 cores):
     - Blood: `BLOOD_CPU=native blood build --opt 3 --lto thin` (отдельно проверить эффект `@overflow(wrap)`).
     - Zig (равные условия с checks): `/opt/homebrew/bin/zig build-exe -O ReleaseSafe -mcpu=native`.
     - Zig (потолок скорости без checks): `/opt/homebrew/bin/zig build-exe -O ReleaseFast -mcpu=native`.
   - Потоки: `BLOOD_THREADS=1` и `BLOOD_THREADS=4` / `8` vs аналогичный `n_threads` в Zig.
   - Инструменты: `blood bench` (чистые single-thread ядра) + парный `blood profile --against "<zig_cmd>" --runs 6` (или `10`).

## 3. Критерии приёмки (Quality Gates)

- `blood check` — 0 ошибок.
- `blood test` и `blood test --release` — 0 fail.
- `blood lint` — 0 errors и 0 критических предупреждений (все оставшиеся, если будут, задокументированы).
- `blood build --opt 3 --lto thin` — успешная сборка release-бинарника.
- **Parity:** `max_abs_err <= 1e-5` для `f32` (`dot_f32`, `matvec_f32`, `rms_norm`, `softmax`) относительно `f64`-эталона и Zig; `cos >= 0.9999` для `matvec_q8_0`.
- **Zero-alloc & Zero-copy:** горячие ядра проходят тест-обёртки с `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` в `--release`.
- **DST (Rule 8):** property-тесты (`blood test --seeds 0:64`) на границы чанков `par_for_chunks_mut` и формы матриц + `MemFs`/`Fs.Empty` тесты для `weights.blood` (усечённые/битые файлы). Для чистых stateless SIMD-ядер: `DST (concurrency): N/A (stateless pure math)`. Полный конкурентный DST-харнесс (`R-003`) — Wave 2.
- **Трассируемость:** результаты замеров, `git rev-parse HEAD` и вердикт `DA_VERIFY` (`Gemini Helium (High)`) зафиксированы в `DEVLOG.md`.
