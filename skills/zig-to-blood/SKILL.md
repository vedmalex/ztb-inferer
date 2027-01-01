---
name: zig-to-blood
description: Migrate or port a Zig (0.15–0.17) codebase to Blood (0.0.30+) with SIMD parity, zero-copy mmap, zero-alloc @budget checks, structured concurrency (PoolTasks), and noise-controlled Blood vs Zig benchmarks. Use when porting a Zig project, library, CLI, or inference engine to Blood.
---

# Zig → Blood Migration Skill

Практический скилл переноса проектов с **Zig (`0.17.x`)** на **Blood (`0.0.30+`)**, основанный на опыте портирования `z-infer` → `ztb-inferer` (21 модуль, 28 release-тестов, паритет `cos = 0.9998`, 4–5× ускорение сборки).

## 1. Подготовка окружения (Wave 0)

1. Установить Blood (`macos-arm64` / Linux):
   ```bash
   curl -fsSL https://blood-lang.org/install.sh | sh
   export PATH="$HOME/.blood/bin:$PATH"
   blood --version
   ```
2. Подключить официальный агентский скилл из тулчейна в проект:
   ```bash
   mkdir -p skills/blood
   cp -R ~/.blood/toolchains/v<VER>/share/skill/* skills/blood/
   rm -rf skills/blood/examples   # ВАЖНО: blood сканирует все *.blood в дереве проекта!
   ```
3. Использовать `skills/blood/std.sig` и `blood guide <topic>` (`perf`, `traps`, `testing`, `concurrency`, `effects`) как первичный источник сигнатур.

## 2. Таблица соответствия Zig → Blood

| Концепция | Zig `0.17.1` | Blood `0.0.30` |
|---|---|---|
| Мутабельная локальная переменная | `var x: u64 = 0;` | `let x: u64 = 0u64` (`let mut` удалён!) |
| Типизация чисел | `0`, `1.0` | Явный суффикс: `0u64`, `1.0f32`, `-1i64` |
| Приведение типов | `@intCast`, `@floatFromInt`, `@bitCast` | `.to_u64()`, `.to_f32()`, `.to_i8()`, `std.f32.from_bits()`, `std.f16.from_bits()` |
| Ошибки | `!T`, `try`, `catch \|e\|` | `-> T fails { E }`, `expr?`, `match try expr { .Ok(v) => ..., .Err(e) => ... }` |
| Zero-copy `mmap` | `openFile` + `std.posix.mmap` | `std.sys.Fs.mmap_ro_os(os_path)` → `std.ReadMap` (обязательно `map.close()`) |
| SIMD `f32` FMA | `@Vector(4, f32)` + `@mulAdd` | `std.simd.f32x4.load_slice` + `fma` + `reduce_add` |
| SIMD `i8` dot (NEON `SDOT`) | `@as(@Vector(32, i32), a) * b` + `@reduce(.Add)` | `std.simd.i8x32.sdot(zero_acc, vw, vx)` + `std.simd.i32x8.reduce_add` |
| Многопоточность | `ThreadPool` + futex | `std.tasks.par_for_chunks_mut` + `provide { std.tasks.Tasks = std.tasks.PoolTasks }` |
| Анти-DCE | `std.mem.doNotOptimizeAway(&x)` | `x.black_box()` |
| Zero-alloc проверка | `std.testing.allocator` | `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` на тест-обёртке |
| JSON | `std.json.parseFromSlice` | `std.json.Value.parse(s)` / `std.json.decode<T>(s)` |
| Строки | `std.fmt.bufPrint` | Интерполяция `"v=$x"` или `std.bytes.Bytes` |
| Release-сборка | `zig build -Doptimize=ReleaseFast -Dcpu=native` | `BLOOD_CPU=native blood build --opt 3 --lto thin` |

## 3. Главные грабли (проверено на практике)

1. **`par_for_chunks_mut` передаёт `chunk_idx`, а НЕ `start_row`:**
   ```blood
   std.tasks.par_for_chunks_mut(mut out[0u64..rows], chunk, { chunk_idx, mut out_chunk =>
       let base_row: u64 = chunk_idx * chunk
       ...
   })
   ```
2. **Сервисы на корне:** `std.tasks.Tasks` нельзя писать в `needs` у `main()`. Используйте `provide { std.tasks.Tasks = std.tasks.PoolTasks } { ... }` (в тестах: `provide { std.sys.Host, std.tasks.Tasks = std.tasks.PoolTasks } { ... }`).
3. **`match` и `move`:** ветки пишутся через `=>`, в паттернах `.Ok(m)` без `move`. Структуры с `Vec`/`str` не `Copy` — используйте `.clone()` или `move`.
4. **Не кладите сторонние `*.blood` файлы в дерево проекта:** компилятор собирает все `*.blood` рекурсивно.
5. **`blood bench`:** функции `pub fn bench_*(mut b: std.perf.Bencher) -> u64` не должны иметь `needs`/`fails`. Для `mmap` и многопоточности используйте release-бинарник + `blood profile --against`.

## 4. Оптимизация производительности (Optimization-by-Design)

1. **`@overflow(wrap)` + pre-loop bounds guards:** ставьте `@overflow(wrap)` на горячие циклы и проверяйте длины слайсов **один раз до цикла**, чтобы LLVM выносил bounds checks.
2. **Zero-copy структуры поверх `std.ReadMap`:** избегайте `Map<Vec<u8>, V>` на больших таблицах (переход на плоскую FNV-1a open-addressing таблицу поверх `mmap` ускорил загрузку+инференс в **7.2×**).
3. **Zero-alloc горячие пути:** выносите все scratch-буферы из внутренних циклов и проверяйте через `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` в `blood test --release`.
4. **Проверяйте ручной unroll через A/B:** в Blood 4-row unroll может увеличить register pressure и bounds checks — оставляйте только то, что подтверждено `blood bench` / interleaved-замером.
5. **Lazy precompute:** не считайте таблицы (например, RoPE `sin_cos`) на `max_seq` при загрузке — считайте на фактический `seq_len`.

## 5. Пошаговый процесс переноса

1. **Wave 1 (Ядра + Бенчмарк):** перенести горячие SIMD-ядра, покрыть `@budget(max_heap_allocs: 0, max_buffer_copies: 0)`, сравнить с Zig (`ReleaseSafe` и `ReleaseFast`) на одинаковых входах с идентичным stdout checksum.
2. **Wave 2 (Первый end-to-end пайплайн):** перенести 1 полную модель/сценарий на реальных данных, проверить parity (`cos >= 0.999` / `max_abs_err <= 1e-5`), оптимизировать загрузку и горячие циклы.
3. **Wave 3+ (Остальные модули):** переносить пакетами, прогоняя `blood check` (~0.1–3 s) и `blood test --release` после каждого блока.
4. **Финал:** `blood lint`, полный `blood test --release`, `blood bench --samples 10`, `BLOOD_CPU=native blood build --opt 3 --lto thin`.
