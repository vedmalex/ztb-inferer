# Практический гайд по переводу проектов с Zig (`0.17.x`) на Blood (`0.0.26`)

Гайд составлен на основе реального переноса inference-движка `z-infer` (Zig `0.17.1`) в `ztb-inferer` (Blood `0.0.26`).

---

## 1. Таблица соответствия: Zig → Blood

| Задача | Zig `0.17.1` | Blood `0.0.26` |
|---|---|---|
| Мутабельная локальная переменная | `var x: u64 = 0;` | `let x: u64 = 0u64` *(локальные переменные мутабельны по умолчанию; `let mut` удалён!)* |
| Типизация литералов | `0`, `1.0` (comptime) | Обязательный суффикс или тип: `0u64`, `1.0f32`, `-1i64` |
| Приведение типов | `@intCast`, `@floatFromInt`, `@bitCast` | Методы: `.to_u64()`, `.to_f32()`, `.to_i8()`, `std.f32.from_bits()`, `std.f16.from_bits()` |
| Обработка ошибок | `!T`, `try`, `catch \|e\|` | `-> T fails { E }`, `expr?`, `match try expr { .Ok(v) => ..., .Err(e) => ... }` |
| Zero-copy `mmap` файла | `std.Io.Dir.cwd().openFile` + `std.posix.mmap` | `std.sys.Fs.mmap_ro_os(os_path)` → `std.ReadMap` (закрывать через `map.close()`) |
| SIMD `f32` FMA | `@Vector(4, f32)` + `@mulAdd` | `std.simd.f32x4.load_slice` + `std.simd.f32x4.fma` + `reduce_add` |
| SIMD `i8` dot (NEON `SDOT`) | `@as(@Vector(32, i32), a) * b` + `@reduce(.Add)` | `std.simd.i8x32.sdot(zero_acc, vw, vx)` + `std.simd.i32x8.reduce_add` |
| Многопоточность | Самописный `ThreadPool` + futex | `std.tasks.par_for_chunks_mut` + `provide { std.tasks.Tasks = std.tasks.PoolTasks }` |
| Анти-DCE в бенчмарках | `std.mem.doNotOptimizeAway(&x)` | `x.black_box()` |
| Zero-alloc проверка | `std.testing.allocator` / ручной подсчёт | `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` на тест-обёртке |
| JSON-парсер | `std.json.parseFromSlice` | `std.json.Value.parse(s)` или `std.json.decode<T>(s)` |
| Форматирование строк | `std.fmt.bufPrint` | Интерполяция `"val=$x"` или `std.bytes.Bytes` (`push_str`, `to_str()`) |
| Сборка release | `zig build -Doptimize=ReleaseFast -Dcpu=native` | `BLOOD_CPU=native blood build --opt 3 --lto thin` |
| Тесты и бенчмарки | `zig build test` | `blood check`, `blood test --release`, `blood bench --samples 10`, `blood lint` |

---

## 2. Главные грабли при переносе (из практики `z-infer` → `ztb-inferer`)

1. **`par_for_chunks_mut` передаёт `chunk_idx`, а не `start_row`!**
   ```blood
   std.tasks.par_for_chunks_mut(mut out[0u64..rows], chunk, { chunk_idx, mut out_chunk =>
       let base_row: u64 = chunk_idx * chunk
       ...
   })
   ```
   Если забыть умножить `chunk_idx` на `chunk`, все потоки будут считать с индекса `0, 1, 2...` вместо `0, 256, 512...`.

2. **Сервисы на корне (`main` / `test`):**
   `std.tasks.Tasks` не имеет `default` слоя — его нельзя писать в `needs` у `main()`. Вместо этого оборачивайте вызов в `provide { std.tasks.Tasks = std.tasks.PoolTasks } { ... }` (в тестах: `provide { std.sys.Host, std.tasks.Tasks = std.tasks.PoolTasks } { ... }`).

3. **Синтаксис `match` и `move`:**
   - Ветки `match` пишутся через `=>` (не `->`).
   - В паттернах `.Ok(m)` пишется **без** `move`; `move` ставится только в параметрах функции (`move m: std.ReadMap`) и при передаче (`fn(move m)`).
   - Если структура содержит `Vec`/`str`, она не `Copy` — при чтении из read-параметра нужен `.clone()` или `move`.

4. **Сканирование `*.blood` файлов:**
   Компилятор Blood автоматически собирает **все** `*.blood` файлы в дереве проекта. Не храните сторонние примеры с расширением `.blood` внутри `skills/` или `docs/`.

5. **Контракт `blood bench`:**
   Функции `pub fn bench_*(mut b: std.perf.Bencher) -> u64` не могут иметь `needs` или `fails`. Чистые single-thread ядра бенчмаркаются в `blood bench`, а `mmap` и многопоточность — через release-бинарник и `blood profile --against`.

---

## 3. Оптимизация производительности (как выйти вплотную к Zig `ReleaseFast`)

1. **`@overflow(wrap)` + pre-loop guards:**
   В Blood `--opt 3` по умолчанию сохраняет overflow и bounds checks. Ставьте `@overflow(wrap)` на горячие вычислительные функции и проверяйте длины всех слайсов **один раз до цикла** (`if out.len() < rows || w.len() < rows * row_bytes { return }`) — это помогает LLVM выносить проверки за цикл.
2. **Zero-copy структуры поверх `mmap`:**
   Избегайте `Map<Vec<u8>, V>` на больших словарях/таблицах. Переход с `Map<Vec<u8>, u32>` (262K аллокаций) на плоскую open-addressing FNV-1a таблицу поверх `std.ReadMap` дал ускорение end-to-end **в 7.2×** (`1.22 s → 0.169 s`).
3. **Выносите scratch-буферы из внутренних циклов:**
   Не создавайте `Vec` внутри циклов по слоям/токенам/головам. Проверяйте отсутствие скрытых аллокаций и копий через `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` в `blood test --release`.
4. **Не делайте ручной 4-row unroll вслепую:**
   В Zig 4-row unroll часто ускоряет `matvec_q8_0`, но в Blood дополнительные обращения к срезам внутри тела цикла могут увеличить давление на регистры и bounds checks (на нашем замере 4-row ухудшил `user` CPU с `0.09 s` до `0.12 s`). Всегда проверяйте A/B-замером.
5. **Lazy precompute:**
   Не предвычисляйте таблицы (например, RoPE `sin_cos` на `2048 × 128`) в `load_model`, если на типичном запросе используется 4–32 токена — считайте ровно на `seq_len`.

---

## 4. Пошаговый чеклист миграции проекта

1. **Wave 0 (Инфраструктура):** установите `blood` (`curl -fsSL https://blood-lang.org/install.sh | sh`), создайте пакет `blood new`, скопируйте официальный агентский скилл из `~/.blood/toolchains/v<VER>/share/skill/` (удалив `examples/*.blood`), зафиксируйте версию `blood --version` в `DEVLOG.md`.
2. **Wave 1 (Ядро + Бенчмарк):** перенесите 3–5 базовых горячих функций (`std.simd`), оберните их в `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` и замерьте `blood bench` + парный прогон против Zig (`ReleaseSafe` и `ReleaseFast`) с идентичным checksum.
3. **Wave 2 (Первый сквозной пайплайн):** перенесите один полный end-to-end сценарий на реальных данных, добейтесь численного паритета (`cos >= 0.999` / `max_abs_err <= 1e-5`) и оптимизируйте загрузку + горячие циклы.
4. **Wave 3+ (Масштабирование):** переносите остальные модули пакетами, используя `blood check` (~0.1–3 s) и `blood test --release` после каждого блока.
5. **Финал:** прогоните `blood lint`, полный `blood test --release`, `blood bench --samples 10` и `BLOOD_CPU=native blood build --opt 3 --lto thin`.
