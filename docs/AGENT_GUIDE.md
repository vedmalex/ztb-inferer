# Agent Guide — ztb-inferer

Краткое руководство для ИИ-агентов, работающих с `ztb-inferer` (Blood `0.0.26`).

## Ключевые команды
- `blood check` — проверка типов, владения и эффектов (~0.07–3.75 s).
- `blood test --release` — полный прогон всех 28 тестов в `-O3` (включая `@budget(max_heap_allocs: 0, max_buffer_copies: 0)`).
- `blood bench --samples 10` — статистический бенчмарк ядер (`bench_*` без `needs`/`fails`).
- `BLOOD_CPU=native blood build --opt 3 --lto thin` — сборка release-бинарника.
- `blood lint` — аудит неиспользуемых экспортов, слабых ассертов и проглоченных `try`.

## Инженерные правила (Blood 0.0.26)
- Локальные переменные мутабельны по умолчанию (`let x = ...`, без `let mut`).
- Для горячих циклов использовать `@overflow(wrap)` и pre-loop проверки длины слайсов для выноса bounds checks.
- Для `Q8_0`/`Q5_0`/`Q4_0` использовать `std.simd.i8x32.sdot` и `std.simd.i32x8.reduce_add`.
- Для параллельных матричных умножений использовать `std.tasks.par_for_chunks_mut` (первый аргумент замыкания — `chunk_idx`, смещение строки = `chunk_idx * chunk`) с `provide { std.tasks.Tasks = std.tasks.PoolTasks }`.
- Для чтения весов — `std.sys.Fs.mmap_ro_os` → `std.ReadMap` с обязательным `close()`.
- Процесс разработки, Plan Gate и матрица моделей зафиксированы в [AGENTS.md](../AGENTS.md).
