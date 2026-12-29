# Risk Register — ztb-inferer

Единый реестр рисков, out-of-path замечаний и отложенных задач (Rule 2, Rule 4).

| ID | Дата | Severity | Категория | Описание | Митигация / План | Статус |
|---|---|---|---|---|---|---|
| `R-001` | 2026-12-29 | HIGH | Toolchain / Pre-Alpha | Blood находится в ранней pre-alpha: ownership checker имеет известные пробелы, API `std` и флаги компилятора могут меняться между релизами. | Фиксировать точную версию `blood --version` в `DEVLOG.md`; перед переносом end-to-end моделей прогнать Wave 1 (ядро + замеры компиляции/тестов/SIMD). | OPEN |
| `R-002` | 2026-12-29 | MEDIUM | Performance / SIMD & Low-Level | Необходимо эмпирически проверить качество кодогенерации `std.simd` (ARM64 NEON) и доступность `mmap`/zero-copy через `std.Unsafe` / локальный FFI по сравнению с `z-infer` (Zig 0.17.1). | Включить прямые бенчмарки `f32`/`q8` matmul и загрузки весов в Wave 1 против `z-infer`. | OPEN |
| `R-003` | 2026-12-29 | MEDIUM | DST (Rule 8) | Требуется специализированный DST-харнесс под Blood (seeded PRNG + `needs`-эффекты + multi-seed прогоны через `blood test`/`verify`) для конкурентных/стейтфул модулей (`ModelManager`, пул задач). | Зафиксирован в `AGENTS.md` §4; реализовать базовый DST-модуль при переходе к стейтфул/конкурентному коду (Wave 1/2). | OPEN |
