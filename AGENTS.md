# Agent Instructions — ztb-inferer

> **Канонический шаблон рабочего потока:** [WORKFLOW_TEMPLATE.md](WORKFLOW_TEMPLATE.md)  
> Workflow: https://github.com/vedmalex/workflow | version: 1.3.0  
> **Единственный активный процесс:** [`workflows/wave-coding.md`](workflows/wave-coding.md) через [`skills/workflow-run/SKILL.md`](skills/workflow-run/SKILL.md).  
> **Локальные скиллы и процессы имеют приоритет** над глобальными: `skills/` (подключены относительными symlink `.agents/skills`, `.claude/skills`, `.codex/skills` → `../skills`) и `workflows/`.  
> **Обновление workflow:** по команде «обнови workflow» / «проверь обновления workflow» выполнять **Раздел 6** [WORKFLOW_TEMPLATE.md](WORKFLOW_TEMPLATE.md) (self-update: загрузка релиза в `$TMPDIR`, сверка, fail-closed при коллизиях, синк symlinks, запись в `DEVLOG.md`/`RISK_REGISTER.md`, очистка temp).

## 1. Миссия и ключевые документы

**ztb-inferer** — параллельный inference-движок на языке **Blood** (`https://blood-lang.org/`, `anomalyco/blood`), создаваемый по тем же инженерным принципам, что и Zig-реализация `z-infer`:
- **DST-first** (Rule 8: детерминированная симуляция конкурентной/стейтфул логики, multi-seed прогоны, встроенные `needs`-эффекты и `blood test --seed/--fuzz/--replay`);
- **Inference & Speed Performance** (Optimization-by-Design, SIMD через `std.simd`, zero-copy/mmap, кэш-локальность, `blood bench` / `blood profile`, честные замеры release-производительности);
- **Быстрый цикл разработки** (инкрементальная компиляция `blood check`, выборочный `blood test`, быстрая перекомпиляция).

Этап 1 (Wave 1): базовое вычислительное ядро (`f32`/`q8` matmul на `std.simd`, RMSNorm, Softmax, загрузка весов) + замеры скорости компиляции, перекомпиляции, тестирования и inference-производительности в сравнении с `z-infer`.  
Этап 2 (Wave 2+): перенос end-to-end моделей из `z-infer` после подтверждения метрик на Этапе 1.

| Документ | Роль |
|---|---|
| [WORKFLOW_TEMPLATE.md](WORKFLOW_TEMPLATE.md) | Канонический процесс (Rules 1–9, роли, Self-Update) |
| [workflows/wave-coding.md](workflows/wave-coding.md) | Обязательный волновой цикл и Plan Gate |
| [workflows/GUARDS.md](workflows/GUARDS.md), [workflows/ENTITIES.md](workflows/ENTITIES.md) | Гарды и переиспользуемые SM-сущности |
| [DEVLOG.md](DEVLOG.md) | Журнал волн: baseline, коммиты, тесты, замеры, вердикты |
| [RISK_REGISTER.md](RISK_REGISTER.md) | Единый реестр рисков, замечаний вне пути и перенесённого бэклога |

## 2. Multi-Agent Wave Workflow, Rules 1–9 и Plan Gate

Все агенты (координатор и субагенты) работают **исключительно** по декларативному волновому workflow (`WORKFLOW_TEMPLATE.md` v1.2.1 + `workflows/`):

- **Разделение ролей:** `исполнитель ≠ проверяющий DA/LV ≠ документатор`. Массовый сбор контекста делегируется **Исследователю** ([`research`](skills/research/SKILL.md)), готовящему **Context Pack** с якорями `file:line-range`.
- **Rules 1–9:**
  1. **Rule 1 (Эмпирическая верификация):** все метрики, бенчмарки и фиксы подтверждаются запуском команд/тестов и `git rev-parse HEAD`.
  2. **Rule 2 (Нулевая терпимость к потерянным замечаниям):** все замечания DA/LV (включая `LOW`) исправляются до чистого `PASS`; вынос в follow-up — только с фиксацией в [RISK_REGISTER.md](RISK_REGISTER.md) и [DEVLOG.md](DEVLOG.md).
  3. **Rule 3 (Контроль прогресса):** реактивные уведомления/таймеры вместо поллинга в цикле.
  4. **Rule 4 (Трассируемость):** по итогам каждой волны — запись в [DEVLOG.md](DEVLOG.md).
  5. **Rule 5 (Изоляция опасных проверок):** fuzzing/DoS/OOM и недоверенный код — только в изолированных процессах с таймаутом ([`worker-safety`](skills/worker-safety/SKILL.md)).
  6. **Rule 6 (Замкнутый цикл DA/LV):** значимый план/RFC проходит [`adversarial-critic-util`](skills/adversarial-critic-util/SKILL.md) до кода, а код — [`adversarial-verify-util`](skills/adversarial-verify-util/SKILL.md) / [`logic-verification`](skills/logic-verification/SKILL.md) против `HEAD` до чистого `PASS`.
  7. **Rule 7 (Системный temp и гигиена диска):** временные каталоги треков — только в `$TMPDIR/ztb_inferer_target/<track>`, с обязательной очисткой по завершении и проверкой `df -h`.
  8. **Rule 8 (Обязательное DST-покрытие):** конкурентная/стейтфул/поисковая логика покрывается DST с multi-seed прогонами ([`dst-audit`](skills/dst-audit/SKILL.md), [`dst-sim`](skills/dst-sim/SKILL.md), [`dst-log`](skills/dst-log/SKILL.md)); при неприменимости DA/LV фиксирует `DST: N/A (<причина>)`.
  9. **Rule 9 (Явный выбор модели пользователем):** иерархия `task → wave → repo → инспекция моделей среды + grilling`; при сомнении в тире — спросить пользователя.
- **Plan Gate (обязателен):** любая нетривиальная кодовая задача ведётся по [`workflows/wave-coding.md`](workflows/wave-coding.md) с `docs/WAVE<N>_PLAN.md` и аппрувом `PLAN_GATE` **до** правок рабочего кода.

## 3. Матрица моделей уровня репозитория (`repo`)

*(Синхронизирована с `z-infer` и подтверждена пользователем 2026-12-29)*

| Роль | Скилл(ы) | Тир | Модель (провайдер / опции) | Зона ответственности |
|---|---|---|---|---|
| **Координатор** | `commit`, `worker-safety`, `workflow-run` | Разработка | `vedmalex` / `gemini-4-neon` | Оркестрация волн, файловые локи, интеграция, атомарные коммиты, `DEVLOG.md` / `RISK_REGISTER.md`, очистка temp. **Делегирование: ON.** |
| **Планировщик / Архитектор** | `workflow-author`, `adversarial-critic-util` | Разработка | `vedmalex` / `gemini-4-neon` | `docs/WAVE<N>_PLAN.md`, декомпозиция, зависимости, критерии приёмки. |
| **Исследователь** | `research` | Разработка | `vedmalex` / `gemini-4-neon` | Read-only контекст и **Context Pack** с якорями `file:line-range`. |
| **Реализатор (Tracks)** | по области | Разработка | `vedmalex` / `gemini-4-neon` | Треки `W<N>-A/B` по RED → GREEN + parity/DST в рамках локов. |
| **Оптимизатор (Perf & Inference Audit)** | `performance-optimization-util`, `inference-optimisation`, `training-optimisation` | Оптимизация | `vedmalex` / `gemini-4-neon` (`thought_level: high`) | Профилирование и аудит горячих путей инференса (`std.simd`, кэш-локальность, zero-copy, `blood bench`/`blood profile`) и бенчмарк-сравнение с `z-infer`. |
| **DA/LV (Critic & Verifier)** | `adversarial-critic-util`, `adversarial-verify-util`, `logic-verification` | Независимый инстанс | `Google` / `Gemini Helium (High)` | Независимый аудит планов (`Critic R1`) и кода против `HEAD` (`DA_VERIFY`), контрпримеры, инварианты, «зубастость» тестов (`PASS`/`CONCERNS`/`FAIL`). |

## 4. Инженерные принципы, Blood Toolchain и Quality Gates

- **Toolchain:** Blood `0.0.28` (`~/.blood/bin/blood`, встроенный агентский гайд: `blood guide` / `~/.blood/toolchains/v0.0.28/share/skill/SKILL.md`).
- **DST-харнесс под Blood (Rule 8):** Blood имеет встроенные typed effects (`needs { ... }`), structured concurrency и `blood test --seed / --fuzz / --replay`. Специализированный DST-харнесс для `ztb-inferer` проектируется нативно на `needs`-эффектах + seeded PRNG + multi-seed прогонах через `blood test` (создаётся при появлении стейтфул/конкурентных модулей в Wave 1/2).
- **Parity-first и Optimization-by-Design:** сначала численная точность (parity против `z-infer` / референса), затем оптимизация горячих путей (`std.simd`, отсутствие лишних аллокаций в циклах) и замер через `blood bench` / `blood profile`.
- **Базовый принцип GPU-ускорения всех моделей (Full-Graph Single-`MTLCommandBuffer`):**
  - Для **всех** нейросетевых моделей в `ztb-inferer` (`VoxCPM2`, `TinyASR`, `Gemma 4`, `EmbeddingGemma/2`, `Qwen3-ASR/TTS` и новых) базовым стандартом Metal GPU является **исполнение всего графа (энкодера/декодера/стека слоёв) в одном `MTLCommandBuffer`** с приватными GPU-буферами без послойного возврата на CPU (`per-op sync` допускается только как временный шаг до паритета).
  - Цель: убрать сотни барьеров CPU↔GPU и выходить на теоретический потолок пропускной способности памяти Apple Silicon.
- **Quality Gates:**
  - `blood check` — 0 ошибок.
  - `blood test` — 0 fail.
  - `blood lint` — 0 критических предупреждений.
  - `blood build` — сборка без ошибок.
  - Symlinks `.agents/skills`, `.claude/skills`, `.codex/skills` → `../skills` целы.
- **UI-разработка (`blood-ui`, `blood-ui-testing`, `ui-workflow-qa`, `actor-workflow-da`):**
  - При любых запросах или изменениях в UI (`ui_app/`) **автоматически** (без напоминания пользователя) фиксировать новые требования, экраны, ключи `wf_*` и гарды в `workflows/UI_ACTIONS.md` и `workflows/server-ui.yaml` синхронно с кодом.
  - Для изменений переходов/гардов state-machine прогонять `actor-workflow-da`, а после правок UI — headless-тесты `blood test` в `ui_app/` по `blood-ui-testing` и `ui-workflow-qa`.
