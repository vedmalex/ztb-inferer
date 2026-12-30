# Новые модели (VoxCPM, TinyASR) и инструментарий обучения (BloodSpark + Colab)

Документ фиксирует архитектуру, источники весов, план портирования в `ztb-inferer` и карту инструментов обучения (локально + Google Colab).

---

## 1. TTS: VoxCPM (`OpenBMB/VoxCPM`)

- **Репозиторий:** https://github.com/OpenBMB/VoxCPM
- **Веса (HuggingFace):** `openbmb/VoxCPM2` (2B, 30 языков, Voice Design + Voice Cloning) и `openbmb/VoxCPM-0.5B` (компактная 0.5B).
- **Архитектура:** tokenizer-free diffusion autoregressive TTS на базе **MiniCPM-4** + FSQ (Finite Scalar Quantization) + локальный **Diffusion Transformer (DiT)** + **AudioVAE V2** (16 kHz вход → 48 kHz студийный выход).
- **План портирования в `ztb-inferer`:**
  1. Backbone MiniCPM-4 → переиспользуем `causal_lm.blood` (`Q4_0`/`Q5_0`/`Q8_0` на `std.simd.i8x32.sdot`).
  2. Локальный DiT + Flow-matching / Euler ODE → переиспользуем `codecs.blood` (`euler_ode_step`).
  3. AudioVAE V2 декодер (48 kHz) → новый модуль `voxcpm.blood`.
- **Где и как обучать / дообучать:**
  - **Скрипт:** `OpenBMB/VoxCPM` → `scripts/train_voxcpm_finetune.py`, конфиги в `conf/voxcpm_v2/`, датасет в формате JSONL (`audio_path` + `text`).
  - **LoRA fine-tuning (голос/стиль):** rank `r = 32..64`, 5–50 клипов (5–10 минут речи), **~20 GB VRAM** → подходит **Google Colab L4 (24 GB)** с применением скилла `skills/training-optimisation/SKILL.md` (TF32/BF16, прекэш на SSD, 0 Drive внутри шага, по-эпохный resume).
  - **Full fine-tuning (новый язык):** сотни часов речи, **40+ GB VRAM** → **Colab A100 (40/80 GB)**.

---

## 2. ASR: TinyASR (`dkaraush/tinyasr`, Telegram)

- **Репозиторий:** https://github.com/dkaraush/tinyasr
- **Веса (HuggingFace):** `https://huggingface.co/TelegramMessenger/TinyASR` (формат `.tzf.gz` / `.tzf`, ~30–38 MiB на языковой пакет; русский, английский, хинди, украинский и др. — всего 75 языков).
- **Архитектура:** квантованный **INT4 Zipformer** (веса хранятся в INT4 прямо в RAM без деквантизации — ~46–120 MiB RAM), streaming + second-pass (`beam=4`), ~155× realtime на Apple Silicon (4 потока). Внутри также:
  - **Silero VAD** (уже есть `silero_vad.blood`),
  - **`tinylid`** (~4 MiB, 4-bit Whisper-tiny encoder, 78 языков),
  - **`tinypar`** (~700 KB, пунктуация и разбиение на абзацы).
- **План портирования в `ztb-inferer`:**
  1. Парсер `.tzf` (INT4 weight pack) + INT4 SIMD-ядра (`kernels.blood` уже имеет `Q4_0` + `sdot`).
  2. Zipformer encoder + RNN-T / beam=4 декодер → новый модуль `tinyasr.blood`.
  3. Замер RTF и WER против Rust-оригинала `tinyasr` и `qwen3_asr`.
- **Где и как обучать / дообучать:**
  - Архитектура Zipformer обучается в **PyTorch + k2 / icefall** (`k2-fsa/icefall`, рецепты `zipformer/pruned_transducer_stateless7`), затем экспортируется и квантуется в INT4 `.tzf`.
  - **Где запускать:** Google Colab **L4 / A100** (для дообучения на своём домене/языке, напр. санскрит/русский), с обязательным применением `skills/training-optimisation/SKILL.md`.

---

## 3. Обучение на Blood: BloodSpark (`gl00mt1t4n/bloodspark`)

- **Репозиторий:** https://github.com/gl00mt1t4n/bloodspark (MIT, Blood `0.0.23+`, `blood pkg add github:gl00mt1t4n/bloodspark@v0.1.2 --caps Fs,Random`).
- **Что внутри:**
  - Чистый Blood (0 Python, 0 C, 0 BLAS): strided N-D тензоры (`f32`/`f64`), arena-пул `StoragePool` с `O(1)` сбросом (`@budget(max_heap_allocs: 0)` на шаг обучения!).
  - Reverse-mode autograd (Wengert tape), SIMD-ядра (`6×16` FMA matmul, 8-wide `exp`/`softmax`, fused cross-entropy & MSE), оптимизаторы **SGD** и **AdamW**, чекпоинты `BSPK` (SHA-256) и детерминированный `SeededRandom` (идеально под Rule 8 DST).
  - На CPU (1 поток, MNIST MLP) **быстрее PyTorch CPU на 32%** (`5.21 s` vs `6.89 s`) и Rust `candle` на 67%.
- **Ограничения и применимость:**
  - **Только CPU (`std.simd`)** — **нет CUDA и нет Metal GPU**.
  - **Локальное обучение (macOS / Linux CPU):** отлично подходит для **малых моделей, классификаторов, адаптеров, `tinypar`, `TypedDecisionModel` head, проекторов и DST-тестирования обучения** прямо на Blood без Python.
  - **Google Colab (облако):** `blood` можно поставить в Colab-контейнере (`curl -fsSL https://blood-lang.org/install.sh | sh`) для запуска CPU-тренировок `bloodspark`, **но** GPU L4/A100 в Colab `bloodspark` использовать не сможет. Поэтому для тяжёлого обучения **VoxCPM (0.5B/2B)** и **Zipformer / TinyASR** в Colab остаётся **PyTorch (CUDA BF16/TF32)** по скиллу `training-optimisation`, а `bloodspark` — для лёгкого локального/CPU обучения и адаптеров на Blood.
