# UI Actions & Requirements Spec — `wf_01` (`server-ui` / `ztb-inferer-ui`)

Canonical semantic keys (`ui.key("wf_01_<action>")`) and user requirements for `ui-workflow-qa` Level 1 (headless `blood-ui-testing`) and Level 2 (live macOS window).

## Core Requirements (Synced with Implementation)
1. **Server Lifecycle & Port Safety:**
   - Startup and Start-button check via `lsof` for busy port (`Port <port> is already in use` error banner).
   - Real background `ztb_inferer serve` process verified via `/health`.
   - Guaranteed server shutdown (`kill` + PID cleanup) on Stop and on window close (`defer stop_real_server()`).
2. **Adaptive Theme:**
   - Follows macOS system appearance (`defaults read -g AppleInterfaceStyle`) with manual `System → Light → Dark` cycle (`wf_01_cycle_theme`).
3. **Live Process Telemetry (1s tick):**
   - Overview KPI tiles: `UPTIME`, `REQUESTS (2XX)`, `AUTH 401 / 5XX`, `AVG LATENCY`, `MEMORY (RSS MB)`, `CPU LOAD (%)`.
4. **Multi-Directory Model Discovery & Route Defaults:**
   - Ordered `model_dirs` with **last-declared wins** and `<name> (<quant>, <dir>)` labels.
   - Scrollable model list (`v.scroll`) with **`★ [ACTIVE]`** badges on currently active STT/TTS/Embed models.
   - OpenAI Agent Routes card on Overview showing `Base URL`, auth policy, and route-to-model mapping (`POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, `POST /v1/embeddings`, `GET /v1/models`, `GET /health`).
   - Native macOS Finder `Browse...` / `Save As...` dialogs + path quote sanitization.
5. **Security & Localhost Convenience:**
   - Optional Bearer API key auth (`Require API Key`, fail-closed `INV-02`) + **`Allow Localhost (127.0.0.1) Without Key`** (default `true`).
6. **Live Sandbox & Persistent `bsqlite` Task Queue:**
   - `Sandbox` tab for live **STT** (auto-converts `.mp4`/`.m4a`/`.mp3`/etc. via macOS built-in `afconvert` to 16 kHz mono WAV), **TTS** (custom output `.wav`), and **Embeddings**.
   - Pure-Blood SQLite (`bsqlite`, `~/.cache/z-infer/ztb_ui_jobs.db`) persists `jobs` (Task Queue) and `route_pins` (default pinned models) across restarts.

## Header Controls (Always Visible)
| Key | Control | `stopped` / `error` | `starting` | `stopping` | `running` |
|---|---|---|---|---|---|
| `wf_01_start_server` | Start button | **Enabled** (when `draft_port_valid`) | Disabled | Disabled | Hidden |
| `wf_01_stop_server` | Stop / Cancel button | Hidden | **Enabled** (`cancel_start`) | Disabled | **Enabled** (`stop_server`) |
| `wf_01_toggle_gpu` | Metal GPU / CPU switch | **Enabled** | Disabled | Disabled | **Enabled** |
| `wf_01_cycle_theme` | Theme: System / Light / Dark | **Enabled** | **Enabled** | **Enabled** | **Enabled** |
| `wf_01_tab_overview` | Tab: Overview | **Enabled** | **Enabled** | **Enabled** | **Enabled** |
| `wf_01_tab_models` | Tab: Models & Paths | **Enabled** | **Enabled** | **Enabled** | **Enabled** |
| `wf_01_tab_sandbox` | Tab: Sandbox | **Enabled** | **Enabled** | **Enabled** | **Enabled** |
| `wf_01_tab_settings` | Tab: Settings & Auth | **Enabled** | **Enabled** | **Enabled** | **Enabled** |
| `wf_01_tab_logs` | Tab: Logs | **Enabled** | **Enabled** | **Enabled** | **Enabled** |

## Tab 1: Overview (`wf_01_tab_overview`)
- KPI row: `UPTIME`, `REQUESTS (2XX)`, `AUTH 401 / 5XX`, `AVG LATENCY`, `MEMORY (RSS)`, `CPU LOAD`.
- Error banner when `last_error != None`.
- OpenAI Agent Routes card: `Base URL: http://127.0.0.1:<port>/v1`, auth badge, active STT/TTS/Embed models.
- Persistent Task Queue card (`bsqlite` `jobs` table).

## Tab 2: Models & Paths (`wf_01_tab_models`)
| Key | Control | Guard / Behavior |
|---|---|---|
| `wf_01_model_dir_input` | Text field for new directory path | Enabled when `!busy` |
| `wf_01_browse_model_dir` | Native macOS Finder folder picker | Appends selected dir and rescans |
| `wf_01_add_model_dir` | Add Path button | Enabled when `model_dir_valid && !busy` |
| `wf_01_rescan_models` | Rescan button | Enabled when `!busy` |
| `wf_01_remove_model_dir_<ix>` | Remove Path button | Enabled when `!busy` |
| `wf_01_select_model_<ix>` | Scrollable model button (`★ [ACTIVE] <name> (<quant>, <dir>)`) | Pins model and persists in `bsqlite` `route_pins` |
| `wf_01_unpin_model_<role>` | Auto (Last-Declared) button | Clears pin and persists in `bsqlite` |

## Tab 3: Sandbox (`wf_01_tab_sandbox`)
| Key | Control | Guard / Behavior |
|---|---|---|
| `wf_01_sb_stt_in` / `wf_01_sb_browse_stt` / `wf_01_sb_run_stt` | Input audio path + Finder picker + Run STT | Auto-converts non-WAV via `afconvert`, logs job to `bsqlite` |
| `wf_01_sb_tts_txt` / `wf_01_sb_tts_out` / `wf_01_sb_browse_tts` / `wf_01_sb_run_tts` | Text + Output WAV + Save As dialog + Run TTS | Synthesizes 48 kHz WAV, logs job to `bsqlite` |
| `wf_01_sb_emb_txt` / `wf_01_sb_run_emb` | Text + Run Embed | Returns 768-dim vector preview, logs job to `bsqlite` |

## Tab 4: Settings & Auth (`wf_01_tab_settings`)
| Key | Control | Guard / Behavior |
|---|---|---|
| `wf_01_port_input` / `wf_01_apply_port` | `draft_port` (`1024..65535`) + Apply / Apply & Restart | Enabled when `draft_port_valid && !busy` |
| `wf_01_toggle_auth` | Require API Key switch | Enabled when `auth_toggle_allowed && !busy` (`INV-02`) |
| `wf_01_toggle_localhost_no_auth` | Allow Localhost (127.0.0.1) Without Key switch | Default `true` |
| `wf_01_key_input` / `wf_01_add_key` / `wf_01_revoke_key_<ix>` | API key management (masked display) | Fail-closed `INV-02` & `INV-05` |

## Tab 5: Logs (`wf_01_tab_logs`)
| Key | Control | Guard / Behavior |
|---|---|---|
| `wf_01_clear_logs` | Clear Logs button | Always enabled |
