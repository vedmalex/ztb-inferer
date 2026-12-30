# UI Actions Matrix — `wf_01` (`server-ui` / `ztb-inferer-ui`)

Canonical semantic keys (`ui.key("wf_01_<action>")`) for `ui-workflow-qa` Level 1 (headless `blood-ui-testing`) and Level 2 (live macOS window).

## Header Controls (Always Visible)
| Key | Control | `stopped` / `error` | `starting` | `stopping` | `running` |
|---|---|---|---|---|---|
| `wf_01_start_server` | Start button | **Enabled** (when `draft_port_valid`) | Disabled | Disabled | Hidden |
| `wf_01_stop_server` | Stop / Cancel button | Hidden | **Enabled** (`cancel_start`) | Disabled | **Enabled** (`stop_server`) |
| `wf_01_toggle_gpu` | Metal GPU / CPU switch | **Enabled** | Disabled | Disabled | **Enabled** |
| `wf_01_tab_overview` | Tab: Overview | **Enabled** | **Enabled** | **Enabled** | **Enabled** |
| `wf_01_tab_models` | Tab: Models & Paths | **Enabled** | **Enabled** | **Enabled** | **Enabled** |
| `wf_01_tab_settings` | Tab: Settings & Auth | **Enabled** | **Enabled** | **Enabled** | **Enabled** |
| `wf_01_tab_logs` | Tab: Logs | **Enabled** | **Enabled** | **Enabled** | **Enabled** |

## Tab 1: Overview (`wf_01_tab_overview`)
- Status cards: `status`, `uptime_s`, `total_req`, `ok_2xx`, `err_401`, `err_4xx`, `err_5xx`, `avg_latency_ms`.
- Error banner when `last_error != None`.
- Active endpoint summary: `http://127.0.0.1:<port>`, auth badge (`Open` / `Bearer Auth (+Localhost)` / `Bearer Auth (Strict)`), active STT/TTS/Embed models formatted as `<name> (<quant>, <dir>)`.

## Tab 2: Models & Paths (`wf_01_tab_models`)
| Key | Control | Guard / Behavior |
|---|---|---|
| `wf_01_model_dir_input` | Text field for new directory path | Enabled when `status != starting && status != stopping` |
| `wf_01_add_model_dir` | Add Path button | Enabled when `model_dir_valid && status != starting && status != stopping` |
| `wf_01_rescan_models` | Rescan button | Enabled when `status != starting && status != stopping` |
| `wf_01_remove_model_dir_<ix>` | Remove Path button | Enabled when `status != starting && status != stopping` |
| `wf_01_select_model_<ix>` | Select model button (`<name> (<quant>, <dir>)`) | Enabled when `model_target_valid && status != starting && status != stopping` |
| `wf_01_unpin_model_<role>` | Auto (Last-Declared) button | Enabled when slot is pinned and `status != starting && status != stopping` |

## Tab 3: Settings & Auth (`wf_01_tab_settings`)
| Key | Control | Guard / Behavior |
|---|---|---|
| `wf_01_port_input` | Text field (`draft_port`, `1024..65535`) | Enabled when `status != starting && status != stopping` |
| `wf_01_apply_port` | Apply / Apply & Restart button | Enabled when `draft_port_valid && (status != running || port_changed) && status != starting && status != stopping` |
| `wf_01_toggle_auth` | Require API Key switch | Enabled when `auth_toggle_allowed && status != starting && status != stopping` |
| `wf_01_toggle_localhost_no_auth` | Allow Localhost Without Key switch | Enabled when `status != starting && status != stopping` |
| `wf_01_key_input` | Text field for new API key (`>= 8` chars) | Enabled when `api_keys.len() < 32 && status != starting && status != stopping` |
| `wf_01_add_key` | Add Key button | Enabled when `auth_key_valid && status != starting && status != stopping` |
| `wf_01_revoke_key_<ix>` | Revoke button per masked key | Enabled when `key_revoke_allowed && status != starting && status != stopping` |

## Tab 4: Logs (`wf_01_tab_logs`)
| Key | Control | Guard / Behavior |
|---|---|---|
| `wf_01_clear_logs` | Clear Logs button | Always enabled |
