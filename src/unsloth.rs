//! HTTP client for the Unsloth Studio backend.
//!
//! Endpoints and payloads mirror the server's OpenAPI (title "Unsloth UI
//! Backend"), not the OpenAI-style guesses used earlier:
//!   - version / hardware : GET /api/health, GET /api/system, GET /api/system/hardware
//!   - models             : GET /api/inference/models, /api/inference/loaded-models,
//!                          /api/models/local
//!   - load / unload      : POST /api/inference/load|unload, GET /api/inference/load-progress
//!   - training           : GET /api/train/runs, POST /api/train/start|stop
//!   - downloads          : GET /api/hub/active-downloads, POST /api/hub/download
//!   - chat               : POST /api/inference/chat/completions
#![allow(dead_code)]

use serde::Deserialize;

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum UnslothError {
    Server(String),
    Protocol(String),
    Unreachable(String),
}

impl std::fmt::Display for UnslothError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UnslothError::Server(msg) => write!(f, "serveur : {msg}"),
            UnslothError::Protocol(m) => write!(f, "réponse inattendue : {m}"),
            UnslothError::Unreachable(m) => write!(f, "serveur injoignable : {m}"),
        }
    }
}

impl std::error::Error for UnslothError {}

// ---------------------------------------------------------------------------
// Data types (match the server JSON)
// ---------------------------------------------------------------------------

/// A model as returned by /api/inference/models (OpenAI list shape + extras).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelInfo {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub loaded: Option<bool>,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub status: Option<StatusValue>,
    #[serde(default)]
    pub owned_by: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StatusValue {
    #[serde(default)]
    pub value: Option<String>,
}

impl ModelInfo {
    /// Nom affichable (display_name sinon id).
    pub fn display(&self) -> &str {
        self.display_name.as_deref().unwrap_or(&self.id)
    }

    /// Chargé ? (flag `loaded` ou status.value == "loaded").
    pub fn loaded(&self) -> bool {
        self.loaded.unwrap_or(false)
            || self.status.as_ref().and_then(|s| s.value.as_deref()) == Some("loaded")
    }
}

/// Loaded model — same JSON items as [`ModelInfo`]; kept as its own type for
/// /api/inference/loaded-models. VRAM fields are not exposed there (default 0).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct LoadedModel {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub gpu_weights_mib: f64,
    #[serde(default)]
    pub host_weights_mib: f64,
}

/// Progress of a model load (GET /api/inference/load-progress).
#[derive(Debug, Clone, Default)]
pub struct LoadProgress {
    pub progress: f64,
    pub state: String,
    pub message: Option<String>,
}

/// System hardware, mapped from /api/system (and /api/system/hardware).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct HardwareInfo {
    #[serde(default)]
    pub gpu_count: Option<i64>,
    #[serde(default)]
    pub gpu_memory_total_mib: Option<f64>,
    #[serde(default)]
    pub gpu_memory_used_mib: Option<f64>,
    #[serde(default)]
    pub cpu_cores: Option<i64>,
    #[serde(default)]
    pub ram_total_mib: Option<f64>,
    #[serde(default)]
    pub ram_used_mib: Option<f64>,
}

/// A training run (GET /api/train/runs → runs[]).
#[derive(Debug, Clone, Deserialize)]
pub struct TrainRun {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub status: String,
    #[serde(default, rename = "model_name")]
    pub model: String,
    #[serde(default, rename = "dataset_name")]
    pub dataset: String,
    #[serde(default)]
    pub final_step: Option<f64>,
    #[serde(default)]
    pub total_steps: Option<f64>,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default, rename = "ended_at")]
    pub finished_at: Option<String>,
}

impl TrainRun {
    /// Fraction 0.0..=1.0 (final_step / total_steps), 0 if unknown.
    pub fn progress(&self) -> f64 {
        match (self.final_step, self.total_steps) {
            (Some(f), Some(t)) if t > 0.0 => (f / t).clamp(0.0, 1.0),
            _ => 0.0,
        }
    }
}

/// A model download (GET /api/hub/active-downloads → downloads[]).
#[derive(Debug, Clone, Deserialize)]
pub struct DownloadTask {
    #[serde(default)]
    pub repo_id: String,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub progress: f64,
    #[serde(default)]
    pub message: Option<String>,
}

/// Active-model memory placement (GET /api/inference/status).
/// `gpu_weights_mib` / `host_weights_mib` give the GPU-vs-CPU weight split;
/// `offloaded_layers` vs `offload_total_layers`/`n_layers` says how much of the
/// model sits on the GPU; `overflow_layers` flags MoE experts left in RAM.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct InferenceStatus {
    #[serde(default)]
    pub loaded: Vec<String>,
    #[serde(default)]
    pub loading: Vec<String>,
    #[serde(default)]
    pub model_identifier: Option<String>,
    #[serde(default)]
    pub active_model: Option<String>,
    #[serde(default)]
    pub gpu_weights_mib: Option<f64>,
    #[serde(default)]
    pub host_weights_mib: Option<f64>,
    #[serde(default)]
    pub offloaded_layers: Option<i64>,
    #[serde(default)]
    pub offload_total_layers: Option<i64>,
    #[serde(default)]
    pub n_layers: Option<i64>,
    #[serde(default)]
    pub overflow_layers: Option<i64>,
    #[serde(default)]
    pub resident_mib: Option<f64>,
    #[serde(default)]
    pub resident_on_gpu: Option<bool>,
    #[serde(default)]
    pub memory_warning: Option<String>,
    #[serde(default)]
    pub cpu_fallback_reason: Option<String>,
}

// ---------------------------------------------------------------------------
// Internal response wrappers
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct DataList<T> {
    #[serde(default)]
    data: Vec<T>,
}

#[derive(Deserialize)]
struct ModelsList {
    #[serde(default)]
    models: Vec<ModelInfo>,
}

#[derive(Deserialize)]
struct DownloadsResp {
    #[serde(default)]
    downloads: Vec<DownloadTask>,
}

#[derive(Deserialize)]
struct RunsResp {
    #[serde(default)]
    runs: Vec<TrainRun>,
}

#[derive(Deserialize, Default)]
struct SystemRaw {
    #[serde(default)]
    cpu_count: Option<i64>,
    #[serde(default)]
    cpu: Option<CpuRaw>,
    #[serde(default)]
    memory: Option<MemRaw>,
    #[serde(default)]
    gpu: Option<GpuRaw>,
}

#[derive(Deserialize, Default)]
struct CpuRaw {
    #[serde(default)]
    logical_count: Option<i64>,
}

#[derive(Deserialize, Default)]
struct MemRaw {
    #[serde(default)]
    total_gb: Option<f64>,
    #[serde(default)]
    available_gb: Option<f64>,
}

#[derive(Deserialize, Default)]
struct GpuRaw {
    #[serde(default)]
    available: Option<bool>,
    #[serde(default)]
    devices: Vec<GpuDev>,
}

#[derive(Deserialize, Default)]
struct GpuDev {
    #[serde(default)]
    memory_total_gb: Option<f64>,
    #[serde(default)]
    vram_used_gb: Option<f64>,
}

#[derive(Deserialize)]
struct HealthRaw {
    #[serde(default)]
    status: String,
}

#[derive(Deserialize)]
struct HardwareVersionsRaw {
    #[serde(default)]
    versions: Option<VersionsRaw>,
}

#[derive(Deserialize)]
struct VersionsRaw {
    #[serde(default)]
    unsloth: Option<String>,
}

#[derive(Deserialize)]
struct RawLoadProgress {
    #[serde(default)]
    fraction: f64,
    #[serde(default)]
    phase: Option<String>,
}

// ---------------------------------------------------------------------------
// API client — global api_key
// ---------------------------------------------------------------------------

static API_KEY: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Set the Bearer API key (empty = no auth header).
pub fn set_api_key(key: Option<String>) {
    let mut guard = API_KEY.lock().unwrap();
    *guard = key;
}

fn get_auth_header() -> Option<String> {
    API_KEY
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .filter(|k| !k.is_empty())
}

/// Percent-encode a string for use in a query parameter (RFC 3986).
pub fn percent_encode(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' || c == '~' {
                c.to_string()
            } else {
                let mut buf = [0u8; 4];
                let bytes = c.encode_utf8(&mut buf).as_bytes();
                bytes.iter().map(|b| format!("%{:02X}", b)).collect::<String>()
            }
        })
        .collect()
}

fn make_client(_base: &str) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout(std::time::Duration::from_secs(30))
        .build()
}

fn full_url(base: &str, path: &str) -> String {
    if path.starts_with("http") {
        path.to_string()
    } else {
        format!(
            "{}/{}",
            base.trim_end_matches('/'),
            path.trim_start_matches('/')
        )
    }
}

fn map_io_err(e: std::io::Error) -> UnslothError {
    UnslothError::Protocol(e.to_string())
}

fn map_ureq_err(e: ureq::Error) -> UnslothError {
    match e {
        ureq::Error::Status(code, r) => {
            let body = r.into_string().unwrap_or_default();
            UnslothError::Server(format!("HTTP {code}: {body}"))
        }
        ureq::Error::Transport(t) => UnslothError::Unreachable(t.to_string()),
    }
}

/// GET + JSON, with Bearer auth.
fn get_json<T: for<'de> Deserialize<'de>>(base: &str, path: &str) -> Result<T, UnslothError> {
    let agent = make_client(base);
    let url = full_url(base, path);
    let mut req = agent.get(&url);
    if let Some(ref key) = get_auth_header() {
        req = req.set("Authorization", &format!("Bearer {key}"));
    }
    match req.call() {
        Ok(r) => r.into_json().map_err(map_io_err),
        Err(e) => Err(map_ureq_err(e)),
    }
}

/// POST JSON, returns raw response string, with Bearer auth.
fn post_raw(base: &str, path: &str, body: &serde_json::Value) -> Result<String, UnslothError> {
    let agent = make_client(base);
    let url = full_url(base, path);
    let mut req = agent.post(&url);
    if let Some(ref key) = get_auth_header() {
        req = req.set("Authorization", &format!("Bearer {key}"));
    }
    match req.send_json(ureq::json!(body)) {
        Ok(r) => r.into_string().map_err(map_io_err),
        Err(e) => Err(map_ureq_err(e)),
    }
}

// ---------------------------------------------------------------------------
// Public API functions
// ---------------------------------------------------------------------------

/// Server version: from /api/system/hardware (`versions.unsloth`), else
/// /api/health (`status`). Used by the "Tester" button.
pub fn get_version(base: &str) -> Result<String, UnslothError> {
    if let Ok(hw) = get_json::<HardwareVersionsRaw>(base, "api/system/hardware") {
        if let Some(v) = hw.versions.and_then(|x| x.unsloth) {
            if !v.is_empty() {
                return Ok(v);
            }
        }
    }
    let health = get_json::<HealthRaw>(base, "api/health")?;
    Ok(health.status)
}

/// List all models (GET /api/inference/models → data[]).
pub fn list_models(base: &str) -> Result<Vec<ModelInfo>, UnslothError> {
    let list = get_json::<DataList<ModelInfo>>(base, "api/inference/models")?;
    Ok(list.data)
}

/// Get currently loaded models (GET /api/inference/loaded-models → data[]).
pub fn get_loaded_models(base: &str) -> Result<Vec<LoadedModel>, UnslothError> {
    let list = get_json::<DataList<LoadedModel>>(base, "api/inference/loaded-models")?;
    Ok(list.data)
}

/// List local models on disk (GET /api/models/local → models[]).
pub fn list_local_models(base: &str) -> Result<Vec<ModelInfo>, UnslothError> {
    let list = get_json::<ModelsList>(base, "api/models/local")?;
    Ok(list.models)
}

/// Load a model (POST /api/inference/load).
pub fn load_model(base: &str, model_path: &str) -> Result<String, UnslothError> {
    let body = serde_json::json!({ "model_path": model_path });
    post_raw(base, "api/inference/load", &body)
}

/// Unload a model (POST /api/inference/unload).
pub fn unload_model(base: &str, model_path: &str) -> Result<String, UnslothError> {
    let body = serde_json::json!({ "model_path": model_path });
    post_raw(base, "api/inference/unload", &body)
}

/// Load progress (GET /api/inference/load-progress).
pub fn get_load_progress(base: &str, _model_path: &str) -> Result<LoadProgress, UnslothError> {
    let raw = get_json::<RawLoadProgress>(base, "api/inference/load-progress")?;
    Ok(LoadProgress {
        progress: raw.fraction,
        state: raw.phase.unwrap_or_else(|| "idle".into()),
        message: None,
    })
}

/// Hardware info (GET /api/system → cpu/memory/gpu).
pub fn get_hardware(base: &str) -> Result<HardwareInfo, UnslothError> {
    let s = get_json::<SystemRaw>(base, "api/system")?;
    let mut hw = HardwareInfo::default();

    hw.cpu_cores = s
        .cpu_count
        .or_else(|| s.cpu.as_ref().and_then(|c| c.logical_count));

    if let Some(mem) = &s.memory {
        if let Some(total) = mem.total_gb {
            hw.ram_total_mib = Some(total * 1024.0);
            if let Some(avail) = mem.available_gb {
                hw.ram_used_mib = Some((total - avail) * 1024.0);
            }
        }
    }

    if let Some(gpu) = &s.gpu {
        if gpu.available.unwrap_or(false) {
            hw.gpu_count = Some(gpu.devices.len() as i64);
            let total: f64 = gpu.devices.iter().filter_map(|d| d.memory_total_gb).sum();
            let used: f64 = gpu.devices.iter().filter_map(|d| d.vram_used_gb).sum();
            if total > 0.0 {
                hw.gpu_memory_total_mib = Some(total * 1024.0);
                hw.gpu_memory_used_mib = Some(used * 1024.0);
            }
        } else {
            hw.gpu_count = Some(0);
        }
    }
    Ok(hw)
}

/// Chat completion (POST /api/inference/chat/completions, OpenAI-compatible).
pub fn chat_completion(
    base: &str,
    model: &str,
    messages: &[serde_json::Value],
) -> Result<serde_json::Value, UnslothError> {
    let url = full_url(base, "api/inference/chat/completions");
    let agent = make_client(base);
    let body = serde_json::json!({ "model": model, "messages": messages, "stream": false });
    let mut req = agent.post(&url);
    if let Some(ref key) = get_auth_header() {
        req = req.set("Authorization", &format!("Bearer {key}"));
    }
    req.send_json(ureq::json!(body))
        .map_err(map_ureq_err)?
        .into_json::<serde_json::Value>()
        .map_err(map_io_err)
}

/// Start a fine-tuning run (POST /api/train/start).
pub fn start_training(base: &str, params: &serde_json::Value) -> Result<String, UnslothError> {
    post_raw(base, "api/train/start", params)
}

/// List training runs (GET /api/train/runs → runs[]).
pub fn list_training_runs(base: &str) -> Result<Vec<TrainRun>, UnslothError> {
    let r = get_json::<RunsResp>(base, "api/train/runs")?;
    Ok(r.runs)
}

/// Stop a training run (POST /api/train/stop).
pub fn stop_training(base: &str, run_id: &str) -> Result<String, UnslothError> {
    let body = serde_json::json!({ "save": false, "expected_job_id": run_id });
    post_raw(base, "api/train/stop", &body)
}

/// Get one training run's status (GET /api/train/runs/{run_id}).
pub fn get_training_status(base: &str, run_id: &str) -> Result<serde_json::Value, UnslothError> {
    get_json(base, &format!("api/train/runs/{}", percent_encode(run_id)))
}

/// Download a model from the Hub (POST /api/hub/download).
pub fn download_model(base: &str, repo_id: &str) -> Result<String, UnslothError> {
    let body = serde_json::json!({ "repo_id": repo_id });
    post_raw(base, "api/hub/download", &body)
}

/// Active downloads (GET /api/hub/active-downloads → downloads[]).
pub fn get_active_downloads(base: &str) -> Result<Vec<DownloadTask>, UnslothError> {
    let r = get_json::<DownloadsResp>(base, "api/hub/active-downloads")?;
    Ok(r.downloads)
}

/// Active-model placement/memory (GET /api/inference/status).
pub fn get_inference_status(base: &str) -> Result<InferenceStatus, UnslothError> {
    get_json(base, "api/inference/status")
}

// ---------------------------------------------------------------------------
// Helpers for the GUI (formatting)
// ---------------------------------------------------------------------------

pub fn fmt_bytes(mib: f64) -> String {
    if mib < 1024.0 {
        format!("{:.1} MiB", mib)
    } else {
        format!("{:.1} GiB", mib / 1024.0)
    }
}

pub fn fmt_progress(p: f64) -> String {
    format!("{:.0}%", p * 100.0)
}
