//! HTTP client for Unsloth Studio API (192.168.122.1:18054).
//! Pattern: same as ollama.rs — global api_key, set_header on each request.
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
// Data types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    #[serde(default)]
    pub model_path: Option<String>,
    #[serde(default)]
    pub is_loaded: Option<bool>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub quantization: Option<String>,
    #[serde(default)]
    pub context_length: Option<i64>,
    #[serde(default)]
    pub gpu_weights_mib: Option<f64>,
    #[serde(default)]
    pub host_weights_mib: Option<f64>,
    #[serde(default)]
    pub is_gguf: Option<bool>,
    #[serde(default)]
    pub is_local_model: Option<bool>,
    #[serde(default)]
    pub memory_warning: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LoadedModel {
    pub name: String,
    pub model_path: String,
    pub display_name: String,
    pub gpu_weights_mib: f64,
    pub host_weights_mib: f64,
    #[serde(default)]
    pub offloaded_layers: Option<i64>,
    #[serde(default)]
    pub n_layers: Option<i64>,
    pub status: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LoadProgress {
    pub progress: f64,
    pub state: String,
    pub message: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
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

#[derive(Debug, Clone, Deserialize)]
pub struct TrainRun {
    pub id: String,
    pub status: String,
    pub model: String,
    pub dataset: String,
    pub progress: f64,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub finished_at: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DownloadTask {
    pub repo_id: String,
    pub state: String,
    pub progress: f64,
    pub message: Option<String>,
}

// ---------------------------------------------------------------------------
// API client — global api_key (same pattern as ollama.rs)
// ---------------------------------------------------------------------------

static API_KEY: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Set the Bearer API key (empty = no auth header).
pub fn set_api_key(key: Option<String>) {
    let mut guard = API_KEY.lock().unwrap();
    *guard = key;
}

fn get_auth_header() -> Option<String> {
    API_KEY.lock().ok().and_then(|g| g.clone()).filter(|k| !k.is_empty())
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

/// Build an HTTP client. Each request adds the auth header separately.
fn make_client(_base: &str) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout(std::time::Duration::from_secs(30))
        .build()
}

/// Map a std::io::Error into UnslothError.
fn map_io_err(e: std::io::Error) -> UnslothError {
    UnslothError::Protocol(e.to_string())
}

/// Send a GET request and deserialize JSON.
fn get_json<T: for<'de> Deserialize<'de>>(base: &str, path: &str) -> Result<T, UnslothError> {
    let agent = make_client(base);
    let url = if path.starts_with("http") {
        path.to_string()
    } else {
        format!("{}/{}", base.trim_end_matches('/'), path.trim_start_matches('/'))
    };
    let mut req = agent.get(&url);
    if let Some(ref key) = get_auth_header() {
        req = req.set("Authorization", &format!("Bearer {key}"));
    }
    match req.call() {
        Ok(r) => r.into_json().map_err(map_io_err),
        Err(e) => Err(map_ureq_err(e)),
    }
}

/// Send a POST request with JSON body, return raw response string.
fn post_raw(base: &str, path: &str, body: &serde_json::Value) -> Result<String, UnslothError> {
    let agent = make_client(base);
    let url = if path.starts_with("http") {
        path.to_string()
    } else {
        format!("{}/{}", base.trim_end_matches('/'), path.trim_start_matches('/'))
    };
    match agent.post(&url).send_json(ureq::json!(body)) {
        Ok(r) => r.into_string().map_err(map_io_err),
        Err(e) => Err(map_ureq_err(e)),
    }
}

// ---------------------------------------------------------------------------
// Public API functions
// ---------------------------------------------------------------------------

/// Get the server version / health.
pub fn get_version(base: &str) -> Result<String, UnslothError> {
    let agent = make_client(base);
    let url = format!("{}/api/version", base.trim_end_matches('/'));
    let mut req = agent.get(&url);
    if let Some(ref key) = get_auth_header() {
        req = req.set("Authorization", &format!("Bearer {key}"));
    }
    req.call()
        .map_err(map_ureq_err)?
        .into_json::<serde_json::Value>()
        .map_err(map_io_err)?
        .get("version")
        .and_then(|v| v.as_str())
        .map(String::from)
        .ok_or_else(|| UnslothError::Protocol("missing version field".into()))
}

/// List all models (loaded + unloaded).
pub fn list_models(base: &str) -> Result<Vec<ModelInfo>, UnslothError> {
    get_json(base, "api/inference/models")
}

/// Get currently loaded models.
pub fn get_loaded_models(base: &str) -> Result<Vec<LoadedModel>, UnslothError> {
    get_json(base, "api/inference/loaded-models")
}

/// Load a model (minimal request: just model_path).
pub fn load_model(base: &str, model_path: &str) -> Result<String, UnslothError> {
    let agent = make_client(base);
    let body = serde_json::json!({ "model_path": model_path });
    post_raw(base, "api/inference/load", &body)
}

/// Unload a model.
pub fn unload_model(base: &str, model_path: &str) -> Result<String, UnslothError> {
    let agent = make_client(base);
    let body = serde_json::json!({ "model_path": model_path });
    post_raw(base, "api/inference/unload", &body)
}

/// Get load progress for a model.
pub fn get_load_progress(base: &str, model_path: &str) -> Result<LoadProgress, UnslothError> {
    let agent = make_client(base);
    let url = format!("{}/api/inference/load-progress?model_path={}", base.trim_end_matches('/'), percent_encode(model_path));
    agent.get(&url).call()
        .map_err(map_ureq_err)?
        .into_json::<LoadProgress>()
        .map_err(map_io_err)
}

/// Get hardware info.
pub fn get_hardware(base: &str) -> Result<HardwareInfo, UnslothError> {
    get_json(base, "api/system/hardware")
}

/// Send a chat completion (OpenAI-compatible).
pub fn chat_completion(
    base: &str,
    model: &str,
    messages: &[serde_json::Value],
) -> Result<serde_json::Value, UnslothError> {
    let agent = make_client(base);
    let body = serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": false,
    });
    let response = agent.post("v1/chat/completions").send_json(ureq::json!(body))
        .map_err(|e| UnslothError::Protocol(format!("{e}")))?;
    response.into_json::<serde_json::Value>()
        .map_err(|e| UnslothError::Protocol(format!("JSON: {e}")))
}

/// Start a fine-tuning run.
pub fn start_training(base: &str, params: &serde_json::Value) -> Result<String, UnslothError> {
    let agent = make_client(base);
    post_raw(base, "api/train/start", params)
}

/// List training runs.
pub fn list_training_runs(base: &str) -> Result<Vec<TrainRun>, UnslothError> {
    get_json(base, "api/train/runs")
}

/// Stop a training run.
pub fn stop_training(base: &str, run_id: &str) -> Result<String, UnslothError> {
    let agent = make_client(base);
    let body = serde_json::json!({ "run_id": run_id });
    post_raw(base, "api/train/stop", &body)
}

/// Get training status.
pub fn get_training_status(base: &str, run_id: &str) -> Result<serde_json::Value, UnslothError> {
    let agent = make_client(base);
    let url = format!("{}/api/train/status?run_id={}", base.trim_end_matches('/'), percent_encode(run_id));
    agent.get(&url).call()
        .map_err(map_ureq_err)?
        .into_json::<serde_json::Value>()
        .map_err(map_io_err)
}

/// List local models.
pub fn list_local_models(base: &str) -> Result<Vec<ModelInfo>, UnslothError> {
    get_json(base, "api/hub/local")
}

/// Download a model from Hub.
pub fn download_model(base: &str, repo_id: &str) -> Result<String, UnslothError> {
    let agent = make_client(base);
    let body = serde_json::json!({ "repo_id": repo_id });
    post_raw(base, "api/hub/download", &body)
}

/// Get active downloads.
pub fn get_active_downloads(base: &str) -> Result<Vec<DownloadTask>, UnslothError> {
    get_json(base, "api/hub/downloads")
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

// ---------------------------------------------------------------------------
// Helpers for the GUI (formatting)
// ---------------------------------------------------------------------------

pub fn fmt_bytes(mib: f64) -> String {
    if mib < 1.0 {
        format!("{:.1} MiB", mib)
    } else if mib < 1024.0 {
        format!("{:.1} MiB", mib)
    } else {
        format!("{:.1} GiB", mib / 1024.0)
    }
}

pub fn fmt_progress(p: f64) -> String {
    format!("{:.0}%", p * 100.0)
}
