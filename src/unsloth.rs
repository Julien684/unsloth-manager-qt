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
    /// HF repo id (endpoint /api/models/local) — sert à croiser les dates.
    #[serde(default)]
    pub model_id: Option<String>,
    /// Timestamp Unix de la dernière mise à jour observée (modèles locaux).
    #[serde(default)]
    pub updated_at: Option<f64>,
    /// Date de dernière modification du cache (dépôts GGUF / safetensors).
    #[serde(default)]
    pub last_modified: Option<f64>,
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

/// A cached GGUF repo on disk (GET /api/hub/cached-gguf → cached[]).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct CachedGgufRepo {
    #[serde(default)]
    pub repo_id: String,
    #[serde(default)]
    pub format_variant: Option<String>,
    #[serde(default)]
    pub size_bytes: i64,
    #[serde(default)]
    pub cache_path: Option<String>,
}

/// A GGUF quantization variant in a repo (GET /api/hub/gguf-variants → variants[]).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct GgufVariant {
    #[serde(default)]
    pub filename: String,
    #[serde(default)]
    pub quant: String,
    #[serde(default)]
    pub downloaded: bool,
    /// Nouveau blob GGUF disponible sur Hugging Face pour cette variante.
    #[serde(default)]
    pub update_available: bool,
    #[serde(default)]
    pub size_bytes: i64,
    #[serde(default)]
    pub download_remaining_bytes: Option<i64>,
}

impl GgufVariant {
    /// Libellé affichable : le label quant, sinon le nom de fichier.
    pub fn label(&self) -> &str {
        if self.quant.is_empty() {
            &self.filename
        } else {
            &self.quant
        }
    }
}

/// A cached non-GGUF repo — safetensors snapshot, diffusers pipeline, adapter
/// (GET /api/hub/cached-models → cached[]).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct CachedModelRepo {
    #[serde(default)]
    pub repo_id: String,
    #[serde(default)]
    pub size_bytes: i64,
    #[serde(default)]
    pub model_format: Option<String>,
    #[serde(default)]
    pub quant_method: Option<String>,
    #[serde(default)]
    pub pipeline_tag: Option<String>,
    #[serde(default)]
    pub partial: bool,
    #[serde(default)]
    pub single_file: bool,
    /// Date de dernière modification du cache (timestamp Unix, secondes).
    #[serde(default)]
    pub last_modified: Option<f64>,
}

impl CachedModelRepo {
    /// Libellé affichable : repo_id suffixé du format quand il est connu.
    pub fn display(&self) -> String {
        match self.model_format.as_deref() {
            Some(f) if !f.is_empty() => format!("{} ({})", self.repo_id, f),
            _ => self.repo_id.clone(),
        }
    }
}

/// Une mise à jour disponible pour un modèle local (repo + variante).
#[derive(Debug, Clone)]
pub struct ModelUpdate {
    pub repo_id: String,
    pub variant: Option<String>,
    pub size_bytes: i64,
}

impl ModelUpdate {
    /// Résumé lisible d'une entrée « mise à jour disponible ».
    pub fn describe(&self) -> String {
        match &self.variant {
            Some(v) if !v.is_empty() => format!("{} [{}]", self.repo_id, v),
            _ => self.repo_id.clone(),
        }
    }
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
    // --- État du contexte ---
    #[serde(default)]
    pub context_length: Option<i64>,
    #[serde(default)]
    pub max_context_length: Option<i64>,
    #[serde(default)]
    pub native_context_length: Option<i64>,
    #[serde(default)]
    pub requested_context_length: Option<i64>,
    #[serde(default)]
    pub cache_type_kv: Option<String>,
    #[serde(default)]
    pub engine_kv_cache_dtype: Option<String>,
    #[serde(default)]
    pub engine: Option<String>,
    #[serde(default)]
    pub engine_precision: Option<String>,
    #[serde(default)]
    pub parallel_slots: Option<i64>,
    #[serde(default)]
    pub gguf_variant: Option<String>,
}

/// Paramètres d'échantillonnage effectifs du modèle chargé
/// (GET /api/inference/sampling-defaults?model=…). Les « tops » sont
/// `top_p`, `top_k` (+ `min_p`), avec température et pénalités.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct SamplingDefaults {
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<f64>,
    #[serde(default)]
    pub min_p: Option<f64>,
    #[serde(default)]
    pub repetition_penalty: Option<f64>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
}

/// Une entrée du journal API (GET /api/inference/monitor → entries[]).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct MonitorEntry {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub context_length: Option<i64>,
    /// Fraction 0..=1 du contexte utilisée par cette requête.
    #[serde(default)]
    pub context_usage: Option<f64>,
    #[serde(default)]
    pub prompt_tokens: Option<i64>,
    #[serde(default)]
    pub completion_tokens: Option<i64>,
    #[serde(default)]
    pub total_tokens: Option<i64>,
    #[serde(default)]
    pub tok_per_sec: Option<f64>,
    #[serde(default)]
    pub ttft_ms: Option<f64>,
    #[serde(default)]
    pub updated_at: Option<f64>,
    #[serde(default)]
    pub finished_at: Option<f64>,
}

/// État du moniteur API (GET /api/inference/monitor).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Monitor {
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub active_model: Option<String>,
    #[serde(default)]
    pub context_length: Option<i64>,
    #[serde(default)]
    pub active_requests: Option<i64>,
    #[serde(default)]
    pub logging_enabled: Option<bool>,
    #[serde(default)]
    pub entries: Vec<MonitorEntry>,
}

impl Monitor {
    /// Entrée la plus récente (celle terminée ou mise à jour le plus tard).
    pub fn latest_entry(&self) -> Option<&MonitorEntry> {
        self.entries.iter().max_by(|a, b| {
            let ka = a.updated_at.or(a.finished_at).unwrap_or(0.0);
            let kb = b.updated_at.or(b.finished_at).unwrap_or(0.0);
            ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
        })
    }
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
struct CachedGgufResp {
    #[serde(default)]
    cached: Vec<CachedGgufRepo>,
}

#[derive(Deserialize)]
struct CachedModelsResp {
    #[serde(default)]
    cached: Vec<CachedModelRepo>,
}

#[derive(Deserialize)]
struct GgufVariantsResp {
    #[serde(default)]
    variants: Vec<GgufVariant>,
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

/// Liste des dépôts GGUF présents dans le cache local (GET /api/hub/cached-gguf).
pub fn list_cached_gguf(base: &str) -> Result<Vec<CachedGgufRepo>, UnslothError> {
    let r = get_json::<CachedGgufResp>(base, "api/hub/cached-gguf")?;
    Ok(r.cached)
}

/// Liste des dépôts non-GGUF en cache — safetensors, diffusers, adapters
/// (GET /api/hub/cached-models).
pub fn list_cached_models(base: &str) -> Result<Vec<CachedModelRepo>, UnslothError> {
    let r = get_json::<CachedModelsResp>(base, "api/hub/cached-models")?;
    Ok(r.cached)
}

/// Force le re-téléchargement d'un snapshot safetensors (POST /api/hub/download
/// sans `gguf_variant` → le serveur rafraîchit le snapshot complet).
pub fn redownload_safetensors(base: &str, repo_id: &str) -> Result<String, UnslothError> {
    update_model(base, repo_id, None)
}

/// Variantes GGUF d'un dépôt (GET /api/hub/gguf-variants?repo_id=…).
/// `prefer_local_cache=true` demande au serveur d'annoter ce qui est déjà
/// téléchargé (état du cache local) MAIS ne vérifie pas les nouvelles révisions
/// sur Hugging Face → `update_available` reste à `false`. Pour un scan de MAJ,
/// passer `prefer_local_cache=false` pour forcer la comparaison remote.
pub fn list_gguf_variants(
    base: &str,
    repo_id: &str,
    prefer_local_cache: bool,
) -> Result<Vec<GgufVariant>, UnslothError> {
    let mut path = format!("api/hub/gguf-variants?repo_id={}", percent_encode(repo_id));
    if prefer_local_cache {
        path.push_str("&prefer_local_cache=true");
    }
    let r = get_json::<GgufVariantsResp>(base, &path)?;
    Ok(r.variants)
}

/// Résultat d'un scan de mises à jour : dépôts avec MAJ + dépôts déjà à jour.
#[derive(Debug, Clone, Default)]
pub struct UpdateScan {
    /// Modèles avec un nouveau blob disponible.
    pub updates: Vec<ModelUpdate>,
    /// Dépôts GGUF vérifiés et déjà à jour.
    pub up_to_date: Vec<String>,
}

/// Scanne tous les GGUF en cache et renvoie ceux dont une variante téléchargée
/// a un nouveau blob disponible sur Hugging Face (`update_available`), plus la
/// liste des dépôts vérifiés déjà à jour.
/// Une erreur sur un dépôt (réseau, dépôt supprimé) n'invalide pas les autres.
pub fn scan_updates(base: &str) -> Result<UpdateScan, UnslothError> {
    let mut updates = Vec::new();
    let mut up_to_date = Vec::new();
    for repo in list_cached_gguf(base)? {
        if repo.repo_id.is_empty() {
            continue;
        }
        // Scan de MAJ : on NE demande PAS le cache local (`prefer_local_cache=false`).
        // Ce flag empêcherait le serveur de comparer les révisions Hugging Face,
        // laissant `update_available` à false et masquant toutes les MAJ.
        let variants = match list_gguf_variants(base, &repo.repo_id, false) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let mut had_update = false;
        for v in variants.iter().filter(|v| v.update_available) {
            had_update = true;
            updates.push(ModelUpdate {
                repo_id: repo.repo_id.clone(),
                variant: if v.quant.is_empty() {
                    None
                } else {
                    Some(v.quant.clone())
                },
                size_bytes: v.size_bytes,
            });
        }
        if !had_update {
            up_to_date.push(repo.repo_id.clone());
        }
    }
    Ok(UpdateScan { updates, up_to_date })
}

/// Force le re-téléchargement d'un modèle (mise à jour en place) via
/// POST /api/hub/download. Le serveur récupère le nouveau blob et écrase
/// l'ancien dans le cache HF. `variant` vide/None = snapshot complet.
pub fn update_model(
    base: &str,
    repo_id: &str,
    variant: Option<&str>,
) -> Result<String, UnslothError> {
    let mut body = serde_json::json!({ "repo_id": repo_id });
    if let Some(v) = variant {
        let v = v.trim();
        if !v.is_empty() {
            body["gguf_variant"] = serde_json::Value::String(v.to_string());
        }
    }
    post_raw(base, "api/hub/download", &body)
}

/// Active-model placement/memory (GET /api/inference/status).
pub fn get_inference_status(base: &str) -> Result<InferenceStatus, UnslothError> {
    get_json(base, "api/inference/status")
}

/// Paramètres d'échantillonnage effectifs d'un modèle
/// (GET /api/inference/sampling-defaults?model=…).
pub fn get_sampling_defaults(base: &str, model: &str) -> Result<SamplingDefaults, UnslothError> {
    let path = format!(
        "api/inference/sampling-defaults?model={}",
        percent_encode(model)
    );
    get_json(base, &path)
}

/// Journal d'activité de l'API — entrées avec usage de tokens
/// (GET /api/inference/monitor).
pub fn get_monitor(base: &str) -> Result<Monitor, UnslothError> {
    get_json(base, "api/inference/monitor")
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

// ---------------------------------------------------------------------------
// Filtre et dates — fonctions pures (testables sans GUI)
// ---------------------------------------------------------------------------

/// Correspondance tolérante entre un identifiant de modèle (variante `repo`,
/// `repo:quant`, chemin local finissant par le nom du dépôt) et un dépôt HF.
/// Insensible à la casse ; servie aux marqueurs de MAJ et au croisement des
/// dates de mise à jour.
pub fn repo_matches(id: &str, display: &str, repo: &str) -> bool {
    let idl = id.to_lowercase();
    let dl = display.to_lowercase();
    let r = repo.to_lowercase();
    let base = r.rsplit('/').next().unwrap_or(&r).to_string();
    idl == r
        || dl == r
        || idl.contains(&r)
        || dl.contains(&r)
        || idl.contains(&base)
        || dl.contains(&base)
}

/// Le modèle passe-t-il le filtre ? Sous-chaîne insensible à la casse sur le
/// nom affiché, l'identifiant et la quantization. Filtre vide/blanc : tout
/// passe.
pub fn model_matches(m: &ModelInfo, filter: &str) -> bool {
    let f = filter.trim().to_lowercase();
    if f.is_empty() {
        return true;
    }
    m.display().to_lowercase().contains(&f)
        || m.id.to_lowercase().contains(&f)
        || m.quant.as_deref().unwrap_or("").to_lowercase().contains(&f)
}

/// Complète la date de dernière mise à jour des modèles d'inférence avec
/// celle des modèles locaux (`/api/models/local` → `updated_at`), en croisant
/// par dépôt HF (`model_id`) ou par identifiant. Une date déjà présente n'est
/// jamais écrasée ; sans correspondance, la date reste `None`.
pub fn merge_model_dates(models: &mut [ModelInfo], locals: &[ModelInfo]) {
    for m in models.iter_mut() {
        if m.updated_at.is_some() {
            continue;
        }
        m.updated_at = locals.iter().find_map(|l| {
            let repo = l.model_id.as_deref().unwrap_or("");
            let hit = (!repo.is_empty() && repo_matches(&m.id, m.display(), repo))
                || repo_matches(&m.id, m.display(), &l.id);
            if hit {
                l.updated_at
            } else {
                None
            }
        });
    }
}

/// Jour civil (année, mois 1-12, jour 1-31) pour `z` jours depuis 1970-01-01.
/// Algorithme de Howard Hinnant — pur (UTC), testable sans fuseau horaire.
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Formate un timestamp Unix (secondes) en date française JJ/MM/AAAA dans le
/// fuseau local de la machine. Chaîne vide si le timestamp est invalide
/// (négatif, NaN, infini) ; repli UTC si la conversion locale échoue.
pub fn fmt_unix_date(ts: f64) -> String {
    if !ts.is_finite() || ts < 0.0 {
        return String::new();
    }
    let secs = ts as i64;
    let t: libc::time_t = secs as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::localtime_r(&t, &mut tm) };
    if !ok.is_null() {
        return format!("{:02}/{:02}/{:04}", tm.tm_mday, tm.tm_mon + 1, tm.tm_year + 1900);
    }
    let (y, m, d) = civil_from_days(secs.div_euclid(86400));
    format!("{d:02}/{m:02}/{y:04}")
}
