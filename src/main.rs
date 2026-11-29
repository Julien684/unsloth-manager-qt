//! Unsloth Studio Manager — Qt6 GUI for managing models, monitoring VRAM, and launching fine-tuning jobs.
//!
//! Same architecture as ollama-manager-qt: Rust 2021 + qtrs + ureq HTTP client.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::{mpsc, Arc, Mutex};

use qtrs::{
    Application, Dialog, Label, LineEdit, ListWidget, PlainTextEdit, PushButton, TabWidget,
    MainWindow, VBoxLayout, HBoxLayout, Widget, ScrollArea, Timer, AsWidget, GroupBox, ProgressBar,
    Spacer, SpacerExt,
};
use unsloth_manager_qt::unsloth;

#[cfg(test)]
mod tests;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

fn config_dir() -> String {
    dirs::config_dir()
        .map(|d| d.join("unsloth-manager-qt").to_string_lossy().into_owned())
        .unwrap_or_else(|| format!("{}/.unsloth-manager", std::env::var("HOME").unwrap_or_default()))
}

fn config_path() -> String {
    format!("{}/config.ini", config_dir())
}

#[derive(Clone, Debug)]
struct AppConfig {
    server: String,
    api_key: String,
}

/// Config partagée entre l'UI (qui la modifie) et le thread worker (qui la lit
/// à chaque requête) — permet de changer d'adresse sans redémarrer l'app.
type SharedConfig = Arc<Mutex<AppConfig>>;

/// Lit le texte d'un `QLineEdit` via son pointeur C++.
fn read_line_edit(ptr: *mut qtrs::ffi::QLineEdit) -> String {
    if ptr.is_null() {
        return String::new();
    }
    unsafe { qtrs::ffi::QLineEdit_text(ptr) }
}

fn load_config() -> AppConfig {
    let path = config_path();
    let ini = std::fs::read_to_string(&path).unwrap_or_default();
    let mut server = "http://localhost:18054".to_string();
    let mut api_key = String::new();
    for line in ini.lines() {
        let line = line.trim();
        if line.starts_with('[') || line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            match k.trim() {
                "server" => server = v.trim().to_string(),
                "api_key" => api_key = v.trim().to_string(),
                _ => {}
            }
        }
    }
    AppConfig { server, api_key }
}

fn save_config(cfg: &AppConfig) {
    let dir = config_dir();
    std::fs::create_dir_all(&dir).ok();
    let ini = format!(
        "[unsloth-manager-qt]\nserver = {}\napi_key = {}\n",
        cfg.server, cfg.api_key
    );
    std::fs::write(config_path(), &ini).ok();
}

// ---------------------------------------------------------------------------
// Worker messages (UI thread → worker thread)
// ---------------------------------------------------------------------------

/// Messages envoyées du thread worker vers le thread UI.
#[derive(Debug)]
enum UiMsg {
    ServerVersion(String),
    ModelsRefreshed(Vec<unsloth::ModelInfo>),
    LoadedModelsRefreshed(Vec<unsloth::LoadedModel>),
    HardwareRefreshed(unsloth::HardwareInfo),
    LoadProgress { model_path: String, progress: unsloth::LoadProgress },
    LoadError(String),
    UnloadError(String),
    DownloadStarted(String),
    DownloadsRefreshed(Vec<unsloth::DownloadTask>),
    ModelUpdatesFound(unsloth::UpdateScan),
    UpdateCheckError(String),
    UpdateReport { ok: usize, fail: usize, errors: Vec<String> },
    CachedModelsRefreshed(Vec<unsloth::CachedModelRepo>),
    RedownloadReport { repo_id: String, ok: bool, error: Option<String> },
    TrainRunsRefreshed(Vec<unsloth::TrainRun>),
    TrainStatus { run_id: String, status: serde_json::Value },
    ChatResponse(String),
    ChatError(String),
    InferenceStatus {
        status: unsloth::InferenceStatus,
        sampling: Option<unsloth::SamplingDefaults>,
        monitor: Option<unsloth::Monitor>,
    },
    ConfigUpdated(AppConfig),
}

/// Messages envoyées du thread UI vers le thread worker.
#[derive(Debug)]
enum WorkerMsg {
    GetVersion,
    ListModels,
    GetInferenceStatus,
    LoadModel { model_path: String },
    UnloadModel { model_path: String },
    GetHardware,
    StartTraining { params: serde_json::Value },
    StopTraining { run_id: String },
    ListTrainRuns,
    GetTrainStatus { run_id: String },
    DownloadModel { repo_id: String },
    ListDownloads,
    CheckModelUpdates,
    InstallUpdates { updates: Vec<unsloth::ModelUpdate> },
    ListCachedModels,
    RedownloadSafetensors { repo_id: String },
    Chat { model: String, messages: Vec<serde_json::Value> },
}

// ---------------------------------------------------------------------------
// GUI state — widgets stored in Rc<RefCell> for shared mutable access
// ---------------------------------------------------------------------------

struct GuiState {
    server: Rc<RefCell<String>>,
    api_key: Rc<RefCell<String>>,
    models_list: Rc<RefCell<ListWidget>>,
    loaded_list: Rc<RefCell<ListWidget>>,
    hardware_label_ptr: Rc<Cell<*mut qtrs::ffi::QLabel>>,
    status_label: Rc<RefCell<Label>>,
    model_status_ptr: Rc<Cell<*mut qtrs::ffi::QLabel>>,
    context_ptr: Rc<Cell<*mut qtrs::ffi::QLabel>>,
    sampling_ptr: Rc<Cell<*mut qtrs::ffi::QLabel>>,
    usage_ptr: Rc<Cell<*mut qtrs::ffi::QLabel>>,
    context_bar_ptr: Rc<Cell<*mut qtrs::ffi::QProgressBar>>,
    model_ids: Rc<RefCell<Vec<String>>>,
    train_list: Rc<RefCell<ListWidget>>,
    chat_output: Rc<RefCell<PlainTextEdit>>,
    pending_updates: Rc<RefCell<Vec<unsloth::ModelUpdate>>>,
    update_scan: Rc<RefCell<Option<unsloth::UpdateScan>>>,
    last_version: Rc<RefCell<String>>,
    safetensors_list: Rc<RefCell<ListWidget>>,
    safetensors_ids: Rc<RefCell<Vec<String>>>,
    // Layouts kept alive (rule 13)
    gestion_layout: VBoxLayout,
    moniteur_layout: VBoxLayout,
    finetune_layout: VBoxLayout,
    // Layouts internes des cartes (GroupBox) du Moniteur — gardés vivants.
    moniteur_group_layouts: Vec<VBoxLayout>,
    // Nested row layouts (server/API/chat) : un QLayout local serait détruit
    // au retour de build_ui, laissant le widget parent sans layout.
    row_layouts: Vec<HBoxLayout>,
}

impl GuiState {
    fn new(cfg: &AppConfig) -> Self {
        Self {
            server: Rc::new(RefCell::new(cfg.server.clone())),
            api_key: Rc::new(RefCell::new(cfg.api_key.clone())),
            models_list: Rc::new(RefCell::new(ListWidget::new().build())),
            loaded_list: Rc::new(RefCell::new(ListWidget::new().build())),
            hardware_label_ptr: Rc::new(Cell::new(std::ptr::null_mut())),
            status_label: Rc::new(RefCell::new(Label::new("Prêt.").build())),
            model_status_ptr: Rc::new(Cell::new(std::ptr::null_mut())),
            context_ptr: Rc::new(Cell::new(std::ptr::null_mut())),
            sampling_ptr: Rc::new(Cell::new(std::ptr::null_mut())),
            usage_ptr: Rc::new(Cell::new(std::ptr::null_mut())),
            context_bar_ptr: Rc::new(Cell::new(std::ptr::null_mut())),
            model_ids: Rc::new(RefCell::new(Vec::new())),
            train_list: Rc::new(RefCell::new(ListWidget::new().build())),
            chat_output: Rc::new(RefCell::new(PlainTextEdit::new().build())),
            pending_updates: Rc::new(RefCell::new(Vec::new())),
            update_scan: Rc::new(RefCell::new(None)),
            last_version: Rc::new(RefCell::new(String::new())),
            safetensors_list: Rc::new(RefCell::new(ListWidget::new().build())),
            safetensors_ids: Rc::new(RefCell::new(Vec::new())),
            gestion_layout: VBoxLayout::new(),
            moniteur_layout: VBoxLayout::new(),
            finetune_layout: VBoxLayout::new(),
            moniteur_group_layouts: Vec::new(),
            row_layouts: Vec::new(),
        }
    }

    /// Handles clonables vers les widgets mis à jour par la pompe UI.
    /// Les layouts restent dans `GuiState` ; seuls les `Rc<RefCell<..>>`
    /// peuvent franchir la frontière `'static` du timer Qt.
    fn handles(&self) -> UiHandles {
        UiHandles {
            server: Rc::clone(&self.server),
            api_key: Rc::clone(&self.api_key),
            models_list: Rc::clone(&self.models_list),
            loaded_list: Rc::clone(&self.loaded_list),
            hardware_label_ptr: Rc::clone(&self.hardware_label_ptr),
            status_label: Rc::clone(&self.status_label),
            model_status_ptr: Rc::clone(&self.model_status_ptr),
            context_ptr: Rc::clone(&self.context_ptr),
            sampling_ptr: Rc::clone(&self.sampling_ptr),
            usage_ptr: Rc::clone(&self.usage_ptr),
            context_bar_ptr: Rc::clone(&self.context_bar_ptr),
            model_ids: Rc::clone(&self.model_ids),
            train_list: Rc::clone(&self.train_list),
            chat_output: Rc::clone(&self.chat_output),
            pending_updates: Rc::clone(&self.pending_updates),
            update_scan: Rc::clone(&self.update_scan),
            last_version: Rc::clone(&self.last_version),
            safetensors_list: Rc::clone(&self.safetensors_list),
            safetensors_ids: Rc::clone(&self.safetensors_ids),
        }
    }
}

/// Sous-ensemble clonable de `GuiState` (widgets + config) utilisable dans
/// les callbacks Qt (`Timer::on_timeout` exige `Fn() + 'static`).
#[derive(Clone)]
struct UiHandles {
    server: Rc<RefCell<String>>,
    api_key: Rc<RefCell<String>>,
    models_list: Rc<RefCell<ListWidget>>,
    loaded_list: Rc<RefCell<ListWidget>>,
    hardware_label_ptr: Rc<Cell<*mut qtrs::ffi::QLabel>>,
    status_label: Rc<RefCell<Label>>,
    model_status_ptr: Rc<Cell<*mut qtrs::ffi::QLabel>>,
    context_ptr: Rc<Cell<*mut qtrs::ffi::QLabel>>,
    sampling_ptr: Rc<Cell<*mut qtrs::ffi::QLabel>>,
    usage_ptr: Rc<Cell<*mut qtrs::ffi::QLabel>>,
    context_bar_ptr: Rc<Cell<*mut qtrs::ffi::QProgressBar>>,
    model_ids: Rc<RefCell<Vec<String>>>,
    train_list: Rc<RefCell<ListWidget>>,
    chat_output: Rc<RefCell<PlainTextEdit>>,
    pending_updates: Rc<RefCell<Vec<unsloth::ModelUpdate>>>,
    update_scan: Rc<RefCell<Option<unsloth::UpdateScan>>>,
    last_version: Rc<RefCell<String>>,
    safetensors_list: Rc<RefCell<ListWidget>>,
    safetensors_ids: Rc<RefCell<Vec<String>>>,
}

// ---------------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------------

fn worker_loop(shared: SharedConfig, rx: mpsc::Receiver<WorkerMsg>, tx: mpsc::Sender<UiMsg>) {
    loop {
        let msg = match rx.recv() {
            Ok(m) => m,
            Err(_) => break,
        };

        // Adresse lue à chaque requête : une modification dans l'UI est prise
        // en compte immédiatement, sans redémarrer le thread.
        let server = {
            let g = shared.lock().unwrap();
            g.server.clone()
        };

        let result = match msg {
            WorkerMsg::GetVersion => unsloth::get_version(&server).map(UiMsg::ServerVersion),
            WorkerMsg::ListModels => unsloth::list_models(&server).map(UiMsg::ModelsRefreshed),
            WorkerMsg::GetInferenceStatus => match unsloth::get_inference_status(&server) {
                Ok(st) => {
                    let model = st.model_identifier.clone().or_else(|| st.active_model.clone());
                    let sampling = model
                        .as_deref()
                        .and_then(|m| unsloth::get_sampling_defaults(&server, m).ok());
                    let monitor = unsloth::get_monitor(&server).ok();
                    Ok(UiMsg::InferenceStatus { status: st, sampling, monitor })
                }
                Err(e) => Err(e),
            },
            WorkerMsg::LoadModel { model_path } => unsloth::load_model(&server, &model_path)
                .map(|_| UiMsg::LoadProgress { model_path, progress: unsloth::LoadProgress { state: "loaded".into(), progress: 1.0, message: None } }),
            WorkerMsg::UnloadModel { model_path } => unsloth::unload_model(&server, &model_path)
                .map(|_| UiMsg::LoadProgress { model_path, progress: unsloth::LoadProgress { state: "unloaded".into(), progress: 1.0, message: None } }),
            WorkerMsg::GetHardware => unsloth::get_hardware(&server).map(UiMsg::HardwareRefreshed),
            WorkerMsg::ListTrainRuns => unsloth::list_training_runs(&server).map(UiMsg::TrainRunsRefreshed),
            WorkerMsg::StopTraining { run_id } => unsloth::stop_training(&server, &run_id)
                .map(|_| UiMsg::TrainRunsRefreshed(Vec::new())),
            WorkerMsg::GetTrainStatus { run_id } => unsloth::get_training_status(&server, &run_id)
                .map(|v| UiMsg::TrainStatus { run_id, status: v }),
            WorkerMsg::DownloadModel { repo_id } => unsloth::download_model(&server, &repo_id)
                .map(|_| UiMsg::DownloadsRefreshed(Vec::new())),
            WorkerMsg::ListDownloads => unsloth::get_active_downloads(&server).map(UiMsg::DownloadsRefreshed),
            WorkerMsg::CheckModelUpdates => Ok(match unsloth::scan_updates(&server) {
                Ok(u) => UiMsg::ModelUpdatesFound(u),
                Err(e) => UiMsg::UpdateCheckError(e.to_string()),
            }),
            WorkerMsg::InstallUpdates { updates } => {
                let mut ok = 0usize;
                let mut fail = 0usize;
                let mut errors = Vec::new();
                for u in &updates {
                    match unsloth::update_model(&server, &u.repo_id, u.variant.as_deref()) {
                        Ok(_) => ok += 1,
                        Err(e) => {
                            fail += 1;
                            errors.push(format!("{} : {}", u.describe(), e));
                        }
                    }
                }
                Ok(UiMsg::UpdateReport { ok, fail, errors })
            }
            WorkerMsg::ListCachedModels => unsloth::list_cached_models(&server)
                .map(UiMsg::CachedModelsRefreshed),
            WorkerMsg::RedownloadSafetensors { repo_id } => {
                Ok(match unsloth::redownload_safetensors(&server, &repo_id) {
                    Ok(_) => UiMsg::RedownloadReport { repo_id, ok: true, error: None },
                    Err(e) => UiMsg::RedownloadReport {
                        repo_id,
                        ok: false,
                        error: Some(e.to_string()),
                    },
                })
            }
            WorkerMsg::Chat { model, messages } => unsloth::chat_completion(&server, &model, &messages)
                .map(|r| UiMsg::ChatResponse(serde_json::to_string(&r).unwrap_or_default())),
            WorkerMsg::StartTraining { params } => unsloth::start_training(&server, &params)
                .map(|_| UiMsg::TrainRunsRefreshed(Vec::new())),
        };

        match result {
            Ok(msg) => {
                let _ = tx.send(msg);
            }
            Err(e) => eprintln!("Worker error: {e}"),
        }
    }
}

// ---------------------------------------------------------------------------
// UI helpers
// ---------------------------------------------------------------------------

/// Utilisé quand l'UI sera complétée (affichage VRAM, RAM utilisée, etc.)
#[allow(dead_code)]
fn fmt_bytes(mib: f64) -> String {
    unsloth::fmt_bytes(mib)
}

/// Utilisé quand l'UI sera complétée (pourcentage de chargement)
#[allow(dead_code)]
fn fmt_progress(p: f64) -> String {
    unsloth::fmt_progress(p)
}

/// Résume l'occupation du modèle actif : part GPU vs CPU (poids) et débordement.
fn format_inference_status(st: &unsloth::InferenceStatus) -> String {
    let loading = !st.loading.is_empty();
    let loaded = !st.loaded.is_empty();
    if !loaded && !loading {
        return "Aucun modèle chargé.\nUtilise « Charger le modèle sélectionné » (onglet Gestion).".to_string();
    }

    let name = st
        .model_identifier
        .as_deref()
        .or(st.active_model.as_deref())
        .unwrap_or("(inconnu)");

    let gpu = st.gpu_weights_mib.unwrap_or(0.0);
    let host = st.host_weights_mib.unwrap_or(0.0);
    let total = gpu + host;
    let (gp, cp) = if total > 0.0 {
        (gpu / total * 100.0, host / total * 100.0)
    } else {
        (0.0, 0.0)
    };

    let total_layers = st.offload_total_layers.or(st.n_layers);
    let spill = if st.overflow_layers.unwrap_or(0) > 0 {
        format!(
            "⚠ déborde sur CPU — {} couches MoE en RAM",
            st.overflow_layers.unwrap()
        )
    } else if let (Some(o), Some(t)) = (st.offloaded_layers, total_layers) {
        if o < t {
            format!("⚠ déborde sur CPU — {o}/{t} couches sur GPU")
        } else {
            "✓ 100% sur GPU".to_string()
        }
    } else if st.resident_on_gpu == Some(false) {
        "⚠ en mémoire système (CPU)".to_string()
    } else {
        String::new()
    };

    let mut s = String::new();
    if loading {
        s.push_str("⏳ Chargement en cours…\n");
    }
    s.push_str(&format!("Modèle actif : {name}\n"));
    s.push_str(&format!(
        "GPU : {:.1} GiB ({:.0}%)   •   CPU : {:.1} GiB ({:.0}%)\n",
        gpu / 1024.0,
        gp,
        host / 1024.0,
        cp
    ));
    if let (Some(o), Some(t)) = (st.offloaded_layers, total_layers) {
        s.push_str(&format!("Couches sur GPU : {o}/{t}    "));
    }
    if !spill.is_empty() {
        s.push_str(&spill);
    }
    if let Some(r) = st.resident_mib {
        s.push_str(&format!("\nMémoire résidente : {:.1} GiB", r / 1024.0));
    }
    if let Some(w) = &st.memory_warning {
        s.push_str(&format!("\n⚠ {w}"));
    }
    if let Some(c) = &st.cpu_fallback_reason {
        s.push_str(&format!("\nRepli CPU : {c}"));
    }
    s.trim_end().to_string()
}

/// État du contexte du modèle chargé : fenêtre effective / max / natif,
/// fenêtre demandée, type de KV cache, slots parallèles et moteur.
fn format_context_state(st: &unsloth::InferenceStatus) -> String {
    if st.loaded.is_empty() && st.loading.is_empty() {
        return "État du contexte : aucun modèle chargé.".to_string();
    }
    let mut s = String::new();
    let ctx = st.context_length;
    let max = st.max_context_length.or(st.native_context_length);
    match (ctx, max) {
        (Some(c), Some(m)) => s.push_str(&format!("Contexte : {c} / {m} tokens")),
        (Some(c), None) => s.push_str(&format!("Contexte : {c} tokens")),
        (None, Some(m)) => s.push_str(&format!("Contexte max : {m} tokens")),
        _ => s.push_str("Contexte : (inconnu)"),
    }
    if let Some(n) = st.native_context_length {
        if Some(n) != max {
            s.push_str(&format!("  (natif {n})"));
        }
    }
    if let Some(r) = st.requested_context_length {
        s.push_str(&format!("\nDemandé : {r} tokens"));
    }
    if let Some(kv) = st.cache_type_kv.as_deref().or(st.engine_kv_cache_dtype.as_deref()) {
        if !kv.is_empty() {
            s.push_str(&format!("\nKV cache : {kv}"));
        }
    }
    if let Some(p) = st.parallel_slots {
        s.push_str(&format!("\nSlots parallèles : {p}"));
    }
    if let Some(e) = &st.engine {
        if !e.is_empty() {
            let mut line = format!("\nMoteur : {e}");
            if let Some(pr) = &st.engine_precision {
                if !pr.is_empty() {
                    line.push_str(&format!(" · précision {pr}"));
                }
            }
            s.push_str(&line);
        }
    }
    s
}

/// Paramètres d'échantillonnage (les « tops ») du modèle chargé.
fn format_sampling(sd: &Option<unsloth::SamplingDefaults>) -> String {
    let sd = match sd {
        Some(s) => s,
        None => return "Échantillonnage (tops) : (aucun modèle chargé)".to_string(),
    };
    let mut parts = Vec::new();
    if let Some(t) = sd.temperature {
        parts.push(format!("temp {t:.2}"));
    }
    if let Some(p) = sd.top_p {
        parts.push(format!("top_p {p:.2}"));
    }
    if let Some(k) = sd.top_k {
        parts.push(format!("top_k {k:.0}"));
    }
    if let Some(m) = sd.min_p {
        parts.push(format!("min_p {m:.3}"));
    }
    if let Some(r) = sd.repetition_penalty {
        parts.push(format!("rep_pen {r:.2}"));
    }
    if let Some(pp) = sd.presence_penalty {
        parts.push(format!("pres_pen {pp:.2}"));
    }
    if parts.is_empty() {
        "Échantillonnage (tops) : (indisponible)".to_string()
    } else {
        format!("Échantillonnage (tops) : {}", parts.join("   ·   "))
    }
}

/// Compteur de tokens utilisés par la dernière requête, à partir des entrées
/// du journal `/api/inference/monitor` (prompt + génération, % du contexte).
fn format_context_usage(mon: &Option<unsloth::Monitor>) -> String {
    let mon = match mon {
        Some(m) => m,
        None => return "Contexte utilisé : journal API indisponible.".to_string(),
    };
    if mon.logging_enabled == Some(false) {
        return "Contexte utilisé : journal API désactivé côté serveur.".to_string();
    }
    let entry = match mon.latest_entry() {
        Some(e) => e,
        None => return "Contexte utilisé : aucune requête enregistrée.".to_string(),
    };
    let prompt = entry.prompt_tokens.unwrap_or(0);
    let gen = entry.completion_tokens.unwrap_or(0);
    let total = entry.total_tokens.unwrap_or(prompt + gen);
    let ctx_len = entry.context_length.or(mon.context_length);
    let mut s = format!("Dernière requête : {total} tokens (prompt {prompt} + gén. {gen})");
    if let Some(cl) = ctx_len {
        if cl > 0 {
            let frac = entry.context_usage.unwrap_or(total as f64 / cl as f64);
            s.push_str(&format!(" — {:.0}% de {cl}", frac * 100.0));
        }
    }
    if let Some(tps) = entry.tok_per_sec {
        s.push_str(&format!("\nVitesse : {tps:.1} tok/s"));
    }
    if let Some(ttft) = entry.ttft_ms {
        s.push_str(&format!(" · TTFT {ttft:.0} ms"));
    }
    if let Some(m) = &entry.model {
        if !m.is_empty() {
            s.push_str(&format!("\nModèle : {m}"));
        }
    }
    if let Some(ar) = mon.active_requests {
        if ar > 0 {
            s.push_str(&format!("\n{ar} requête(s) en cours"));
        }
    }
    s
}

/// Met à jour la barre de progression du contexte : tokens utilisés
/// (dernière requête du monitor) sur la fenêtre de contexte disponible.
fn update_context_bar(
    bar: *mut qtrs::ffi::QProgressBar,
    status: &unsloth::InferenceStatus,
    monitor: &Option<unsloth::Monitor>,
) {
    if bar.is_null() {
        return;
    }
    let entry = monitor.as_ref().and_then(|m| m.latest_entry());
    let used = entry
        .map(|e| {
            e.total_tokens
                .unwrap_or_else(|| e.prompt_tokens.unwrap_or(0) + e.completion_tokens.unwrap_or(0))
        })
        .unwrap_or(0);
    let cap = entry
        .and_then(|e| e.context_length)
        .or_else(|| monitor.as_ref().and_then(|m| m.context_length))
        .or(status.context_length)
        .unwrap_or(0);
    unsafe {
        if cap > 0 {
            qtrs::ffi::QProgressBar_setRange(bar, 0, cap as i32);
            qtrs::ffi::QProgressBar_setValue(bar, used.clamp(0, cap) as i32);
            cxx::let_cxx_string!(fmt = "%v / %m tokens");
            qtrs::ffi::QProgressBar_setFormat(bar, &fmt);
        } else {
            qtrs::ffi::QProgressBar_setRange(bar, 0, 100);
            qtrs::ffi::QProgressBar_setValue(bar, 0);
            cxx::let_cxx_string!(fmt = "n/a");
            qtrs::ffi::QProgressBar_setFormat(bar, &fmt);
        }
    }
}

/// Compacte un widget : largeur extensible, hauteur ajustée au contenu.
/// QSizePolicy : Horizontal Expanding (7), Vertical Maximum (4).
fn compact_widget(w: &dyn AsWidget) {
    unsafe {
        qtrs::ffi::QWidget_setSizePolicy(w.widget_ptr(), 7, 4);
    }
}

/// Met à jour le texte d'un QLabel via son pointeur brut (label placé dans un layout).
fn set_label_text(ptr: *mut qtrs::ffi::QLabel, text: &str) {
    if ptr.is_null() {
        return;
    }
    cxx::let_cxx_string!(c = text);
    unsafe {
        qtrs::ffi::QLabel_setText(ptr, &c);
    }
}

/// Indicateur d'état de MAJ d'un modèle : 🟧 si une MAJ est disponible, 🟩 si à
/// jour, vide si le modèle n'a pas été couvert par la vérification (pas un GGUF
/// en cache). La correspondance tolère les variantes d'identifiant
/// (`repo`, `repo:quant`, chemin local finissant par le nom du dépôt).
fn update_mark(scan: &Option<unsloth::UpdateScan>, id: &str, display: &str) -> &'static str {
    let scan = match scan {
        Some(s) => s,
        None => return "",
    };
    let idl = id.to_lowercase();
    let dl = display.to_lowercase();
    let matches = |repo: &str| {
        let r = repo.to_lowercase();
        let base = r.rsplit('/').next().unwrap_or(&r).to_string();
        idl == r
            || dl == r
            || idl.contains(&r)
            || dl.contains(&r)
            || idl.contains(&base)
            || dl.contains(&base)
    };
    if scan.updates.iter().any(|u| matches(&u.repo_id)) {
        "🟧"
    } else if scan.up_to_date.iter().any(|r| matches(r)) {
        "🟩"
    } else {
        ""
    }
}

// ---------------------------------------------------------------------------
// Build UI — TabWidget needs AsWidget children.
/// Layouts don't implement AsWidget, so we wrap each in a container Widget + set_vlayout.
// ---------------------------------------------------------------------------

fn build_ui(state: &mut GuiState, tx: mpsc::SyncSender<WorkerMsg>, shared: SharedConfig) -> TabWidget {
    let mut tabs = TabWidget::new().build();

    // === TAB 1: Gestion (config serveur, models, downloads) ===
    // Champs éditiables inline (pas de dialogue modal dont les widgets sont
    // détruits) : on garde le pointeur C++ de chaque QLineEdit pour le lire au
    // moment du clic.
    let srv_row = Widget::new().build();
    let mut srv_l = HBoxLayout::with_parent(&srv_row);
    let url_edit = LineEdit::new(state.server.borrow().as_str()).build();
    let url_ptr = AsWidget::widget_ptr(&url_edit) as *mut qtrs::ffi::QLineEdit;
    srv_l.add(url_edit);

    // Clé API (créée avant les boutons pour que son pointeur soit disponible).
    let api_row = Widget::new().build();
    let mut api_l = HBoxLayout::with_parent(&api_row);
    let api_edit = LineEdit::new(state.api_key.borrow().as_str()).build();
    api_edit.set_echo_mode(2); // 2 = Password
    let api_ptr = AsWidget::widget_ptr(&api_edit) as *mut qtrs::ffi::QLineEdit;
    api_l.add(api_edit);

    // « Tester » : lit l'adresse courante et interroge /api/version.
    let test_btn = PushButton::new("Tester").on_clicked({
        let status = Rc::clone(&state.status_label);
        move || {
            let url = read_line_edit(url_ptr).trim().to_string();
            if url.is_empty() {
                status.borrow_mut().set_text("Adresse serveur vide.");
                return;
            }
            match unsloth::get_version(&url) {
                Ok(v) => status.borrow_mut().set_text(&format!("Connecté — Unsloth Studio v{v}")),
                Err(e) => status.borrow_mut().set_text(&format!("Échec de connexion : {e}")),
            }
        }
    }).build();
    srv_l.add(test_btn);

    // « Enregistrer » : persiste, met à jour la config partagée + le worker.
    let save_btn = PushButton::new("Enregistrer").on_clicked({
        let status = Rc::clone(&state.status_label);
        let server_rc = Rc::clone(&state.server);
        let key_rc = Rc::clone(&state.api_key);
        let shared2 = Arc::clone(&shared);
        let tx2 = tx.clone();
        move || {
            let url = read_line_edit(url_ptr).trim().to_string();
            if url.is_empty() {
                status.borrow_mut().set_text("Adresse serveur vide — rien enregistré.");
                return;
            }
            let key = read_line_edit(api_ptr).trim().to_string();
            let cfg = AppConfig { server: url.clone(), api_key: key.clone() };
            save_config(&cfg);
            *shared2.lock().unwrap() = cfg;
            *server_rc.borrow_mut() = url.clone();
            *key_rc.borrow_mut() = key.clone();
            unsloth::set_api_key(if key.is_empty() { None } else { Some(key) });
            status.borrow_mut().set_text(&format!("Adresse enregistrée : {url}"));
            // Rafraîchissement immédiat avec la nouvelle adresse.
            let _ = tx2.try_send(WorkerMsg::GetVersion);
            let _ = tx2.try_send(WorkerMsg::ListModels);
            let _ = tx2.try_send(WorkerMsg::GetHardware);
        }
    }).build();
    srv_l.add(save_btn);

    // « Rafraîchir » : relance un cycle de requêtes tout de suite.
    let refresh_btn = PushButton::new("⟳ Rafraîchir").on_clicked({
        let tx2 = tx.clone();
        move || {
            let _ = tx2.try_send(WorkerMsg::GetVersion);
            let _ = tx2.try_send(WorkerMsg::ListModels);
            let _ = tx2.try_send(WorkerMsg::GetHardware);
            let _ = tx2.try_send(WorkerMsg::ListTrainRuns);
            let _ = tx2.try_send(WorkerMsg::ListCachedModels);
        }
    }).build();

    // Callbacks construits : on ajoute les lignes dans l'ordre visuel.
    state.gestion_layout.add(Label::new("Serveur Unsloth Studio (ex : http://localhost:18054)").build());
    state.gestion_layout.add(srv_row);
    state.gestion_layout.add(Label::new("Clé API (facultatif — laisser vide si non requise)").build());
    state.gestion_layout.add(api_row);
    state.gestion_layout.add(refresh_btn);

    // Ligne de statut (retour des boutons Tester/Enregistrer).
    let status_sa = ScrollArea::new().set_widget_resizable(true).build();
    status_sa.set_widget(&*state.status_label.borrow());
    state.gestion_layout.add(status_sa);

    state.gestion_layout.add(Label::new("Modèles disponibles :").build());
    state.gestion_layout.add(Label::new(
        "    🟩 à jour      🟧 mise à jour disponible (après « Vérifier les MAJ »)",
    ).build());
    let models_sa = ScrollArea::new().set_widget_resizable(true).build();
    models_sa.set_widget(&*state.models_list.borrow());
    state.gestion_layout.add(models_sa);

    // Charger / Décharger le modèle sélectionné dans la liste ci-dessus.
    let act_row = Widget::new().build();
    let mut act_l = HBoxLayout::with_parent(&act_row);
    let load_btn = PushButton::new("Charger le modèle sélectionné").on_clicked({
        let tx2 = tx.clone();
        let list = Rc::clone(&state.models_list);
        let ids = Rc::clone(&state.model_ids);
        let status = Rc::clone(&state.status_label);
        move || {
            let row = list.borrow().current_row();
            if row < 0 {
                status.borrow_mut().set_text("Sélectionne d'abord un modèle dans la liste.");
                return;
            }
            let id = ids.borrow().get(row as usize).cloned();
            match id {
                Some(id) => {
                    status.borrow_mut().set_text(&format!("Chargement de {id}…"));
                    let _ = tx2.try_send(WorkerMsg::LoadModel { model_path: id });
                    let _ = tx2.try_send(WorkerMsg::GetInferenceStatus);
                }
                None => status.borrow_mut().set_text("Modèle introuvable à cette ligne."),
            }
        }
    }).build();
    act_l.add(load_btn);
    let unload_btn = PushButton::new("Décharger le modèle sélectionné").on_clicked({
        let tx2 = tx.clone();
        let list = Rc::clone(&state.models_list);
        let ids = Rc::clone(&state.model_ids);
        let status = Rc::clone(&state.status_label);
        move || {
            let row = list.borrow().current_row();
            if row < 0 {
                status.borrow_mut().set_text("Sélectionne d'abord un modèle dans la liste.");
                return;
            }
            let id = ids.borrow().get(row as usize).cloned();
            match id {
                Some(id) => {
                    status.borrow_mut().set_text(&format!("Déchargement de {id}…"));
                    let _ = tx2.try_send(WorkerMsg::UnloadModel { model_path: id });
                    let _ = tx2.try_send(WorkerMsg::GetInferenceStatus);
                }
                None => status.borrow_mut().set_text("Modèle introuvable à cette ligne."),
            }
        }
    }).build();
    act_l.add(unload_btn);
    state.gestion_layout.add(act_row);
    state.row_layouts.push(act_l);

    // Ligne « mises à jour » : vérifie le cache GGUF puis re-télécharge in-place.
    let upd_row = Widget::new().build();
    let mut upd_l = HBoxLayout::with_parent(&upd_row);

    let check_upd_btn = PushButton::new("🔄 Vérifier les MAJ").on_clicked({
        let tx2 = tx.clone();
        let status = Rc::clone(&state.status_label);
        move || {
            status.borrow_mut().set_text("Recherche de mises à jour parmi les modèles locaux…");
            let _ = tx2.try_send(WorkerMsg::CheckModelUpdates);
        }
    }).build();
    upd_l.add(check_upd_btn);

    let install_upd_btn = PushButton::new("⬆ Installer les MAJ").on_clicked({
        let tx2 = tx.clone();
        let status = Rc::clone(&state.status_label);
        let pending = Rc::clone(&state.pending_updates);
        move || {
            let updates = pending.borrow().clone();
            if updates.is_empty() {
                status.borrow_mut().set_text(
                    "Aucune mise à jour en attente — lance d'abord « Vérifier les MAJ ».",
                );
                return;
            }
            status.borrow_mut().set_text(&format!(
                "Installation de {} mise(s) à jour… (re-téléchargement en cours)",
                updates.len()
            ));
            let _ = tx2.try_send(WorkerMsg::InstallUpdates { updates });
        }
    }).build();
    upd_l.add(install_upd_btn);

    state.gestion_layout.add(upd_row);
    state.row_layouts.push(upd_l);

    // Section safetensors : liste des snapshots non-GGUF en cache + re-téléchargement.
    state.gestion_layout.add(Label::new("Modèles safetensors / non-GGUF en cache :").build());
    let st_sa = ScrollArea::new().set_widget_resizable(true).build();
    st_sa.set_widget(&*state.safetensors_list.borrow());
    state.gestion_layout.add(st_sa);

    let st_row = Widget::new().build();
    let mut st_l = HBoxLayout::with_parent(&st_row);
    st_l.add(PushButton::new("⟳ Lister").on_clicked({
        let tx2 = tx.clone();
        let status = Rc::clone(&state.status_label);
        move || {
            status.borrow_mut().set_text("Lecture des modèles safetensors en cache…");
            let _ = tx2.try_send(WorkerMsg::ListCachedModels);
        }
    }).build());
    st_l.add(PushButton::new("⬇ Re-télécharger (safetensors)").on_clicked({
        let tx2 = tx.clone();
        let list = Rc::clone(&state.safetensors_list);
        let ids = Rc::clone(&state.safetensors_ids);
        let status = Rc::clone(&state.status_label);
        move || {
            let row = list.borrow().current_row();
            if row < 0 {
                status
                    .borrow_mut()
                    .set_text("Sélectionne d'abord un modèle safetensors dans la liste.");
                return;
            }
            match ids.borrow().get(row as usize).cloned() {
                Some(id) => {
                    status
                        .borrow_mut()
                        .set_text(&format!("Re-téléchargement de {id}…"));
                    let _ = tx2.try_send(WorkerMsg::RedownloadSafetensors { repo_id: id });
                }
                None => status.borrow_mut().set_text("Modèle introuvable à cette ligne."),
            }
        }
    }).build());
    state.gestion_layout.add(st_row);
    state.row_layouts.push(st_l);

    state.gestion_layout.add(Label::new("Modèles chargés :").build());
    let loaded_sa = ScrollArea::new().set_widget_resizable(true).build();
    loaded_sa.set_widget(&*state.loaded_list.borrow());
    state.gestion_layout.add(loaded_sa);

    // Garde les layouts de ligne en vie (sinon QLayout détruit au return).
    state.row_layouts.push(srv_l);
    state.row_layouts.push(api_l);

    // Wrap layout in container widget (layouts don't implement AsWidget)
    let mut gestion_widget = Widget::new().build();
    gestion_widget.set_vlayout(state.gestion_layout.layout_ptr() as *mut _);
    tabs.add_tab(Box::new(gestion_widget), "Gestion");

    // === TAB 2: Moniteur — cartes groupées (GroupBox) ===
    state.moniteur_layout.set_spacing(6);
    state.moniteur_layout.set_contents_margins(10, 10, 10, 10);

    // Carte : Matériel
    let g_hw = GroupBox::new("Matériel").build();
    compact_widget(&g_hw);
    let mut l_hw = VBoxLayout::with_parent(&g_hw);
    l_hw.set_spacing(6);
    let hw_label = Label::new("Chargement...").build();
    state
        .hardware_label_ptr
        .set(AsWidget::widget_ptr(&hw_label) as *mut qtrs::ffi::QLabel);
    l_hw.add(hw_label);
    state.moniteur_group_layouts.push(l_hw);
    state.moniteur_layout.add(g_hw);

    // Carte : Modèle actif (occupation GPU / CPU)
    let g_model = GroupBox::new("Modèle actif — occupation GPU / CPU").build();
    compact_widget(&g_model);
    let mut l_model = VBoxLayout::with_parent(&g_model);
    l_model.set_spacing(6);
    let model_label = Label::new("Aucun modèle chargé.").build();
    state
        .model_status_ptr
        .set(AsWidget::widget_ptr(&model_label) as *mut qtrs::ffi::QLabel);
    l_model.add(model_label);
    state.moniteur_group_layouts.push(l_model);
    state.moniteur_layout.add(g_model);

    // Carte : Contexte, KV cache, utilisation + barre de progression
    let g_ctx = GroupBox::new("Contexte & KV cache").build();
    compact_widget(&g_ctx);
    let mut l_ctx = VBoxLayout::with_parent(&g_ctx);
    l_ctx.set_spacing(8);
    let ctx_label = Label::new("État du contexte : —").build();
    state
        .context_ptr
        .set(AsWidget::widget_ptr(&ctx_label) as *mut qtrs::ffi::QLabel);
    l_ctx.add(ctx_label);
    l_ctx.add(Label::new("Utilisation du contexte :").build());
    let bar = ProgressBar::new().range(0, 100).value(0).format("—").build();
    state
        .context_bar_ptr
        .set(AsWidget::widget_ptr(&bar) as *mut qtrs::ffi::QProgressBar);
    l_ctx.add(bar);
    let usage_label = Label::new("Contexte utilisé : —").build();
    state
        .usage_ptr
        .set(AsWidget::widget_ptr(&usage_label) as *mut qtrs::ffi::QLabel);
    l_ctx.add(usage_label);
    state.moniteur_group_layouts.push(l_ctx);
    state.moniteur_layout.add(g_ctx);

    // Carte : Échantillonnage (les « tops »)
    let g_smp = GroupBox::new("Échantillonnage (temps, top_p, top_k, min_p)").build();
    compact_widget(&g_smp);
    let mut l_smp = VBoxLayout::with_parent(&g_smp);
    l_smp.set_spacing(6);
    let smp_label = Label::new("Échantillonnage (tops) : —").build();
    state
        .sampling_ptr
        .set(AsWidget::widget_ptr(&smp_label) as *mut qtrs::ffi::QLabel);
    l_smp.add(smp_label);
    state.moniteur_group_layouts.push(l_smp);
    state.moniteur_layout.add(g_smp);

    // Pousse les cartes vers le haut au lieu de les étirer sur toute la hauteur.
    state
        .moniteur_layout
        .add_spacer(Spacer::new(0, 0, qtrs::spacer::MINIMUM, qtrs::spacer::EXPANDING));

    let mut moniteur_widget = Widget::new().build();
    moniteur_widget.set_vlayout(state.moniteur_layout.layout_ptr() as *mut _);
    moniteur_widget.set_style_sheet(
        "QGroupBox { border: 1px solid rgba(128,128,128,0.35); border-radius: 8px; \
         margin-top: 14px; padding: 10px 12px; font-weight: 600; } \
         QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; } \
         QLabel { font-weight: normal; font-size: 13px; } \
         QScrollArea, QScrollArea > QWidget#qt_scrollarea_viewport, \
         QScrollArea > QWidget > QWidget { border: none; background: transparent; } \
         QProgressBar { border: 1px solid rgba(128,128,128,0.45); border-radius: 6px; \
         text-align: center; min-height: 18px; background: rgba(128,128,128,0.10); } \
         QProgressBar::chunk { background-color: #2f81f7; }",
    );
    tabs.add_tab(Box::new(moniteur_widget), "Moniteur");

    // === TAB 3: Fine-tuning + Chat ===
    state.finetune_layout.add(Label::new("Jobs de fine-tuning :").build());
    let train_sa = ScrollArea::new().set_widget_resizable(true).build();
    train_sa.set_widget(&*state.train_list.borrow());
    state.finetune_layout.add(train_sa);
    state.finetune_layout.add(PushButton::new("+ Nouveau job").on_clicked({
        move || {
            show_train_dialog();
        }
    }).build());
    state.finetune_layout.add(Label::new("Chat (OpenAI-compatible) :").build());

    // Chat input row: container Widget + HBoxLayout (kept alive via row_layouts)
    let chat_row_container = Widget::new().build();
    let mut chat_input_layout = HBoxLayout::with_parent(&chat_row_container);
    chat_input_layout.add(LineEdit::new("").build());
    chat_input_layout.add(PushButton::new("Envoyer").on_clicked({
        move || {}
    }).build());
    state.finetune_layout.add(chat_row_container);
    state.row_layouts.push(chat_input_layout);

    let chat_sa = ScrollArea::new().set_widget_resizable(true).build();
    chat_sa.set_widget(&*state.chat_output.borrow());
    state.finetune_layout.add(chat_sa);

    let mut finetune_widget = Widget::new().build();
    finetune_widget.set_vlayout(state.finetune_layout.layout_ptr() as *mut _);
    tabs.add_tab(Box::new(finetune_widget), "Fine-tuning");

    tabs
}

fn show_train_dialog() {
    let _dialog = Dialog::new()
        .title("Nouveau job de fine-tuning")
        .modal(true)
        .size(450, 300)
        .build(|layout| {
            layout.add(Label::new("Modèle source :").build());
            layout.add(LineEdit::new("").build());
            layout.add(Label::new("Dataset :").build());
            layout.add(LineEdit::new("").build());
            layout.add(Label::new("Paramètres (JSON) :").build());
            layout.add(LineEdit::new(r#"{"n_epochs": 3, "learning_rate": 1e-5}"#).read_only(true).build());
            layout.add(PushButton::new("Démarrer").on_clicked(|| {}).build());
        });
    _dialog.show();
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    // Application::new() DOIT être appelé AVANT toute construction de widget.
    let app = Application::new();
    app.set_desktop_file_name("unsloth-manager-qt");

    let cfg = load_config();
    unsloth::set_api_key(if cfg.api_key.is_empty() { None } else { Some(cfg.api_key.clone()) });

    // Channel pairs: UI→worker (tx_worker/rx_worker) and worker→UI (tx_ui/rx_ui)
    let (tx_worker, rx_worker) = mpsc::sync_channel::<WorkerMsg>(10);
    let (tx_ui, rx_ui) = mpsc::channel::<UiMsg>();

    // Config partagée : l'UI peut changer l'adresse/la clé à chaud.
    let shared: SharedConfig = Arc::new(Mutex::new(cfg.clone()));

    // Shared state — Rc so it can be cloned into closures safely
    let mut gui = GuiState::new(&cfg);

    // Worker thread — lit la config partagée à chaque requête ; renvoie via tx_ui.
    let shared_worker = Arc::clone(&shared);
    let tx_ui_worker = tx_ui.clone();
    std::thread::spawn(move || worker_loop(shared_worker, rx_worker, tx_ui_worker));

    let window = MainWindow::new()
        .window_title("Unsloth Studio Manager")
        .size(900, 650)
        .build();
    window.show();

    let tabs = build_ui(&mut gui, tx_worker.clone(), Arc::clone(&shared));
    window.set_central_widget(&tabs);

    // Premier chargement de la liste safetensors (non-GGUF) en cache.
    let _ = tx_worker.try_send(WorkerMsg::ListCachedModels);

    // Timer for periodic polling — sends WorkerMsg::ListModels + GetHardware every 2s
    let tx_poll = tx_worker.clone();
    let _timer = Timer::new(2000).on_timeout(move || {
        let _ = tx_poll.try_send(WorkerMsg::GetVersion);
        let _ = tx_poll.try_send(WorkerMsg::ListModels);
        let _ = tx_poll.try_send(WorkerMsg::GetInferenceStatus);
        let _ = tx_poll.try_send(WorkerMsg::GetHardware);
        let _ = tx_poll.try_send(WorkerMsg::ListDownloads);
        let _ = tx_poll.try_send(WorkerMsg::ListTrainRuns);
    }).build();

    // Pump worker→UI messages into the widgets. Declared in `main` (not in a
    // block) so it lives until `app.exec()` returns; the receiver is pumped
    // from inside the Qt event loop, never in a blocking loop before it.
    let handles = gui.handles();
    let _pump = Timer::new(100).on_timeout(move || {
        while let Ok(msg) = rx_ui.try_recv() {
            handle_ui_msg(&handles, msg);
        }
    }).build();

    // Enter the Qt event loop — required, the window only renders inside it.
    app.exec();
}

fn handle_ui_msg(h: &UiHandles, msg: UiMsg) {
    match msg {
        UiMsg::ServerVersion(v) => {
            // Ne réécrit le statut que si la version change : sinon le timer (2 s)
            // écraserait les messages transitoires (résultat de recherche de MAJ…).
            let mut last = h.last_version.borrow_mut();
            if *last != v {
                *last = v.clone();
                h.status_label
                    .borrow_mut()
                    .set_text(&format!("Connecté — Unsloth Studio v{v}"));
            }
        }
        UiMsg::ModelsRefreshed(models) => {
            // Le timer recharge la liste toutes les 2 s ; sans ça, clear()
            // réinitialise la sélection et le modèle se « désélectionne » seul.
            // On mémorise la sélection par identifiant puis on la restaure.
            let selected_id = {
                let row = h.models_list.borrow().current_row();
                if row >= 0 {
                    h.model_ids.borrow().get(row as usize).cloned()
                } else {
                    None
                }
            };
            // Scan de MAJ mémorisé (None tant que la vérification n'a pas tourné).
            let scan = h.update_scan.borrow().clone();
            {
                let list = h.models_list.borrow_mut();
                list.clear();
                for m in &models {
                    let status = if m.loaded() { "✓ Chargé" } else { "○ Déchargé" };
                    let mark = update_mark(&scan, &m.id, m.display());
                    let prefix = if mark.is_empty() {
                        "    ".to_string()
                    } else {
                        format!("{mark} ")
                    };
                    list.add_item(&format!("{prefix}{} {}", m.display(), status));
                }
            }
            // Garde les identifiants dans l'ordre de la liste (pour Charger/Décharger).
            let new_ids: Vec<String> = models.iter().map(|m| m.id.clone()).collect();
            *h.model_ids.borrow_mut() = new_ids.clone();
            // Restaure la sélection si le modèle est toujours présent.
            if let Some(sel) = selected_id {
                if let Some(pos) = new_ids.iter().position(|id| *id == sel) {
                    h.models_list.borrow().set_current_row(pos as i32);
                }
            }
            // Alimente aussi la liste « Modèles chargés ».
            let loaded = h.loaded_list.borrow_mut();
            loaded.clear();
            for m in models.iter().filter(|m| m.loaded()) {
                loaded.add_item(&format!("{} [{}]", m.display(), m.quant.as_deref().unwrap_or("?")));
            }
        }
        UiMsg::LoadedModelsRefreshed(models) => {
            let list = h.loaded_list.borrow_mut();
            list.clear();
            for m in &models {
                list.add_item(&format!(
                    "{} ({:.1} GiB VRAM / {:.1} GiB RAM)",
                    m.display_name,
                    m.gpu_weights_mib / 1024.0,
                    m.host_weights_mib / 1024.0
                ));
            }
        }
        UiMsg::HardwareRefreshed(hw) => {
            let text = format!(
                "GPU: {} × {:.0} GiB | CPU: {} cœurs | RAM: {:.1}/{} GiB",
                hw.gpu_count.unwrap_or(0),
                hw.gpu_memory_total_mib.unwrap_or(0.0) / 1024.0,
                hw.cpu_cores.unwrap_or(0),
                hw.ram_used_mib.unwrap_or(0.0) / 1024.0,
                hw.ram_total_mib.unwrap_or(0.0) / 1024.0,
            );
            set_label_text(h.hardware_label_ptr.get(), &text);
        }
        UiMsg::InferenceStatus { status, sampling, monitor } => {
            set_label_text(h.model_status_ptr.get(), &format_inference_status(&status));
            set_label_text(h.context_ptr.get(), &format_context_state(&status));
            set_label_text(h.sampling_ptr.get(), &format_sampling(&sampling));
            set_label_text(h.usage_ptr.get(), &format_context_usage(&monitor));
            update_context_bar(h.context_bar_ptr.get(), &status, &monitor);
        }
        UiMsg::LoadProgress { progress, .. } => {
            println!("Chargement : {} ({})", fmt_progress(progress.progress), progress.state);
        }
        UiMsg::LoadError(e) => {
            eprintln!("Erreur chargement : {}", e);
        }
        UiMsg::UnloadError(e) => {
            eprintln!("Erreur déchargement : {}", e);
        }
        UiMsg::DownloadStarted(repo_id) => {
            println!("Téléchargement démarré : {}", repo_id);
        }
        UiMsg::DownloadsRefreshed(downloads) => {
            for d in &downloads {
                println!("Download: {} - {} ({})", d.repo_id, d.state, fmt_progress(d.progress));
            }
        }
        UiMsg::ModelUpdatesFound(scan) => {
            // Mémorise le scan complet (indicateurs 🟩/🟧 dans la liste) et la
            // liste des MAJ pour le bouton « Installer ».
            *h.pending_updates.borrow_mut() = scan.updates.clone();
            *h.update_scan.borrow_mut() = Some(scan.clone());
            if scan.updates.is_empty() {
                h.status_label.borrow_mut().set_text(&format!(
                    "✓ Tous les modèles GGUF locaux sont à jour ({} vérifié(s)).",
                    scan.up_to_date.len()
                ));
            } else {
                let mut s = format!(
                    "{} mise(s) à jour disponible(s) ({} à jour) :\n",
                    scan.updates.len(),
                    scan.up_to_date.len()
                );
                for u in &scan.updates {
                    s.push_str(&format!("• {}\n", u.describe()));
                }
                s.push_str("\nClique « ⬆ Installer les MAJ » pour re-télécharger.");
                h.status_label.borrow_mut().set_text(&s);
            }
        }
        UiMsg::UpdateCheckError(e) => {
            h.status_label
                .borrow_mut()
                .set_text(&format!("Échec de la vérification des MAJ : {e}"));
        }
        UiMsg::UpdateReport { ok, fail, errors } => {
            let mut s = format!("MAJ terminée : {ok} réussi(s), {fail} échec(s).");
            for e in &errors {
                s.push_str(&format!("\n✗ {e}"));
            }
            h.status_label.borrow_mut().set_text(&s);
            if ok > 0 {
                h.pending_updates.borrow_mut().clear();
            }
        }
        UiMsg::CachedModelsRefreshed(models) => {
            {
                let list = h.safetensors_list.borrow_mut();
                list.clear();
                for m in &models {
                    let tag = if m.partial { " ⏳ incomplet" } else { "" };
                    list.add_item(&format!("{}{}", m.display(), tag));
                }
            }
            *h.safetensors_ids.borrow_mut() =
                models.iter().map(|m| m.repo_id.clone()).collect();
            h.status_label.borrow_mut().set_text(&format!(
                "{} modèle(s) safetensors/non-GGUF en cache.",
                models.len()
            ));
        }
        UiMsg::RedownloadReport { repo_id, ok, error } => {
            let msg = if ok {
                format!("⬇ Re-téléchargement lancé pour {repo_id}.")
            } else {
                format!("✗ Échec du re-téléchargement de {repo_id} : {}", error.unwrap_or_default())
            };
            h.status_label.borrow_mut().set_text(&msg);
        }
        UiMsg::TrainRunsRefreshed(runs) => {
            let list = h.train_list.borrow_mut();
            list.clear();
            for r in &runs {
                list.add_item(&format!(
                    "[{}] {} - Dataset: {} ({:.0}%)",
                    r.status, r.id, r.model, r.progress() * 100.0
                ));
            }
        }
        UiMsg::TrainStatus { status, .. } => {
            println!("Train status: {}", serde_json::to_string(&status).unwrap_or_default());
        }
        UiMsg::ChatResponse(response) => {
            let data: serde_json::Value = serde_json::from_str(&response).unwrap_or_default();
            if let Some(content) = data.get("choices")
                .and_then(|v| v.get(0))
                .and_then(|v| v.get("message"))
                .and_then(|v| v.get("content"))
                .and_then(|v| v.as_str()) {
                println!("Chat response: {}", content.chars().take(200).collect::<String>());
            }
        }
        UiMsg::ChatError(e) => {
            eprintln!("Chat error: {}", e);
        }
        UiMsg::ConfigUpdated(cfg) => {
            let server = cfg.server.clone();
            let key = cfg.api_key.clone();
            *h.server.borrow_mut() = server;
            *h.api_key.borrow_mut() = key;
            save_config(&cfg);
            unsloth::set_api_key(if cfg.api_key.is_empty() { None } else { Some(cfg.api_key) });
        }
    }
}
