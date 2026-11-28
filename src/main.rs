//! Unsloth Studio Manager — Qt6 GUI for managing models, monitoring VRAM, and launching fine-tuning jobs.
//!
//! Same architecture as ollama-manager-qt: Rust 2021 + qtrs + ureq HTTP client.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{mpsc, Arc, Mutex};

use qtrs::{
    Application, Dialog, Label, LineEdit, ListWidget, PlainTextEdit, PushButton, TabWidget,
    MainWindow, VBoxLayout, HBoxLayout, Widget, ScrollArea, Timer, AsWidget,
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
    let mut server = "http://192.168.122.1:18054".to_string();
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
    TrainRunsRefreshed(Vec<unsloth::TrainRun>),
    TrainStatus { run_id: String, status: serde_json::Value },
    ChatResponse(String),
    ChatError(String),
    InferenceStatus(unsloth::InferenceStatus),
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
    hardware_label: Rc<RefCell<Label>>,
    status_label: Rc<RefCell<Label>>,
    model_status_label: Rc<RefCell<Label>>,
    model_ids: Rc<RefCell<Vec<String>>>,
    train_list: Rc<RefCell<ListWidget>>,
    chat_output: Rc<RefCell<PlainTextEdit>>,
    // Layouts kept alive (rule 13)
    gestion_layout: VBoxLayout,
    moniteur_layout: VBoxLayout,
    finetune_layout: VBoxLayout,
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
            hardware_label: Rc::new(RefCell::new(Label::new("Chargement...").build())),
            status_label: Rc::new(RefCell::new(Label::new("Prêt.").build())),
            model_status_label: Rc::new(RefCell::new(Label::new("Aucun modèle chargé.").build())),
            model_ids: Rc::new(RefCell::new(Vec::new())),
            train_list: Rc::new(RefCell::new(ListWidget::new().build())),
            chat_output: Rc::new(RefCell::new(PlainTextEdit::new().build())),
            gestion_layout: VBoxLayout::new(),
            moniteur_layout: VBoxLayout::new(),
            finetune_layout: VBoxLayout::new(),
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
            hardware_label: Rc::clone(&self.hardware_label),
            status_label: Rc::clone(&self.status_label),
            model_status_label: Rc::clone(&self.model_status_label),
            model_ids: Rc::clone(&self.model_ids),
            train_list: Rc::clone(&self.train_list),
            chat_output: Rc::clone(&self.chat_output),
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
    hardware_label: Rc<RefCell<Label>>,
    status_label: Rc<RefCell<Label>>,
    model_status_label: Rc<RefCell<Label>>,
    model_ids: Rc<RefCell<Vec<String>>>,
    train_list: Rc<RefCell<ListWidget>>,
    chat_output: Rc<RefCell<PlainTextEdit>>,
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
            WorkerMsg::GetInferenceStatus => unsloth::get_inference_status(&server).map(UiMsg::InferenceStatus),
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
        }
    }).build();

    // Callbacks construits : on ajoute les lignes dans l'ordre visuel.
    state.gestion_layout.add(Label::new("Serveur Unsloth Studio (ex : http://192.168.122.1:18054)").build());
    state.gestion_layout.add(srv_row);
    state.gestion_layout.add(Label::new("Clé API (facultatif — laisser vide si non requise)").build());
    state.gestion_layout.add(api_row);
    state.gestion_layout.add(refresh_btn);

    // Ligne de statut (retour des boutons Tester/Enregistrer).
    let status_sa = ScrollArea::new().set_widget_resizable(true).build();
    status_sa.set_widget(&*state.status_label.borrow());
    state.gestion_layout.add(status_sa);

    state.gestion_layout.add(Label::new("Modèles disponibles :").build());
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

    // === TAB 2: Moniteur (Hardware + Load Progress) ===
    state.moniteur_layout.add(Label::new("Matériel GPU :").build());
    // Label vivant (mis à jour par la pompe UI) : on le garde dans GuiState et
    // on l'insère via un ScrollArea, comme les listes, pour que Qt le possède
    // tout en conservant notre handle Rc<RefCell<Label>>.
    let hw_sa = ScrollArea::new().set_widget_resizable(true).build();
    hw_sa.set_widget(&*state.hardware_label.borrow());
    state.moniteur_layout.add(hw_sa);

    // Occupation GPU/CPU du modèle actif (comme Ollama : débordement CPU).
    state.moniteur_layout
        .add(Label::new("Modèle actif — occupation GPU / CPU :").build());
    let ms_sa = ScrollArea::new().set_widget_resizable(true).build();
    ms_sa.set_widget(&*state.model_status_label.borrow());
    state.moniteur_layout.add(ms_sa);

    state.moniteur_layout.add(Label::new("Progression chargement :").build());

    let mut moniteur_widget = Widget::new().build();
    moniteur_widget.set_vlayout(state.moniteur_layout.layout_ptr() as *mut _);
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
            h.status_label
                .borrow_mut()
                .set_text(&format!("Connecté — Unsloth Studio v{v}"));
        }
        UiMsg::ModelsRefreshed(models) => {
            {
                let list = h.models_list.borrow_mut();
                list.clear();
                for m in &models {
                    let status = if m.loaded() { "✓ Chargé" } else { "○ Déchargé" };
                    list.add_item(&format!("{} {}", m.display(), status));
                }
            }
            // Garde les identifiants dans l'ordre de la liste (pour Charger/Décharger).
            *h.model_ids.borrow_mut() = models.iter().map(|m| m.id.clone()).collect();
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
            h.hardware_label.borrow_mut().set_text(&text);
        }
        UiMsg::InferenceStatus(st) => {
            h.model_status_label
                .borrow_mut()
                .set_text(&format_inference_status(&st));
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
