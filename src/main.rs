//! Unsloth Studio Manager — Qt6 GUI for managing models, monitoring VRAM, and launching fine-tuning jobs.
//!
//! Same architecture as ollama-manager-qt: Rust 2021 + qtrs + ureq HTTP client.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::mpsc;

use qtrs::{
    Application, Dialog, Label, LineEdit, ListWidget, PlainTextEdit, PushButton, TabWidget,
    MainWindow, VBoxLayout, HBoxLayout, Widget, ScrollArea, Timer,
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
    ConfigUpdated(AppConfig),
}

/// Messages envoyées du thread UI vers le thread worker.
#[derive(Debug)]
enum WorkerMsg {
    GetVersion,
    ListModels,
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
    train_list: Rc<RefCell<ListWidget>>,
    chat_output: Rc<RefCell<PlainTextEdit>>,
    // Layouts kept alive (rule 13)
    gestion_layout: VBoxLayout,
    moniteur_layout: VBoxLayout,
    finetune_layout: VBoxLayout,
}

impl GuiState {
    fn new(cfg: &AppConfig) -> Self {
        Self {
            server: Rc::new(RefCell::new(cfg.server.clone())),
            api_key: Rc::new(RefCell::new(cfg.api_key.clone())),
            models_list: Rc::new(RefCell::new(ListWidget::new().build())),
            loaded_list: Rc::new(RefCell::new(ListWidget::new().build())),
            hardware_label: Rc::new(RefCell::new(Label::new("Chargement...").build())),
            train_list: Rc::new(RefCell::new(ListWidget::new().build())),
            chat_output: Rc::new(RefCell::new(PlainTextEdit::new().build())),
            gestion_layout: VBoxLayout::new(),
            moniteur_layout: VBoxLayout::new(),
            finetune_layout: VBoxLayout::new(),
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
    train_list: Rc<RefCell<ListWidget>>,
    chat_output: Rc<RefCell<PlainTextEdit>>,
}

// ---------------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------------

fn worker_loop(cfg: AppConfig, rx: mpsc::Receiver<WorkerMsg>, tx: mpsc::Sender<UiMsg>) {
    loop {
        let msg = match rx.recv() {
            Ok(m) => m,
            Err(_) => break,
        };

        let result = match msg {
            WorkerMsg::GetVersion => unsloth::get_version(&cfg.server).map(UiMsg::ServerVersion),
            WorkerMsg::ListModels => unsloth::list_models(&cfg.server).map(UiMsg::ModelsRefreshed),
            WorkerMsg::LoadModel { model_path } => unsloth::load_model(&cfg.server, &model_path)
                .map(|_| UiMsg::LoadProgress { model_path, progress: unsloth::LoadProgress { state: "loaded".into(), progress: 1.0, message: None } }),
            WorkerMsg::UnloadModel { model_path } => unsloth::unload_model(&cfg.server, &model_path)
                .map(|_| UiMsg::LoadProgress { model_path, progress: unsloth::LoadProgress { state: "unloaded".into(), progress: 1.0, message: None } }),
            WorkerMsg::GetHardware => unsloth::get_hardware(&cfg.server).map(UiMsg::HardwareRefreshed),
            WorkerMsg::ListTrainRuns => unsloth::list_training_runs(&cfg.server).map(UiMsg::TrainRunsRefreshed),
            WorkerMsg::StopTraining { run_id } => unsloth::stop_training(&cfg.server, &run_id)
                .map(|_| UiMsg::TrainRunsRefreshed(Vec::new())),
            WorkerMsg::GetTrainStatus { run_id } => unsloth::get_training_status(&cfg.server, &run_id)
                .map(|v| UiMsg::TrainStatus { run_id, status: v }),
            WorkerMsg::DownloadModel { repo_id } => unsloth::download_model(&cfg.server, &repo_id)
                .map(|_| UiMsg::DownloadsRefreshed(Vec::new())),
            WorkerMsg::ListDownloads => unsloth::get_active_downloads(&cfg.server).map(UiMsg::DownloadsRefreshed),
            WorkerMsg::Chat { model, messages } => unsloth::chat_completion(&cfg.server, &model, &messages)
                .map(|r| UiMsg::ChatResponse(serde_json::to_string(&r).unwrap_or_default())),
            WorkerMsg::StartTraining { params } => unsloth::start_training(&cfg.server, &params)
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

// ---------------------------------------------------------------------------
// Build UI — TabWidget needs AsWidget children.
/// Layouts don't implement AsWidget, so we wrap each in a container Widget + set_vlayout.
// ---------------------------------------------------------------------------

fn build_ui(state: &mut GuiState) -> TabWidget {
    let mut tabs = TabWidget::new().build();

    // === TAB 1: Gestion (Models + Downloads) ===
    state.gestion_layout.add(Label::new("Serveur :").build());
    state.gestion_layout.add(LineEdit::new(state.server.borrow().as_str()).read_only(true).build());
    state.gestion_layout.add(PushButton::new("⟳ Rafraîchir").on_clicked({
        move || { /* periodic poll sends messages via timer */ }
    }).build());
    state.gestion_layout.add(Label::new("Modèles disponibles :").build());
    let models_sa = ScrollArea::new().set_widget_resizable(true).build();
    models_sa.set_widget(&*state.models_list.borrow());
    state.gestion_layout.add(models_sa);
    state.gestion_layout.add(Label::new("Modèles chargés :").build());
    let loaded_sa = ScrollArea::new().set_widget_resizable(true).build();
    loaded_sa.set_widget(&*state.loaded_list.borrow());
    state.gestion_layout.add(loaded_sa);
    state.gestion_layout.add(PushButton::new("⚙ Config serveur").on_clicked({
        let server = state.server.clone();
        let api_key = state.api_key.clone();
        move || {
            show_config_dialog(&AppConfig {
                server: server.borrow().clone(),
                api_key: api_key.borrow().clone(),
            });
        }
    }).build());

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

    // Chat input row: container Widget + HBoxLayout (nested layout pattern)
    let mut chat_row_container = Widget::new().build();
    let mut chat_input_layout = HBoxLayout::new();
    chat_input_layout.add(LineEdit::new("").build());
    chat_input_layout.add(PushButton::new("Envoyer").on_clicked({
        move || {}
    }).build());
    chat_row_container.set_hlayout(chat_input_layout.layout_ptr() as *mut _);
    state.finetune_layout.add(chat_row_container);

    let chat_sa = ScrollArea::new().set_widget_resizable(true).build();
    chat_sa.set_widget(&*state.chat_output.borrow());
    state.finetune_layout.add(chat_sa);

    let mut finetune_widget = Widget::new().build();
    finetune_widget.set_vlayout(state.finetune_layout.layout_ptr() as *mut _);
    tabs.add_tab(Box::new(finetune_widget), "Fine-tuning");

    tabs
}

fn show_config_dialog(cfg: &AppConfig) {
    let _dialog = Dialog::new()
        .title("Configuration serveur")
        .modal(true)
        .size(450, 200)
        .build(|layout| {
            layout.add(Label::new(format!("Serveur actuel : {}", cfg.server)).build());
            layout.add(Label::new("Nouveau serveur (ex: http://192.168.122.1:18054)").build());
            layout.add(LineEdit::new("").build());
            layout.add(Label::new("Clé API (sk-uns...)").build());
            layout.add(LineEdit::new("").build());
            layout.add(PushButton::new("Sauver").on_clicked(|| {}).build());
        });
    _dialog.show();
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

    // Shared state — Rc so it can be cloned into closures safely
    let mut gui = GuiState::new(&cfg);

    // Worker thread — cfg is moved in here; worker receives via rx_worker and
    // reports back through tx_ui, pumped into the widgets by the UI timer below.
    let worker_cfg = cfg.clone();
    let tx_ui_worker = tx_ui.clone();
    std::thread::spawn(move || worker_loop(worker_cfg, rx_worker, tx_ui_worker));

    let window = MainWindow::new()
        .window_title("Unsloth Studio Manager")
        .size(900, 650)
        .build();
    window.show();

    let tabs = build_ui(&mut gui);
    window.set_central_widget(&tabs);

    // Timer for periodic polling — sends WorkerMsg::ListModels + GetHardware every 2s
    let tx_poll = tx_worker.clone();
    let _timer = Timer::new(2000).on_timeout(move || {
        let _ = tx_poll.try_send(WorkerMsg::GetVersion);
        let _ = tx_poll.try_send(WorkerMsg::ListModels);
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
            println!("Unsloth Studio v{}", v);
        }
        UiMsg::ModelsRefreshed(models) => {
            let list = h.models_list.borrow_mut();
            list.clear();
            for m in &models {
                let status = if m.is_loaded.unwrap_or(false) || m.status.as_deref() == Some("loaded") {
                    "✓ Chargé"
                } else if m.status.as_deref() == Some("unloaded") {
                    "○ Déchargé"
                } else {
                    "—"
                };
                let name = m.display_name.as_ref().unwrap_or(&m.name);
                list.add_item(&format!("{} {}", name, status));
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
                    r.status, r.id, r.model, r.progress * 100.0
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
