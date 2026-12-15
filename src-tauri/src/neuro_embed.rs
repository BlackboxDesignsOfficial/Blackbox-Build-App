//! Optional embeddings for the Coding Agent's recall: any OpenAI-compatible
//! /embeddings endpoint (Ollama, LM Studio, llama.cpp server, OpenAI, ...).
//! Called from Rust so the webview's CSP never blocks it. The pipeline works
//! without it (BM25 + graph); the generative side stays the Grok Build CLI.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct EmbedItem {
    embedding: Vec<f32>,
    #[serde(default)]
    index: usize,
}

#[derive(Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedItem>,
}

/// The Ollama server root (without /v1) when the base URL points at Ollama's default port.
fn ollama_root(base: &str) -> Option<String> {
    base.contains(":11434").then(|| {
        base.trim_end_matches('/')
            .trim_end_matches("/v1")
            .trim_end_matches('/')
            .to_string()
    })
}

#[tauri::command]
pub async fn neuro_embed(
    base_url: String,
    api_key: Option<String>,
    model: String,
    texts: Vec<String>,
) -> Result<Vec<Vec<f32>>, String> {
    // A local Ollama that is not running is started first.
    let base = base_url.clone();
    let _ = tauri::async_runtime::spawn_blocking(move || ensure_server_at(&base)).await;
    embed_request(base_url, api_key, model, texts, Duration::from_secs(60)).await
}

async fn embed_request(
    base_url: String,
    api_key: Option<String>,
    model: String,
    texts: Vec<String>,
    timeout: Duration,
) -> Result<Vec<Vec<f32>>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let base = base_url.trim().trim_end_matches('/');
    if !(base.starts_with("http://") || base.starts_with("https://")) {
        return Err("the embedding base URL must start with http:// or https://".into());
    }
    let mut builder = reqwest::Client::builder().timeout(timeout);
    // A server on this computer is reached directly: a system proxy set up for the
    // internet would otherwise take (and fail) the request to Ollama or LM Studio.
    if on_this_computer(base) {
        builder = builder.no_proxy();
    }
    let client = builder.build().map_err(|e| e.to_string())?;
    // Ollama: its native endpoint takes keep_alive, so the model stays in VRAM while
    // you work instead of unloading after 5 idle minutes (and reloading slowly);
    // while the app sits hidden in the tray, only a minute after its last use.
    if let Some(root) = ollama_root(base) {
        let native = client
            .post(format!("{root}/api/embed"))
            .json(&serde_json::json!({ "model": model.trim(), "input": texts, "keep_alive": keep_alive() }))
            .send()
            .await;
        if let Ok(resp) = native {
            if resp.status().is_success() {
                if let Ok(v) = resp.json::<serde_json::Value>().await {
                    if let Some(rows) = v.get("embeddings").and_then(|e| e.as_array()) {
                        let out: Vec<Vec<f32>> = rows
                            .iter()
                            .map(|row| {
                                row.as_array()
                                    .map(|r| {
                                        r.iter()
                                            .filter_map(|x| x.as_f64())
                                            .map(|x| x as f32)
                                            .collect()
                                    })
                                    .unwrap_or_default()
                            })
                            .collect();
                        if out.len() == texts.len() && out.iter().all(|r| !r.is_empty()) {
                            return Ok(out);
                        }
                    }
                }
            }
        }
    }
    let mut req = client
        .post(format!("{base}/embeddings"))
        .json(&serde_json::json!({ "model": model.trim(), "input": texts }));
    if let Some(key) = api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
        req = req.bearer_auth(key);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("embedding request failed: {e}"))?;
    let status = resp.status();
    let body = resp.text().await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!(
            "embedding endpoint returned {status}: {}",
            body.chars().take(300).collect::<String>()
        ));
    }
    let mut parsed: EmbedResponse =
        serde_json::from_str(&body).map_err(|e| format!("unexpected embedding response: {e}"))?;
    parsed.data.sort_by_key(|d| d.index);
    if parsed.data.len() != texts.len() {
        return Err(format!(
            "expected {} embeddings, got {}",
            texts.len(),
            parsed.data.len()
        ));
    }
    if parsed.data.iter().any(|d| d.embedding.is_empty()) {
        return Err("the embedding model returned an empty vector".into());
    }
    Ok(parsed.data.into_iter().map(|d| d.embedding).collect())
}

/* ------------------------------------------------------------------ */
/* The same model for the Coding Agent's MCP server (`neuro_search`)    */
/* ------------------------------------------------------------------ */

/// The Coding Embed setting, mirrored from the app (its UI keeps it in the
/// WebView) so the `--neuro-mcp` server can use the same model. The API key
/// is not in here: `secrets::coding_embed_key_*` keeps it.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CodingEmbedConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub has_key: bool,
    #[serde(default)]
    pub updated_at: u64,
}

fn config_file() -> std::path::PathBuf {
    crate::paths::app_data_root().join("coding-embed.json")
}

/// The mirrored setting when an embedding model is switched on and complete.
pub fn active_config() -> Option<CodingEmbedConfig> {
    let text = std::fs::read_to_string(config_file()).ok()?;
    let cfg: CodingEmbedConfig = serde_json::from_str(&text).ok()?;
    (cfg.enabled && !cfg.base_url.trim().is_empty() && !cfg.model.trim().is_empty()).then_some(cfg)
}

/// Mirror the Coding Embed setting for the Coding Agent's tools. Called by the
/// app whenever the setting changes, and once at start-up.
#[tauri::command]
pub async fn coding_embed_sync(
    app: tauri::AppHandle,
    mgr: tauri::State<'_, std::sync::Arc<crate::session_manager::SessionManager>>,
    enabled: bool,
    base_url: String,
    model: String,
    api_key: Option<String>,
) -> Result<(), String> {
    // One embedding model for the whole app: the CLI's own memory uses it too.
    let cli = (base_url.clone(), model.clone(), api_key.clone());
    let changed = tauri::async_runtime::spawn_blocking(move || {
        let key = cli.2.as_deref().map(str::trim).filter(|k| !k.is_empty());
        enabled && sync_cli_memory_embedding(cli.0.trim(), cli.1.trim(), key)
    })
    .await
    .unwrap_or(false);
    if changed {
        // The next turn reloads the agent profile with the new memory embedding.
        mgr.soft_respawn_with_reason(&app, "memory_embed_config")
            .await;
    }
    tauri::async_runtime::spawn_blocking(move || {
        let key = api_key.as_deref().map(str::trim).filter(|k| !k.is_empty());
        crate::secrets::coding_embed_key_set(key)?;
        let cfg = CodingEmbedConfig {
            enabled,
            base_url: base_url.trim().to_string(),
            model: model.trim().to_string(),
            has_key: key.is_some(),
            updated_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
        };
        let file = config_file();
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let text = serde_json::to_string_pretty(&cfg).map_err(|e| e.to_string())?;
        let tmp = file.with_extension("json.tmp");
        std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &file).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The CLI's own memory (`[memory.embedding]` in the agent's config.toml) uses the
/// app's embedding model. Independent mode only: in shared mode that file is the
/// user's own `~/.grok`, which the app does not rewrite. True when it changed.
fn sync_cli_memory_embedding(base_url: &str, model: &str, key: Option<&str>) -> bool {
    if model.is_empty() || base_url.is_empty() {
        return false;
    }
    let Ok(now) = crate::agent_memory_embed::load_memory_embed_config() else {
        return false;
    };
    if !now.writable {
        return false;
    }
    let base = base_url.trim_end_matches('/');
    let same = now.embedding_model.as_deref() == Some(model)
        && now
            .embedding_base_url
            .as_deref()
            .map(|b| b.trim_end_matches('/'))
            == Some(base)
        && now.embedding_provider.as_deref() == Some("api")
        && now.has_embedding_api_key == key.is_some();
    if same {
        return false;
    }
    let patch = crate::agent_memory_embed::MemoryEmbedConfigPatch {
        embedding_model: Some(model.to_string()),
        embedding_provider: Some("api".into()),
        embedding_base_url: Some(base.to_string()),
        embedding_api_key: key.map(str::to_string),
        clear_embedding_api_key: key.is_none().then_some(true),
        ..Default::default()
    };
    crate::agent_memory_embed::save_memory_embed_config(&patch).is_ok()
}

/// Blocking embeddings for code outside the async runtime (the MCP server).
pub fn embed_blocking(
    cfg: &CodingEmbedConfig,
    texts: Vec<String>,
) -> Result<Vec<Vec<f32>>, String> {
    embed_within(cfg, texts, Duration::from_secs(60))
}

/// Blocking embeddings with a time limit per request (a plain thread, not the async runtime).
pub fn embed_within(
    cfg: &CodingEmbedConfig,
    texts: Vec<String>,
    timeout: Duration,
) -> Result<Vec<Vec<f32>>, String> {
    let key = if cfg.has_key {
        crate::secrets::coding_embed_key_get()
    } else {
        None
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("embedding runtime: {e}"))?;
    rt.block_on(embed_request(
        cfg.base_url.clone(),
        key,
        cfg.model.clone(),
        texts,
        timeout,
    ))
}

/* ------------------------------------------------------------------ */
/* The local server the semantic stage depends on                      */
/* ------------------------------------------------------------------ */

/// Host and port when the base URL is a local Ollama on its default port.
fn local_ollama(base: &str) -> Option<(String, u16)> {
    let rest = base.trim().strip_prefix("http://")?;
    let hostport = rest.split('/').next()?;
    let (host, port) = hostport.rsplit_once(':')?;
    let port: u16 = port.parse().ok()?;
    let host = host.trim_matches(['[', ']']).to_ascii_lowercase();
    let local = matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1" | "0.0.0.0");
    (local && port == 11434).then(|| {
        (
            if host == "localhost" || host == "0.0.0.0" {
                "127.0.0.1".to_string()
            } else {
                host
            },
            port,
        )
    })
}

fn reachable(host: &str, port: u16) -> bool {
    use std::net::{TcpStream, ToSocketAddrs};
    (host, port)
        .to_socket_addrs()
        .map(|addrs| {
            addrs
                .into_iter()
                .any(|a| TcpStream::connect_timeout(&a, Duration::from_millis(300)).is_ok())
        })
        .unwrap_or(false)
}

fn wait_for(host: &str, port: u16, limit: Duration) -> bool {
    let started = std::time::Instant::now();
    while started.elapsed() < limit {
        if reachable(host, port) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    false
}

/// The Ollama executable: on PATH, else where its installer puts it.
fn ollama_exe() -> Option<std::path::PathBuf> {
    let name = if cfg!(windows) {
        "ollama.exe"
    } else {
        "ollama"
    };
    if let Some(path) = std::env::var_os("PATH") {
        if let Some(found) = std::env::split_paths(&path)
            .map(|d| d.join(name))
            .find(|p| p.is_file())
        {
            return Some(found);
        }
    }
    let mut known: Vec<std::path::PathBuf> = Vec::new();
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        known.push(
            std::path::PathBuf::from(local)
                .join("Programs")
                .join("Ollama")
                .join("ollama.exe"),
        );
    }
    for p in [
        "/usr/local/bin/ollama",
        "/opt/homebrew/bin/ollama",
        "/usr/bin/ollama",
        "/Applications/Ollama.app/Contents/Resources/ollama",
    ] {
        known.push(std::path::PathBuf::from(p));
    }
    known.into_iter().find(|p| p.is_file())
}

/// When the app last tried to start the server, and whether it started.
static OLLAMA_START: std::sync::Mutex<Option<(std::time::Instant, bool)>> =
    std::sync::Mutex::new(None);

/// The semantic stage needs the embedding server. When the Embed model points at
/// a local Ollama that is not running, start it (hidden, `ollama serve`) and wait
/// for it; the app stops it again when it quits (`release_on_exit`). Not from
/// the Coding Agent's `--neuro-mcp` server, whose children end with its
/// session. Blocking; true when the server answers (or is not a local Ollama,
/// which is not the app's to start).
pub fn ensure_server(cfg: &CodingEmbedConfig) -> bool {
    ensure_server_at(&cfg.base_url)
}

pub fn ensure_server_at(base_url: &str) -> bool {
    let Some((host, port)) = local_ollama(base_url) else {
        return true;
    };
    if reachable(&host, port) {
        return true;
    }
    if std::env::args().any(|a| a == "--neuro-mcp") {
        return false;
    }
    let mut last = OLLAMA_START.lock().unwrap_or_else(|p| p.into_inner());
    let previous = *last;
    match previous {
        // Started a moment ago: it may still be loading.
        Some((at, true)) if at.elapsed() < Duration::from_secs(30) => {
            drop(last);
            return wait_for(&host, port, Duration::from_secs(2));
        }
        // Could not start it a moment ago (not installed, say): do not retry on every call.
        Some((at, false)) if at.elapsed() < Duration::from_secs(60) => return false,
        _ => {}
    }
    let started = ollama_exe().is_some_and(|exe| {
        let mut cmd = std::process::Command::new(exe);
        cmd.arg("serve")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        crate::process_util::apply_process_group_no_window_std(&mut cmd);
        match cmd.spawn() {
            Ok(child) => {
                *STARTED_SERVER.lock().unwrap_or_else(|p| p.into_inner()) = Some(child);
                true
            }
            Err(_) => false,
        }
    });
    *last = Some((std::time::Instant::now(), started));
    drop(last);
    if !started {
        return false;
    }
    tracing::info!(target: "blackbox_build::neuro_embed", "started `ollama serve` for the Embed model");
    wait_for(&host, port, Duration::from_secs(12))
}

/* ------------------------------------------------------------------ */
/* Nothing left in memory once the app is closed                       */
/* ------------------------------------------------------------------ */

/// The `ollama serve` this app started (none when Ollama was already running).
static STARTED_SERVER: std::sync::Mutex<Option<std::process::Child>> = std::sync::Mutex::new(None);

/// The workbench is hidden in the tray, or the app is quitting.
static BACKGROUND: AtomicBool = AtomicBool::new(false);

/// How long the model may stay loaded after the last embedding.
const KEEP_ALIVE_IN_USE: &str = "30m";
const KEEP_ALIVE_IN_BACKGROUND: &str = "1m";
/// An unload at most waits this long (quitting must stay quick).
const RELEASE_LIMIT: Duration = Duration::from_secs(4);

/// The Coding Agent's tool server is a process of its own: it learns that the app
/// is in the tray from this file.
fn background_marker() -> std::path::PathBuf {
    crate::paths::app_data_root().join("embed-background")
}

fn in_background() -> bool {
    BACKGROUND.load(Ordering::SeqCst)
        || (std::env::args().any(|a| a == "--neuro-mcp") && background_marker().exists())
}

fn keep_alive() -> &'static str {
    if in_background() {
        KEEP_ALIVE_IN_BACKGROUND
    } else {
        KEEP_ALIVE_IN_USE
    }
}

/// A fresh start is in use, whatever a crash left behind.
pub fn clear_background_marker() {
    let _ = std::fs::remove_file(background_marker());
}

/// The workbench went to the tray (`true`) or came back (`false`). Going to the
/// tray unloads the Embed model at once, and while the app stays there,
/// background work keeps it loaded only a minute after its last use.
pub fn set_background(hidden: bool) {
    let was = BACKGROUND.swap(hidden, Ordering::SeqCst);
    if hidden {
        let _ = std::fs::write(background_marker(), b"1");
        if !was {
            std::thread::spawn(|| release_model(RELEASE_LIMIT));
        }
    } else {
        clear_background_marker();
    }
}

/// The app is quitting: unload the Embed model and stop the `ollama serve` the
/// app started, so neither keeps memory after the app is closed. An Ollama that
/// was already running (its own tray app) keeps running; only the model is
/// unloaded. Blocking, a few seconds at most.
pub fn release_on_exit() {
    BACKGROUND.store(true, Ordering::SeqCst);
    clear_background_marker();
    let _ = std::thread::spawn(|| release_model(RELEASE_LIMIT)).join();
    stop_started_server();
}

/// Unload the configured model from the server on this computer that runs it.
/// Call from a plain thread: the request runs its own runtime.
fn release_model(limit: Duration) -> bool {
    let Some(cfg) = active_config() else {
        return false;
    };
    let base = cfg.base_url.trim().trim_end_matches('/').to_string();
    let model = cfg.model.trim().to_string();
    if model.is_empty() || !on_this_computer(&base) {
        return false;
    }
    let key = if cfg.has_key {
        crate::secrets::coding_embed_key_get()
    } else {
        None
    };
    let Ok(rt) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return false;
    };
    let freed = rt.block_on(async {
        tokio::time::timeout(limit, unload(&base, &model, key.as_deref()))
            .await
            .unwrap_or(false)
    });
    if freed {
        tracing::info!(target: "blackbox_build::neuro_embed", model = %model, "unloaded the Embed model");
    }
    freed
}

/// A server on this computer (a remote endpoint holds nothing here).
fn on_this_computer(base: &str) -> bool {
    let rest = base
        .trim()
        .split_once("://")
        .map(|(_, r)| r)
        .unwrap_or(base);
    let hostport = rest.split('/').next().unwrap_or("");
    let host = if hostport.starts_with('[') {
        hostport
            .split(']')
            .next()
            .unwrap_or("")
            .trim_start_matches('[')
    } else {
        hostport
            .rsplit_once(':')
            .map(|(h, _)| h)
            .unwrap_or(hostport)
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "localhost" | "127.0.0.1" | "::1" | "0.0.0.0"
    )
}

/// Ollama: a request with `keep_alive: 0` and no prompt unloads the model (what
/// `ollama stop` sends; it never loads a model that is not loaded). LM Studio
/// (0.4+): unload each loaded instance of the model through its REST API. Other
/// servers have no unload, and nothing is sent to them.
async fn unload(base: &str, model: &str, key: Option<&str>) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()
    else {
        return false;
    };
    if let Some(root) = ollama_root(base) {
        return client
            .post(format!("{root}/api/generate"))
            .json(&serde_json::json!({ "model": model, "keep_alive": 0 }))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success());
    }
    let root = base
        .trim_end_matches('/')
        .trim_end_matches("/v1")
        .trim_end_matches('/');
    let authed = |req: reqwest::RequestBuilder| match key {
        Some(k) if !k.trim().is_empty() => req.bearer_auth(k.trim()),
        _ => req,
    };
    let Ok(resp) = authed(client.get(format!("{root}/api/v1/models")))
        .send()
        .await
    else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(list) = resp.json::<serde_json::Value>().await else {
        return false;
    };
    let mut freed = false;
    for id in lmstudio_instances(&list, model) {
        let sent = authed(client.post(format!("{root}/api/v1/models/unload")))
            .json(&serde_json::json!({ "instance_id": id }))
            .send()
            .await;
        freed |= sent.is_ok_and(|r| r.status().is_success());
    }
    freed
}

/// The loaded instances of `model` in an LM Studio `GET /api/v1/models` answer.
fn lmstudio_instances(list: &serde_json::Value, model: &str) -> Vec<String> {
    let want = model.trim().to_ascii_lowercase();
    let mut ids = Vec::new();
    for m in list
        .get("models")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
    {
        let key = m
            .get("key")
            .and_then(|k| k.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let loaded: Vec<String> = m
            .get("loaded_instances")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|i| i.get("id").and_then(|id| id.as_str()).map(str::to_string))
            .collect();
        let named = key == want
            || loaded.iter().any(|id| {
                let id = id.to_ascii_lowercase();
                id == want
                    || id
                        .strip_prefix(want.as_str())
                        .is_some_and(|rest| rest.starts_with(':'))
            });
        if named {
            ids.extend(loaded);
        }
    }
    ids
}

/// Stop the `ollama serve` this app started, with the model runners under it.
fn stop_started_server() {
    let Some(mut child) = STARTED_SERVER
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
    else {
        return;
    };
    if matches!(child.try_wait(), Ok(Some(_))) {
        return;
    }
    #[cfg(windows)]
    {
        if !crate::process_util::kill_process_tree(child.id()) {
            let _ = child.kill();
        }
    }
    #[cfg(unix)]
    {
        // Ollama ends its runners on SIGTERM; a kill follows if it does not stop.
        unsafe {
            libc::kill(child.id() as i32, libc::SIGTERM);
        }
        let until = Instant::now() + Duration::from_secs(3);
        while Instant::now() < until && !matches!(child.try_wait(), Ok(Some(_))) {
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = child.kill();
    }
    let _ = child.wait();
    tracing::info!(target: "blackbox_build::neuro_embed", "stopped the `ollama serve` the app started");
}

/* ------------------------------------------------------------------ */
/* Ready before a send, and sends before background fills              */
/* ------------------------------------------------------------------ */

/// Until when (ms since the epoch) a send being packed has the embedding server first.
static PRIORITY_UNTIL: AtomicU64 = AtomicU64::new(0);
const PRIORITY_MAX: Duration = Duration::from_secs(30);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// A send is being packed: background fills hold their next batch for up to `ms` (0 ends it).
pub fn set_priority(ms: u64) {
    let until = if ms == 0 {
        0
    } else {
        now_ms() + ms.min(PRIORITY_MAX.as_millis() as u64)
    };
    PRIORITY_UNTIL.store(until, Ordering::SeqCst);
}

/// Background fills call this before each batch: while a send is packed, they wait,
/// so the send's own embeddings never queue behind them.
pub fn yield_to_sends() {
    let started = Instant::now();
    while now_ms() < PRIORITY_UNTIL.load(Ordering::SeqCst) && started.elapsed() < PRIORITY_MAX {
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[tauri::command]
pub async fn coding_embed_priority(ms: u64) -> Result<(), String> {
    set_priority(ms);
    Ok(())
}

/// Whether the embedding model answers, and how long it took to get there.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbedReady {
    /// False when no embedding model is set up (Coding Embed).
    pub on: bool,
    pub ready: bool,
    pub ms: u64,
    pub error: Option<String>,
}

/// Start a local Ollama when it is down, load the model and wait for it to answer. Blocking.
fn ready_within(limit: Duration) -> EmbedReady {
    let started = Instant::now();
    let Some(cfg) = active_config() else {
        return EmbedReady {
            on: false,
            ready: false,
            ms: 0,
            error: None,
        };
    };
    ensure_server(&cfg);
    let left = limit
        .saturating_sub(started.elapsed())
        .max(Duration::from_secs(1));
    let result = embed_within(&cfg, vec!["ready".into()], left);
    let ms = started.elapsed().as_millis() as u64;
    match result {
        Ok(v) if v.first().is_some_and(|x| !x.is_empty()) => EmbedReady {
            on: true,
            ready: true,
            ms,
            error: None,
        },
        Ok(_) => EmbedReady {
            on: true,
            ready: false,
            ms,
            error: Some("the embedding model returned nothing".into()),
        },
        Err(e) => EmbedReady {
            on: true,
            ready: false,
            ms,
            error: Some(e),
        },
    }
}

/// Load the embedding model now (a cold model takes ten seconds or more), so the
/// pipeline has it before the Coding Agent's model starts working. `keep_warm`
/// is the Coding Agent's periodic refresh: skipped while the app is in the tray,
/// so a closed window never keeps the model loaded.
#[tauri::command]
pub async fn coding_embed_ready(
    timeout_ms: Option<u64>,
    keep_warm: Option<bool>,
) -> Result<EmbedReady, String> {
    if keep_warm == Some(true) && in_background() {
        return Ok(EmbedReady {
            on: active_config().is_some(),
            ready: false,
            ms: 0,
            error: None,
        });
    }
    let limit = Duration::from_millis(timeout_ms.unwrap_or(90_000).clamp(1_000, 180_000));
    tauri::async_runtime::spawn_blocking(move || {
        // A plain thread: the embedding client runs its own runtime.
        std::thread::spawn(move || ready_within(limit))
            .join()
            .map_err(|_| "embedding check stopped".to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Whether the embedding server answers right now (Coding Embed panel, the semantic stage's status).
#[tauri::command]
pub async fn coding_embed_reachable() -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(|| match active_config() {
        Some(cfg) => local_ollama(&cfg.base_url)
            .map(|(h, p)| reachable(&h, p))
            .unwrap_or(true),
        None => false,
    })
    .await
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_fills_wait_while_a_send_has_priority() {
        set_priority(250);
        let t = Instant::now();
        yield_to_sends();
        assert!(t.elapsed() >= Duration::from_millis(150));
        set_priority(0);
        let t = Instant::now();
        yield_to_sends();
        assert!(t.elapsed() < Duration::from_millis(50));
    }

    #[test]
    fn only_servers_on_this_computer_are_asked_to_unload() {
        assert!(on_this_computer("http://localhost:11434/v1"));
        assert!(on_this_computer("http://127.0.0.1:1234/v1"));
        assert!(on_this_computer("http://[::1]:8080"));
        assert!(!on_this_computer("http://192.168.1.5:11434/v1"));
        assert!(!on_this_computer("https://api.openai.com/v1"));
    }

    #[test]
    fn lm_studio_unloads_only_the_embed_models_instances() {
        let list = serde_json::json!({ "models": [
            { "key": "text-embedding-nomic-embed-text-v1.5", "type": "embedding",
              "loaded_instances": [{ "id": "text-embedding-nomic-embed-text-v1.5" }, { "id": "text-embedding-nomic-embed-text-v1.5:2" }] },
            { "key": "qwen/qwen3-coder", "type": "llm", "loaded_instances": [{ "id": "qwen/qwen3-coder" }] },
            { "key": "other-embed", "type": "embedding", "loaded_instances": [] }
        ]});
        assert_eq!(
            lmstudio_instances(&list, "Text-Embedding-Nomic-Embed-Text-v1.5"),
            vec![
                "text-embedding-nomic-embed-text-v1.5".to_string(),
                "text-embedding-nomic-embed-text-v1.5:2".to_string()
            ]
        );
        assert!(lmstudio_instances(&list, "other-embed").is_empty());
        assert!(lmstudio_instances(&serde_json::json!({ "data": [] }), "x").is_empty());
    }

    #[test]
    fn the_model_stays_loaded_briefly_while_the_app_is_in_the_tray() {
        BACKGROUND.store(true, Ordering::SeqCst);
        assert_eq!(keep_alive(), KEEP_ALIVE_IN_BACKGROUND);
        BACKGROUND.store(false, Ordering::SeqCst);
        assert_eq!(keep_alive(), KEEP_ALIVE_IN_USE);
    }

    #[test]
    fn only_a_local_ollama_is_started() {
        assert_eq!(
            local_ollama("http://localhost:11434/v1"),
            Some(("127.0.0.1".into(), 11434))
        );
        assert_eq!(
            local_ollama("http://127.0.0.1:11434"),
            Some(("127.0.0.1".into(), 11434))
        );
        assert_eq!(local_ollama("http://localhost:1234/v1"), None);
        assert_eq!(local_ollama("https://api.openai.com/v1"), None);
        assert_eq!(local_ollama("http://192.168.1.5:11434/v1"), None);
    }
}
