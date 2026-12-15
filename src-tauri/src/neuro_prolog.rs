//! SWI-Prolog bridge: the logic planner runs here (the Datalog rule layer is next).
//! Finds swipl (BLACKBOX_SWIPL, PATH, standard install folders), runs a program on
//! a facts file with options first, stdin closed, no console window and a timeout.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde::Serialize;

/// The path set in Settings > Account > Embed model wins, then BLACKBOX_SWIPL, PATH and the install folders.
pub fn find_swipl_with(setting: Option<&str>) -> Option<PathBuf> {
    if let Some(p) = setting
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
    {
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(p) = std::env::var("BLACKBOX_SWIPL") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let exe = if cfg!(windows) { "swipl.exe" } else { "swipl" };
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let c = dir.join(exe);
            if c.is_file() {
                return Some(c);
            }
        }
    }
    [
        "C:\\Program Files\\swipl\\bin\\swipl.exe",
        "C:\\Program Files (x86)\\swipl\\bin\\swipl.exe",
        "/usr/bin/swipl",
        "/usr/local/bin/swipl",
        "/opt/homebrew/bin/swipl",
        "/Applications/SWI-Prolog.app/Contents/MacOS/swipl",
    ]
    .iter()
    .map(PathBuf::from)
    .find(|p| p.is_file())
}

fn command(swipl: &Path) -> std::process::Command {
    let mut cmd = std::process::Command::new(swipl);
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

fn wait_output(
    mut child: std::process::Child,
    limit: Duration,
) -> Result<(bool, String, String), String> {
    use std::io::Read;
    let mut out = child.stdout.take();
    let mut err = child.stderr.take();
    // Bytes, decoded leniently: one byte the decoder does not expect must not
    // lose the whole answer.
    let t_out = std::thread::spawn(move || {
        let mut s = Vec::new();
        if let Some(o) = out.as_mut() {
            let _ = o.read_to_end(&mut s);
        }
        String::from_utf8_lossy(&s).into_owned()
    });
    let t_err = std::thread::spawn(move || {
        let mut s = Vec::new();
        if let Some(e) = err.as_mut() {
            let _ = e.read_to_end(&mut s);
        }
        String::from_utf8_lossy(&s).into_owned()
    });
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if started.elapsed() >= limit => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "SWI-Prolog did not finish within {} ms",
                    limit.as_millis()
                ));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(15)),
            Err(e) => return Err(e.to_string()),
        }
    };
    Ok((
        status.success(),
        t_out.join().unwrap_or_default(),
        t_err.join().unwrap_or_default(),
    ))
}

/// Both files are read as UTF-8 and the answer is written as UTF-8, whatever the
/// system's code page: on a Windows set to CP932 (Japanese) or another non-UTF-8
/// page, a request, path or attribute outside ASCII would otherwise break the
/// facts or the JSON answer, and the planner and the rules would go quiet.
const UTF8_STREAMS: &str =
    "set_stream(user_output,encoding(utf8)),set_stream(user_error,encoding(utf8))";

fn utf8_source(text: &str) -> String {
    format!(":- encoding(utf8).\n{text}")
}

/// Run `goal` (a bare predicate name) with `program` and `facts` consulted; stdout on success.
pub fn run(
    program: &str,
    facts: &str,
    goal: &str,
    limit: Duration,
    swipl: Option<&str>,
) -> Result<String, String> {
    if goal.is_empty()
        || !goal.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        || !goal.starts_with(|c: char| c.is_ascii_lowercase())
    {
        return Err("goal must be a plain predicate name".into());
    }
    let swipl = find_swipl_with(swipl).ok_or("SWI-Prolog was not found (install it, or set its path in Settings > Account > Embed model)")?;
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "blackbox-prolog-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::SeqCst)
    ));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (prog_path, facts_path) = (dir.join("program.pl"), dir.join("facts.pl"));
    std::fs::write(&prog_path, utf8_source(program)).map_err(|e| e.to_string())?;
    std::fs::write(&facts_path, utf8_source(facts)).map_err(|e| e.to_string())?;
    let child = command(&swipl)
        .args(["-q", "-g", UTF8_STREAMS, "-g", goal, "-t", "halt"])
        .arg(&prog_path)
        .arg(&facts_path)
        .spawn()
        .map_err(|e| format!("could not start SWI-Prolog: {e}"))?;
    let result = wait_output(child, limit);
    let _ = std::fs::remove_dir_all(&dir);
    let (ok, stdout, stderr) = result?;
    if ok {
        Ok(stdout)
    } else {
        Err(if stderr.trim().is_empty() {
            "SWI-Prolog goal failed".into()
        } else {
            stderr.trim().chars().take(2000).collect()
        })
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PrologStatus {
    pub found: bool,
    pub path: Option<String>,
    pub version: Option<String>,
}

#[tauri::command]
pub async fn neuro_prolog_status(swipl: Option<String>) -> Result<PrologStatus, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let Some(swipl) = find_swipl_with(swipl.as_deref()) else {
            return PrologStatus {
                found: false,
                path: None,
                version: None,
            };
        };
        let version = command(&swipl)
            .arg("--version")
            .spawn()
            .ok()
            .and_then(|c| wait_output(c, Duration::from_secs(10)).ok())
            .map(|(_, out, _)| out.trim().to_string())
            .filter(|v| !v.is_empty());
        PrologStatus {
            found: true,
            path: Some(swipl.to_string_lossy().into_owned()),
            version,
        }
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn neuro_prolog_run(
    program: String,
    facts: String,
    goal: Option<String>,
    timeout_ms: Option<u64>,
    swipl: Option<String>,
) -> Result<String, String> {
    let goal = goal.unwrap_or_else(|| "main".into());
    let limit = Duration::from_millis(timeout_ms.unwrap_or(8000).clamp(500, 60_000));
    tauri::async_runtime::spawn_blocking(move || {
        run(&program, &facts, &goal, limit, swipl.as_deref())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    #[test]
    fn refuses_anything_but_a_predicate_name() {
        assert!(super::run(
            "",
            "",
            "main, shell('x')",
            std::time::Duration::from_secs(1),
            None
        )
        .is_err());
        assert!(super::run("", "", "Main", std::time::Duration::from_secs(1), None).is_err());
    }

    #[test]
    fn text_outside_ascii_survives_the_round_trip() {
        if super::find_swipl_with(None).is_none() {
            return; // SWI-Prolog is not installed on this machine
        }
        let program = ":- use_module(library(http/json)).\n\
            main :- findall(T, word(T), Ts), json_write_dict(current_output, _{words:Ts}, [width(0)]), nl.\n";
        let out = super::run(
            program,
            "word(\"日本語 — café\").\n",
            "main",
            std::time::Duration::from_secs(30),
            None,
        )
        .expect("SWI-Prolog ran the program");
        let json: serde_json::Value =
            serde_json::from_str(out.trim().lines().last().unwrap_or("{}")).expect("a JSON answer");
        assert_eq!(json["words"][0], "日本語 — café");
    }
}
