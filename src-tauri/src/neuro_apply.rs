//! `neuro_apply`: atomic, guarded multi-edit across files (ported from
//! atom-mcp's `editor_apply_edits` and its EDIT-GUARDS.md).
//!
//! Every edit in a call lands or none does. Before anything is written, each
//! file as the call would leave it is checked, and the call is refused (naming
//! the lines) when an edit would:
//!   1. define a function / class / method a second time (before vs after,
//!      so a file that already has duplicates does not block every edit),
//!   2. write a block that is already in the file outside the replaced range,
//!   3. repeat an edit that already landed (fingerprint, whitespace-collapsed),
//!   4. leave a file that no longer parses (one fix attempt on an already
//!      broken file is allowed; a streak of broken edits is refused).
//!
//! `force: true` overrides the guards. A change that alters nothing is a no-op.
//! Writes go through temp + rename; if one fails, files already written are
//! restored. Paths are confined to the session folder.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::neuro_checks::{apply_change, block_exists_elsewhere, duplicate_symbols};
use crate::neuro_verify::check_syntax;

const FINGERPRINT_TTL: Duration = Duration::from_secs(30 * 60);
const MAX_EDITS: usize = 200;

#[derive(Debug, Clone)]
enum Op {
    Find { find: String },
    Range { start: usize, end: usize },
    Create,
    Append,
}

#[derive(Debug, Clone)]
struct Edit {
    index: usize,
    path: String,
    op: Op,
    text: String,
}

fn fingerprints() -> &'static Mutex<HashMap<String, Instant>> {
    static F: OnceLock<Mutex<HashMap<String, Instant>>> = OnceLock::new();
    F.get_or_init(|| Mutex::new(HashMap::new()))
}

fn broken_streaks() -> &'static Mutex<HashMap<String, u32>> {
    static S: OnceLock<Mutex<HashMap<String, u32>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashMap::new()))
}

fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn fingerprint(path: &str, e: &Edit) -> String {
    let anchor = match &e.op {
        Op::Find { find } => format!("find:{}", collapse(find)),
        Op::Range { start, end } => format!("range:{start}-{end}"),
        Op::Create => "create".into(),
        Op::Append => "append".into(),
    };
    format!("{}|{}|{}", path.to_lowercase(), anchor, collapse(&e.text))
}

fn parse_edits(args: &Value) -> Result<Vec<Edit>, String> {
    let list: Vec<Value> = match args.get("edits").and_then(Value::as_array) {
        Some(a) => a.clone(),
        None => vec![args.clone()],
    };
    if list.is_empty() {
        return Err("edits is empty".into());
    }
    if list.len() > MAX_EDITS {
        return Err(format!("at most {MAX_EDITS} edits per call"));
    }
    let mut out = Vec::new();
    for (index, v) in list.iter().enumerate() {
        let path = v
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("edits[{index}]: path is required"))?
            .replace('\\', "/");
        let text = v
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let op = if let Some(find) = v
            .get("find")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            Op::Find {
                find: find.to_string(),
            }
        } else if let (Some(s), Some(e)) = (
            v.get("start_line").and_then(Value::as_u64),
            v.get("end_line").and_then(Value::as_u64),
        ) {
            if s == 0 || e < s {
                return Err(format!(
                    "edits[{index}]: start_line/end_line must be 1-based with end >= start"
                ));
            }
            Op::Range {
                start: s as usize,
                end: e as usize,
            }
        } else if v.get("create").and_then(Value::as_bool).unwrap_or(false) {
            Op::Create
        } else if v.get("append").and_then(Value::as_bool).unwrap_or(false) {
            Op::Append
        } else {
            return Err(format!("edits[{index}] ({path}): give find, start_line+end_line, create:true or append:true"));
        };
        out.push(Edit {
            index,
            path,
            op,
            text,
        });
    }
    Ok(out)
}

/// Absolute path inside `root`, or an error for anything that escapes it.
pub(crate) fn confine(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(rel);
    let abs = if p.is_absolute() {
        p
    } else {
        root.join(rel.trim_start_matches("./"))
    };
    let mut parts: Vec<std::ffi::OsString> = Vec::new();
    for c in abs.components() {
        match c {
            std::path::Component::ParentDir => {
                parts.pop();
            }
            std::path::Component::CurDir => {}
            other => parts.push(other.as_os_str().to_os_string()),
        }
    }
    let normal: PathBuf = parts.iter().collect();
    let root_s = root
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_lowercase();
    let norm_s = normal.to_string_lossy().replace('\\', "/").to_lowercase();
    if norm_s != root_s && !norm_s.starts_with(&format!("{root_s}/")) {
        return Err(format!("{rel} is outside the workspace folder"));
    }
    Ok(normal)
}

/// 1-based line of a byte offset.
fn line_of(text: &str, byte: usize) -> usize {
    text[..byte.min(text.len())].matches('\n').count() + 1
}

/// True when most of the text's line breaks are CRLF.
fn uses_crlf(text: &str) -> bool {
    let crlf = text.matches("\r\n").count();
    crlf > 0 && crlf * 2 >= text.matches('\n').count()
}

fn to_lf(text: &str) -> String {
    text.replace("\r\n", "\n")
}

/// The edited "\n" text in the file's own line endings, with its BOM again.
fn restore_eol(text: String, crlf: bool, bom: bool) -> String {
    let text = if crlf {
        text.replace('\n', "\r\n")
    } else {
        text
    };
    if bom {
        format!("\u{feff}{text}")
    } else {
        text
    }
}

/// (edit index, lines of the original the edit replaces, text it writes)
type PlannedWrite = (usize, Option<(usize, usize)>, String);

struct FilePlan {
    rel: String,
    abs: PathBuf,
    existed: bool,
    before: String,
    after: String,
    writes: Vec<PlannedWrite>,
    fingerprints: Vec<String>,
}

fn plan_file(root: &Path, rel: &str, edits: &[&Edit]) -> Result<FilePlan, String> {
    let abs = confine(root, rel)?;
    let existed = abs.is_file();
    let creating = edits.iter().any(|e| matches!(e.op, Op::Create));
    if creating && existed {
        let first = edits
            .iter()
            .find(|e| matches!(e.op, Op::Create))
            .map(|e| e.index)
            .unwrap_or(0);
        return Err(format!("edits[{first}]: {rel} already exists; edit it with find or a line range instead of create"));
    }
    if !existed && !creating {
        return Err(format!("{rel} does not exist; use create:true to make it"));
    }
    let before = if existed {
        std::fs::read_to_string(&abs).map_err(|e| format!("{rel}: {e}"))?
    } else {
        String::new()
    };
    // Edits arrive with "\n" line endings. A CRLF file (Windows, git's autocrlf)
    // is edited in "\n" and written back in CRLF, and a UTF-8 BOM is kept: a
    // multi-line find still matches, and an edit never rewrites every line.
    let crlf = uses_crlf(&before);
    let bom = before.starts_with('\u{feff}');
    let base = to_lf(before.strip_prefix('\u{feff}').unwrap_or(&before));

    // Line ranges refer to the file as it was before this call: apply bottom-up.
    let mut ranges: Vec<&&Edit> = edits
        .iter()
        .filter(|e| matches!(e.op, Op::Range { .. }))
        .collect();
    ranges.sort_by_key(|e| match e.op {
        Op::Range { start, .. } => std::cmp::Reverse(start),
        _ => std::cmp::Reverse(0),
    });
    for w in ranges.windows(2) {
        if let (Op::Range { start: s1, .. }, Op::Range { end: e2, .. }) = (&w[0].op, &w[1].op) {
            if e2 >= s1 {
                return Err(format!(
                    "edits[{}] and edits[{}] overlap in {rel}",
                    w[1].index, w[0].index
                ));
            }
        }
    }
    let total = base.lines().count();
    let mut text = base.clone();
    let mut writes = Vec::new();
    for e in &ranges {
        if let Op::Range { start, end } = e.op {
            if start > total + 1 {
                return Err(format!(
                    "edits[{}]: {rel} has {total} lines; line {start} does not exist",
                    e.index
                ));
            }
            text = apply_change(
                &text,
                &to_lf(&e.text),
                Some((start, end.min(total.max(start)))),
            );
            writes.push((e.index, Some((start, end)), e.text.clone()));
        }
    }
    if !ranges.is_empty() && base.ends_with('\n') && !text.ends_with('\n') {
        text.push('\n');
    }
    for e in edits {
        match &e.op {
            Op::Find { find } => {
                let find = to_lf(find);
                let n = text.matches(find.as_str()).count();
                if n == 0 {
                    return Err(format!("edits[{}]: the find text was not found in {rel} (it must match exactly, whitespace included)", e.index));
                }
                if n > 1 {
                    return Err(format!("edits[{}]: the find text occurs {n} times in {rel}; include more surrounding lines so it is unique", e.index));
                }
                let at = text.find(find.as_str()).unwrap_or(0);
                let lines = (
                    line_of(&text, at),
                    line_of(&text, at + find.len().saturating_sub(1)),
                );
                text = format!(
                    "{}{}{}",
                    &text[..at],
                    to_lf(&e.text),
                    &text[at + find.len()..]
                );
                writes.push((e.index, Some(lines), e.text.clone()));
            }
            Op::Create => {
                text = to_lf(&e.text);
                writes.push((e.index, None, e.text.clone()));
            }
            Op::Append => {
                let sep = if text.is_empty() || text.ends_with('\n') {
                    ""
                } else {
                    "\n"
                };
                text = format!("{text}{sep}{}", to_lf(&e.text));
                writes.push((e.index, None, e.text.clone()));
            }
            Op::Range { .. } => {}
        }
    }
    let fingerprints = edits.iter().map(|e| fingerprint(rel, e)).collect();
    Ok(FilePlan {
        rel: rel.to_string(),
        abs,
        existed,
        before,
        after: restore_eol(text, crlf, bom),
        writes,
        fingerprints,
    })
}

fn guard(plan: &FilePlan) -> Vec<String> {
    let mut refusals = Vec::new();
    let rel = &plan.rel;
    // 3. Already sent.
    {
        let now = Instant::now();
        let mut map = fingerprints().lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, t| now.duration_since(*t) < FINGERPRINT_TTL);
        for fp in &plan.fingerprints {
            if let Some(t) = map.get(fp) {
                refusals.push(format!(
                    "REFUSED: you already applied this exact edit to {rel} {}s ago. It landed; sending it again would write the same text twice.",
                    now.duration_since(*t).as_secs()
                ));
            }
        }
    }
    // 1. Defines something twice.
    for d in duplicate_symbols(&plan.before, &plan.after, rel) {
        refusals.push(format!(
            "REFUSED: this would define {} `{}` {} times in {rel} (it would then exist at line(s) {}). Edit the one that exists instead (neuro_graph / neuro_locate give its range), or force:true if a second copy is deliberate.",
            d.kind,
            d.name,
            d.after,
            d.lines.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
        ));
    }
    // 2. Block already in the file.
    for (index, replaced, text) in &plan.writes {
        if let Some((a, b)) = block_exists_elsewhere(&plan.before, text, *replaced) {
            refusals.push(format!(
                "REFUSED: edits[{index}] writes lines that are already in {rel} at lines {a}-{b}, which this edit does not replace. Either target lines {a}-{b} instead, or the edit already landed."
            ));
        }
    }
    // 4. Parse.
    let after = check_syntax(rel, &plan.after);
    if !after.ok {
        let before_ok = !plan.existed || check_syntax(rel, &plan.before).ok;
        let streak = broken_streaks()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&rel.to_lowercase())
            .copied()
            .unwrap_or(0);
        let issue = after
            .issue
            .as_ref()
            .map(|i| {
                format!(
                    "{}{}",
                    i.message,
                    i.line.map(|l| format!(" (line {l})")).unwrap_or_default()
                )
            })
            .unwrap_or_default();
        if before_ok {
            refusals.push(format!(
                "REFUSED: {rel} would no longer parse: {issue}. Fix the edit, then apply again."
            ));
        } else if streak >= 1 {
            refusals.push(format!(
                "REFUSED: {rel} still does not parse after your last edit too ({issue}); that would be {} edits in a row on a broken file. Fix the parse error first.",
                streak + 1
            ));
        }
    }
    refusals
}

pub(crate) fn write_atomic(abs: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = abs.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let tmp = abs.with_file_name(format!(
        ".{}.bbapply",
        abs.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    ));
    std::fs::write(&tmp, text.as_bytes()).map_err(|e| format!("{}: {e}", abs.display()))?;
    std::fs::rename(&tmp, abs).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", abs.display())
    })
}

pub fn apply(args: &Value, cwd: Option<&Path>) -> Result<String, String> {
    let root = cwd
        .filter(|p| p.is_dir())
        .ok_or("No workspace folder is known for this session.")?;
    let force = args.get("force").and_then(Value::as_bool).unwrap_or(false);
    let edits = parse_edits(args)?;

    // Group by file, keeping first-seen order.
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<&Edit>> = HashMap::new();
    for e in &edits {
        let key = e.path.to_lowercase();
        if !groups.contains_key(&key) {
            order.push(key.clone());
        }
        groups.entry(key).or_default().push(e);
    }
    let mut plans = Vec::new();
    for key in &order {
        let group = &groups[key];
        plans.push(plan_file(root, &group[0].path, group)?);
    }

    let changed: Vec<&FilePlan> = plans
        .iter()
        .filter(|p| !p.existed || p.before != p.after)
        .collect();
    if changed.is_empty() {
        return Ok("Nothing to do: every file already reads exactly like that. The edit has already been applied.".into());
    }
    if !force {
        let refusals: Vec<String> = changed.iter().flat_map(|p| guard(p)).collect();
        if !refusals.is_empty() {
            return Ok(format!(
                "Nothing was written (the call is atomic).\n{}\nforce:true overrides the guards.",
                refusals.join("\n")
            ));
        }
    }

    // Write all, or restore what was written.
    let mut done: Vec<&FilePlan> = Vec::new();
    for p in &changed {
        if let Err(e) = write_atomic(&p.abs, &p.after) {
            for w in &done {
                if w.existed {
                    let _ = write_atomic(&w.abs, &w.before);
                } else {
                    let _ = std::fs::remove_file(&w.abs);
                }
            }
            return Err(format!("Write failed, every file restored: {e}"));
        }
        done.push(p);
    }

    let now = Instant::now();
    let mut lines = vec![format!(
        "Applied {} edit(s) to {} file(s), atomically.",
        edits.len(),
        changed.len()
    )];
    {
        let mut fps = fingerprints().lock().unwrap_or_else(|e| e.into_inner());
        let mut streaks = broken_streaks().lock().unwrap_or_else(|e| e.into_inner());
        for p in &changed {
            for fp in &p.fingerprints {
                fps.insert(fp.clone(), now);
            }
            let verdict = check_syntax(&p.rel, &p.after);
            let key = p.rel.to_lowercase();
            if verdict.ok {
                streaks.remove(&key);
            } else {
                *streaks.entry(key).or_insert(0) += 1;
            }
            let state = if verdict.ok {
                format!("parses ({})", verdict.checked)
            } else {
                format!(
                    "DOES NOT PARSE: {}",
                    verdict.issue.map(|i| i.message).unwrap_or_default()
                )
            };
            lines.push(format!(
                "  {}{}: now {} lines, {}",
                p.rel,
                if p.existed { "" } else { " (new)" },
                p.after.lines().count(),
                state
            ));
        }
    }
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws() -> PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("neuro-apply-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn creates_files_and_folders_atomically() {
        let root = ws();
        let out = apply(
            &serde_json::json!({ "edits": [
                { "path": "src/os/index.html", "text": "<!doctype html>\n<html><body></body></html>\n", "create": true },
                { "path": "src/os/app.js", "text": "function boot() {\n  return 1;\n}\n", "create": true }
            ]}),
            Some(&root),
        )
        .unwrap();
        assert!(out.starts_with("Applied 2 edit(s) to 2 file(s)"), "{out}");
        assert!(root.join("src/os/app.js").is_file());
    }

    #[test]
    fn refuses_a_second_definition_and_writes_nothing() {
        let root = ws();
        std::fs::write(root.join("a.js"), "function boot() {\n  return 1;\n}\n").unwrap();
        let out = apply(
            &serde_json::json!({ "edits": [
                { "path": "b.js", "text": "const x = 1;\n", "create": true },
                { "path": "a.js", "text": "\nfunction boot() {\n  return 2;\n}\n", "append": true }
            ]}),
            Some(&root),
        )
        .unwrap();
        assert!(out.contains("Nothing was written"), "{out}");
        assert!(out.contains("`boot`"), "{out}");
        assert!(
            !root.join("b.js").exists(),
            "atomic: the other file must not be created"
        );
    }

    #[test]
    fn replaces_a_unique_find_and_reports_noop_and_repeat() {
        let root = ws();
        std::fs::write(root.join("c.js"), "function f() {\n  return 1;\n}\n").unwrap();
        let edit = serde_json::json!({ "path": "c.js", "find": "return 1;", "text": "return 2;" });
        let first = apply(&edit, Some(&root)).unwrap();
        assert!(first.starts_with("Applied 1 edit(s)"), "{first}");
        assert!(std::fs::read_to_string(root.join("c.js"))
            .unwrap()
            .contains("return 2;"));
        let again = apply(&edit, Some(&root));
        assert!(again.unwrap_err().contains("not found"));
        let noop = apply(
            &serde_json::json!({ "path": "c.js", "find": "return 2;", "text": "return 2;" }),
            Some(&root),
        )
        .unwrap();
        assert!(noop.starts_with("Nothing to do"), "{noop}");
    }

    #[test]
    fn refuses_breaking_the_parse_and_escaping_the_folder() {
        let root = ws();
        std::fs::write(root.join("d.js"), "function g() {\n  return 1;\n}\n").unwrap();
        let out = apply(
            &serde_json::json!({ "path": "d.js", "find": "return 1;\n}", "text": "return 1;" }),
            Some(&root),
        )
        .unwrap();
        assert!(out.contains("would no longer parse"), "{out}");
        assert!(apply(
            &serde_json::json!({ "path": "../escape.js", "text": "x", "create": true }),
            Some(&root)
        )
        .is_err());
    }

    #[test]
    fn keeps_crlf_line_endings_and_the_bom() {
        let root = ws();
        let file = root.join("w.js");
        std::fs::write(
            &file,
            "\u{feff}function a() {\r\n  return 1;\r\n}\r\n\r\nfunction b() {\r\n  return 2;\r\n}\r\n",
        )
        .unwrap();
        let out = apply(
            &serde_json::json!({ "edits": [
                { "path": "w.js", "find": "function b() {\n  return 2;\n}", "text": "function b() {\n  return 3;\n}" },
                { "path": "w.js", "start_line": 2, "end_line": 2, "text": "  return 10;" }
            ]}),
            Some(&root),
        )
        .unwrap();
        assert!(out.starts_with("Applied 2 edit(s)"), "{out}");
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "\u{feff}function a() {\r\n  return 10;\r\n}\r\n\r\nfunction b() {\r\n  return 3;\r\n}\r\n"
        );
    }
}
