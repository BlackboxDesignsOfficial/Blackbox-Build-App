//! Symbolic memory: what this project taught the agent, kept as sentences.
//!
//! Port of atom-mcp `lib/agents/symbolic-memory.js` and `lib/agents/bm25-memory.js`.
//!
//! The code index remembers what the code says. This remembers what was learned:
//! that an edit to a file broke its brackets, that a call must never be used,
//! that a pattern is how this codebase does a thing. None of that can be read
//! back out of the code, and all of it makes the second attempt cheaper.
//!
//! Six kinds, ranked differently on recall:
//!
//!   rule     something that must or must not hold   (1.35)
//!   failure  something that was tried and broke      (1.25)
//!   lesson   something learned the hard way          (1.15)
//!   solution a problem that was solved, and how      (1.10)
//!   pattern  how this codebase does a thing          (1.05)
//!   insight  an observation worth keeping            (1.00)
//!
//! Recall is Okapi BM25 over content + tags (tags counted twice) + kind, then:
//!
//!   × type weight
//!   × (0.6 + 0.8 · coverage)            every query word once beats one word six times
//!   × (1 + 0.15 · matched tags)         an explicit tag is a stronger signal than prose
//!   × 1.2 when the entry is from this project
//!   × resemblance when it is from another project, or a training set whose
//!     examples resemble this project (`neuro_profile`, 0.7 … 1.2)
//!   × (1 + standing)                    confirmed or used before outranks written once
//!
//! Storage is one flat JSON file under the app data root. Recording the same
//! sentence twice confirms it instead of duplicating it. Rules are never evicted.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::neuro_bm25::{tokenize, Bm25Index};
use crate::neuro_semantic::{concepts, flat_terms, with_stems, Concept};

pub const TYPES: [&str; 6] = [
    "pattern", "rule", "solution", "lesson", "failure", "insight",
];

/// One entry of a training set, for `replace_pack`.
pub struct PackItem {
    pub kind: String,
    pub content: String,
    pub tags: Vec<String>,
    pub metadata: serde_json::Map<String, serde_json::Value>,
    /// The entry's id in the set (empty: matched by its sentence only).
    pub knowledge_id: String,
}

/// What teaching a training set changed in memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackTaught {
    pub added: usize,
    pub confirmed: usize,
    pub removed: usize,
    pub skipped: usize,
}
const MAX_CONTENT_CHARS: usize = 4000;
/// Room for trained training sets next to what projects teach (rules are never evicted).
const MAX_ENTRIES: usize = 20_000;
const MAX_TAGS: usize = 16;
const MAX_TAG_CHARS: usize = 40;
const VERSION: u32 = 1;
/// Recall bumps `uses`. Persist that at most this often, not on every search.
const SAVE_USES_AFTER_MS: u64 = 15_000;
const FILE_NAME: &str = "neurosymbolic-memory.json";
/// The app and the Coding Agent's tool servers share the store: a change waits
/// this long for another process's change to finish before it goes ahead anyway.
const LOCK_WAIT: Duration = Duration::from_secs(5);
/// A copy of the store is kept beside it at most this often, to come back to if
/// the store is ever damaged.
const BACKUP_EVERY_MS: u64 = 10 * 60 * 1000;

/// Chat filler that says nothing about code. Dropped from recall queries only,
/// so a prompt full of "please fix the file" does not recall every entry.
const QUERY_FILLER: &[&str] = &[
    "please",
    "make",
    "fix",
    "add",
    "use",
    "can",
    "could",
    "would",
    "should",
    "need",
    "want",
    "just",
    "like",
    "also",
    "into",
    "when",
    "what",
    "how",
    "why",
    "where",
    "which",
    "there",
    "here",
    "some",
    "any",
    "all",
    "get",
    "set",
    "new",
    "file",
    "files",
    "code",
    "line",
    "lines",
    "app",
    "one",
    "two",
    "now",
    "will",
    "it",
    "is",
    "in",
    "on",
    "to",
    "of",
    "be",
    "do",
    "if",
    "or",
    "as",
    "at",
    "by",
    "we",
    "me",
    "my",
    "so",
    "an",
    "no",
    "yes",
    "ok",
    "okay",
    "thanks",
    "thank",
    "help",
    "let",
    "lets",
    "see",
    "look",
    "check",
    "try",
    "work",
    "working",
    "still",
    "again",
    "more",
    "much",
    "very",
    "really",
    "thing",
    "things",
    "stuff",
    "way",
    "about",
    // Conversation: never evidence of code.
    "hello",
    "hi",
    "hey",
    "you",
    "your",
    "yours",
    "are",
    "was",
    "were",
    "doing",
    "does",
    "did",
    "today",
    "tonight",
    "tomorrow",
    "yesterday",
    "good",
    "great",
    "nice",
    "cool",
    "awesome",
    "sure",
    "maybe",
    "think",
    "know",
    "going",
    "gonna",
    "wanna",
    "feel",
    "feeling",
    "fine",
    "well",
    "someone",
    "people",
    "tell",
    "said",
    "say",
    "talk",
    "question",
    "answer",
    "there",
    "their",
    "they",
    "them",
    "what's",
    "whats",
    "i'm",
    "im",
    "lol",
    "thx",
    "pls",
    // Path noise: every attached file under src/ would otherwise share these.
    "src",
    "lib",
    "ts",
    "tsx",
    "js",
    "jsx",
    "mjs",
    "rs",
    "py",
    "json",
    "md",
    "html",
    "css",
    "index",
    "mod",
    "test",
    "tests",
    "spec",
    "components",
    "component",
    "utils",
    "util",
    "hooks",
    "dist",
    "users",
    "documents",
    "onedrive",
    "desktop",
    "home",
];

fn type_weight(kind: &str) -> f64 {
    match kind {
        "rule" => 1.35,
        "failure" => 1.25,
        "lesson" => 1.15,
        "solution" => 1.1,
        "pattern" => 1.05,
        _ => 1.0,
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn one() -> u32 {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MemoryEntry {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Structured extras. A rule with `pattern` (+ optional `polarity`, `files`)
    /// is enforceable by verify. Everything else is advice.
    #[serde(default)]
    pub metadata: serde_json::Map<String, serde_json::Value>,
    #[serde(default)]
    pub created_at: u64,
    #[serde(default)]
    pub last_used_at: Option<u64>,
    #[serde(default)]
    pub project: Option<String>,
    #[serde(default = "one")]
    pub confirmations: u32,
    #[serde(default)]
    pub uses: u32,
}

#[derive(Serialize, Deserialize)]
struct FilePayload {
    version: u32,
    entries: Vec<MemoryEntry>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryHit {
    pub entry: MemoryEntry,
    pub score: f64,
    pub coverage: f64,
    /// Distinct query terms this entry contains. Callers gate weak recall on it.
    pub matched: Vec<String>,
    pub why: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryStats {
    pub total: usize,
    pub by_type: HashMap<String, usize>,
    pub file: String,
    pub projects: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct SearchOptions {
    pub types: Vec<String>,
    pub project: Option<String>,
    pub min_score: Option<f64>,
    /// An entry must share at least this many distinct query terms, or a tag.
    pub min_matched: usize,
    pub mark_used: bool,
    /// Also rank the built-in knowledge pack (labelled "core pack").
    pub include_core: bool,
    /// How much other projects (folder-name keys) and training sets (`pack:<name>`)
    /// resemble this one (`neuro_profile::similarities_for_path`); empty = neutral.
    pub similar: HashMap<String, f32>,
}

/// An entry recalled by meaning (the embedding model), with its cosine similarity
/// to the query and the score after the project weighting.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MeaningHit {
    pub entry: MemoryEntry,
    pub similarity: f32,
    pub score: f32,
    pub why: Vec<String>,
}

/// This project's lessons count a little more; another project's, or a training
/// set's, count by how much that project (or the set's examples) resembles this one.
pub(crate) fn project_weight(
    entry: &MemoryEntry,
    project: Option<&str>,
    similar: &HashMap<String, f32>,
) -> (f64, Option<String>) {
    let Some(want) = project else {
        return (1.0, None);
    };
    if let Some(have) = entry.project.as_deref() {
        if want.eq_ignore_ascii_case(have) {
            return (1.2, Some("this project".into()));
        }
        return match similar.get(&have.to_lowercase()) {
            Some(sim) => (
                crate::neuro_profile::cross_project_factor(&entry.kind, *sim, false),
                (*sim >= 0.5).then(|| format!("similar project {have} ({:.0}%)", sim * 100.0)),
            ),
            None => (1.0, None),
        };
    }
    let pack = entry.metadata.get("pack").and_then(|v| v.as_str());
    match pack.and_then(|p| similar.get(&format!("pack:{}", p.to_lowercase()))) {
        Some(sim) => (
            crate::neuro_profile::cross_project_factor(&entry.kind, *sim, true),
            (*sim >= 0.5).then(|| format!("training set fits this project ({:.0}%)", sim * 100.0)),
        ),
        None => (1.0, None),
    }
}

/// Entries ranked by meaning (pure; `similarity_of(content)` is None while an
/// entry has no vector). Returns the hits, how many entries have a vector, and
/// how many entries there are.
pub fn rank_meaning(
    entries: &[MemoryEntry],
    similarity_of: impl Fn(&str) -> Option<f32>,
    project: Option<&str>,
    similar: &HashMap<String, f32>,
    min_similarity: f32,
    limit: usize,
) -> (Vec<MeaningHit>, usize, usize) {
    let mut embedded = 0usize;
    let mut scored: Vec<(usize, f32, f64, Option<String>)> = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let Some(sim) = similarity_of(&entry.content) else {
            continue;
        };
        embedded += 1;
        if sim < min_similarity {
            continue;
        }
        let (factor, why) = project_weight(entry, project, similar);
        scored.push((i, sim, f64::from(sim) * factor, why));
    }
    scored.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then(entries[b.0].created_at.cmp(&entries[a.0].created_at))
    });
    scored.truncate(limit);
    let round = |x: f64| ((x * 1000.0).round() / 1000.0) as f32;
    let hits = scored
        .into_iter()
        .map(|(i, sim, score, why)| MeaningHit {
            entry: entries[i].clone(),
            similarity: round(f64::from(sim)),
            score: round(score),
            why: why.into_iter().collect(),
        })
        .collect();
    (hits, embedded, entries.len())
}

/// Last path component, which is what atom-mcp keys a project by.
pub fn project_key(path: &str) -> Option<String> {
    let trimmed = path.trim().trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        return None;
    }
    let name = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed).trim();
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

fn clean_tags(tags: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for tag in tags {
        for piece in tag.split([',', ' ', '\t', '\n']) {
            let clean: String = piece
                .trim()
                .to_lowercase()
                .chars()
                .take(MAX_TAG_CHARS)
                .collect();
            if !clean.is_empty() && !out.contains(&clean) {
                out.push(clean);
            }
        }
    }
    out.truncate(MAX_TAGS);
    out
}

fn normalize_sentence(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Usefulness, for eviction: confirmed and used beats old and untouched.
fn standing_for_eviction(entry: &MemoryEntry, now: u64) -> f64 {
    let age_days = now.saturating_sub(entry.created_at) as f64 / 86_400_000.0;
    f64::from(entry.uses) * 3.0 + f64::from(entry.confirmations) * 2.0 - (age_days / 30.0).min(6.0)
}

/// What identifies a version of the store on disk: its mtime and size.
fn stamp_of(path: &Path) -> Option<(SystemTime, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

/// The store's lock across processes, held while a change is read, made and
/// written. Released when dropped.
struct StoreLock(std::fs::File);

impl Drop for StoreLock {
    fn drop(&mut self) {
        let _ = fs2::FileExt::unlock(&self.0);
    }
}

/// Lock the store against the other processes that share it (the app and the
/// Coding Agent's tool servers). None when it cannot be had in time or the file
/// system has no locks: the change then goes ahead unlocked, as before.
fn lock_store(file: &Path, wait: Duration) -> Option<StoreLock> {
    let path = file.with_extension("json.lock");
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&path)
        .ok()?;
    let busy = fs2::lock_contended_error().raw_os_error();
    let started = Instant::now();
    loop {
        match fs2::FileExt::try_lock_exclusive(&lock) {
            Ok(()) => return Some(StoreLock(lock)),
            Err(e) if e.raw_os_error() == busy && started.elapsed() < wait => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => return None,
        }
    }
}

/// Put `tmp` in place of `dest`. Windows refuses for a moment while another
/// program (an indexer, an antivirus, the other process reading) has it open.
fn replace_file(tmp: &Path, dest: &Path) -> std::io::Result<()> {
    let mut attempt = 0u64;
    loop {
        match std::fs::rename(tmp, dest) {
            Ok(()) => return Ok(()),
            Err(_) if attempt < 8 => {
                attempt += 1;
                std::thread::sleep(Duration::from_millis(15 * attempt));
            }
            Err(e) => return Err(e),
        }
    }
}

/// A file beside the store that belongs to this process alone (`what` names its use).
fn temp_beside(file: &Path, what: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    file.with_extension(format!(
        "json.{what}.{}.{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ))
}

/// What reading the store found.
enum Stored {
    Missing,
    /// There, but it could not be read (another program holds it).
    Unreadable,
    /// Read, but it is not a store (damaged).
    Broken,
    Read(FilePayload),
}

/// Read the store. A failure is tried again a moment later, so a file caught
/// in the middle of being replaced is not taken for a damaged one.
fn read_store(path: &Path) -> Stored {
    let mut attempt = 0u64;
    loop {
        let found = match std::fs::read(path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Stored::Missing,
            Err(_) => Stored::Unreadable,
            Ok(bytes) => match serde_json::from_slice::<FilePayload>(&bytes) {
                Ok(payload) => return Stored::Read(payload),
                Err(_) => Stored::Broken,
            },
        };
        attempt += 1;
        if attempt >= 3 {
            return found;
        }
        std::thread::sleep(Duration::from_millis(40 * attempt));
    }
}

pub struct SymbolicMemory {
    file: PathBuf,
    entries: Vec<MemoryEntry>,
    loaded: bool,
    /// Document ids are positions in `entries`. Rebuilt after any change.
    index: Option<Bm25Index>,
    dirty_uses: bool,
    last_save_ms: u64,
    /// mtime and size of the file as last read or written. The CLI's MCP server and
    /// the app share this store, so a different stamp means another process wrote it.
    loaded_stamp: Option<(SystemTime, u64)>,
    /// When this process last kept a copy of the store (`.json.bak`).
    last_backup_ms: u64,
}

impl SymbolicMemory {
    pub fn new(file: PathBuf) -> Self {
        Self {
            file,
            entries: Vec::new(),
            loaded: false,
            index: None,
            dirty_uses: false,
            last_save_ms: 0,
            loaded_stamp: None,
            last_backup_ms: 0,
        }
    }

    #[cfg(test)]
    pub fn file(&self) -> &std::path::Path {
        &self.file
    }

    fn backup_file(&self) -> PathBuf {
        self.file.with_extension("json.bak")
    }

    fn load(&mut self) {
        let stamp = stamp_of(&self.file);
        if self.loaded && stamp == self.loaded_stamp {
            return;
        }
        // First read, or written by another process since: (re)read.
        // Unsaved `uses` bumps are dropped.
        self.entries.clear();
        self.index = None;
        self.dirty_uses = false;
        self.loaded = true;
        self.loaded_stamp = stamp;
        let mut restored = false;
        let payload = match read_store(&self.file) {
            Stored::Missing => return, // no memory yet: the normal first run
            Stored::Unreadable => {
                // Another program holds it right now: read it again next time, and
                // never write over a store that could not be read.
                self.loaded = false;
                self.loaded_stamp = None;
                return;
            }
            Stored::Read(payload) => payload,
            Stored::Broken => {
                // Keep the damaged file for the user, and go on from the last good copy.
                let aside = self
                    .file
                    .with_extension(format!("json.corrupt-{}", now_ms()));
                let _ = std::fs::rename(&self.file, &aside);
                tracing::warn!(target: "blackbox_build::neuro_memory", file = %aside.display(), "the memory store was damaged; it was set aside");
                match read_store(&self.backup_file()) {
                    Stored::Read(payload) => {
                        restored = true;
                        payload
                    }
                    _ => {
                        self.loaded_stamp = stamp_of(&self.file);
                        return;
                    }
                }
            }
        };
        let mut seen = HashSet::new();
        for entry in payload.entries {
            if entry.id.is_empty() || !TYPES.contains(&entry.kind.as_str()) {
                continue;
            }
            if seen.insert(entry.id.clone()) {
                self.entries.push(entry);
            }
        }
        if restored {
            // The last good copy becomes the store again.
            let _ = self.save();
        }
    }

    fn save(&mut self) -> Result<(), String> {
        if !self.loaded {
            return Err(
                "the memory file could not be read just now, so it was left as it is".into(),
            );
        }
        if let Some(dir) = self.file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("memory dir: {e}"))?;
        }
        let payload = FilePayload {
            version: VERSION,
            entries: self.entries.clone(),
        };
        let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        // Write beside, then swap, so a crash mid-write cannot truncate the store.
        // The temp file is this process's own: two processes saving at once never
        // write into the same file.
        let tmp = temp_beside(&self.file, "tmp");
        if let Err(e) = std::fs::write(&tmp, text) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("memory write: {e}"));
        }
        if let Err(e) = replace_file(&tmp, &self.file) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("memory swap: {e}"));
        }
        let now = now_ms();
        self.dirty_uses = false;
        self.last_save_ms = now;
        self.loaded_stamp = stamp_of(&self.file);
        if now.saturating_sub(self.last_backup_ms) >= BACKUP_EVERY_MS {
            // A copy to come back to if the store is ever damaged.
            let copy = temp_beside(&self.file, "baktmp");
            if std::fs::copy(&self.file, &copy).is_ok()
                && replace_file(&copy, &self.backup_file()).is_ok()
            {
                self.last_backup_ms = now;
            } else {
                let _ = std::fs::remove_file(&copy);
            }
        }
        Ok(())
    }

    /// Persist `uses` bumps, unless another process wrote the store since it was
    /// read: its changes win, and the bumps are dropped (as a re-read drops them).
    fn save_uses(&mut self) -> Result<(), String> {
        let _lock = lock_store(&self.file, Duration::from_millis(300));
        if stamp_of(&self.file) != self.loaded_stamp {
            self.dirty_uses = false;
            return Ok(());
        }
        self.save()
    }

    fn ensure_index(&mut self) {
        if self.index.is_some() {
            return;
        }
        let mut index = Bm25Index::new();
        for (i, entry) in self.entries.iter().enumerate() {
            index.add(i, &entry_tokens(entry));
        }
        self.index = Some(index);
    }

    /// Record one memory. The same sentence again is a confirmation, not a copy.
    pub fn add(
        &mut self,
        kind: &str,
        content: &str,
        tags: &[String],
        metadata: Option<serde_json::Map<String, serde_json::Value>>,
        project: Option<String>,
    ) -> Result<MemoryEntry, String> {
        let _lock = lock_store(&self.file, LOCK_WAIT);
        self.load();
        let kind = kind.trim().to_lowercase();
        if !TYPES.contains(&kind.as_str()) {
            return Err(format!(
                "Unknown memory type \"{kind}\". Use one of: {}.",
                TYPES.join(", ")
            ));
        }
        let body: String = content.trim().chars().take(MAX_CONTENT_CHARS).collect();
        if body.is_empty() {
            return Err("A memory needs content.".into());
        }
        let now = now_ms();
        let needle = normalize_sentence(&body);
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.kind == kind && normalize_sentence(&e.content) == needle)
        {
            existing.confirmations = existing.confirmations.saturating_add(1);
            let mut merged = existing.tags.clone();
            merged.extend(clean_tags(tags));
            existing.tags = clean_tags(&merged);
            existing.last_used_at = Some(now);
            if let Some(meta) = metadata {
                for (k, v) in meta {
                    existing.metadata.insert(k, v);
                }
            }
            let out = existing.clone();
            self.index = None;
            self.save()?;
            return Ok(out);
        }
        let entry = MemoryEntry {
            id: format!(
                "entry_{:x}_{:06x}",
                now,
                rand::random::<u32>() & 0x00ff_ffff
            ),
            kind,
            content: body,
            tags: clean_tags(tags),
            metadata: metadata.unwrap_or_default(),
            created_at: now,
            last_used_at: None,
            project,
            confirmations: 1,
            uses: 0,
        };
        self.entries.push(entry.clone());
        self.evict(now);
        self.index = None;
        self.save()?;
        Ok(entry)
    }

    /// Defer saves across many add() calls (teaching a pack).
    /// Teach a training set in one pass, however large: what it taught before and
    /// no longer has is removed, what it still has is kept (updated in place when
    /// reworded), and new entries are added; a sentence memory already holds from
    /// elsewhere is confirmed instead. One save.
    pub fn replace_pack(&mut self, pack: &str, items: Vec<PackItem>) -> Result<PackTaught, String> {
        let _lock = lock_store(&self.file, LOCK_WAIT);
        self.load();
        let mut out = PackTaught::default();
        let owned = |e: &MemoryEntry| e.metadata.get("pack").and_then(|v| v.as_str()) == Some(pack);
        let id_of = |e: &MemoryEntry| {
            e.metadata
                .get("knowledgeId")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        };
        let wanted: HashSet<&str> = items
            .iter()
            .map(|i| i.knowledge_id.as_str())
            .filter(|k| !k.is_empty())
            .collect();
        let before = self.entries.len();
        self.entries
            .retain(|e| !(owned(e) && id_of(e).is_some_and(|k| !wanted.contains(k.as_str()))));
        out.removed = before - self.entries.len();
        let mut have: HashMap<String, usize> = HashMap::new();
        let mut by_sentence: HashMap<(String, String), usize> = HashMap::new();
        for (i, e) in self.entries.iter().enumerate() {
            if owned(e) {
                if let Some(k) = id_of(e) {
                    have.insert(k, i);
                }
            }
            by_sentence
                .entry((e.kind.clone(), normalize_sentence(&e.content)))
                .or_insert(i);
        }
        let now = now_ms();
        for item in items {
            let kind = item.kind.trim().to_lowercase();
            let body: String = item
                .content
                .trim()
                .chars()
                .take(MAX_CONTENT_CHARS)
                .collect();
            if !TYPES.contains(&kind.as_str()) || body.is_empty() {
                out.skipped += 1;
                continue;
            }
            let key = (kind.clone(), normalize_sentence(&body));
            let mut metadata = item.metadata;
            metadata.insert("pack".into(), serde_json::Value::String(pack.to_string()));
            if !item.knowledge_id.is_empty() {
                metadata.insert(
                    "knowledgeId".into(),
                    serde_json::Value::String(item.knowledge_id.clone()),
                );
            }
            if let Some(&i) = have
                .get(&item.knowledge_id)
                .filter(|_| !item.knowledge_id.is_empty())
            {
                let e = &mut self.entries[i];
                if e.kind == kind && normalize_sentence(&e.content) == key.1 {
                    out.confirmed += 1;
                } else {
                    // Reworded in the set: the new wording replaces the old one.
                    e.kind = kind;
                    e.content = body;
                    e.tags = clean_tags(&item.tags);
                    e.metadata = metadata;
                    by_sentence.insert(key, i);
                    out.added += 1;
                }
                continue;
            }
            if let Some(&i) = by_sentence.get(&key) {
                let e = &mut self.entries[i];
                e.confirmations = e.confirmations.saturating_add(1);
                let mut merged = e.tags.clone();
                merged.extend(clean_tags(&item.tags));
                e.tags = clean_tags(&merged);
                out.confirmed += 1;
                continue;
            }
            let id = format!(
                "entry_{now:x}_{:06x}_{}",
                rand::random::<u32>() & 0x00ff_ffff,
                out.added
            );
            if !item.knowledge_id.is_empty() {
                have.insert(item.knowledge_id.clone(), self.entries.len());
            }
            by_sentence.insert(key, self.entries.len());
            self.entries.push(MemoryEntry {
                id,
                kind,
                content: body,
                tags: clean_tags(&item.tags),
                metadata,
                created_at: now,
                last_used_at: None,
                project: None,
                confirmations: 1,
                uses: 0,
            });
            out.added += 1;
        }
        self.evict(now);
        self.index = None;
        self.save()?;
        Ok(out)
    }

    /// Edit an entry's sentence and/or tags in place (the workspace's memory editor).
    pub fn update(
        &mut self,
        id: &str,
        content: Option<&str>,
        tags: Option<&[String]>,
    ) -> Result<MemoryEntry, String> {
        let _lock = lock_store(&self.file, LOCK_WAIT);
        self.load();
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or_else(|| format!("no memory with id {id}"))?;
        if let Some(c) = content {
            let body: String = c.trim().chars().take(MAX_CONTENT_CHARS).collect();
            if body.is_empty() {
                return Err("A memory needs content.".into());
            }
            entry.content = body;
        }
        if let Some(t) = tags {
            entry.tags = clean_tags(t);
        }
        let out = entry.clone();
        self.index = None;
        self.save()?;
        Ok(out)
    }

    pub fn remove(&mut self, id: &str) -> Result<bool, String> {
        let _lock = lock_store(&self.file, LOCK_WAIT);
        self.load();
        let before = self.entries.len();
        self.entries.retain(|e| e.id != id);
        if self.entries.len() == before {
            return Ok(false);
        }
        self.index = None;
        self.save()?;
        Ok(true)
    }

    /// Drop every lesson this training set wrote. A sentence the set only
    /// confirmed (already in memory from somewhere else) has no pack tag and stays.
    pub fn forget_pack(&mut self, pack: &str) -> Result<usize, String> {
        let _lock = lock_store(&self.file, LOCK_WAIT);
        self.load();
        let before = self.entries.len();
        self.entries
            .retain(|e| e.metadata.get("pack").and_then(|v| v.as_str()) != Some(pack));
        let removed = before - self.entries.len();
        if removed > 0 {
            self.index = None;
            self.save()?;
        }
        Ok(removed)
    }

    pub fn all(&mut self, types: &[String], project: Option<&str>) -> Vec<MemoryEntry> {
        self.load();
        self.entries
            .iter()
            .filter(|e| types.is_empty() || types.contains(&e.kind))
            .filter(|e| project.is_none_or(|p| e.project.as_deref() == Some(p)))
            .cloned()
            .collect()
    }

    /// Keep the store bounded. Rules are never evicted: forgetting one is how
    /// the mistake it records gets made again.
    fn evict(&mut self, now: u64) {
        if self.entries.len() <= MAX_ENTRIES {
            return;
        }
        let mut victims: Vec<(usize, f64)> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.kind != "rule")
            .map(|(i, e)| (i, standing_for_eviction(e, now)))
            .collect();
        victims.sort_by(|a, b| a.1.total_cmp(&b.1));
        let excess = self.entries.len() - MAX_ENTRIES;
        let mut drop: Vec<usize> = victims.into_iter().take(excess).map(|(i, _)| i).collect();
        drop.sort_unstable_by(|a, b| b.cmp(a));
        for i in drop {
            self.entries.remove(i);
        }
    }

    pub fn search(&mut self, query: &str, limit: usize, opts: &SearchOptions) -> Vec<MemoryHit> {
        self.load();
        let terms = query_terms(query);
        if terms.is_empty() {
            return Vec::new();
        }
        let concepts = concepts(&terms);
        let flat = flat_terms(&concepts);
        let max = if limit == 0 { 8 } else { limit };

        let mut own: Vec<(usize, MemoryHit)> = Vec::new();
        if !self.entries.is_empty() {
            self.ensure_index();
            if let Some(index) = self.index.as_ref() {
                own = score_entries(&self.entries, index, &concepts, &flat, opts, 1.0, None);
            }
        }
        let mut merged: Vec<(Option<usize>, MemoryHit)> =
            own.into_iter().map(|(id, hit)| (Some(id), hit)).collect();
        if opts.include_core {
            let (entries, index) = core_index();
            merged.extend(
                score_entries(
                    entries,
                    index,
                    &concepts,
                    &flat,
                    opts,
                    CORE_SCALE,
                    Some("core pack"),
                )
                .into_iter()
                .map(|(_, hit)| (None, hit)),
            );
        }
        merged.sort_by(|a, b| {
            b.1.score
                .total_cmp(&a.1.score)
                .then(b.1.entry.created_at.cmp(&a.1.entry.created_at))
        });
        merged.truncate(max);

        if opts.mark_used && merged.iter().any(|(id, _)| id.is_some()) {
            let now = now_ms();
            for (id, _) in &merged {
                if let Some(entry) = id.and_then(|i| self.entries.get_mut(i)) {
                    entry.uses = entry.uses.saturating_add(1);
                    entry.last_used_at = Some(now);
                }
            }
            self.dirty_uses = true;
            if now.saturating_sub(self.last_save_ms) >= SAVE_USES_AFTER_MS {
                let _ = self.save_uses();
            }
        }
        merged.into_iter().map(|(_, hit)| hit).collect()
    }

    /// Entries ranked by meaning; see `rank_meaning`.
    pub fn rank_by_meaning(
        &mut self,
        similarity_of: impl Fn(&str) -> Option<f32>,
        project: Option<&str>,
        similar: &HashMap<String, f32>,
        min_similarity: f32,
        limit: usize,
    ) -> (Vec<MeaningHit>, usize, usize) {
        self.load();
        rank_meaning(
            &self.entries,
            similarity_of,
            project,
            similar,
            min_similarity,
            limit,
        )
    }

    /// Up to `limit` distinct texts that have no vector yet (`has` says), this
    /// project's first, then the most used, then the newest.
    pub fn missing_for_meaning(
        &mut self,
        has: impl Fn(&str) -> bool,
        project: Option<&str>,
        limit: usize,
    ) -> Vec<String> {
        self.load();
        let mut missing: Vec<&MemoryEntry> =
            self.entries.iter().filter(|e| !has(&e.content)).collect();
        let mine = |e: &MemoryEntry| match (project, e.project.as_deref()) {
            (Some(want), Some(have)) => want.eq_ignore_ascii_case(have),
            _ => false,
        };
        missing.sort_by(|a, b| {
            mine(b)
                .cmp(&mine(a))
                .then(b.uses.cmp(&a.uses))
                .then(b.created_at.cmp(&a.created_at))
        });
        let mut seen = HashSet::new();
        missing
            .into_iter()
            .filter(|e| seen.insert(e.content.as_str()))
            .take(limit)
            .map(|e| e.content.clone())
            .collect()
    }

    /// (entries with a vector, all entries).
    pub fn meaning_coverage(&mut self, has: impl Fn(&str) -> bool) -> (usize, usize) {
        self.load();
        (
            self.entries.iter().filter(|e| has(&e.content)).count(),
            self.entries.len(),
        )
    }

    pub fn stats(&mut self) -> MemoryStats {
        self.load();
        let mut by_type: HashMap<String, usize> =
            TYPES.iter().map(|t| ((*t).to_string(), 0)).collect();
        let mut projects: Vec<String> = Vec::new();
        for entry in &self.entries {
            *by_type.entry(entry.kind.clone()).or_insert(0) += 1;
            if let Some(p) = &entry.project {
                if !projects.contains(p) {
                    projects.push(p.clone());
                }
            }
        }
        MemoryStats {
            total: self.entries.len(),
            by_type,
            file: self.file.to_string_lossy().into_owned(),
            projects,
        }
    }

    /// Persist pending `uses` bumps. Called on a timer-free path: the next write.
    pub fn flush(&mut self) -> Result<(), String> {
        if self.dirty_uses {
            self.save_uses()
        } else {
            Ok(())
        }
    }
}

/// Built-in pack hits rank a little below what this project taught.
const CORE_SCALE: f64 = 0.85;

/// Query terms minus chat filler and path noise.
pub(crate) fn query_terms(query: &str) -> Vec<String> {
    tokenize(query)
        .into_iter()
        .filter(|t| !QUERY_FILLER.contains(&t.as_str()))
        .collect()
}

/// Content + tags (counted twice: an explicit tag is a stronger signal) + kind, with stems.
fn entry_tokens(entry: &MemoryEntry) -> Vec<String> {
    let tag_text = entry.tags.join(" ");
    let mut tokens = tokenize(&entry.content);
    tokens.extend(tokenize(&tag_text));
    tokens.extend(tokenize(&tag_text));
    tokens.extend(tokenize(&entry.kind));
    with_stems(tokens)
}

fn core_index() -> &'static (Vec<MemoryEntry>, Bm25Index) {
    static CORE: std::sync::OnceLock<(Vec<MemoryEntry>, Bm25Index)> = std::sync::OnceLock::new();
    CORE.get_or_init(|| {
        let entries = crate::neuro_core_pack::entries();
        let mut index = Bm25Index::new();
        for (i, entry) in entries.iter().enumerate() {
            index.add(i, &entry_tokens(entry));
        }
        (entries, index)
    })
}

/// atom-mcp bm25-memory scoring over concepts. `label` marks pack hits, which
/// also need two matched concepts (a tag alone is not enough for them).
#[allow(clippy::too_many_arguments)]
fn score_entries(
    entries: &[MemoryEntry],
    index: &Bm25Index,
    concepts: &[Concept],
    flat: &[String],
    opts: &SearchOptions,
    scale: f64,
    label: Option<&str>,
) -> Vec<(usize, MemoryHit)> {
    let mut out = Vec::new();
    for (id, bm25) in index.search(flat) {
        let Some(entry) = entries.get(id) else {
            continue;
        };
        if !opts.types.is_empty() && !opts.types.contains(&entry.kind) {
            continue;
        }
        let matched: Vec<String> = concepts
            .iter()
            .filter(|c| c.variants.iter().any(|v| index.contains(id, v)))
            .map(|c| c.term.clone())
            .collect();
        let coverage = if concepts.is_empty() {
            0.0
        } else {
            matched.len() as f64 / concepts.len() as f64
        };
        let matched_tags: Vec<&String> = entry
            .tags
            .iter()
            .filter(|tag| {
                concepts
                    .iter()
                    .any(|c| c.variants.iter().any(|v| v == *tag))
            })
            .collect();
        let gate = if label.is_some() {
            opts.min_matched.max(2)
        } else {
            opts.min_matched
        };
        if matched.len() < gate && (label.is_some() || matched_tags.is_empty()) {
            continue;
        }
        // Pack lessons must really fit the task: three concepts, or two covering a third of it.
        if label.is_some() && matched.len() < 3 && coverage < 0.34 {
            continue;
        }

        let mut why = Vec::new();
        let weight = type_weight(&entry.kind);
        let mut value = bm25 * weight;
        if (weight - 1.0).abs() > f64::EPSILON {
            why.push(entry.kind.clone());
        }
        value *= 0.6 + 0.8 * coverage;
        if !matched_tags.is_empty() {
            value *= 1.0 + 0.15 * matched_tags.len() as f64;
            why.push(format!(
                "tagged {}",
                matched_tags
                    .iter()
                    .map(|t| t.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let (factor, note) = project_weight(entry, opts.project.as_deref(), &opts.similar);
        value *= factor;
        if let Some(note) = note {
            why.push(note);
        }
        let standing = f64::from(entry.confirmations.saturating_sub(1).min(4)) * 0.06
            + f64::from(entry.uses.min(6)) * 0.04;
        if standing > 0.0 {
            value *= 1.0 + standing;
            let mut parts = Vec::new();
            if entry.confirmations > 1 {
                parts.push(format!("confirmed {}×", entry.confirmations));
            }
            if entry.uses > 0 {
                parts.push(format!("used {}×", entry.uses));
            }
            why.push(parts.join(", "));
        }
        value *= scale;
        if let Some(label) = label {
            why.push(label.to_string());
        }
        if opts.min_score.is_some_and(|min| value < min) {
            continue;
        }
        out.push((
            id,
            MemoryHit {
                entry: entry.clone(),
                score: (value * 1000.0).round() / 1000.0,
                coverage: (coverage * 100.0).round() / 100.0,
                matched,
                why,
            },
        ));
    }
    out
}

static MEMORY: Mutex<Option<SymbolicMemory>> = Mutex::new(None);

fn default_file() -> PathBuf {
    crate::paths::app_data_root().join(FILE_NAME)
}

pub(crate) fn with_memory<R>(f: impl FnOnce(&mut SymbolicMemory) -> R) -> R {
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let memory = guard.get_or_insert_with(|| SymbolicMemory::new(default_file()));
    f(memory)
}

async fn blocking<R: Send + 'static>(
    f: impl FnOnce(&mut SymbolicMemory) -> R + Send + 'static,
) -> Result<R, String> {
    tauri::async_runtime::spawn_blocking(move || with_memory(f))
        .await
        .map_err(|e| format!("neuro memory task failed: {e}"))
}

fn project_arg(project: Option<String>) -> Option<String> {
    project.as_deref().and_then(project_key)
}

/// Record a memory. `project` is a workspace path; only its last component is kept.
#[tauri::command]
pub async fn neuro_memory_add(
    kind: String,
    content: String,
    tags: Option<Vec<String>>,
    metadata: Option<serde_json::Value>,
    project: Option<String>,
) -> Result<MemoryEntry, String> {
    let meta = match metadata {
        Some(serde_json::Value::Object(map)) => Some(map),
        _ => None,
    };
    let project = project_arg(project);
    blocking(move |m| m.add(&kind, &content, &tags.unwrap_or_default(), meta, project)).await?
}

/// Ranked recall. `minMatched` drops entries sharing fewer distinct query terms (unless tagged).
#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn neuro_memory_search(
    query: String,
    limit: Option<usize>,
    types: Option<Vec<String>>,
    project: Option<String>,
    min_score: Option<f64>,
    min_matched: Option<usize>,
    mark_used: Option<bool>,
) -> Result<Vec<MemoryHit>, String> {
    let similar = match project.clone() {
        Some(path) => tauri::async_runtime::spawn_blocking(move || {
            crate::neuro_profile::similarities_for_path(&path)
        })
        .await
        .unwrap_or_default(),
        None => HashMap::new(),
    };
    let opts = SearchOptions {
        types: types.unwrap_or_default(),
        project: project_arg(project),
        min_score,
        min_matched: min_matched.unwrap_or(0),
        mark_used: mark_used.unwrap_or(true),
        include_core: true,
        similar,
    };
    blocking(move |m| m.search(&query, limit.unwrap_or(8), &opts)).await
}

#[tauri::command]
pub async fn neuro_memory_list(
    types: Option<Vec<String>>,
    project: Option<String>,
) -> Result<Vec<MemoryEntry>, String> {
    let project = project_arg(project);
    blocking(move |m| m.all(&types.unwrap_or_default(), project.as_deref())).await
}

#[tauri::command]
pub async fn neuro_memory_update(
    id: String,
    content: Option<String>,
    tags: Option<Vec<String>>,
) -> Result<MemoryEntry, String> {
    blocking(move |m| m.update(id.trim(), content.as_deref(), tags.as_deref())).await?
}

#[tauri::command]
pub async fn neuro_memory_remove(id: String) -> Result<bool, String> {
    blocking(move |m| m.remove(id.trim())).await?
}

#[tauri::command]
pub async fn neuro_memory_stats() -> Result<MemoryStats, String> {
    blocking(|m| {
        let _ = m.flush();
        m.stats()
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(name: &str) -> SymbolicMemory {
        let dir = std::env::temp_dir().join(format!(
            "neuro-memory-test-{name}-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let _ = std::fs::create_dir_all(&dir);
        SymbolicMemory::new(dir.join(FILE_NAME))
    }

    fn opts() -> SearchOptions {
        SearchOptions {
            mark_used: false,
            ..SearchOptions::default()
        }
    }

    fn names_beside(file: &std::path::Path) -> Vec<String> {
        std::fs::read_dir(file.parent().unwrap())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn saves_leave_no_temp_files_and_keep_a_backup() {
        let mut m = temp_store("tempfiles");
        for i in 0..3 {
            m.add(
                "insight",
                &format!("note number {i} about saving"),
                &[],
                None,
                None,
            )
            .unwrap();
        }
        let names = names_beside(m.file());
        assert!(names.iter().all(|n| !n.contains("tmp.")), "{names:?}");
        assert!(names.iter().any(|n| n.ends_with(".json.bak")), "{names:?}");
    }

    #[test]
    fn a_damaged_store_is_set_aside_and_the_backup_restored() {
        let mut m = temp_store("damaged");
        m.add(
            "rule",
            "Always close the pool in shutdown()",
            &[],
            None,
            None,
        )
        .unwrap();
        let file = m.file().to_path_buf();
        std::fs::write(&file, b"{ \"version\": 1, \"entries\": [ {").unwrap();
        let mut again = SymbolicMemory::new(file.clone());
        assert_eq!(again.all(&[], None).len(), 1, "restored from the backup");
        assert!(names_beside(&file)
            .iter()
            .any(|n| n.contains(".json.corrupt-")));
        let mut third = SymbolicMemory::new(file);
        assert_eq!(third.all(&[], None).len(), 1, "the store reads again");
    }

    #[test]
    fn uses_never_overwrite_what_another_process_wrote() {
        let mut a = temp_store("uses");
        a.add(
            "rule",
            "Prefer the shared pool in database.rs over new clients",
            &[],
            None,
            None,
        )
        .unwrap();
        let file = a.file().to_path_buf();
        let used = SearchOptions {
            mark_used: true,
            ..SearchOptions::default()
        };
        a.search("shared pool database clients", 5, &used);
        assert!(a.dirty_uses, "the recall marked a use, saved later");
        // Another process records something meanwhile.
        let mut b = SymbolicMemory::new(file.clone());
        b.add(
            "failure",
            "Opening a client per request exhausted the connections",
            &[],
            None,
            None,
        )
        .unwrap();
        a.flush().unwrap();
        let mut c = SymbolicMemory::new(file);
        assert_eq!(
            c.all(&[], None).len(),
            2,
            "the other process's entry survives"
        );
    }

    #[test]
    fn two_writers_at_once_keep_every_entry() {
        let file = temp_store("together").file().to_path_buf();
        let writers: Vec<_> = (0..2)
            .map(|w| {
                let file = file.clone();
                std::thread::spawn(move || {
                    let mut m = SymbolicMemory::new(file);
                    for i in 0..12 {
                        m.add(
                            "insight",
                            &format!("writer {w} recorded fact number {i} here"),
                            &[],
                            None,
                            None,
                        )
                        .unwrap();
                    }
                })
            })
            .collect();
        for w in writers {
            w.join().unwrap();
        }
        let mut m = SymbolicMemory::new(file);
        assert_eq!(m.all(&[], None).len(), 24);
    }

    #[test]
    fn same_sentence_twice_is_one_confirmed_entry() {
        let mut m = temp_store("dedupe");
        m.add("rule", "Never call fetch_update in ws.rs", &[], None, None)
            .unwrap();
        let again = m
            .add(
                "rule",
                "  never call   fetch_update in ws.rs ",
                &["mirror".into()],
                None,
                None,
            )
            .unwrap();
        assert_eq!(again.confirmations, 2);
        assert_eq!(again.tags, vec!["mirror".to_string()]);
        assert_eq!(m.all(&[], None).len(), 1);
    }

    #[test]
    fn rejects_unknown_kind_and_empty_content() {
        let mut m = temp_store("reject");
        assert!(m.add("hunch", "x", &[], None, None).is_err());
        assert!(m.add("rule", "   ", &[], None, None).is_err());
    }

    #[test]
    fn rule_outranks_insight_on_the_same_words() {
        let mut m = temp_store("weights");
        m.add(
            "insight",
            "renderTeamShop double counts the strength bonus",
            &[],
            None,
            None,
        )
        .unwrap();
        m.add(
            "rule",
            "renderTeamShop double counts the strength bonus",
            &[],
            None,
            None,
        )
        .unwrap();
        let hits = m.search("team shop strength", 5, &opts());
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].entry.kind, "rule");
        assert!(hits[0].score > hits[1].score);
    }

    #[test]
    fn identifier_split_reaches_camel_case_memory() {
        let mut m = temp_store("split");
        m.add(
            "failure",
            "getScreenLineCount returned stale rows after resize",
            &[],
            None,
            None,
        )
        .unwrap();
        let hits = m.search("screen line count", 5, &opts());
        assert_eq!(hits.len(), 1);
        assert!(hits[0].matched.contains(&"screen".to_string()));
    }

    #[test]
    fn min_matched_gates_single_word_noise_but_tags_pass() {
        let mut m = temp_store("gate");
        m.add(
            "rule",
            "Mirror client counter uses try_update",
            &[],
            None,
            None,
        )
        .unwrap();
        m.add(
            "rule",
            "Keep wallpaper fetches cached",
            &["mirror".into()],
            None,
            None,
        )
        .unwrap();
        let gated = SearchOptions {
            min_matched: 2,
            ..opts()
        };
        let hits = m.search("mirror", 5, &gated);
        assert_eq!(
            hits.len(),
            1,
            "only the tagged entry passes a one-word query"
        );
        assert!(hits[0].entry.content.contains("wallpaper"));
    }

    #[test]
    fn filler_words_do_not_recall() {
        let mut m = temp_store("filler");
        m.add("insight", "please make the code work", &[], None, None)
            .unwrap();
        assert!(m.search("please fix the code", 5, &opts()).is_empty());
    }

    #[test]
    fn project_and_type_filters() {
        let mut m = temp_store("project");
        m.add(
            "rule",
            "Bridge polls every 500ms",
            &[],
            None,
            Some("blackbox-build-main".into()),
        )
        .unwrap();
        m.add(
            "rule",
            "Bridge polls every 500ms in the other tool",
            &[],
            None,
            Some("other".into()),
        )
        .unwrap();
        m.add("insight", "Bridge polls slowly", &[], None, None)
            .unwrap();
        let o = SearchOptions {
            types: vec!["rule".into()],
            project: Some("blackbox-build-main".into()),
            ..opts()
        };
        let hits = m.search("bridge polls", 5, &o);
        assert_eq!(hits.len(), 2);
        assert_eq!(
            hits[0].entry.project.as_deref(),
            Some("blackbox-build-main")
        );
        assert!(hits[0].why.iter().any(|w| w == "this project"));
    }

    #[test]
    fn a_similar_project_outranks_an_unrelated_one() {
        let mut m = temp_store("similar");
        m.add(
            "solution",
            "Cart totals round with Math.round after the discount",
            &[],
            None,
            Some("gta-mod".into()),
        )
        .unwrap();
        m.add(
            "solution",
            "Cart totals round with Math.round once the discount applies",
            &[],
            None,
            Some("shop-admin".into()),
        )
        .unwrap();
        let similar: HashMap<String, f32> = [
            ("shop-admin".to_string(), 0.9),
            ("gta-mod".to_string(), 0.05),
        ]
        .into_iter()
        .collect();
        let o = SearchOptions {
            project: Some("shop".into()),
            similar,
            ..opts()
        };
        let hits = m.search("cart totals round discount", 5, &o);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].entry.project.as_deref(), Some("shop-admin"));
        assert!(
            hits[0]
                .why
                .iter()
                .any(|w| w == "similar project shop-admin (90%)"),
            "{:?}",
            hits[0].why
        );
        assert!(hits[0].score > hits[1].score * 1.4);
    }

    #[test]
    fn meaning_ranks_every_entry_with_a_vector_and_weights_the_project() {
        let entry = |id: &str, content: &str, project: Option<&str>, pack: Option<&str>| {
            let mut metadata = serde_json::Map::new();
            if let Some(p) = pack {
                metadata.insert("pack".into(), serde_json::Value::String(p.into()));
            }
            MemoryEntry {
                id: id.into(),
                kind: "pattern".into(),
                content: content.into(),
                tags: vec![],
                metadata,
                created_at: 1,
                last_used_at: None,
                project: project.map(str::to_string),
                confirmations: 1,
                uses: 0,
            }
        };
        let entries = vec![
            entry("a", "tween the camera", Some("shop"), None),
            entry("b", "luau task.wait", None, Some("train-luau")),
            entry("c", "no vector yet", None, None),
            entry("d", "unrelated", Some("other"), None),
        ];
        let sims: HashMap<&str, f32> = [
            ("tween the camera", 0.6),
            ("luau task.wait", 0.62),
            ("unrelated", 0.1),
        ]
        .into_iter()
        .collect();
        let similar: HashMap<String, f32> =
            [("pack:train-luau".to_string(), 0.0)].into_iter().collect();
        let (hits, embedded, total) = rank_meaning(
            &entries,
            |c| sims.get(c).copied(),
            Some("shop"),
            &similar,
            0.2,
            10,
        );
        assert_eq!((embedded, total), (3, 4));
        assert_eq!(
            hits.iter().map(|h| h.entry.id.as_str()).collect::<Vec<_>>(),
            vec!["a", "b"]
        );
        assert_eq!(hits[0].why, vec!["this project".to_string()]);
        assert!((hits[1].score - 0.527).abs() < 0.002, "{}", hits[1].score);
    }

    #[test]
    fn missing_vectors_come_this_project_first_then_most_used() {
        let mut m = temp_store("missing");
        m.add("insight", "global lesson about tweens", &[], None, None)
            .unwrap();
        m.add(
            "insight",
            "shop lesson about carts",
            &[],
            None,
            Some("shop".into()),
        )
        .unwrap();
        m.add(
            "insight",
            "already embedded lesson",
            &[],
            None,
            Some("shop".into()),
        )
        .unwrap();
        let todo = m.missing_for_meaning(|c| c.starts_with("already"), Some("shop"), 10);
        assert_eq!(
            todo,
            vec![
                "shop lesson about carts".to_string(),
                "global lesson about tweens".to_string()
            ]
        );
        assert_eq!(m.meaning_coverage(|c| c.starts_with("already")), (1, 3));
    }

    #[test]
    fn persists_and_reloads() {
        let mut m = temp_store("persist");
        let file = m.file().to_path_buf();
        let mut meta = serde_json::Map::new();
        meta.insert(
            "pattern".into(),
            serde_json::Value::String("fetch_update".into()),
        );
        m.add(
            "rule",
            "Do not use fetch_update",
            &["atomic".into()],
            Some(meta),
            None,
        )
        .unwrap();
        let mut again = SymbolicMemory::new(file);
        let all = again.all(&[], None);
        assert_eq!(all.len(), 1);
        assert_eq!(
            all[0].metadata.get("pattern").and_then(|v| v.as_str()),
            Some("fetch_update")
        );
    }

    #[test]
    fn a_training_set_is_taught_in_one_pass_and_replaced_cleanly() {
        let mut m = temp_store("replace-pack");
        m.load();
        m.add(
            "insight",
            "Opcode 0AB1 calls a SCM function with its parameters in order.",
            &[],
            None,
            None,
        )
        .unwrap();
        let item = |id: &str, kind: &str, content: &str| PackItem {
            kind: kind.into(),
            content: content.into(),
            tags: vec!["cleo".into()],
            metadata: serde_json::Map::new(),
            knowledge_id: id.into(),
        };
        let first = m
            .replace_pack(
                "cleo",
                vec![
                    item(
                        "a",
                        "insight",
                        "Models must be loaded before a car is created.",
                    ),
                    item(
                        "b",
                        "pattern",
                        "Spawn a car: request the model, load it, then create the car.",
                    ),
                    item(
                        "c",
                        "insight",
                        "Opcode 0AB1 calls a SCM function with its parameters in order.",
                    ),
                    item("d", "nonsense", "Not a memory kind."),
                ],
            )
            .unwrap();
        assert_eq!(
            first,
            PackTaught {
                added: 2,
                confirmed: 1,
                removed: 0,
                skipped: 1
            }
        );
        // Again, with b reworded and a gone: a is removed, b replaced in place, nothing duplicated.
        let second = m
            .replace_pack(
                "cleo",
                vec![
                    item(
                        "b",
                        "pattern",
                        "Spawn a car: request and load its model, then create it.",
                    ),
                    item(
                        "e",
                        "rule",
                        "Never create a car before its model is loaded.",
                    ),
                ],
            )
            .unwrap();
        assert_eq!(
            second,
            PackTaught {
                added: 2,
                confirmed: 0,
                removed: 1,
                skipped: 0
            }
        );
        let owned: Vec<String> = m
            .all(&[], None)
            .into_iter()
            .filter(|e| e.metadata.get("pack").and_then(|v| v.as_str()) == Some("cleo"))
            .map(|e| e.content)
            .collect();
        assert_eq!(
            owned,
            [
                "Spawn a car: request and load its model, then create it.",
                "Never create a car before its model is loaded."
            ]
        );
        assert_eq!(m.all(&[], None).len(), 3);
        let third = m
            .replace_pack(
                "cleo",
                vec![item(
                    "b",
                    "pattern",
                    "Spawn a car: request and load its model, then create it.",
                )],
            )
            .unwrap();
        assert_eq!(
            third,
            PackTaught {
                added: 0,
                confirmed: 1,
                removed: 1,
                skipped: 0
            }
        );
        // Removing the set drops only what it wrote. The sentence it confirmed stays.
        assert_eq!(m.forget_pack("cleo").unwrap(), 1);
        assert!(m
            .all(&[], None)
            .iter()
            .all(|e| e.metadata.get("pack").and_then(|v| v.as_str()) != Some("cleo")));
        assert_eq!(m.all(&[], None).len(), 1);
        assert_eq!(m.forget_pack("cleo").unwrap(), 0);
    }

    #[test]
    fn eviction_never_drops_rules() {
        let mut m = temp_store("evict");
        m.load();
        for i in 0..MAX_ENTRIES {
            m.entries.push(MemoryEntry {
                id: format!("i{i}"),
                kind: if i == 0 {
                    "rule".into()
                } else {
                    "insight".into()
                },
                content: format!("entry {i}"),
                tags: vec![],
                metadata: serde_json::Map::new(),
                created_at: 0,
                last_used_at: None,
                project: None,
                confirmations: 1,
                uses: 0,
            });
        }
        m.add("insight", "one too many", &[], None, None).unwrap();
        assert_eq!(m.entries.len(), MAX_ENTRIES);
        assert!(m.entries.iter().any(|e| e.id == "i0"));
    }

    #[test]
    fn project_key_takes_last_component() {
        assert_eq!(
            project_key(r"C:\Users\dev\Projects\blackbox-build-main\").as_deref(),
            Some("blackbox-build-main")
        );
        assert_eq!(project_key("/home/x/repo").as_deref(), Some("repo"));
        assert_eq!(project_key("  "), None);
    }
}
