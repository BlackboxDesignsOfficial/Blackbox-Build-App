//! Embedding vectors on disk for the Coding Agent's `neuro_search`.
//!
//! One append-only file per embedding model under `{app data}/embeddings/`,
//! shared by every session (file locks), each vector stored normalised and
//! int8-quantised with its scale: about a quarter of f32 and plenty for
//! ranking. Keys are 64-bit FNV-1a hashes of whatever identifies the text
//! (model, path, symbol range, file stamp), so a lookup never needs the text.
//!
//! Record: key u64 LE · dims u16 LE · scale f32 LE · dims × i8.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use fs2::FileExt;

const MAGIC: &[u8; 6] = b"BBEV1\n";
/// A cache file past this size starts over (old vectors are re-made on demand).
const MAX_FILE: u64 = 256 * 1024 * 1024;
const MAX_DIMS: usize = 8192;

/// A normalised vector: `scale * q[i] / 127` ≈ the unit vector's component.
#[derive(Clone, Debug)]
pub struct QVec {
    pub scale: f32,
    pub q: Vec<i8>,
}

pub fn fnv64(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            h ^= 0x1f;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for b in *part {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Normalise and quantise; None for an empty or all-zero vector.
pub fn quantize(v: &[f32]) -> Option<QVec> {
    if v.is_empty() || v.len() > MAX_DIMS {
        return None;
    }
    let norm = v
        .iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= f64::EPSILON {
        return None;
    }
    let unit: Vec<f64> = v.iter().map(|x| f64::from(*x) / norm).collect();
    let max = unit.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if max <= f64::EPSILON {
        return None;
    }
    let q = unit
        .iter()
        .map(|x| (x / max * 127.0).round().clamp(-127.0, 127.0) as i8)
        .collect();
    Some(QVec {
        scale: max as f32,
        q,
    })
}

/// ≈ cosine similarity of the two original vectors.
pub fn similarity(a: &QVec, b: &QVec) -> f32 {
    if a.q.len() != b.q.len() {
        return 0.0;
    }
    let dot: i64 =
        a.q.iter()
            .zip(&b.q)
            .map(|(x, y)| i64::from(*x) * i64::from(*y))
            .sum();
    (dot as f64 * f64::from(a.scale) * f64::from(b.scale) / (127.0 * 127.0)) as f32
}

/// Where the whole records end, when the bytes after `from` (a record boundary
/// already read) end in a damaged or partial record; None when they are whole.
fn damaged_tail(file: &mut std::fs::File, from: u64) -> Option<u64> {
    let len = file.metadata().ok()?.len();
    if len <= from {
        return None;
    }
    let mut bytes = Vec::new();
    file.seek(SeekFrom::Start(from)).ok()?;
    file.read_to_end(&mut bytes).ok()?;
    let mut i = 0usize;
    if from == 0 {
        if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
            return Some(0);
        }
        i = MAGIC.len();
    }
    while i < bytes.len() {
        if i + 14 > bytes.len() {
            return Some(from + i as u64);
        }
        let dims = u16::from_le_bytes([bytes[i + 8], bytes[i + 9]]) as usize;
        let scale =
            f32::from_le_bytes([bytes[i + 10], bytes[i + 11], bytes[i + 12], bytes[i + 13]]);
        if dims == 0 || dims > MAX_DIMS || !scale.is_finite() || i + 14 + dims > bytes.len() {
            return Some(from + i as u64);
        }
        i += 14 + dims;
    }
    None
}

pub struct Store {
    path: PathBuf,
    map: HashMap<u64, QVec>,
    /// Bytes of the file already read (records other sessions append later are picked up).
    read_to: u64,
}

impl Store {
    fn new(path: PathBuf) -> Self {
        let mut s = Store {
            path,
            map: HashMap::new(),
            read_to: 0,
        };
        s.refresh();
        s
    }

    pub fn get(&self, key: u64) -> Option<&QVec> {
        self.map.get(&key)
    }

    /// Read records appended since the last read (by this or another session).
    pub fn refresh(&mut self) {
        let Ok(mut file) = std::fs::File::open(&self.path) else {
            self.map.clear();
            self.read_to = 0;
            return;
        };
        let len = file.metadata().map(|m| m.len()).unwrap_or(0);
        if len > MAX_FILE {
            drop(file);
            let _ = std::fs::remove_file(&self.path);
            self.map.clear();
            self.read_to = 0;
            return;
        }
        if len < self.read_to {
            // The file was replaced: start over.
            self.map.clear();
            self.read_to = 0;
        }
        if len == self.read_to {
            return;
        }
        let _ = FileExt::lock_shared(&file);
        let mut bytes = Vec::new();
        let start = self.read_to;
        let ok = file.seek(SeekFrom::Start(start)).is_ok() && file.read_to_end(&mut bytes).is_ok();
        let _ = FileExt::unlock(&file);
        if !ok {
            return;
        }
        let mut i = 0usize;
        if start == 0 {
            if bytes.len() < MAGIC.len() {
                return; // being created
            }
            if &bytes[..MAGIC.len()] != MAGIC {
                // Not ours, or damaged: start a fresh cache.
                drop(file);
                let _ = std::fs::remove_file(&self.path);
                self.map.clear();
                return;
            }
            i = MAGIC.len();
        }
        while i + 14 <= bytes.len() {
            let key = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap_or_default());
            let dims =
                u16::from_le_bytes(bytes[i + 8..i + 10].try_into().unwrap_or_default()) as usize;
            let scale = f32::from_le_bytes(bytes[i + 10..i + 14].try_into().unwrap_or_default());
            if dims == 0 || dims > MAX_DIMS || !scale.is_finite() {
                break; // damaged tail: ignore the rest
            }
            if i + 14 + dims > bytes.len() {
                break; // a record still being written
            }
            let q: Vec<i8> = bytes[i + 14..i + 14 + dims]
                .iter()
                .map(|b| *b as i8)
                .collect();
            self.map.insert(key, QVec { scale, q });
            i += 14 + dims;
        }
        self.read_to = start + i as u64;
    }

    /// Quantise and append vectors (one locked write).
    pub fn put_many(&mut self, items: Vec<(u64, Vec<f32>)>) {
        let mut buf = Vec::new();
        let mut fresh = Vec::new();
        for (key, v) in items {
            let Some(qv) = quantize(&v) else { continue };
            buf.extend_from_slice(&key.to_le_bytes());
            buf.extend_from_slice(&(qv.q.len() as u16).to_le_bytes());
            buf.extend_from_slice(&qv.scale.to_le_bytes());
            buf.extend(qv.q.iter().map(|x| *x as u8));
            fresh.push((key, qv));
        }
        if fresh.is_empty() {
            return;
        }
        if let Some(dir) = self.path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        // Read + write, not append: on Windows an append-only handle lacks the
        // GENERIC_READ / GENERIC_WRITE access LockFileEx needs, so the lock
        // (and with it every write) would fail. The end is found under the lock.
        let opened = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&self.path);
        if let Ok(mut file) = opened {
            if FileExt::lock_exclusive(&file).is_ok() {
                // A record cut short (a session killed mid-write) would shift every
                // record appended after it: cut back to the last whole record first.
                if let Some(whole) = damaged_tail(&mut file, self.read_to) {
                    let _ = file.set_len(whole);
                }
                let mut ok = match file.seek(SeekFrom::End(0)) {
                    Ok(0) => file.write_all(MAGIC).is_ok(),
                    Ok(_) => true,
                    Err(_) => false,
                };
                if ok {
                    ok = file.write_all(&buf).is_ok();
                    let _ = file.flush();
                }
                let _ = FileExt::unlock(&file);
                if !ok {
                    tracing::debug!(target: "blackbox_build::neuro_vectors", "could not append to the vector cache");
                }
            }
        }
        // What other sessions appended meanwhile comes in on the next refresh;
        // ours is usable right away.
        for (key, qv) in fresh {
            self.map.insert(key, qv);
        }
    }
}

/// The store for one embedding model (base URL + model name), loaded once per process.
pub fn with_store<R>(model_key: &str, f: impl FnOnce(&mut Store) -> R) -> R {
    static STORES: OnceLock<Mutex<HashMap<u64, Store>>> = OnceLock::new();
    let id = fnv64(&[model_key.as_bytes()]);
    let mut guard = STORES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let store = guard.entry(id).or_insert_with(|| {
        let path = crate::paths::app_data_root()
            .join("embeddings")
            .join(format!("{id:016x}.bin"));
        Store::new(path)
    });
    store.refresh();
    f(store)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantised_similarity_tracks_cosine() {
        let a = [0.9f32, 0.1, 0.4, -0.2];
        let b = [0.8f32, 0.2, 0.5, -0.1];
        let c = [-0.5f32, 0.9, -0.3, 0.6];
        let (qa, qb, qc) = (
            quantize(&a).unwrap(),
            quantize(&b).unwrap(),
            quantize(&c).unwrap(),
        );
        let cos = |x: &[f32], y: &[f32]| {
            let d: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
            let nx: f32 = x.iter().map(|p| p * p).sum::<f32>().sqrt();
            let ny: f32 = y.iter().map(|p| p * p).sum::<f32>().sqrt();
            d / (nx * ny)
        };
        assert!((similarity(&qa, &qb) - cos(&a, &b)).abs() < 0.02);
        assert!((similarity(&qa, &qc) - cos(&a, &c)).abs() < 0.02);
        assert!(similarity(&qa, &qb) > similarity(&qa, &qc));
        assert!(quantize(&[0.0, 0.0]).is_none());
    }

    #[test]
    fn store_round_trips_and_reads_appends() {
        let dir = std::env::temp_dir().join(format!("bb-vectors-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.bin");
        let mut one = Store::new(path.clone());
        one.put_many(vec![(1, vec![1.0, 0.0, 0.0]), (2, vec![0.0, 1.0, 0.0])]);
        let mut two = Store::new(path.clone());
        assert_eq!(two.map.len(), 2);
        one.put_many(vec![(3, vec![0.0, 0.0, 2.0])]);
        two.refresh();
        assert_eq!(two.map.len(), 3);
        let s = similarity(two.get(3).unwrap(), &quantize(&[0.0, 0.0, 1.0]).unwrap());
        assert!(s > 0.99, "{s}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_cut_short_is_dropped_before_the_next_append() {
        let dir = std::env::temp_dir().join(format!("bb-vectors-cut-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cut.bin");
        let mut first = Store::new(path.clone());
        first.put_many(vec![(1, vec![0.5, 0.5, 0.1])]);
        // A session killed mid-write leaves half a record behind.
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        f.write_all(&7u64.to_le_bytes()).unwrap();
        f.write_all(&3u16.to_le_bytes()).unwrap();
        drop(f);
        let mut next = Store::new(path.clone());
        next.put_many(vec![(2, vec![0.1, 0.9, 0.2])]);
        let fresh = Store::new(path);
        assert!(fresh.get(1).is_some(), "the record before the cut is kept");
        assert!(fresh.get(2).is_some(), "the next append lines up again");
        assert!(fresh.get(7).is_none(), "the cut record is gone");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
