/**
 * Optional embedding model for the Coding Agent's recall (its own setting,
 * separate from the custom chat providers). Any OpenAI-compatible
 * /embeddings endpoint; the request runs in Rust (neuro_embed). Memory's
 * vectors live in Rust (`neuro_meaning`); what the WebView embeds itself
 * (queries, code snippets, Enhance drafts) is cached in IndexedDB per model and
 * text, with the hot ones in memory, so each text is embedded once per model
 * and switching back to a model reuses its vectors.
 * Everything here degrades to "no embeddings" (null) instead of failing.
 */

import { invoke, isTauri } from "@/lib/api/host";

export type EmbedConfig = { enabled: boolean; preset: string; baseUrl: string; model: string; apiKey: string };

export const EMBED_PRESETS: Array<{ id: string; label: string; baseUrl: string; model: string }> = [
  { id: "ollama", label: "Ollama (local)", baseUrl: "http://localhost:11434/v1", model: "nomic-embed-text" },
  { id: "lmstudio", label: "LM Studio (local)", baseUrl: "http://localhost:1234/v1", model: "text-embedding-nomic-embed-text-v1.5" },
  { id: "openai", label: "OpenAI", baseUrl: "https://api.openai.com/v1", model: "text-embedding-3-small" },
  { id: "custom", label: "Custom (OpenAI-compatible)", baseUrl: "", model: "" },
];

const KEY = "blackbox-build.code-embed";
const DEFAULT: EmbedConfig = { enabled: false, preset: "ollama", baseUrl: EMBED_PRESETS[0]!.baseUrl, model: EMBED_PRESETS[0]!.model, apiKey: "" };
const listeners = new Set<() => void>();

export function getEmbedConfig(): EmbedConfig {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? { ...DEFAULT, ...(JSON.parse(raw) as Partial<EmbedConfig>) } : DEFAULT;
  } catch {
    return DEFAULT;
  }
}

export function setEmbedConfig(patch: Partial<EmbedConfig>): EmbedConfig {
  const next = { ...getEmbedConfig(), ...patch };
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    /* not remembered */
  }
  for (const l of listeners) l();
  scheduleSync(next);
  return next;
}

/* ---- the Coding Agent's tools use the same model ---- */

let syncTimer: ReturnType<typeof setTimeout> | null = null;

/**
 * Mirror the setting for the Coding Agent's MCP server (`neuro_search`), which
 * cannot read this WebView's storage: the URL and model go to the app's data
 * folder, the API key to the app's secret store (never to a plain config).
 * Debounced, so typing in Settings writes once.
 */
function syncNow(c: EmbedConfig): Promise<void> {
  return invoke<void>("coding_embed_sync", {
    enabled: c.enabled,
    baseUrl: c.baseUrl,
    model: c.model,
    apiKey: c.apiKey || null,
  });
}

function scheduleSync(c: EmbedConfig, delayMs = 600): void {
  if (!isTauri()) return;
  if (syncTimer) clearTimeout(syncTimer);
  syncTimer = setTimeout(() => {
    syncTimer = null;
    void syncNow(c).catch(() => undefined);
  }, delayMs);
}

/** Write the setting for the Rust side now (before asking it to embed). */
export async function syncEmbedConfigNow(): Promise<void> {
  if (!isTauri()) return;
  if (syncTimer) {
    clearTimeout(syncTimer);
    syncTimer = null;
  }
  await syncNow(getEmbedConfig());
}

// Once per app start, so a setting saved by an earlier version reaches the tools too.
if (isTauri()) scheduleSync(getEmbedConfig(), 1500);

export function subscribeEmbedConfig(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function embeddingsActive(c: EmbedConfig = getEmbedConfig()): boolean {
  return c.enabled && !!c.baseUrl.trim() && !!c.model.trim() && isTauri();
}

/* ---- local vector cache (IndexedDB + hot entries in memory) ---- */

function fnv(s: string, seed = 0x811c9dc5): string {
  let h = seed;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 0x01000193) >>> 0;
  return h.toString(36);
}

/** Cache key: the model and two independent hashes of the text (no collisions across tens of thousands of texts). */
export function vectorKey(model: string, text: string): string {
  return `v2|${model}|${fnv(text)}${fnv(text, 0x050c5d1f)}|${text.length}`;
}

/** The key earlier versions used (read once, then copied under the new key). */
const legacyKey = (model: string, text: string) => `${model}:${fnv(text)}:${text.length}`;

/** A vector worth keeping: an empty one, once cached, would never be embedded again. */
function usable(v: unknown): Float32Array | null {
  return v instanceof Float32Array && v.length > 0 ? v : null;
}

const HOT_MAX = 2000;
const hot = new Map<string, Float32Array>();
function remember(key: string, v: Float32Array): void {
  hot.delete(key);
  hot.set(key, v);
  if (hot.size > HOT_MAX) hot.delete(hot.keys().next().value!);
}

let dbp: Promise<IDBDatabase | null> | null = null;
function db(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === "undefined") return Promise.resolve(null);
  dbp ??= new Promise((resolve) => {
    const req = indexedDB.open("blackbox-embeddings", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("v");
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => resolve(null);
  });
  return dbp;
}

/** One read transaction for all the keys. */
async function cacheGet(keys: string[]): Promise<Array<Float32Array | null>> {
  const d = await db();
  if (!d || !keys.length) return keys.map(() => null);
  return new Promise((resolve) => {
    const out: Array<Float32Array | null> = keys.map(() => null);
    let tx: IDBTransaction;
    try {
      tx = d.transaction("v");
    } catch {
      resolve(out);
      return;
    }
    const store = tx.objectStore("v");
    keys.forEach((k, i) => {
      const r = store.get(k);
      r.onsuccess = () => {
        out[i] = usable(r.result);
      };
    });
    tx.oncomplete = () => resolve(out);
    tx.onerror = () => resolve(out);
    tx.onabort = () => resolve(out);
  });
}

async function cachePut(entries: Array<[string, Float32Array]>): Promise<void> {
  const d = await db();
  if (!d || !entries.length) return;
  const tx = d.transaction("v", "readwrite");
  for (const [k, v] of entries) tx.objectStore("v").put(v, k);
}

export async function clearEmbedCache(): Promise<void> {
  hot.clear();
  const d = await db();
  if (d) d.transaction("v", "readwrite").objectStore("v").clear();
}

/** What the embedding model has been doing (shown in Settings > Account > Embed model). */
export type EmbedActivity = { calls: number; texts: number; cached: number; lastAt: number | null; lastMs: number | null; lastError: string | null };
const activity: EmbedActivity = { calls: 0, texts: 0, cached: 0, lastAt: null, lastMs: null, lastError: null };
export function embedActivity(): EmbedActivity {
  return { ...activity };
}

/**
 * Vectors for texts, or null when no embedding model is set up or it fails.
 * Incremental: hot vectors come from memory, the rest from IndexedDB in one
 * read, and only texts this model has never seen are embedded (each distinct
 * text once, in batches of 32).
 */
export async function embed(texts: string[], c: EmbedConfig = getEmbedConfig()): Promise<Float32Array[] | null> {
  if (!texts.length || !embeddingsActive(c)) return null;
  const keys = texts.map((t) => vectorKey(c.model, t));
  try {
    const found: Array<Float32Array | null> = keys.map((k) => usable(hot.get(k)));
    const cold = keys.map((_, i) => i).filter((i) => !found[i]);
    if (cold.length) {
      const stored = await cacheGet(cold.map((i) => keys[i]!));
      cold.forEach((i, j) => {
        found[i] = stored[j] ?? null;
      });
      // Vectors cached under the earlier key format are reused, not re-embedded.
      const legacy = cold.filter((i) => !found[i]);
      if (legacy.length) {
        const old = await cacheGet(legacy.map((i) => legacyKey(c.model, texts[i]!)));
        const moved: Array<[string, Float32Array]> = [];
        legacy.forEach((i, j) => {
          const v = old[j];
          if (v) {
            found[i] = v;
            moved.push([keys[i]!, v]);
          }
        });
        await cachePut(moved);
      }
    }
    // Each distinct missing text is embedded once.
    const firstOf = new Map<string, number>();
    const missing: number[] = [];
    keys.forEach((k, i) => {
      if (found[i] || firstOf.has(k)) return;
      firstOf.set(k, i);
      missing.push(i);
    });
    activity.cached += texts.length - missing.length;
    for (let at = 0; at < missing.length; at += 32) {
      const batch = missing.slice(at, at + 32);
      const t0 = performance.now();
      const vecs = await invoke<number[][]>("neuro_embed", { baseUrl: c.baseUrl, apiKey: c.apiKey || null, model: c.model, texts: batch.map((i) => texts[i]!.slice(0, 8000)) });
      activity.calls += 1;
      activity.texts += batch.length;
      activity.lastMs = Math.round(performance.now() - t0);
      activity.lastError = null;
      const put: Array<[string, Float32Array]> = [];
      batch.forEach((i, j) => {
        // An empty answer is not a vector: it is not cached, so the text is embedded again next time.
        const v = usable(Float32Array.from(vecs[j] ?? []));
        if (!v) return;
        found[i] = v;
        put.push([keys[i]!, v]);
      });
      await cachePut(put);
    }
    keys.forEach((k, i) => {
      const v = found[i] ?? found[firstOf.get(k) ?? -1] ?? null;
      found[i] = v;
      if (v) remember(k, v);
    });
    activity.lastAt = Date.now();
    for (const l of listeners) l();
    return found.map((v) => v ?? new Float32Array());
  } catch (e) {
    activity.lastError = String(e).slice(0, 300);
    activity.lastAt = Date.now();
    for (const l of listeners) l();
    return null;
  }
}

let readyAt = 0;
let readying: Promise<EmbedReadiness> | null = null;

export type EmbedReadiness = { ready: boolean; ms: number; error?: string };

/** The embedding model just answered (a send's own embedding): it is loaded. */
export function noteEmbedReady(): void {
  readyAt = Date.now();
}

/**
 * Load the embedding model before the pipeline needs it: a local Ollama that is
 * not running is started, and this resolves once the model answers (a cold 8B
 * model takes ten seconds or more). Instant when it answered in the last minute.
 */
export function ensureEmbedModel(timeoutMs = 90_000): Promise<EmbedReadiness> {
  if (!isTauri() || !embeddingsActive()) return Promise.resolve({ ready: false, ms: 0 });
  const recent = Date.now() - readyAt < 60_000 || (!!activity.lastAt && !activity.lastError && Date.now() - activity.lastAt < 60_000);
  if (recent) return Promise.resolve({ ready: true, ms: 0 });
  readying ??= invoke<{ on: boolean; ready: boolean; ms: number; error: string | null }>("coding_embed_ready", { timeoutMs })
    .then((r) => {
      if (r.ready) readyAt = Date.now();
      return { ready: r.ready, ms: r.ms, ...(r.error ? { error: r.error } : {}) };
    })
    .catch((e: unknown) => ({ ready: false, ms: 0, error: String(e) }))
    .finally(() => {
      readying = null;
    });
  return readying;
}

/**
 * The Coding Agent's periodic refresh that keeps the model loaded while it is in
 * use. The host skips it while the app sits hidden in the tray, so a closed
 * window never keeps the model in memory.
 */
export function keepEmbedModelWarm(): void {
  if (!isTauri() || !embeddingsActive()) return;
  void invoke<{ ready: boolean }>("coding_embed_ready", { timeoutMs: 60_000, keepWarm: true })
    .then((r) => {
      if (r.ready) readyAt = Date.now();
    })
    .catch(() => undefined);
}

/** While a send is being packed, background embedding fills hold their next batch (`0` ends it; at most 30 s). */
export function embedPriority(ms: number): void {
  if (isTauri() && embeddingsActive()) void invoke("coding_embed_priority", { ms }).catch(() => undefined);
}

/** Load the model early (fire and forget): the first real recall then finds it ready. */
export function warmEmbeddings(text: string): void {
  if (embeddingsActive() && text.trim()) void embed([text.slice(0, 2000)]).catch(() => null);
}

/** One round trip to check a configuration: dimensions and time taken. */
export async function testEmbedding(c: EmbedConfig): Promise<{ dims: number; ms: number }> {
  const t0 = performance.now();
  const vecs = await invoke<number[][]>("neuro_embed", { baseUrl: c.baseUrl, apiKey: c.apiKey || null, model: c.model, texts: ["Blackbox Build embedding test"] });
  return { dims: vecs[0]?.length ?? 0, ms: Math.round(performance.now() - t0) };
}

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    dot += a[i]! * b[i]!;
    na += a[i]! * a[i]!;
    nb += b[i]! * b[i]!;
  }
  return na && nb ? dot / Math.sqrt(na * nb) : 0;
}

/** Reciprocal-rank fusion of several ranked id lists (k = 60). */
export function rrf(lists: string[][], k = 60): Map<string, number> {
  const scores = new Map<string, number>();
  for (const list of lists) list.forEach((id, rank) => scores.set(id, (scores.get(id) ?? 0) + 1 / (k + rank + 1)));
  return scores;
}
