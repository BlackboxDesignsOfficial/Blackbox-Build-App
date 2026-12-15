/**
 * Neurosymbolic Workspace: a Pulsar-style editor over real folders on this PC,
 * with the symbolic engine underneath and the Grok Build CLI as the neural side.
 *
 *   left    workspace folders (any folder on the PC, remembered) + search
 *   centre  editable file tabs (CodeMirror), outline, live symbolic diagnostics
 *   bottom  tool dock: Check · Graph · Memory · Training sets · Overview
 *   right   the app's own CLI chat (real session, tools, approvals, MCP)
 *
 * Everything that needs judgement goes to the CLI: it sees what is open,
 * selected and unsaved (WORKSPACE prompt block), receives hand-offs, and its
 * edits reload clean tabs as they land. Saves run the guide's before → after
 * checks (parse, duplication, rules) and never silently overwrite a file that
 * changed on disk (the agent's edit or another program's).
 */

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { outlineSymbols } from "@/lib/contextPack";
import { isTauri } from "@/lib/api/host";
import {
  fsCreate,
  fsList,
  fsNewProject,
  fsPickFolder,
  fsReadText,
  fsRename,
  fsReveal,
  fsStat,
  fsWriteText,
  neuroRun,
  type FsItem,
  type RunResult,
} from "@/lib/api/neuroFs";
import * as ws from "@/lib/api/neuroWorkspace";
import { projectsList } from "@/lib/api/project";
import { installBuiltinPacks } from "@/lib/builtinPacks";
import { primeMemoryEmbeddings } from "@/lib/fusedRecall";
import { ensureEmbedModel, keepEmbedModelWarm } from "@/lib/embeddings";
import { checkSyntax } from "@/lib/neuroVerify";
import { eolOf, toLf, withEol, type Eol } from "@/lib/lineEndings";
import { isMarkupPath, lintMarkup } from "@/lib/markupLint";
import { playSystemSound } from "@/lib/systemSounds";
import { openHtmlPreviewWindow, publishPreviewPage, setPreviewOverride } from "@/lib/htmlPreviewBridge";
import { neuroMemoryList } from "@/lib/api/neuroMemory";
import { neuroTaskProblems } from "@/lib/api/neuroTasks";
import { setProjectRules, type KernelRule } from "@/lib/vendor/htmlLintKernel";
import {
  activateTab,
  addFolder,
  closeNeuroWorkspace,
  closeTab,
  dirName,
  getNeuroWorkspace,
  handToChat,
  hidePath,
  joinPath,
  normPath,
  openFile,
  openNeuroWorkspace,
  openPath,
  removeFolder,
  renameTabs,
  setChatVisible,
  setDirty,
  setLastRun,
  setProblems,
  setDockOpen,
  setNeuroWorkspaceTab,
  setSelection,
  setWorkspaceRoot,
  showGraph,
  tabPath,
  unhidePath,
  useNeuroWorkspace,
} from "@/lib/neuroWorkspaceStore";
import { NeuroChatPanel } from "./NeuroChat";
import { Dock } from "./NeuroWorkspaceTools";
import { WorkspaceEditor, type EditorDiag, type EditorSel } from "./WorkspaceEditor";

const DIM_DIRS = new Set(["node_modules", ".git", "target", "dist", ".neuro-backup", ".neuro-logs", "__pycache__", ".next", "out", "build", ".tauri-web"]);
const POLL_MS = 3000;
/** Build / test problems the agent's runs recorded: re-read this often while visible. */
const TASK_POLL_MS = 15_000;

const keyOf = (abs: string) => normPath(abs).toLowerCase();
const baseName = (p: string) => normPath(p).split("/").pop() || p;

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function NeuroIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <circle cx="12" cy="12" r="2.4" />
      <circle cx="5" cy="6" r="1.8" />
      <circle cx="19" cy="6" r="1.8" />
      <circle cx="5" cy="18" r="1.8" />
      <circle cx="19" cy="18" r="1.8" />
      <path d="M6.5 7.2 10.2 10.6M17.5 7.2l-3.7 3.4M6.5 16.8l3.7-3.4M17.5 16.8l-3.7-3.4" />
    </svg>
  );
}

/** Sidebar entry: switches the main area to the Neurosymbolic pane (like Kanban). */
export function NeuroWorkspaceNavButton({ active }: { active: boolean }) {
  return (
    <button
      type="button"
      className={"nav-item" + (active ? " nav-item--active" : "")}
      onClick={() => window.dispatchEvent(new CustomEvent("bb:navigate-neuro"))}
      data-testid="nav-neuro-workspace"
    >
      <span className="nav-item__icon">
        <NeuroIcon />
      </span>
      Coding Agent
    </button>
  );
}

/**
 * The Neurosymbolic pane: a normal main pane (the regular top bar stays).
 * `cliProject` only seeds the first workspace folder; the pane's chat runs its
 * own CLI session in the selected workspace folder.
 */
export function NeuroWorkspacePane({ cliProject }: { cliProject: string | null }) {
  const s = useNeuroWorkspace();
  const [notice, setNotice] = useState("");
  const [creating, setCreating] = useState(false);

  useEffect(() => {
    openNeuroWorkspace();
    // The markup linter enforces the project's learned rules too (shared symbolic memory).
    void neuroMemoryList()
      .then((list) => setProjectRules(list.filter((e) => e.type === "rule" && typeof e.metadata?.pattern === "string") as KernelRule[]))
      .catch(() => {
        /* the pack still applies */
      });
    // Load the embedding model as soon as the Coding Agent opens, and keep it loaded while it
    // stays open and in use (every ten minutes, one tiny request; never from the tray), so no
    // request waits for it.
    let keepWarm: ReturnType<typeof setInterval> | null = null;
    if (isTauri()) {
      void ensureEmbedModel(120_000);
      keepWarm = setInterval(keepEmbedModelWarm, 10 * 60_000);
      // Embed memory in the background so recall by meaning is ready (no-op without an embedding model).
      void primeMemoryEmbeddings().catch(() => 0);
      // Built-in training sets: web development, responsive design, drawing quality.
      void installBuiltinPacks()
        .then((msg) => {
          if (msg) setNotice(msg);
        })
        .catch(() => {
          /* retried next time */
        });
    }
    return () => {
      if (keepWarm) clearInterval(keepWarm);
      closeNeuroWorkspace();
    };
  }, []);

  useEffect(() => {
    if (s.folders.length === 0 && cliProject) addFolder(cliProject);
    else if (!s.root && s.folders[0]) setWorkspaceRoot(s.folders[0]);
  }, [s.folders, s.root, cliProject]);

  const root = s.root ?? "";
  return (
    <section className="nw" aria-label="Coding Agent">
      <div className="nw__head">
        <div className="nw__actions">
          <button
            type="button"
            className={"nw-toggle" + (creating ? " is-on" : "")}
            onClick={() => setCreating(!creating)}
            title={`Create an empty project folder in ${PROJECTS_HOME} and open it`}
          >
            New Project
          </button>
          <button
            type="button"
            className="nw-toggle"
            onClick={async () => {
              try {
                const picked = await fsPickFolder();
                if (picked) addFolder(picked);
              } catch (e) {
                setNotice(errText(e));
              }
            }}
            title="Add a folder from this PC to the workspace"
          >
            Add folder
          </button>
          <button
            type="button"
            className={"nw-toggle" + (s.dockOpen ? " is-on" : "")}
            data-sfx="sidebar-toggle"
            onClick={() => setDockOpen(!s.dockOpen)}
            title="Check, Graph, Memory, Training sets and Overview; Memory, Training sets and Overview work without a project"
          >
            Tools
          </button>
          <button
            type="button"
            className={"nw-toggle" + (s.chat ? " is-on" : "")}
            data-sfx="sidebar-toggle"
            onClick={() => setChatVisible(!s.chat)}
            title="This workspace's own Grok Build CLI chat"
          >
            Chat
          </button>
        </div>
        <span className="nw-grow" />
        <span className="nw__cli" title={root}>
          {root ? `folder · ${baseName(root)}` : "no folder"}
        </span>
      </div>
      {creating ? (
        <NewProjectForm
          onDone={(path, message) => {
            setCreating(false);
            if (path) addFolder(path);
            if (message) setNotice(message);
          }}
        />
      ) : null}
      {notice ? (
        <p className="nw-sub nw__pad" role="status">
          {notice}
        </p>
      ) : null}
      {!isTauri() ? (
        <p className="nw__empty nw__pad">The workspace runs in the desktop app.</p>
      ) : (
        <div className={"nw__grid" + (s.dockOpen ? " has-dock" : "") + (s.chat ? " has-chat" : "")}>
          <Explorer />
          <Editor />
          {s.dockOpen ? <Dock root={root} /> : null}
          {s.chat ? <NeuroChatPanel folder={root || null} /> : null}
        </div>
      )}
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* New Project: an empty folder in Documents/Blackbox Code Projects    */
/* ------------------------------------------------------------------ */

/** Where New Project saves (the host's `neuro_fs::PROJECTS_FOLDER` in Documents). */
const PROJECTS_HOME = "Documents › Blackbox Code Projects";

function NewProjectForm({ onDone }: { onDone: (path: string | null, message?: string) => void }) {
  const [name, setName] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const create = async () => {
    const n = name.trim();
    if (!n || busy) return;
    setBusy(true);
    setError("");
    try {
      const path = await fsNewProject(n);
      onDone(path, path ? `Created ${n} (${path}). It is open in Folders, and the chat works in it.` : undefined);
    } catch (e) {
      setError(errText(e));
      setBusy(false);
    }
  };
  return (
    <div className="nw-newproject nw__pad" role="group" aria-label="New Project">
      <input
        className="nw-input nw-grow"
        autoFocus
        value={name}
        placeholder="Project name"
        aria-label="Project name"
        onChange={(e) => {
          setName(e.target.value);
          setError("");
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") void create();
          if (e.key === "Escape") onDone(null);
        }}
      />
      <button type="button" className="nw-btn nw-btn--primary" disabled={!name.trim() || busy} onClick={() => void create()}>
        {busy ? "Creating…" : "Create"}
      </button>
      <button type="button" className="nw-btn" onClick={() => onDone(null)}>
        Cancel
      </button>
      <span className="nw-hint">Saved in {PROJECTS_HOME}</span>
      {error ? <span className="nw-error">{error}</span> : null}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Explorer: workspace folders on this PC                              */
/* ------------------------------------------------------------------ */

function Explorer() {
  const [mode, setMode] = useState<"tree" | "search">("tree");
  const { root } = useNeuroWorkspace();
  return (
    <aside className="nw-explorer">
      <div className="nw-seg">
        <button type="button" className={"nw-seg__btn" + (mode === "tree" ? " is-on" : "")} onClick={() => setMode("tree")}>
          Folders
        </button>
        <button type="button" className={"nw-seg__btn" + (mode === "search" ? " is-on" : "")} onClick={() => setMode("search")}>
          Search
        </button>
      </div>
      <PathBar />
      {mode === "tree" ? <FolderTree /> : root ? <SearchPanel root={root} /> : <p className="nw__empty nw__pad">Add a folder first.</p>}
    </aside>
  );
}

function PathBar() {
  const [value, setValue] = useState("");
  const [error, setError] = useState("");
  const go = async () => {
    const p = value.trim().replace(/^"|"$/g, "");
    if (!p) return;
    try {
      const [st] = await fsStat([p]);
      if (!st?.exists) {
        setError("not found");
        return;
      }
      if (st.isDir) addFolder(p);
      else openPath(p);
      setValue("");
      setError("");
    } catch (e) {
      setError(errText(e));
    }
  };
  return (
    <div className="nw-pathbar">
      <input
        className="nw-input"
        value={value}
        placeholder="Open path… (folder or file)"
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") void go();
        }}
      />
      {error ? <span className="nw-error">{error}</span> : null}
    </div>
  );
}

type Pending = { kind: "file" | "folder" | "rename"; dir: string; target?: string; name: string };

function FolderTree() {
  const s = useNeuroWorkspace();
  const [open, setOpen] = useState<Record<string, string>>({});
  const [children, setChildren] = useState<Record<string, FsItem[]>>({});
  const [pending, setPending] = useState<Pending | null>(null);
  const [suggest, setSuggest] = useState<Array<{ name: string; path: string }>>([]);
  const [error, setError] = useState("");
  const inflight = useRef(new Set<string>());
  const activeAbs = s.tabs[s.active] ? tabPath(s.tabs[s.active]!) : "";
  const dirty = useMemo(() => new Set(s.dirty.map(keyOf)), [s.dirty]);
  const hiddenSet = useMemo(() => new Set(s.hidden.map(keyOf)), [s.hidden]);

  useEffect(() => {
    setOpen((o) => {
      let changed = false;
      const out = { ...o };
      for (const f of s.folders) {
        if (!(keyOf(f) in out)) {
          out[keyOf(f)] = f;
          changed = true;
        }
      }
      return changed ? out : o;
    });
  }, [s.folders]);

  useEffect(() => {
    for (const [key, abs] of Object.entries(open)) {
      if (children[key] || inflight.current.has(key)) continue;
      inflight.current.add(key);
      void fsList(abs)
        .then((list) => setChildren((c) => ({ ...c, [key]: list })))
        .catch((e) => {
          setChildren((c) => ({ ...c, [key]: [] }));
          setError(errText(e));
        })
        .finally(() => inflight.current.delete(key));
    }
  }, [open, children]);

  // The agent may have created files: refresh listings after each of its turns.
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    const refreshAll = () => setChildren({});
    // Debounced: a burst of agent edits refreshes the listings once.
    const onEdit = () => {
      if (timer) clearTimeout(timer);
      timer = setTimeout(refreshAll, 400);
    };
    window.addEventListener("bb:neuro-turn", refreshAll);
    window.addEventListener("bb:neuro-edit", onEdit);
    return () => {
      if (timer) clearTimeout(timer);
      window.removeEventListener("bb:neuro-turn", refreshAll);
      window.removeEventListener("bb:neuro-edit", onEdit);
    };
  }, []);

  useEffect(() => {
    if (s.folders.length) return;
    let live = true;
    void projectsList()
      .then((list) => {
        if (live) setSuggest(list.filter((p) => p.path).map((p) => ({ name: p.name, path: p.path })));
      })
      .catch(() => {
        /* no suggestions */
      });
    return () => {
      live = false;
    };
  }, [s.folders.length]);

  const toggle = (abs: string) =>
    setOpen((o) => {
      const out = { ...o };
      if (keyOf(abs) in out) delete out[keyOf(abs)];
      else out[keyOf(abs)] = abs;
      return out;
    });
  const refresh = (dir: string) =>
    setChildren((c) => {
      const out = { ...c };
      delete out[keyOf(dir)];
      return out;
    });

  const commit = async (p: Pending) => {
    const name = p.name.trim();
    setPending(null);
    if (!name) return;
    try {
      if (p.kind === "rename" && p.target) {
        const to = joinPath(dirName(p.target), name);
        await fsRename(p.target, to);
        renameTabs(p.target, to);
        refresh(dirName(p.target));
      } else {
        const path = joinPath(p.dir, name);
        await fsCreate(path, p.kind === "folder");
        setOpen((o) => ({ ...o, [keyOf(p.dir)]: p.dir }));
        refresh(p.dir);
        if (p.kind === "file") openPath(path);
      }
      setError("");
    } catch (e) {
      setError(errText(e));
    }
  };

  const nameInput = (p: Pending, indent: number) => (
    <input
      autoFocus
      className="nw-input nw-tree__input"
      style={{ marginLeft: indent }}
      value={p.name}
      placeholder={p.kind === "file" ? "new-file.ts" : p.kind === "folder" ? "new-folder" : "new name"}
      onChange={(e) => setPending({ ...p, name: e.target.value })}
      onKeyDown={(e) => {
        if (e.key === "Enter") void commit(p);
        if (e.key === "Escape") setPending(null);
      }}
      onBlur={() => setPending(null)}
    />
  );

  const acts = (abs: string, isDir: boolean, extra?: ReactNode) => (
    <span className="nw-tree__acts">
      {isDir ? (
        <>
          <button type="button" title="New file" onClick={() => setPending({ kind: "file", dir: abs, name: "" })}>
            +file
          </button>
          <button type="button" title="New folder" onClick={() => setPending({ kind: "folder", dir: abs, name: "" })}>
            +dir
          </button>
        </>
      ) : (
        <button type="button" title="Rename" onClick={() => setPending({ kind: "rename", dir: dirName(abs), target: abs, name: baseName(abs) })}>
          ren
        </button>
      )}
      <button type="button" title="Reveal in Explorer" onClick={() => void fsReveal(abs)}>
        ⤴
      </button>
      {extra}
    </span>
  );

  const renderDir = (dir: string, depth: number): ReactNode => (
    <ul className="nw-tree">
      {pending && pending.kind !== "rename" && keyOf(pending.dir) === keyOf(dir) ? <li>{nameInput(pending, 22 + depth * 12)}</li> : null}
      {(children[keyOf(dir)] ?? [])
        .filter((item) => !hiddenSet.has(keyOf(item.path)))
        .map((item) => {
        const key = keyOf(item.path);
        if (pending?.kind === "rename" && pending.target && keyOf(pending.target) === key) {
          return <li key={key}>{nameInput(pending, 22 + depth * 12)}</li>;
        }
        if (item.isDir) {
          const isOpen = key in open;
          return (
            <li key={key} className="nw-tree__item">
              <button
                type="button"
                className={"nw-tree__row" + (DIM_DIRS.has(item.name) ? " is-dim" : "")}
                style={{ paddingLeft: 8 + depth * 12 }}
                onClick={() => toggle(item.path)}
                title={item.path}
              >
                <span className="nw-tree__chev">{isOpen ? "▾" : "▸"}</span>
                {item.name}
              </button>
              {acts(item.path, true, <button type="button" title="Remove from workspace (stays on disk)" data-sfx="taskbar-close" onClick={() => hidePath(item.path)}>
                  ✕
                </button>)}
              {isOpen ? renderDir(item.path, depth + 1) : null}
            </li>
          );
        }
        const on = key === keyOf(activeAbs);
        return (
          <li key={key} className="nw-tree__item">
            <button
              type="button"
              className={"nw-tree__row is-file" + (on ? " is-on" : "")}
              style={{ paddingLeft: 20 + depth * 12 }}
              onClick={() => openPath(item.path)}
              title={item.path}
            >
              {item.name}
              {dirty.has(key) ? <span className="nw-filetab__dot" title="Unsaved" /> : null}
            </button>
            {acts(item.path, false, <button type="button" title="Remove from workspace (stays on disk)" data-sfx="taskbar-close" onClick={() => hidePath(item.path)}>
                  ✕
                </button>)}
          </li>
        );
      })}
    </ul>
  );

  return (
    <div className="nw-tree-wrap">
      {s.folders.length === 0 ? (
        <div className="nw__pad">
          <p className="nw__empty">No folders yet. Use New Project, Add folder, Open path, or one of your projects:</p>
          <ul className="nw-list">
            {suggest.map((p) => (
              <li key={p.path}>
                <button type="button" className="nw-row" onClick={() => addFolder(p.path)} title={p.path}>
                  {p.name}
                </button>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      <ul className="nw-tree nw-tree--roots">
        {s.folders.map((f) => {
          const isOpen = keyOf(f) in open;
          const current = s.root && keyOf(s.root) === keyOf(f);
          return (
            <li key={keyOf(f)} className="nw-tree__item">
              <button
                type="button"
                className={"nw-tree__root" + (current ? " is-on" : "")}
                onClick={() => {
                  setWorkspaceRoot(f);
                  toggle(f);
                }}
                title={f}
              >
                <span className="nw-tree__chev">{isOpen ? "▾" : "▸"}</span>
                {baseName(f)}
              </button>
              {acts(
                f,
                true,
                <>
                  <button type="button" title="Refresh" onClick={() => refresh(f)}>
                    ↻
                  </button>
                  <button type="button" title="Remove folder from workspace (nothing is deleted)" data-sfx="taskbar-close" onClick={() => removeFolder(f)}>
                    ✕
                  </button>
                </>,
              )}
              {isOpen ? renderDir(f, 1) : null}
            </li>
          );
        })}
      </ul>
      {s.hidden.length ? (
        <details className="nw-hidden">
          <summary>Removed from workspace ({s.hidden.length})</summary>
          <ul className="nw-list">
            {s.hidden.map((p) => (
              <li key={keyOf(p)} className="nw-hidden__row">
                <span className="nw-row__meta" title={p}>
                  {p}
                </span>
                <button type="button" className="nw-link" onClick={() => unhidePath(p)}>
                  restore
                </button>
              </li>
            ))}
          </ul>
        </details>
      ) : null}
      {error ? <p className="nw-error nw__pad">{error}</p> : null}
    </div>
  );
}

function Highlighted({ path, positions }: { path: string; positions: number[] }) {
  const set = new Set(positions);
  return <>{Array.from(path).map((c, i) => (set.has(i) ? <mark key={i}>{c}</mark> : <span key={i}>{c}</span>))}</>;
}

function SearchPanel({ root }: { root: string }) {
  const [query, setQuery] = useState("");
  const [files, setFiles] = useState<ws.WsFileHit[]>([]);
  const [meaning, setMeaning] = useState("");
  const [hits, setHits] = useState<ws.WsLocateHit[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    let live = true;
    const timer = setTimeout(() => {
      void ws
        .wsFindFiles(root, query, 60)
        .then((r) => {
          if (live) setFiles(r);
        })
        .catch((e) => {
          if (live) setError(errText(e));
        });
    }, 120);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [root, query]);
  return (
    <div className="nw-search">
      <p className="nw-sub">in {baseName(root)}</p>
      <input className="nw-input" value={query} placeholder="Go to file (fuzzy)…" onChange={(e) => setQuery(e.target.value)} />
      <ul className="nw-list">
        {files.map((f) => (
          <li key={f.path}>
            <button type="button" className="nw-row" onClick={() => openFile({ root, rel: f.path })} title={f.path}>
              <Highlighted path={f.path} positions={f.positions} />
            </button>
          </li>
        ))}
      </ul>
      <input
        className="nw-input"
        value={meaning}
        placeholder="Find by meaning, Enter…"
        onChange={(e) => setMeaning(e.target.value)}
        onKeyDown={async (e) => {
          if (e.key !== "Enter" || !meaning.trim()) return;
          try {
            setHits(await ws.wsLocate(root, meaning, 25));
          } catch (err) {
            setError(errText(err));
          }
        }}
      />
      <ul className="nw-list">
        {hits.map((h, i) => (
          <li key={`${h.path}:${h.start}:${i}`}>
            <button type="button" className="nw-row" onClick={() => openFile({ root, rel: h.path, line: h.start, end: h.end })}>
              <span className="nw-row__name">{h.name ?? baseName(h.path)}</span>
              <span className="nw-row__meta">
                {h.path}:{h.start} · {h.matched.join(", ")}
              </span>
            </button>
          </li>
        ))}
      </ul>
      {error ? <p className="nw-error">{error}</p> : null}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Editor                                                              */
/* ------------------------------------------------------------------ */

/** Files atom-script could run, by extension (the Rust side picks the interpreter). */
const RUNNABLE = /\.(m?js|cjs|ts|py|pyw|lua|rb|ps1|bat|cmd|sh|go)$/i;

function RunOutput({ run, onClose, onAsk }: { run: { busy: boolean; result: RunResult | null; error: string }; onClose: () => void; onAsk: (text: string) => void }) {
  const r = run.result;
  const summary = r ? `${r.command} · exit ${r.timedOut ? "timeout" : r.exitCode ?? "?"} · ${r.ms} ms` : run.busy ? "running…" : "";
  const body = r ? [r.stdout, r.stderr ? `--- stderr ---\n${r.stderr}` : ""].filter(Boolean).join("\n") : run.error;
  return (
    <div className="nw-run">
      <div className="nw-run__head">
        <span className="nw-h">Output</span>
        <span className="nw-row__meta">{summary}</span>
        <span className="nw-grow" />
        {r && (r.exitCode !== 0 || r.stderr || r.timedOut) ? (
          <button type="button" className="nw-link" onClick={() => onAsk(`Running it gave this (${summary}):\n\n${body.slice(-3000)}\n\nFix what this shows.`)}>
            ask agent
          </button>
        ) : null}
        <button type="button" className="nw-link" data-sfx="taskbar-close" onClick={onClose}>
          close
        </button>
      </div>
      <pre className={"nw-run__out" + (r && r.exitCode !== 0 ? " is-bad" : "")}>{body || "(no output)"}</pre>
    </div>
  );
}

type Buffer = {
  /** The editor's text and the file as last read or written, both with "\n" line endings. */
  text: string;
  disk: string;
  /** The file's own line ending, used again on save (a CRLF file stays CRLF). */
  eol: Eol;
  mtime: number;
  binary: boolean;
  tooLarge: boolean;
  conflict: null | "agent" | "external";
  note: string;
  checks: EditorDiag[];
  byAgent: boolean;
};

function Editor() {
  const s = useNeuroWorkspace();
  const tab = s.tabs[s.active];
  const abs = tab ? tabPath(tab) : "";
  const key = abs ? keyOf(abs) : "";
  const [buffers, setBuffers] = useState<Record<string, Buffer>>({});
  const [lint, setLint] = useState<Record<string, EditorDiag[]>>({});
  const [turnIssues, setTurnIssues] = useState<Record<string, EditorDiag[]>>({});
  const [taskIssues, setTaskIssues] = useState<Record<string, EditorDiag[]>>({});
  const [showOutline, setShowOutline] = useState(true);
  const [run, setRun] = useState<{ busy: boolean; result: RunResult | null; error: string } | null>(null);
  const [confirmClose, setConfirmClose] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const buffersRef = useRef(buffers);
  buffersRef.current = buffers;
  const saving = useRef(new Set<string>());
  const selTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const load = useCallback(async (path: string, id: string, byAgent = false) => {
    const r = await fsReadText(path);
    if (!r) return;
    setBuffers((m) => ({
      ...m,
      [id]: { text: toLf(r.text), disk: toLf(r.text), eol: eolOf(r.text), mtime: r.mtime, binary: r.binary, tooLarge: r.tooLarge, conflict: null, note: byAgent ? "updated by the agent" : "", checks: m[id]?.checks ?? [], byAgent },
    }));
    setDirty(path, false);
  }, []);

  useEffect(() => {
    if (!abs || buffersRef.current[key]) return;
    void load(abs, key).catch((e) => setError(errText(e)));
  }, [abs, key, load]);

  /** Clean buffer: reload. Unsaved edits: never overwrite, flag the conflict instead. */
  const reloadOrFlag = useCallback(
    async (path: string, why: "agent" | "external") => {
      const id = keyOf(path);
      const b = buffersRef.current[id];
      if (!b || saving.current.has(id)) return;
      if (b.text !== b.disk) {
        if (!b.conflict) setBuffers((m) => (m[id] ? { ...m, [id]: { ...m[id]!, conflict: why } } : m));
        return;
      }
      await load(path, id, why === "agent");
    },
    [load],
  );

  // The CLI (neural side) edits files: reload clean tabs, protect unsaved ones, mark its verify results.
  useEffect(() => {
    const matching = (p: string) => {
      const n = normPath(p).toLowerCase();
      return getNeuroWorkspace()
        .tabs.map(tabPath)
        .filter((t) => {
          const tn = keyOf(t);
          return tn === n || tn.endsWith("/" + n) || n.endsWith("/" + tn);
        });
    };
    const onEdit = (e: Event) => {
      const p = (e as CustomEvent<{ path?: string }>).detail?.path ?? "";
      for (const t of matching(p)) void reloadOrFlag(t, "agent");
    };
    const onTurn = (e: Event) => {
      const verdicts =
        (e as CustomEvent<{ verdicts?: Array<{ path: string; issues: Array<{ line: number | null; message: string }> }> }>).detail
          ?.verdicts ?? [];
      setTurnIssues((m) => {
        const out = { ...m };
        for (const v of verdicts) {
          for (const t of matching(v.path)) {
            out[keyOf(t)] = v.issues.map((i) => ({ line: i.line ?? 1, message: `verify: ${i.message}`, severity: "error" as const }));
          }
        }
        return out;
      });
    };
    window.addEventListener("bb:neuro-edit", onEdit);
    window.addEventListener("bb:neuro-turn", onTurn);
    return () => {
      window.removeEventListener("bb:neuro-edit", onEdit);
      window.removeEventListener("bb:neuro-turn", onTurn);
    };
  }, [reloadOrFlag]);

  // Problems from the agent's build / test / lint runs (neuro_task / neuro_job), per file.
  const taskRoot = tab?.root ?? "";
  useEffect(() => {
    if (!taskRoot || !isTauri()) {
      setTaskIssues({});
      return;
    }
    let alive = true;
    const load = () => {
      void neuroTaskProblems(taskRoot).then((slots) => {
        if (!alive) return;
        const next: Record<string, EditorDiag[]> = {};
        for (const slot of slots) {
          for (const p of slot.problems) {
            if (p.severity !== "error" && p.severity !== "warning") continue;
            const k = keyOf(p.path);
            (next[k] ??= []).push({
              line: Math.max(1, p.line),
              message: `${p.source}${p.code ? ` ${p.code}` : ""}: ${p.message}`,
              severity: p.severity === "error" ? "error" : "warning",
            });
          }
        }
        setTaskIssues(next);
      });
    };
    load();
    const timer = setInterval(() => {
      if (!document.hidden) load();
    }, TASK_POLL_MS);
    window.addEventListener("bb:neuro-turn", load);
    return () => {
      alive = false;
      clearInterval(timer);
      window.removeEventListener("bb:neuro-turn", load);
    };
  }, [taskRoot]);

  // Other programs change files too: poll open tabs (Pulsar watches; this is the cheap equivalent).
  useEffect(() => {
    if (!isTauri()) return;
    const timer = setInterval(() => {
      if (document.hidden) return;
      const paths = getNeuroWorkspace().tabs.map(tabPath);
      if (!paths.length) return;
      void fsStat(paths)
        .then((stats) => {
          for (const st of stats) {
            const b = buffersRef.current[keyOf(st.path)];
            if (b && st.exists && st.mtime !== b.mtime) void reloadOrFlag(st.path, "external");
          }
        })
        .catch(() => {
          /* try again next tick */
        });
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [reloadOrFlag]);

  const buf = key ? buffers[key] : undefined;
  const text = buf?.text ?? "";
  const rel = tab?.rel ?? "";

  // Live symbolic lint (lexer-aware parse) while typing.
  useEffect(() => {
    if (!key || !buf || buf.binary) return;
    const timer = setTimeout(() => {
      if (isMarkupPath(rel)) {
        // atom-html5's linter: errors and warnings (advice stays out of the gutter).
        const findings = lintMarkup(rel, text).filter((f) => f.severity !== "advice");
        setLint((m) => ({
          ...m,
          [key]: findings.map((f) => ({
            line: f.line || 1,
            message: `${f.message}${f.fix ? ` (fix: ${f.fix})` : ""}`,
            severity: f.severity === "error" ? ("error" as const) : ("warning" as const),
          })),
        }));
        return;
      }
      const v = checkSyntax(rel, text);
      setLint((m) => ({ ...m, [key]: v.ok || !v.issue ? [] : [{ line: v.issue.line ?? 1, message: `parse: ${v.issue.message}`, severity: "error" }] }));
    }, 400);
    return () => clearTimeout(timer);
  }, [key, rel, text, buf]);

  const save = useCallback(
    async (force = false) => {
      if (!tab || !key) return;
      const b = buffersRef.current[key];
      if (!b || b.binary) return;
      saving.current.add(key);
      setBusy(true);
      try {
        let note = "saved";
        let checks: EditorDiag[] = [];
        try {
          // The guide's checks, before → after: what this save adds (parse, duplicates, rules).
          const report = await ws.wsCheck({
            project: tab.root,
            path: tab.rel,
            code: b.text,
            start: 1,
            end: Math.max(1, b.disk.split("\n").length),
          });
          const failed = report?.checks.filter((c) => !c.pass && !c.skipped) ?? [];
          checks = failed.map((c) => ({
            line: c.line ?? 1,
            message: `${c.check}: ${c.detail}`,
            severity: c.check === "parse" || c.check === "duplication" ? ("error" as const) : ("warning" as const),
          }));
          note = failed.length ? `saved · ${failed.length} symbolic problem(s)` : "saved · checks pass";
        } catch {
          /* checks are advisory; the save still happens */
        }
        const st = await fsWriteText(abs, withEol(b.text, b.eol), b.mtime, force);
        setBuffers((m) => ({ ...m, [key]: { ...m[key]!, disk: b.text, mtime: st?.mtime ?? b.mtime, conflict: null, note, checks, byAgent: false } }));
        setDirty(abs, false);
        playSystemSound("settings-exit");
      } catch (e) {
        const msg = errText(e);
        setBuffers((m) =>
          m[key] ? { ...m, [key]: { ...m[key]!, conflict: msg.startsWith("changed on disk") ? "external" : m[key]!.conflict, note: msg } } : m,
        );
      } finally {
        saving.current.delete(key);
        setBusy(false);
      }
    },
    [tab, key, abs],
  );

  const onChange = (next: string) => {
    if (!key) return;
    setBuffers((m) => {
      const b = m[key];
      if (!b || b.text === next) return m;
      return { ...m, [key]: { ...b, text: next, byAgent: false } };
    });
    setDirty(abs, next !== (buffersRef.current[key]?.disk ?? next));
  };

  const onSel = (sel: EditorSel | null) => {
    if (selTimer.current) clearTimeout(selTimer.current);
    const t = tab;
    selTimer.current = setTimeout(() => {
      setSelection(sel && t ? { root: t.root, rel: t.rel, ...sel } : null);
    }, 250);
  };

  const diags = useMemo(
    () => [...(lint[key] ?? []), ...(buf?.checks ?? []), ...(turnIssues[key] ?? []), ...(taskIssues[key] ?? [])],
    [lint, key, buf, turnIssues, taskIssues],
  );
  const outline = useMemo(() => (text ? outlineSymbols(rel, text) : []), [text, rel]);
  const dirtySet = useMemo(() => new Set(s.dirty.map(keyOf)), [s.dirty]);
  const isDirty = !!buf && buf.text !== buf.disk;
  const isHtml = /\.(html?|xhtml)$/i.test(rel);
  const runnable = RUNNABLE.test(rel);

  // The live preview serves this file's folder for real (bbpreview://); the
  // server gets this buffer's unsaved text so the page shows what you see, and
  // an HTML tab points the preview window at its page.
  useEffect(() => {
    if (!buf || buf.binary || !tab) return;
    const timer = setTimeout(() => {
      void setPreviewOverride(abs, buf.text !== buf.disk ? buf.text : null).catch(() => undefined);
      if (isHtml) void publishPreviewPage({ root: tab.root, path: abs }).catch(() => undefined);
    }, 300);
    return () => clearTimeout(timer);
  }, [isHtml, buf, abs, tab]);

  // Problems feed Blackbox Code's prompt enhancement.
  useEffect(() => {
    if (abs) setProblems(abs, diags.map((d) => ({ line: d.line, message: d.message, severity: d.severity })));
  }, [abs, diags]);
  const sel = s.selection && tab && keyOf(joinPath(s.selection.root, s.selection.rel)) === key ? s.selection : null;

  return (
    <div className="nw-editor">
      <div className="nw-filetabs">
        {s.tabs.map((t, i) => {
          const tk = keyOf(tabPath(t));
          return (
            <div key={tk} className={"nw-filetab" + (i === s.active ? " is-on" : "")}>
              <button type="button" className="nw-filetab__name" onClick={() => activateTab(i)} title={tabPath(t)}>
                {baseName(t.rel)}
                {dirtySet.has(tk) ? <span className="nw-filetab__dot" title="Unsaved changes" /> : null}
                {(turnIssues[tk] ?? []).length ? (
                  <span className="nw-filetab__bad" title="Verify found problems" />
                ) : (taskIssues[tk] ?? []).some((d) => d.severity === "error") ? (
                  <span className="nw-filetab__bad" title="The last build found errors" />
                ) : null}
              </button>
              {confirmClose === tk ? (
                <span className="nw-filetab__confirm">
                  discard?
                  <button
                    type="button"
                    className="nw-filetab__x" data-sfx="taskbar-close"
                    aria-label={`Discard changes and close ${baseName(t.rel)}`}
                    onClick={() => {
                      setConfirmClose(null);
                      setBuffers((m) => {
                        const out = { ...m };
                        delete out[tk];
                        return out;
                      });
                      closeTab(i);
                    }}
                  >
                    ✓
                  </button>
                  <button type="button" className="nw-filetab__x" data-sfx="taskbar-close" aria-label="Keep the tab open" onClick={() => setConfirmClose(null)}>
                    ✕
                  </button>
                </span>
              ) : (
                <button
                  type="button"
                  className="nw-filetab__x" data-sfx="taskbar-close"
                  aria-label={`Close ${baseName(t.rel)}`}
                  onClick={() => {
                    if (dirtySet.has(tk)) {
                      setConfirmClose(tk);
                      return;
                    }
                    setBuffers((m) => {
                      const out = { ...m };
                      delete out[tk];
                      return out;
                    });
                    closeTab(i);
                  }}
                >
                  ×
                </button>
              )}
            </div>
          );
        })}
      </div>
      {tab ? (
        <div className="nw-editor__bar">
          <span className="nw-editor__path" title={abs}>
            {abs}
          </span>
          {buf?.note ? <span className={"nw-badge" + (buf.note.includes("problem") || buf.conflict ? " nw-badge--bad" : "")}>{buf.note}</span> : null}
          <span className="nw-grow" />
          {sel ? (
            <span className="nw-editor__sel">
              lines {sel.start}-{sel.end}
            </span>
          ) : null}
          <button type="button" className="nw-btn nw-btn--sm" data-sfx="none" disabled={!isDirty || busy} onClick={() => void save()} title="Save (Ctrl+S): runs the symbolic checks first">
            {busy ? "Saving…" : "Save"}
          </button>
          <button
            type="button"
            className="nw-btn nw-btn--primary nw-btn--sm"
            onClick={() =>
              handToChat(sel ? `About ${abs} lines ${sel.start}-${sel.end} (selected in the workspace): ` : `About ${abs} (open in the workspace): `)
            }
            title="Put a reference to this code in the Grok Build chat"
          >
            Ask agent
          </button>
          <button type="button" className="nw-btn nw-btn--sm" onClick={() => setNeuroWorkspaceTab("check")}>
            Check
          </button>
          {runnable ? (
            <button
              type="button"
              className="nw-btn nw-btn--sm"
              disabled={run?.busy}
              title="Run this file (saved first): node, py, powershell, lua, …"
              data-sfx="prompt-send"
              onClick={async () => {
                if (isDirty) await save();
                setRun({ busy: true, result: null, error: "" });
                try {
                  const result = await neuroRun(abs);
                  setRun({ busy: false, result, error: "" });
                  setLastRun({ path: abs, ...result });
                } catch (e) {
                  setRun({ busy: false, result: null, error: errText(e) });
                }
              }}
            >
              {run?.busy ? "Running…" : "Run"}
            </button>
          ) : null}
          {isHtml ? (
            <button
              type="button"
              className="nw-toggle"
              data-sfx="sidebar-toggle"
              onClick={() => {
                if (tab) void publishPreviewPage({ root: tab.root, path: abs });
                void openHtmlPreviewWindow();
              }}
              title="Open the live preview in its own window (resize or maximise it like any window)"
            >
              Preview ↗
            </button>
          ) : null}
          <button type="button" className={"nw-toggle" + (showOutline ? " is-on" : "")} data-sfx="sidebar-toggle" onClick={() => setShowOutline(!showOutline)}>
            Outline
          </button>
        </div>
      ) : null}
      {run ? <RunOutput run={run} onClose={() => setRun(null)} onAsk={handToChat} /> : null}
      {buf?.conflict ? (
        <div className="nw-conflict" role="alert">
          {buf.conflict === "agent"
            ? "The agent changed this file on disk while you have unsaved edits."
            : "This file changed on disk since you opened it."}
          <button type="button" className="nw-btn nw-btn--sm" onClick={() => void load(abs, key, buf.conflict === "agent")}>
            Reload (discard mine)
          </button>
          <button type="button" className="nw-btn nw-btn--sm" onClick={() => void save(true)}>
            Keep mine (overwrite)
          </button>
        </div>
      ) : null}
      <div className={"nw-editor__body" + (showOutline && tab ? " has-outline" : "")}>
        <div className="nw-editor__main">
          {!tab ? (
            <p className="nw__empty nw__pad">Open a file from Folders, Search, or a plan link. Ctrl+S saves; Ctrl+F finds.</p>
          ) : !buf ? (
            <p className="nw__empty nw__pad">{error || "Loading…"}</p>
          ) : buf.binary ? (
            <p className="nw__empty nw__pad">Binary file: not shown.</p>
          ) : buf.tooLarge ? (
            <p className="nw__empty nw__pad">Larger than 5 MB: not opened.</p>
          ) : (
            <WorkspaceEditor
              key={key}
              value={buf.text}
              path={rel}
              onChange={onChange}
              onSave={() => void save()}
              onSelection={onSel}
              reveal={s.reveal}
              diagnostics={diags}
            />
          )}
        </div>
        {showOutline && tab ? (
          <aside className="nw-outline">
            <h3 className="nw-h">Outline</h3>
            <ul className="nw-list">
              {outline.map((sym, i) => (
                <li key={`${sym.name}:${sym.start}:${i}`}>
                  <button
                    type="button"
                    className="nw-row"
                    onClick={() => {
                      openFile({ root: tab.root, rel: tab.rel, line: sym.start, end: sym.end });
                      showGraph({ root: tab.root, rel: tab.rel, name: sym.name });
                    }}
                  >
                    <span>
                      <span className="nw-kind">{sym.kind}</span> {sym.name}
                    </span>
                    <span className="nw-row__meta">{sym.start}</span>
                  </button>
                </li>
              ))}
            </ul>
            {diags.length ? (
              <>
                <h3 className="nw-h">Problems</h3>
                <ul className="nw-list">
                  {diags.map((d, i) => (
                    <li key={i}>
                      <button type="button" className="nw-row nw-row--bad" onClick={() => openFile({ root: tab.root, rel: tab.rel, line: d.line })} title={d.message}>
                        <span className="nw-row__name">line {d.line}</span>
                        <span className="nw-row__meta">{d.message}</span>
                      </button>
                    </li>
                  ))}
                </ul>
                <button
                  type="button"
                  className="nw-btn nw-btn--sm"
                  onClick={() =>
                    handToChat(`The symbolic checks found problems in ${abs}:\n${diags.map((d) => `- line ${d.line}: ${d.message}`).join("\n")}\n\nFix them${isDirty ? " (the file has unsaved edits in the workspace; ask before overwriting)" : ""}, then run neuro_check on it.`)
                  }
                >
                  Ask agent to fix
                </button>
              </>
            ) : null}
          </aside>
        ) : null}
      </div>
    </div>
  );
}
