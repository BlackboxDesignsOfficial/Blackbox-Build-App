/**
 * The logic planner: SWI-Prolog decides what to edit, in what order, which
 * callers to re-check and which duplicate definitions to avoid. Its facts come
 * from three stages that run before it:
 *   words     the index's candidates for the task (BM25 over identifiers)
 *   meaning   the request and each of its parts grounded in the code by the
 *             embedding model (`semanticGrounding.ts`): symbols that stand out
 *             for it whatever words they use
 *   graph     each candidate's callers and definitions from the call graph
 * fused by reciprocal rank. The rules live in prolog/plan.pl. Returns null
 * (and the built-in planner is used) when SWI-Prolog is not installed or
 * nothing relevant is found.
 */

import { invoke, isTauri } from "@/lib/api/host";
import * as ws from "@/lib/api/neuroWorkspace";
import { rrf } from "@/lib/embeddings";
import { fusedRecall } from "@/lib/fusedRecall";
import { confidenceLine, matchReasons, scoreMargin, scorePlan, targetMatch, type PlanConfidence } from "@/lib/planConfidence";
import { groundRequest, meaningLine, semanticStatus, type Grounding } from "@/lib/semanticGrounding";
import PLAN_PL from "./prolog/plan.pl?raw";

export type PlanHit = { path: string; name: string; kind: string; start: number; end: number };
export type PlanEdge = { callerFile: string; callerName: string; callee: string; line: number };
export type PlanDef = { file: string; name: string; line: number };
export type PlanJson = {
  /** `via`: how the target was found ("words", "meaning", "words+meaning"); `sim`: its meaning strength (50–100, 0 without). */
  steps: Array<{ action: string; file: string; name: string; line: number; end: number; via?: string; sim?: number }>;
  callers: Array<{ file: string; name: string; line: number; callee: string }>;
  duplicates: Array<{ name: string; files: string[] }>;
  prior?: string[];
  avoid?: string[];
  /** Each part of the request and the symbol it means most. */
  grounded?: Array<{ part: number; text: string; file: string; name: string; line: number; sim: number }>;
  /** Parts nothing in the code stands out for (likely new code). */
  uncovered?: Array<{ part: number; text: string }>;
};

/** The semantic stage as planner facts: what words matched, the request's parts, and what each part means. */
export type SemanticFacts = {
  lexical: Array<{ file: string; name: string }>;
  parts: Array<{ id: number; text: string }>;
  grounds: Array<{ id: number; file: string; name: string; line: number; end: number; strength: number }>;
};

const STOP = new Set("the and for with that this from into make add use fix change update file files code please should would could some more also then when what".split(" "));

/**
 * A double-quoted Prolog string. Line breaks and tabs become escapes, and any
 * other control character a space: raw, they could end the string early or
 * make SWI-Prolog drop the fact.
 */
export const pl = (s: string): string =>
  `"${String(s)
    .replace(/\\/g, "\\\\")
    .replace(/"/g, '\\"')
    .replace(/\r\n?|\n/g, "\\n")
    .replace(/\t/g, "\\t")
    .replace(/\p{Cc}/gu, " ")}"`;
const int = (n: number): string => String(Number.isFinite(n) ? Math.max(0, Math.trunc(n)) : 0);

export function taskTerms(task: string): string[] {
  const words = task.toLowerCase().match(/[a-z][a-z0-9_]{2,}/g) ?? [];
  return [...new Set(words.filter((w) => !STOP.has(w)))].slice(0, 12);
}

/** The facts file for plan.pl. */
export function buildPlanFacts(
  task: string,
  hits: PlanHit[],
  edges: PlanEdge[],
  defs: PlanDef[],
  memory: { solved: string[]; failed: string[] } = { solved: [], failed: [] },
  semantic?: SemanticFacts,
): string {
  const lines: string[] = [];
  for (const t of taskTerms(task)) lines.push(`task_term(${pl(t)}).`);
  hits.forEach((h, i) => lines.push(`hit(${i + 1}, ${pl(h.path)}, ${pl(h.name)}, ${pl(h.kind)}, ${int(h.start)}, ${int(h.end)}).`));
  for (const e of edges) lines.push(`calls(${pl(e.callerFile)}, ${pl(e.callerName)}, ${pl(e.callee)}, ${int(e.line)}).`);
  for (const d of defs) lines.push(`defines(${pl(d.file)}, ${pl(d.name)}, ${int(d.line)}).`);
  for (const f of memory.solved) lines.push(`solved_file(${pl(f)}).`);
  for (const f of memory.failed) lines.push(`failed_file(${pl(f)}).`);
  if (semantic) {
    for (const l of semantic.lexical) lines.push(`lexical(${pl(l.file)}, ${pl(l.name)}).`);
    for (const p of semantic.parts) lines.push(`request_part(${int(p.id)}, ${pl(p.text)}).`);
    for (const g of semantic.grounds) {
      lines.push(`grounds(${int(g.id)}, ${pl(g.file)}, ${pl(g.name)}, ${int(g.line)}, ${int(g.end)}, ${int(Math.round(g.strength * 100))}).`);
    }
  }
  return lines.join("\n") + "\n";
}

/** How a step was found, for the plan's reader. */
function viaNote(s: PlanJson["steps"][number]): string {
  const strength = ((s.sim ?? 0) / 100).toFixed(2);
  if (s.via === "words+meaning") return ` (words + meaning ${strength})`;
  if (s.via === "meaning") return ` (meaning ${strength})`;
  return "";
}

const quoted = (t: string) => `"${t.length > 90 ? `${t.slice(0, 87)}…` : t}"`;

export function renderPrologPlan(plan: PlanJson, confidence?: PlanConfidence, meaning?: string): string | null {
  if (!plan.steps.length) return null;
  const out = ["=== PLAN (logic planner) ==="];
  if (confidence) out.push(confidenceLine(confidence));
  if (meaning) out.push(meaning);
  out.push("Edit, in this order:");
  plan.steps.forEach((s, i) => out.push(`${i + 1}. ${s.file}:${s.line}${s.end > s.line ? `-${s.end}` : ""} ${s.name}${viaNote(s)}`));
  const parts = [
    ...(plan.grounded ?? []).map((g) => ({ part: g.part, text: `- ${quoted(g.text)} → ${g.file}:${g.line} ${g.name} (meaning ${(g.sim / 100).toFixed(2)})` })),
    ...(plan.uncovered ?? []).map((u) => ({ part: u.part, text: `- ${quoted(u.text)} → nothing in the code stands out: likely new code` })),
  ].sort((a, b) => a.part - b.part);
  if (parts.length) {
    out.push("The request, part by part:");
    for (const p of parts) out.push(p.text);
  }
  if (plan.callers.length) {
    out.push("Then re-check these callers:");
    for (const c of plan.callers.slice(0, 10)) out.push(`- ${c.file}:${c.line} ${c.name || "(top level)"} (calls ${c.callee})`);
  }
  if (plan.prior?.length) out.push(`Changed before by a similar solved task: ${plan.prior.join(", ")}`);
  if (plan.avoid?.length) out.push(`A similar attempt failed in: ${plan.avoid.join(", ")} (try a different approach there)`);
  if (plan.duplicates.length) {
    out.push(`Already defined in more than one file (extend the existing one, do not add another): ${plan.duplicates.map((d) => `${d.name} (${d.files.join(", ")})`).join("; ")}`);
  }
  return out.join("\n");
}

const baseName = (p: string) => p.replace(/\\/g, "/").split("/").pop()!.toLowerCase();

/**
 * Files that similar solved / failed tasks touched (from recalled memory), mapped
 * onto the candidate paths. By meaning too once the request is embedded (the
 * semantic stage ran: its vector is cached, so this costs no second call).
 */
export async function memoryFacts(task: string, root: string, paths: string[], byMeaning = false): Promise<{ solved: string[]; failed: string[] }> {
  const recalled = await fusedRecall(task, root, 12, byMeaning ? {} : { meaning: async () => [] }).catch(() => []);
  const solved = new Set<string>();
  const failed = new Set<string>();
  for (const m of recalled) {
    const files = (/\(changed ([^)]+)\)/.exec(m.content)?.[1] ?? "").split(",").map((s) => baseName(s.trim())).filter(Boolean);
    for (const f of files) (m.type === "solution" ? solved : m.type === "failure" ? failed : new Set<string>()).add(f);
  }
  return { solved: paths.filter((p) => solved.has(baseName(p))), failed: paths.filter((p) => failed.has(baseName(p))) };
}

let available: boolean | null = null;

const SWIPL_KEY = "blackbox-build.swipl-path";

/** The SWI-Prolog path set in Settings > Account > Embed model (empty: find it automatically). */
export function swiplPath(): string {
  try {
    return localStorage.getItem(SWIPL_KEY) ?? "";
  } catch {
    return "";
  }
}

export function setSwiplPath(path: string): void {
  try {
    localStorage.setItem(SWIPL_KEY, path.trim());
  } catch {
    /* not remembered */
  }
  available = null;
}

export type PrologStatus = { found: boolean; path: string | null; version: string | null };

export async function prologStatus(): Promise<PrologStatus> {
  if (!isTauri()) return { found: false, path: null, version: null };
  const s = await invoke<PrologStatus>("neuro_prolog_status", { swipl: swiplPath() || null });
  available = s.found;
  return s;
}

/** Run a program on facts through the logic engine (the configured SWI-Prolog). */
export function prologRun(program: string, facts: string, timeoutMs = 8000): Promise<string> {
  return invoke<string>("neuro_prolog_run", { program, facts, goal: "main", timeoutMs, swipl: swiplPath() || null });
}

export async function prologAvailable(): Promise<boolean> {
  if (!isTauri()) return false;
  if (available === null) {
    try {
      available = (await prologStatus()).found;
    } catch {
      available = false;
    }
  }
  return available;
}

const hitId = (h: { path: string; start: number }) => `${h.path}#${h.start}`;

/** Items ordered by reciprocal-rank fusion of the lists (ids); ties keep the items' order. */
function fuseOrder<T extends { path: string; start: number }>(items: T[], lists: string[][]): T[] {
  const score = rrf(lists.filter((l) => l.length));
  const base = new Map(items.map((t, i) => [hitId(t), i]));
  return [...items].sort((a, b) => (score.get(hitId(b)) ?? 0) - (score.get(hitId(a)) ?? 0) || base.get(hitId(a))! - base.get(hitId(b))!);
}

/** The symbols the request means, best first: the whole request's, then each part's. */
export function meaningOrder(g: Grounding | null): PlanHit[] {
  const out: PlanHit[] = [];
  const seen = new Set<string>();
  for (const c of g?.clauses ?? []) {
    for (const h of c.grounded) {
      if (!h.name || seen.has(hitId(h))) continue;
      seen.add(hitId(h));
      out.push({ path: h.path, name: h.name, kind: h.kind, start: h.start, end: h.end });
    }
  }
  return out;
}

/** The grounding as planner facts. */
export function semanticFacts(g: Grounding | null, lexical: PlanHit[]): SemanticFacts | undefined {
  if (!g) return undefined;
  return {
    lexical: lexical.map((h) => ({ file: h.path, name: h.name })),
    parts: g.clauses.map((c) => ({ id: c.id, text: c.text })),
    grounds: g.clauses.flatMap((c) =>
      c.grounded.filter((h) => h.name).map((h) => ({ id: c.id, file: h.path, name: h.name!, line: h.start, end: h.end, strength: h.strength })),
    ),
  };
}

/** The logic plan for a task in a folder, or null to fall back to the built-in planner. */
export async function prologPlan(root: string, task: string): Promise<string | null> {
  if (!(await prologAvailable())) return null;
  // Words and meaning in parallel: the index's candidates, and the request grounded by the embedding model.
  const [located, grounding] = await Promise.all([ws.wsLocate(root, task, 24).catch(() => []), groundRequest(root, task)]);
  const found = located.filter((h) => h.name);
  const lexical: PlanHit[] = found.map((h) => ({ path: h.path, name: h.name!, kind: (h as { kind?: string }).kind ?? "symbol", start: h.start, end: h.end }));
  const meant = meaningOrder(grounding);
  if (!lexical.length && !meant.length) return null;
  const pool: PlanHit[] = [...lexical];
  for (const h of meant) if (!pool.some((p) => hitId(p) === hitId(h))) pool.push(h);
  const ranked = fuseOrder(pool, [lexical.map(hitId), meant.map(hitId)]);
  const edges: PlanEdge[] = [];
  const defs: PlanDef[] = [];
  // Graph expansion around the best candidates.
  for (const h of ranked.slice(0, 6)) {
    try {
      const g = await ws.wsGraph(root, h.name, h.path);
      if (!g) continue;
      for (const c of g.callers.slice(0, 12)) edges.push({ callerFile: c.path, callerName: c.within ?? "", callee: h.name, line: c.line });
      for (const d of g.definitions) defs.push({ file: d.path, name: h.name, line: d.line });
    } catch {
      /* no graph for this one */
    }
  }
  // Fusion: words, meaning, and the best candidate's call-graph links.
  const best = ranked[0]!;
  const linked = new Set(edges.flatMap((e) => (e.callee === best.name ? [e.callerName] : e.callerName === best.name ? [e.callee] : [])));
  const graph = [hitId(best), ...ranked.slice(1).filter((h) => linked.has(h.name)).map(hitId)];
  const hits = fuseOrder(pool, [lexical.map(hitId), meant.map(hitId), graph]).slice(0, 10);
  // Each part's best match stays a candidate, even past the top ten.
  for (const c of grounding?.clauses.slice(1) ?? []) {
    const top = c.grounded[0];
    if (top?.name && !hits.some((h) => hitId(h) === hitId(top))) hits.push({ path: top.path, name: top.name, kind: top.kind, start: top.start, end: top.end });
  }
  // Memory split: the prose side is recalled (embedded); its structured side becomes facts.
  const memory = await memoryFacts(task, root, hits.map((h) => h.path), !!grounding);
  try {
    const out = await prologRun(PLAN_PL, buildPlanFacts(task, hits, edges, defs, memory, semanticFacts(grounding, lexical)));
    const plan = JSON.parse(out.trim().split("\n").pop() ?? "{}") as PlanJson;
    return renderPrologPlan(plan, prologConfidence(task, plan, found, grounding), meaningLine(grounding, semanticStatus()));
  } catch {
    return null;
  }
}

/** The logic plan's confidence, from the evidence behind its first step (words, meaning) and what memory knows. */
export function prologConfidence(
  task: string,
  plan: PlanJson,
  found: ReadonlyArray<{ path: string; name: string | null; score: number; matched: string[] }>,
  grounding: Grounding | null = null,
): PlanConfidence {
  const first = plan.steps[0];
  const hit = first ? found.find((h) => h.path === first.file && h.name === first.name) : found[0];
  const named = !!first && targetMatch(task, first.name) === 1;
  const words = first ? (hit || named ? targetMatch(task, first.name, { matched: hit?.matched ?? [] }) : 0) : 0;
  // The semantic stage: how strongly the embedding model links the request to the first step.
  const meant = first ? grounding?.clauses.flatMap((c) => c.grounded).filter((h) => h.path === first.file && h.name === first.name) ?? [] : [];
  const meaning = meant.length ? Math.max(...meant.map((h) => h.strength)) : 0;
  const agree = meant.length > 0 && words > 0;
  const whole = grounding?.clauses[0]?.grounded ?? [];
  const byMeaningOnly = !hit && meant.length > 0;
  const scores = found.map((h) => h.score);
  const margin = byMeaningOnly
    ? whole.length >= 2 && whole[0]!.z > 0
      ? Math.min(1, Math.max(0, (whole[0]!.z - whole[1]!.z) / whole[0]!.z))
      : null
    : scoreMargin(scores);
  const reasons: string[] = [];
  if (first && named) reasons.push(`${first.name} is named in the task`);
  else if (first && agree) reasons.push(`words and meaning agree on ${first.name}`);
  else if (first && meaning > words) reasons.push(`${first.name} matches the request by meaning (${meaning.toFixed(2)})`);
  if (!reasons.length) reasons.push(...matchReasons(task, first?.name, words, scores));
  else if (!byMeaningOnly) reasons.push(...matchReasons(task, undefined, words, scores));
  if (plan.prior?.length) reasons.push(`a similar solved task changed ${plan.prior[0]}`);
  if (plan.avoid?.length) reasons.push(`a similar attempt failed in ${plan.avoid[0]}`);
  if (plan.duplicates.length) reasons.push(`${plan.duplicates[0]!.name} is defined in several files`);
  return scorePlan(
    {
      matched: Math.max(words, meaning),
      margin,
      targets: plan.steps.length,
      prior: !!plan.prior?.length,
      failedBefore: !!plan.avoid?.length,
      duplicates: plan.duplicates.length > 0,
      agree,
    },
    reasons,
  );
}
