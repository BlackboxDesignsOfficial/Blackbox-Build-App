import { describe, expect, it } from "vitest";
import { buildPlanFacts, meaningOrder, pl, renderPrologPlan, semanticFacts, taskTerms } from "./prologPlanner";
import type { Grounding } from "./semanticGrounding";
import PLAN_PL from "./prolog/plan.pl?raw";

describe("logic planner (SWI-Prolog)", () => {
  it("quotes strings safely for Prolog", () => {
    expect(pl('C:\\a "b"\nc')).toBe('"C:\\\\a \\"b\\"\\nc"');
    // Windows line breaks, tabs and stray control characters never reach the facts raw.
    expect(pl("a\r\nb\tc\u0007d\re")).toBe('"a\\nb\\tc d\\ne"');
  });

  it("extracts task terms without filler words", () => {
    expect(taskTerms("Fix the shop bonus rounding in the cart")).toEqual(["shop", "bonus", "rounding", "cart"]);
  });

  it("writes recall hits, call-graph edges and definitions as facts", () => {
    const facts = buildPlanFacts(
      "fix shop bonus",
      [{ path: "src/shop.ts", name: "applyShopBonuses", kind: "function", start: 40, end: 62 }],
      [{ callerFile: "src/ui.ts", callerName: "renderShop", callee: "applyShopBonuses", line: 88 }],
      [{ file: "src/shop.ts", name: "applyShopBonuses", line: 40 }],
    );
    expect(facts).toBe(
      'task_term("shop").\ntask_term("bonus").\nhit(1, "src/shop.ts", "applyShopBonuses", "function", 40, 62).\ncalls("src/ui.ts", "renderShop", "applyShopBonuses", 88).\ndefines("src/shop.ts", "applyShopBonuses", 40).\n',
    );
  });

  it("renders the plan the CLI receives, with file:line targets", () => {
    const text = renderPrologPlan({
      steps: [
        { action: "edit", file: "src/shop.ts", name: "applyShopBonuses", line: 40, end: 62 },
        { action: "edit", file: "src/shop.ts", name: "roundPrice", line: 70, end: 78 },
      ],
      callers: [{ file: "src/cart.ts", name: "checkout", line: 31, callee: "roundPrice" }],
      duplicates: [{ name: "roundPrice", files: ["src/shop.ts", "src/utils/money.ts"] }],
    })!;
    expect(text).toContain("=== PLAN (logic planner) ===");
    expect(text).toContain("1. src/shop.ts:40-62 applyShopBonuses");
    expect(text).toContain("- src/cart.ts:31 checkout (calls roundPrice)");
    expect(text).toContain("roundPrice (src/shop.ts, src/utils/money.ts)");
    expect(renderPrologPlan({ steps: [], callers: [], duplicates: [] })).toBeNull();
  });

  it("ships the planner program that was verified against SWI-Prolog 10", () => {
    for (const rule of [
      "target(Rank, File, Name, Line, End) :-",
      "impacted(CallerFile, CallerName, Line, Callee) :-",
      "duplicate(Name, Files) :-",
      "meant(File, Name) :-",
      "covered(Id, Text, File, Name, Line, S) :-",
      "uncovered(Id, Text) :-",
      "main :-",
    ]) {
      expect(PLAN_PL).toContain(rule);
    }
    // clause/2 is built into Prolog: the request's parts use their own name.
    expect(PLAN_PL).not.toMatch(/^clause\(/m);
  });

  const grounding: Grounding = {
    model: "qwen3-embedding",
    embedded: 40,
    total: 40,
    clauses: [
      {
        id: 0,
        text: "bring the tabs back after a crash and tell the user",
        grounded: [{ path: "src/session.ts", name: "restoreWorkspace", kind: "function", start: 12, end: 40, similarity: 0.61, z: 4.4, strength: 0.86 }],
      },
      {
        id: 1,
        text: "bring the tabs back after a crash",
        grounded: [{ path: "src/session.ts", name: "restoreWorkspace", kind: "function", start: 12, end: 40, similarity: 0.64, z: 4.6, strength: 0.9 }],
      },
      { id: 2, text: "tell the user", grounded: [] },
    ],
  };

  it("turns the grounding into facts the planner reasons over", () => {
    const lexical = [{ path: "src/tabs.ts", name: "renderTabs", kind: "function", start: 3, end: 9 }];
    expect(meaningOrder(grounding).map((h) => h.name)).toEqual(["restoreWorkspace"]);
    const facts = buildPlanFacts("bring the tabs back", lexical, [], [], { solved: [], failed: [] }, semanticFacts(grounding, lexical));
    expect(facts).toContain('lexical("src/tabs.ts", "renderTabs").');
    expect(facts).toContain('request_part(2, "tell the user").');
    expect(facts).toContain('grounds(0, "src/session.ts", "restoreWorkspace", 12, 40, 86).');
    expect(facts).toContain('grounds(1, "src/session.ts", "restoreWorkspace", 12, 40, 90).');
    expect(semanticFacts(null, lexical)).toBeUndefined();
  });

  it("shows how each target was found and how each part maps onto the code", () => {
    const text = renderPrologPlan(
      {
        steps: [
          { action: "edit", file: "src/session.ts", name: "restoreWorkspace", line: 12, end: 40, via: "meaning", sim: 90 },
          { action: "edit", file: "src/tabs.ts", name: "renderTabs", line: 3, end: 9, via: "words", sim: 0 },
        ],
        callers: [],
        duplicates: [],
        grounded: [{ part: 1, text: "bring the tabs back after a crash", file: "src/session.ts", name: "restoreWorkspace", line: 12, sim: 90 }],
        uncovered: [{ part: 2, text: "tell the user" }],
      },
      undefined,
      "Meaning: qwen3-embedding grounded the request and its 2 parts in the code (40 of 40 symbols embedded).",
    )!;
    expect(text.split("\n")).toEqual([
      "=== PLAN (logic planner) ===",
      "Meaning: qwen3-embedding grounded the request and its 2 parts in the code (40 of 40 symbols embedded).",
      "Edit, in this order:",
      "1. src/session.ts:12-40 restoreWorkspace (meaning 0.90)",
      "2. src/tabs.ts:3-9 renderTabs",
      "The request, part by part:",
      '- "bring the tabs back after a crash" → src/session.ts:12 restoreWorkspace (meaning 0.90)',
      '- "tell the user" → nothing in the code stands out: likely new code',
    ]);
  });
});
