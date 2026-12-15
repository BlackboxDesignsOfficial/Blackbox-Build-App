/**
 * The workspace's editor: CodeMirror 6 with the app's theme and languages,
 * plus what the neurosymbolic loop needs — reveal a range, report the
 * selection (so the Grok Build CLI can see it), and show symbolic diagnostics
 * as marked lines that stay on the right line while you type.
 */

import { useEffect, useRef } from "react";
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { bracketMatching, indentUnit } from "@codemirror/language";
import { highlightSelectionMatches, searchKeymap } from "@codemirror/search";
import { Compartment, EditorSelection, EditorState, RangeSetBuilder, StateEffect, StateField } from "@codemirror/state";
import {
  Decoration,
  drawSelection,
  EditorView,
  highlightActiveLine,
  highlightActiveLineGutter,
  keymap,
  lineNumbers,
  type DecorationSet,
} from "@codemirror/view";
import { codeEditorLanguageExtension } from "@/lib/codeEditorLang";
import { codeEditorThemeExtensions, readCodeEditorTheme } from "@/lib/codeEditorTheme";

export type EditorDiag = { line: number; message: string; severity: "error" | "warning" };
export type EditorSel = { start: number; end: number; text: string };

const setDiags = StateEffect.define<EditorDiag[]>();

function buildDiagDeco(state: EditorState, diags: EditorDiag[]): DecorationSet {
  const builder = new RangeSetBuilder<Decoration>();
  const sorted = diags.filter((d) => d.line >= 1 && d.line <= state.doc.lines).sort((a, b) => a.line - b.line);
  let last = -1;
  for (const d of sorted) {
    if (d.line === last) continue;
    last = d.line;
    const line = state.doc.line(d.line);
    builder.add(
      line.from,
      line.from,
      Decoration.line({ class: d.severity === "warning" ? "cm-nw-warn" : "cm-nw-bad", attributes: { title: d.message } }),
    );
  }
  return builder.finish();
}

const diagField = StateField.define<{ diags: EditorDiag[]; deco: DecorationSet }>({
  create: () => ({ diags: [], deco: Decoration.none }),
  update(value, tr) {
    let diags = value.diags;
    for (const e of tr.effects) if (e.is(setDiags)) diags = e.value;
    if (diags === value.diags && !tr.docChanged) return value;
    return { diags, deco: buildDiagDeco(tr.state, diags) };
  },
  provide: (f) => EditorView.decorations.from(f, (v) => v.deco),
});

export function WorkspaceEditor({
  value,
  path,
  onChange,
  onSave,
  onSelection,
  reveal,
  diagnostics,
  readOnly = false,
}: {
  value: string;
  path: string;
  onChange: (text: string) => void;
  onSave: () => void;
  onSelection: (sel: EditorSel | null) => void;
  reveal: { line: number; end: number; nonce: number } | null;
  diagnostics: EditorDiag[];
  readOnly?: boolean;
}) {
  const host = useRef<HTMLDivElement | null>(null);
  const viewRef = useRef<EditorView | null>(null);
  const langComp = useRef(new Compartment());
  const themeComp = useRef(new Compartment());
  const editComp = useRef(new Compartment());
  const cb = useRef({ onChange, onSave, onSelection });
  cb.current = { onChange, onSave, onSelection };

  useEffect(() => {
    if (!host.current) return;
    const state = EditorState.create({
      doc: value,
      extensions: [
        lineNumbers(),
        highlightActiveLineGutter(),
        highlightActiveLine(),
        drawSelection(),
        bracketMatching(),
        highlightSelectionMatches(),
        history(),
        indentUnit.of("  "),
        EditorState.tabSize.of(2),
        keymap.of([
          {
            key: "Mod-s",
            run: () => {
              cb.current.onSave();
              return true;
            },
            preventDefault: true,
          },
          ...searchKeymap,
          ...historyKeymap,
          indentWithTab,
          ...defaultKeymap,
        ]),
        langComp.current.of(codeEditorLanguageExtension(path)),
        themeComp.current.of(codeEditorThemeExtensions(readCodeEditorTheme())),
        editComp.current.of([EditorState.readOnly.of(readOnly), EditorView.editable.of(!readOnly)]),
        diagField,
        EditorView.updateListener.of((u) => {
          if (u.docChanged) cb.current.onChange(u.state.doc.toString());
          if (u.selectionSet || u.docChanged) {
            const r = u.state.selection.main;
            if (r.empty) {
              cb.current.onSelection(null);
            } else {
              const doc = u.state.doc;
              cb.current.onSelection({
                start: doc.lineAt(r.from).number,
                end: doc.lineAt(r.to).number,
                text: doc.sliceString(r.from, r.to).slice(0, 4000),
              });
            }
          }
        }),
        EditorView.contentAttributes.of({ "aria-label": `Editor: ${path}` }),
      ],
    });
    const view = new EditorView({ state, parent: host.current });
    viewRef.current = view;
    const raf = window.requestAnimationFrame(() => view.requestMeasure());
    return () => {
      window.cancelAnimationFrame(raf);
      view.destroy();
      viewRef.current = null;
    };
    // One editor per tab: the parent keys this component by file.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Outside text (reload after an agent edit, revert): replace without losing the view.
  useEffect(() => {
    const view = viewRef.current;
    // The editor holds "\n" line endings: a CRLF value is the same text, not an outside edit.
    if (!view || view.state.doc.toString() === value.replace(/\r\n?/g, "\n")) return;
    view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: value } });
  }, [value]);

  useEffect(() => {
    viewRef.current?.dispatch({ effects: setDiags.of(diagnostics) });
  }, [diagnostics]);

  useEffect(() => {
    viewRef.current?.dispatch({
      effects: editComp.current.reconfigure([EditorState.readOnly.of(readOnly), EditorView.editable.of(!readOnly)]),
    });
  }, [readOnly]);

  useEffect(() => {
    const view = viewRef.current;
    if (!view || !reveal) return;
    const doc = view.state.doc;
    const a = doc.line(Math.min(Math.max(reveal.line, 1), doc.lines));
    const b = doc.line(Math.min(Math.max(reveal.end, reveal.line, 1), doc.lines));
    view.dispatch({
      selection: EditorSelection.range(a.from, b.to),
      effects: EditorView.scrollIntoView(a.from, { y: "center" }),
    });
    view.focus();
  }, [reveal]);

  useEffect(() => {
    const apply = () => {
      viewRef.current?.dispatch({ effects: themeComp.current.reconfigure(codeEditorThemeExtensions(readCodeEditorTheme())) });
    };
    const mo = new MutationObserver(apply);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "data-skin"] });
    return () => mo.disconnect();
  }, []);

  return <div ref={host} className="nw-cm" data-testid="workspace-editor" />;
}
