/**
 * A text file's line endings, kept across an edit. The editor (CodeMirror)
 * holds text with "\n"; a Windows file in CRLF (git's autocrlf checkouts, say)
 * is edited with "\n" and written back in CRLF, so opening it never looks like
 * an edit and saving it never rewrites every line.
 */

export type Eol = "\n" | "\r\n";

/** The file's line ending: CRLF when most of its lines end that way. */
export function eolOf(text: string): Eol {
  const crlf = text.match(/\r\n/g)?.length ?? 0;
  if (!crlf) return "\n";
  const lf = (text.match(/\n/g)?.length ?? 0) - crlf;
  return crlf >= lf ? "\r\n" : "\n";
}

/** The text with "\n" line endings, as the editor holds it. */
export function toLf(text: string): string {
  return text.replace(/\r\n?/g, "\n");
}

/** The editor's text in the file's own line ending. */
export function withEol(text: string, eol: Eol): string {
  return eol === "\r\n" ? toLf(text).replace(/\n/g, "\r\n") : text;
}
