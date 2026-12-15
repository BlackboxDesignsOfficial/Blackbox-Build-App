import { describe, expect, it } from "vitest";
import { eolOf, toLf, withEol } from "@/lib/lineEndings";

describe("line endings", () => {
  it("finds the file's own line ending", () => {
    expect(eolOf("a\r\nb\r\n")).toBe("\r\n");
    expect(eolOf("a\nb\n")).toBe("\n");
    expect(eolOf("one line")).toBe("\n");
    expect(eolOf("a\r\nb\nc\nd\n")).toBe("\n");
  });

  it("edits a CRLF file in \\n and writes it back in CRLF, unchanged when nothing changed", () => {
    const disk = "line 1\r\nline 2\r\n";
    const inEditor = toLf(disk);
    expect(inEditor).toBe("line 1\nline 2\n");
    expect(withEol(inEditor, eolOf(disk))).toBe(disk);
    expect(withEol(`${inEditor}line 3\n`, "\r\n")).toBe("line 1\r\nline 2\r\nline 3\r\n");
    expect(withEol("a\nb", "\n")).toBe("a\nb");
  });
});
