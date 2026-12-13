import assert from "node:assert/strict";
import test from "node:test";
import { documentPdfUrl } from "./apiUrls.js";

test("builds a document PDF URL against a separately hosted API base", () => {
  assert.equal(
    documentPdfUrl("sample/document", "https://api.example.test/api/"),
    "https://api.example.test/api/documents/sample%2Fdocument/pdf",
  );
});

test("uses the same-origin API base and returns empty for a missing document id", () => {
  assert.equal(documentPdfUrl("doc-1", "/api/"), "/api/documents/doc-1/pdf");
  assert.equal(documentPdfUrl(null, "/api"), "");
});
