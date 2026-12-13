import { validatedWordBoxes, wordBoxToViewport } from "./pdfAlignment.js";

/** Validate evidence identity and exact word coverage before drawing PDF boxes. */
export function getValidatedEvidenceWords({
  rawText,
  wordMap,
  pageGeometry,
  selectedDocumentId,
  selectedPageNumber,
  evidence,
}) {
  if (!evidence || evidence.mapping_status !== "VALIDATED") {
    return { words: [], reason: "This evidence has no validated PDF location." };
  }
  if (selectedDocumentId == null || evidence.document_id == null
      || String(evidence.document_id) !== String(selectedDocumentId)
      || !Number.isInteger(evidence.page_number)
      || !Number.isInteger(selectedPageNumber)
      || evidence.page_number !== selectedPageNumber) {
    return { words: [], reason: "This evidence belongs to a different document or page." };
  }
  const start = evidence.start_offset;
  const end = evidence.end_offset;
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start
      || typeof rawText !== "string" || end > rawText.length) {
    return { words: [], reason: "Evidence offsets are missing or invalid; precise highlighting is unavailable." };
  }
  if (typeof evidence.quoted_text === "string" && evidence.quoted_text
      && rawText.slice(start, end) !== evidence.quoted_text) {
    return { words: [], reason: "Evidence does not exactly match the selected page text; precise highlighting is unavailable." };
  }

  const mappedWords = validatedWordBoxes({
    raw_text: rawText,
    word_map: wordMap,
    page_geometry: pageGeometry,
  }).filter((word) => word.start_offset < end && word.end_offset > start);
  if (!mappedWords.length) {
    return { words: [], reason: "The page has no reliable word locations for this evidence." };
  }

  // Fail closed if any non-whitespace source character in the evidence range
  // lacks a validated word coordinate. Do not search PDF text for replacements.
  const covered = new Uint8Array(end - start);
  for (const word of mappedWords) {
    const from = Math.max(start, word.start_offset) - start;
    const to = Math.min(end, word.end_offset) - start;
    covered.fill(1, from, to);
  }
  for (let offset = start; offset < end; offset += 1) {
    if (!/\s/.test(rawText[offset]) && covered[offset - start] !== 1) {
      return { words: [], reason: "Some evidence text has no reliable word location; precise highlighting is unavailable." };
    }
  }

  return { words: mappedWords, reason: "" };
}

export function evidenceWordRects({
  rawText,
  wordMap,
  pageGeometry,
  selectedDocumentId,
  selectedPageNumber,
  evidence,
  viewport,
}) {
  const validation = getValidatedEvidenceWords({
    rawText, wordMap, pageGeometry, selectedDocumentId, selectedPageNumber, evidence,
  });
  if (!validation.words.length) return { rects: [], reason: validation.reason };
  const rects = validation.words.map((word) => ({
    word,
    rect: wordBoxToViewport(word, pageGeometry, viewport),
  }));
  if (rects.some(({ rect }) => !rect)) {
    return { rects: [], reason: "Some word locations could not be mapped to the PDF view." };
  }
  return { rects, reason: "" };
}

/** Return every independently validated evidence range on the selected page. */
export function evidenceWordRectsForMany(options) {
  const { evidences, ...shared } = options;
  const rects = [];
  const seen = new Set();
  const reasons = [];
  for (const evidence of Array.isArray(evidences) ? evidences : []) {
    const result = evidenceWordRects({ ...shared, evidence });
    if (result.rects.length) {
      for (const item of result.rects) {
        const key = `${item.word.start_offset}:${item.word.end_offset}`;
        if (!seen.has(key)) {
          seen.add(key);
          rects.push(item);
        }
      }
    } else if (result.reason) reasons.push(result.reason);
  }
  return {
    rects,
    reason: rects.length
      ? ""
      : reasons.length
        ? "No exact, validated evidence mapping is available on this page."
        : "No evidence is associated with this page.",
  };
}
