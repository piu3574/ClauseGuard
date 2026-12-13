import test from "node:test";
import assert from "node:assert/strict";
import { validatedWordBoxes, wordBoxToViewport } from "./pdfAlignment.js";

function pageWithWord({ rotation = 0, text = "Clause", bbox = [10, 20, 40, 32] } = {}) {
  const rotationMatrices = {
    0: [1, 0, 0, 1, 0, 0],
    90: [0, 1, -1, 0, 600, 0],
  };
  return {
    raw_text: text,
    page_geometry: {
      width: rotation === 90 ? 800 : 600,
      height: rotation === 90 ? 600 : 800,
      rotation_matrix: rotationMatrices[rotation],
    },
    word_map: [{ text, bbox, start_offset: 0, end_offset: text.length }],
  };
}

test("word boxes require an exact, in-range source slice", () => {
  const good = pageWithWord();
  assert.equal(validatedWordBoxes(good)[0].mapping_status, "VALIDATED");
  assert.deepEqual(validatedWordBoxes({ ...good, raw_text: "Clausx" }), []);
  assert.deepEqual(validatedWordBoxes({
    ...good,
    word_map: [{ ...good.word_map[0], end_offset: 99 }],
  }), []);
  assert.deepEqual(validatedWordBoxes({
    ...good,
    word_map: [{ ...good.word_map[0], bbox: null }],
  }), []);
});

test("viewport mapping uses stored rotation once and viewport scale", () => {
  const normal = pageWithWord();
  const normalWord = validatedWordBoxes(normal)[0];
  assert.deepEqual(wordBoxToViewport(normalWord, normal.page_geometry, { width: 1200, height: 1600 }), {
    left: 20, top: 40, width: 60, height: 24,
  });

  const rotated = pageWithWord({ rotation: 90 });
  const rotatedWord = validatedWordBoxes(rotated)[0];
  assert.deepEqual(wordBoxToViewport(rotatedWord, rotated.page_geometry, { width: 1600, height: 1200 }), {
    left: 1136, top: 20, width: 24, height: 60,
  });
});

test("unvalidated words and incomplete geometry fail closed", () => {
  const page = pageWithWord();
  const word = { ...page.word_map[0], mapping_status: "UNAVAILABLE" };
  assert.equal(wordBoxToViewport(word, page.page_geometry, { width: 600, height: 800 }), null);
  assert.deepEqual(validatedWordBoxes({ ...page, page_geometry: null }), []);
});
