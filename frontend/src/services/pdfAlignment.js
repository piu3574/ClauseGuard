export function validatedWordBoxes(pageData) {
  const text = pageData?.raw_text;
  const geometry = pageData?.page_geometry;
  if (typeof text !== "string" || !geometry || !Array.isArray(pageData?.word_map)) return [];
  if (!Number.isFinite(geometry.width) || geometry.width <= 0
      || !Number.isFinite(geometry.height) || geometry.height <= 0
      || !Array.isArray(geometry.rotation_matrix) || geometry.rotation_matrix.length !== 6
      || !geometry.rotation_matrix.every(Number.isFinite)) return [];

  return pageData.word_map.flatMap((word, index) => {
    const { start_offset: start, end_offset: end, bbox, text: wordText } = word || {};
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start
        || end > text.length || typeof wordText !== "string"
        || text.slice(start, end) !== wordText || !Array.isArray(bbox) || bbox.length !== 4
        || !bbox.every(Number.isFinite) || bbox[2] <= bbox[0] || bbox[3] <= bbox[1]) return [];
    return [{ ...word, index, mapping_status: "VALIDATED" }];
  });
}

/** Map an unrotated PyMuPDF word box into a PDF.js viewport CSS rectangle. */
export function wordBoxToViewport(word, geometry, viewport) {
  if (word?.mapping_status !== "VALIDATED") return null;
  if (!geometry || !viewport || !Array.isArray(geometry.rotation_matrix)
      || geometry.rotation_matrix.length !== 6 || geometry.width <= 0 || geometry.height <= 0
      || viewport.width <= 0 || viewport.height <= 0) return null;

  const [a, b, c, d, e, f] = geometry.rotation_matrix;
  const [x0, y0, x1, y1] = word.bbox;
  const points = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]].map(([x, y]) => [
    a * x + c * y + e,
    b * x + d * y + f,
  ]);
  const displayX = points.map(([x]) => x);
  const displayY = points.map(([, y]) => y);
  const sx = viewport.width / geometry.width;
  const sy = viewport.height / geometry.height;
  const result = {
    left: Math.min(...displayX) * sx,
    top: Math.min(...displayY) * sy,
    width: (Math.max(...displayX) - Math.min(...displayX)) * sx,
    height: (Math.max(...displayY) - Math.min(...displayY)) * sy,
  };
  return Object.values(result).every(Number.isFinite) && result.width > 0 && result.height > 0
    ? result
    : null;
}

export function viewportRectContainsInk(imageData, rect, viewport) {
  if (!imageData || !rect || !viewport) return false;
  const sx = imageData.width / viewport.width;
  const sy = imageData.height / viewport.height;
  const left = Math.max(0, Math.floor(rect.left * sx));
  const top = Math.max(0, Math.floor(rect.top * sy));
  const right = Math.min(imageData.width, Math.ceil((rect.left + rect.width) * sx));
  const bottom = Math.min(imageData.height, Math.ceil((rect.top + rect.height) * sy));
  const pixels = imageData.data;
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      const offset = (y * imageData.width + x) * 4;
      if (pixels[offset + 3] > 0 && pixels[offset] < 215
          && pixels[offset + 1] < 215 && pixels[offset + 2] < 215) return true;
    }
  }
  return false;
}
