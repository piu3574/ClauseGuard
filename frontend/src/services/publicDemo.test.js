import assert from "node:assert/strict";
import test from "node:test";
import { isPublicDemoReadOnly } from "./publicDemo.js";

test("read-only mode follows the backend setting", () => {
  assert.equal(isPublicDemoReadOnly(true, "false"), true);
  assert.equal(isPublicDemoReadOnly(false, "false"), false);
});

test("the production build flag keeps the interface read-only until rebuilt", () => {
  assert.equal(isPublicDemoReadOnly(false, "true"), true);
});
