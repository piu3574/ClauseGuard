import test from "node:test";
import assert from "node:assert/strict";
import { shouldPollAnalysis } from "./analysisStatus.js";

test("analysis polling continues only while status is running", () => {
  assert.equal(shouldPollAnalysis("running"), true);
  for (const status of ["partial", "completed", "failed", undefined, null]) {
    assert.equal(shouldPollAnalysis(status), false, `${status} should be terminal`);
  }
});
