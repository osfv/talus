import test from "node:test";
import assert from "node:assert/strict";
import { phaseAt } from "../src/js/premiere.js";

test("the mountains stay up until 19:30 CET regardless of when the visitor arrives", () => {
  const reveal = Date.parse("2026-12-18T19:30:00+01:00");
  assert.equal(phaseAt(reveal - 60 * 60_000), "sunrise");
  assert.equal(phaseAt(reveal - 60 * 60_000 + 16_000), "sunrise");
  assert.equal(phaseAt(reveal - 1), "sunrise");
  assert.equal(phaseAt(reveal), "film");
  assert.equal(phaseAt(Date.parse("2026-12-18T13:30:00-05:00")), "film");
  assert.equal(phaseAt(reveal + 86_400_000), "film");
});
