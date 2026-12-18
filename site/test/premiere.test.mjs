import test from "node:test";
import assert from "node:assert/strict";
import { phaseAt } from "../src/js/premiere.js";

test("the Talus film follows the two CET boundaries even in a different viewer time zone", () => {
  const start = Date.parse("2026-12-18T19:30:00+01:00");
  const reveal = Date.parse("2026-12-18T20:00:00+01:00");
  assert.equal(phaseAt(start - 1), "eclipse");
  assert.equal(phaseAt(start), "sunrise");
  assert.equal(phaseAt(reveal - 1), "sunrise");
  assert.equal(phaseAt(reveal), "film");
  assert.equal(phaseAt(reveal + 86_400_000), "film");
});
