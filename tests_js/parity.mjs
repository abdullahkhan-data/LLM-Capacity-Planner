// Node parity test: `node tests_js/parity.mjs` (run in CI). Exits non-zero on any mismatch.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import * as planner from "../site/planner.js";
import { runParity } from "./parity_core.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const read = (p) => JSON.parse(readFileSync(join(root, p), "utf8"));

const { checks, failures } = runParity(
  planner,
  read("site/vectors.json"),
  read("site/data/models.json"),
  read("site/data/gpus.json"),
);
for (const f of failures) console.error(`MISMATCH ${f}`);
console.log(`${checks - failures.length}/${checks} parity checks passed`);
process.exit(failures.length ? 1 : 0);
