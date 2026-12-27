// Packs a release into the archives that are attached to it on GitHub (tools/archives.mjs).
// Usage: node tools/release-archives.mjs <folder> [--unreleased]   (needs zip)
//   <folder>       where the archives go, made if it is not there
//   --unreleased   from unreleased/, to try it; else from dist/ and dist-<body>/, where a release lies
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { pack } from "./archives.mjs";
import { BODIES, filesOf, root } from "./body.mjs";

const [out] = process.argv.slice(2).filter((arg) => !arg.startsWith("--"));
if (!out) {
  console.error("usage: node tools/release-archives.mjs <folder> [--unreleased]");
  process.exit(64);
}
const from = process.argv.includes("--unreleased") ? "dist" : "release";
mkdirSync(resolve(out), { recursive: true });
for (const id of BODIES)
  for (const archive of pack(join(root, filesOf(id)[from]), id, resolve(out))) console.log(archive);
