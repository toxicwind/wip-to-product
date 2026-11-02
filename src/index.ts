#!/usr/bin/env bun
// wip-to-product v2 — bge-m3 semantic classifier via freeinference /v1/embeddings.
// Product-home centroids computed once; each wip artifact name embedded; cosine
// argmax picks the home; score < 0.30 → archive candidate.
import { readdirSync, existsSync, statSync, mkdirSync, renameSync, writeFileSync } from "fs";
import { join, basename, dirname } from "path";
import { cosine, embedMany } from "../../forge/hf/hf.ts";

const WIP = process.env.WIP_DIR || "/home/toxic/pens/wip/products";
const PENS = "/home/toxic/pens";
const ARCHIVE =
  process.env.WIP_ARCHIVE_DIR || "/home/toxic/pens/estate/archive/2026-11-02-wip-firesafe";
const DRY = process.argv.includes("--dry");
const EMBED_URL = "https://freeinference.org/v1/embeddings";
const MODEL = "bge-m3";

// Deterministic noise routing — no embedding needed. These are cache/probe/tmp
// artifacts whose semantic score is meaningless; send them straight to archive.
const NOISE = [
  /\.whl$/i, /\.tar\.gz$/i, /\.zip$/i, /\.egg-info$/i,  // pip/build caches
  /probe/i, /\.log$/i, /trace/i,                          // probe/log traces
  /\.tmp$|\.orig$|\.bak[0-9-]*$/i,                        // editor/merge residue
  /^merged\.|^p\.out$|^pong\.out$/i,                      // scratch output
];

// Product-home concept prompts (centroid sources, normalized once).
const HOMES: Array<[string, string[]]> = [
  ["lg-fleet", ["lg webos tv app deploy install ipk cdp debug tv appliance"]],
  ["nuvio-default", ["nuvio iptv streaming webos app player m3u xtream epg channels"]],
  ["tau", ["tau agent tui coding tool skill extension runtime session"]],
  ["kappa", ["kappa agent tui coding tool skill runtime session"]],
  ["thresher", ["thresher mcp gateway proxy server tool federation"]],
  ["kryptos", ["kryptos secrets keyring credentials secretsmith"]],
  ["estate", ["estate control plane pitchfork daemon config ports supervisor logs"]],
  ["paper-finder", ["paper arxiv research scholarly search reader"]],
  ["pens-docs", ["pens planning checkpoint note document todo audit analysis md"]],
];

async function main() {
  // 1) centroid per home (mean over its prompts)
  const centroids: Record<string, number[]> = {};
  for (const [home, prompts] of HOMES) {
    const vecs = await embedMany(prompts, { baseUrl: EMBED_URL, model: MODEL });
    const n = vecs[0].length;
    const mean = new Array(n).fill(0);
    for (const v of vecs) for (let i = 0; i < n; i++) mean[i] += v[i] / vecs.length;
    centroids[home] = mean;
    console.error("centroid", home, "ok");
  }

  // 2) classify artifacts
  const entries = readdirSync(WIP).filter((n) => !n.startsWith(".") && n !== ".wip-to-product.manifest.json");
  const rows: Array<{ src: string; dest: string | null; score: number; kind: string }> = [];
  const B = 32;
  for (let i = 0; i < entries.length; i += B) {
    const batch = entries.slice(i, i + B);
    const vecs = await embedMany(batch, { baseUrl: EMBED_URL, model: MODEL });
    vecs.forEach((v, k) => {
      const name = batch[k];
      let best = "archive", bestScore = 0;
      for (const [home, c] of Object.entries(centroids)) {
        const s = cosine(v, c);
        if (s > bestScore) { bestScore = s; best = home; }
      }
      const src = join(WIP, name);
      let st;
      try { st = statSync(src); } catch { return; } // concurrent remover/broken link — skip
      // Noise pre-filter: deterministic archive routing, zero embed cost and
      // zero mis-classification risk for pip-wheel/probe/tmp residue.
      if (NOISE.some((re) => re.test(name))) {
        rows.push({ src, dest: join(ARCHIVE, name), score: -1, kind: st.isDirectory() ? "dir" : "file" });
        return;
      }
      // Confidence zones (learned from the 1281-item dry run):
      //   ≥0.50  → move to the classified product home (piped wheel caches,
      //            probe logs score 0.38-0.47 → NOT ownership, keep out)
      //   0.30-0.49 → archive candidate (firesafe) — ambiguous noise, never
      //            blind-move into a product that doesn't own it
      //   <0.30  → keep in wip
      const dest =
        bestScore >= 0.50
          ? join(PENS, best === "pens-docs" ? "wip" : best === "lg-fleet" ? "fleet/devices/lg-fleet" : mapHome(best))
          : bestScore >= 0.30
            ? join(ARCHIVE, name)
            : null;
      rows.push({ src, dest, score: Math.round(bestScore * 100) / 100, kind: st.isDirectory() ? "dir" : "file" });
    });
    console.error("classified", Math.min(i + B, entries.length), "/", entries.length);
  }

  // 3) execute
  let moved = 0, kept = 0;
  for (const row of rows) {
    if (!row.dest) { kept++; continue; }
    if (DRY) continue;
    try {
      mkdirSync(dirname(join(row.dest, basename(row.src))), { recursive: true });
      renameSync(row.src, join(row.dest, basename(row.src)));
      moved++;
    } catch (e) { console.error("FAIL", row.src, (e as Error).message); kept++; }
  }

  const out = { wip: WIP, dry: DRY, model: MODEL, total: rows.length, moved, kept, rows };
  writeFileSync(join(WIP, ".wip-to-product.manifest.json"), JSON.stringify(out, null, 2));
  console.log(JSON.stringify({ total: rows.length, dry: DRY, moved, kept, sample: rows.slice(0, 25).map((r) => ({ n: basename(r.src), home: r.dest, s: r.score })) }, null, 1));
}

function mapHome(home: string): string {
  const map: Record<string, string> = {
    "lg-fleet": "fleet/devices/lg-fleet",
    "nuvio-default": "ranch/products/nuvio-default",
    "tau": "olympus/products/tau",
    "kappa": "olympus/products/kappa",
    "thresher": "barn/products/thresher",
    "kryptos": "olympus/products/kryptos",
    "estate": "estate",
    "paper-finder": "ranch/products/paper-poller",
    "pens-docs": "wip",
  };
  return map[home] ?? "wip";
}

main().catch((e) => { console.error(e); process.exit(1); });
