#!/usr/bin/env bun
// skill-router — semantic skill routing for tau.
//
// Embeds tau's own skill_descriptions.db (393 skills) into qdrant
// `skill_router` (1024-dim cosine, via the free bge-m3 lane @forge/hf).
// `build`  → (re)index all skills; default    → embed a task, return top-k.
//
// FreeInference bge-m3 is unlimited/free/99.9% (AGENTS.md §5.0): embedding
// every skill is the RIGHT design, never a cost to optimize away.

import { Database } from "bun:sqlite";
import { join } from "path";
import {
  type ClassifyEntry,
  embedMany,
} from "/home/toxic/pens/barn/products/forge/hf/hf.ts";

const DB = join(process.env.HOME ?? "/home/toxic", ".tau/agent/skill-descriptions.db");
const QDRANT = "http://127.0.0.1:25133";
const COLLECTION = "skill_router";
const MODEL = "bge-m3";
const BATCH = 64;

async function getKey(): Promise<string> {
  const out = await Bun.$`sh -c "secretsmith env | grep '^FREEINFERENCE_API_KEY=' | cut -d= -f2- | tr -d \\"'"`.text();
  return out.trim();
}

async function ensureCollection(): Promise<void> {
  const r = await fetch(`${QDRANT}/collections/${COLLECTION}`);
  if (r.status === 404) {
    await fetch(`${QDRANT}/collections`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        vectors: { size: 1024, distance: "Cosine" },
      }),
    });
  }
}

async function upsert(points: Array<{ id: number; vector: number[]; payload: Record<string, unknown> }>): Promise<void> {
  // chunked upsert to stay under the HTTP body limit
  for (let i = 0; i < points.length; i += 100) {
    await fetch(`${QDRANT}/collections/${COLLECTION}/points?wait=true`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ points: points.slice(i, i + 100) }),
    });
  }
}

async function build(key: string, db: Database): Promise<void> {
  const rows = db.query("SELECT key, description FROM skill_descriptions").all() as Array<{ key: string; description: string }>;
  console.log(`indexing ${rows.length} skills…`);
  const points: Array<{ id: number; vector: number[]; payload: Record<string, unknown> }> = [];
  for (let i = 0; i < rows.length; i += BATCH) {
    const batch = rows.slice(i, i + BATCH);
    const vecs = await embedMany(batch.map((r) => `${r.key}: ${r.description}`), { model: MODEL, apiKey: key });
    vecs.forEach((v, k) => {
      points.push({ id: i + k, vector: v, payload: { key: batch[k].key, description: batch[k].description } });
    });
    console.log(`  embedded ${points.length}/${rows.length}`);
  }
  await ensureCollection();

  // wipe + reindex is a full replace; qdrant delete-all is a DELETE collection
  const col = await fetch(`${QDRANT}/collections/${COLLECTION}`);
  if (col.ok) {
    await fetch(`${QDRANT}/collections/${COLLECTION}`, { method: "DELETE" });
  }
  await ensureCollection();
  await upsert(points);
  console.log(`indexed ${points.length} skills → ${COLLECTION}`);
}

async function search(key: string, task: string, limit: number): Promise<void> {
  const [qv] = await embedMany([task], { model: MODEL, apiKey: key });
  const r = await fetch(`${QDRANT}/collections/${COLLECTION}/points/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ vector: qv, limit, with_payload: true }),
  });
  const j = (await r.json()) as { result?: Array<{ id: number; score: number; payload?: { key?: string; description?: string } }> };
  for (const hit of j.result ?? []) {
    console.log(`${hit.score.toFixed(3)}\t${hit.payload?.key ?? `#${hit.id}`}\t—\t${(hit.payload?.description ?? "").slice(0, 110)}`);
  }
}

async function main(): Promise<void> {
  const op = process.argv[2] ?? "search";
  const db = new Database(DB, { readonly: true });
  const key = await getKey();
  await ensureCollection();
  if (op === "build") {
    await build(key, db);
  } else {
    const task = process.argv.slice(3).join(" ") || "classify iptv channels";
    const limit = Number(process.argv[3] && !isNaN(Number(process.argv[3])) ? process.argv[3] : 6);
    console.log(`task: ${task}\n`);
    await search(key, task, limit);
  }
}

await main();