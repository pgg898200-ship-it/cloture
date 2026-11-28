import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { loadCloture } from "./cloture.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.resolve(__dirname, "..", "site", "wasm", "cloture_core.wasm");
const wasmBytes = fs.readFileSync(wasmPath);

test("WASM module instantiates with zero imports and runs all core engines", async () => {
  const mod = await WebAssembly.compile(wasmBytes);
  assert.deepEqual(WebAssembly.Module.imports(mod), [], "WASM must have zero host imports");

  const cloture = await loadCloture(wasmBytes);

  // 1. ASC-D grey-box consensus stopping
  const ascd = new cloture.AscdStopper(4, 0.05, 64);
  let dec;
  for (let i = 0; i < 20; i++) {
    dec = ascd.update([0.92, 0.04, 0.02, 0.02]);
    if (dec.certified) break;
  }
  assert.equal(dec.certified, true);
  assert.equal(dec.winner, 0);
  assert.ok(dec.nSamples <= 12);
  ascd.free();

  // 2. CITE unbounded consensus stopping + async cancellation
  const res = await cloture.consensus(
    async (i, signal) => {
      await new Promise((r) => setTimeout(r, 2));
      if (signal.aborted) return "aborted";
      return "SELECT 42;";
    },
    { delta: 0.05, maxCalls: 32, concurrency: 6 }
  );
  assert.equal(res.certified, true);
  assert.equal(res.winner, "SELECT 42;");
  assert.ok(res.nSamples <= 12);
  assert.ok(res.nCancelled >= 1);

  // 3. Correlated judge-panel audit (3 cloned judges -> n_eff = 1.0)
  const votes = [];
  const gold = [];
  for (let i = 0; i < 40; i++) {
    const v = i < 30 ? 1 : 0;
    votes.push([v, v, v]);
    gold.push(1);
  }
  const rep = cloture.auditPanel(votes, gold, { nCondorcetSims: 300, nPerms: 300, nBoot: 200, seed: 7 });
  assert.equal(rep.kJudges, 3);
  assert.equal(rep.nItems, 40);
  assert.ok(Math.abs(rep.nEffKish - 1.0) < 1e-6, `Expected n_eff=1.0 for clones, got ${rep.nEffKish}`);
  assert.equal(rep.looDeltaAcc.length, 3);

  // 4. PopulationCert
  const pop = new cloture.PopulationCert(0.05);
  let pdec;
  for (let u = 0; u < 30; u++) pdec = pop.addUnit([0.5, 0.6, 0.4, 0.5]);
  assert.equal(pdec.certified, true);
  assert.ok(pdec.thetaHat > 0.4);
  pop.free();

  // 5. ActivePPI + EBCS + BettingCS + OnlineConformal
  const ppi = new cloture.ActivePPI(0.05, 0.2, 0.05);
  let pres;
  let s = 123456789;
  const rnd = () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return s / 4294967296; };
  for (let i = 0; i < 400; i++) {
    const y = rnd() < 0.8 ? 1.0 : 0.0;
    const f = Math.min(1.0, Math.max(0.0, y * 0.85 + 0.1));
    const audited = rnd() < 0.2;
    pres = ppi.observe(f, audited, audited ? y : 0.0, 0.2);
  }
  assert.ok(pres.lower <= 0.8 && pres.upper >= 0.8, `Expected [lower,upper] to cover 0.8, got [${pres.lower}, ${pres.upper}]`);
  ppi.free();

  const eb = new cloture.EmpiricalBernsteinCS(0.05, 0.0, 1.0);
  const b = eb.update(0.75);
  assert.equal(b.n, 1);
  eb.free();

  const oc = new cloture.OnlineConformal(0.10);
  const a1 = oc.updatePvalue(0.02);
  assert.ok(Number.isFinite(a1));
  oc.free();

  // 6. 712-byte EvidenceSketch wire monoid roundtrip + merge + subtract
  const s1 = new cloture.EvidenceSketch();
  const s2 = new cloture.EvidenceSketch();
  for (let i = 0; i < 10; i++) {
    s1.observe(0.2 + 0.01 * i, 0.1);
    s2.observe(0.6 + 0.01 * i, 0.1);
  }
  const bytes = s1.toBytes();
  assert.equal(bytes.length, 712);
  const s1Clone = cloture.EvidenceSketch.fromBytes(bytes);
  s1Clone.merge(s2);
  s1Clone.subtract(s2);
  assert.ok(Math.abs(s1Clone.mean() - s1.mean()) < 1e-12);
  s1.free();
  s2.free();
  s1Clone.free();
});

function gatedWorkers(labels) {
  const calls = new Map();
  const spawn = (index, signal) => new Promise((resolve, reject) => {
    calls.set(index, { resolve: () => resolve({ index, label: labels[index] }), reject, signal });
  });
  const tick = () => new Promise((resolve) => setImmediate(resolve));
  return { calls, spawn, tick };
}

test("faster responses supply no statistical evidence before index zero", async () => {
  const cloture = await loadCloture(wasmBytes);
  const labels = Array.from({ length: 40 }, (_, i) => i % 2 ? "fast" : "slow");
  const { calls, spawn, tick } = gatedWorkers(labels);
  let returned = false;
  const task = cloture.consensus(spawn, {
    maxCalls: 40, concurrency: 40, deterministicLock: false, extractAnswer: out => out.label,
  }).then((result) => { returned = true; return result; });
  await tick();
  for (let i = 1; i < 40; i += 2) calls.get(i).resolve();
  await tick();
  assert.equal(returned, false);
  for (let i = 0; i < 40; i += 2) calls.get(i).resolve();
  const result = await task;
  assert.equal(result.certified, false);
  assert.equal(result.nSamples, 40);
  assert.deepEqual(result.rawOutputs.map(x => x.index), labels.map((_, i) => i));
});

test("finite tally can lock before index zero returns", async () => {
  const cloture = await loadCloture(wasmBytes);
  const { calls, spawn, tick } = gatedWorkers(["B", "A", "A", "A", "B"]);
  const task = cloture.consensus(spawn, {
    maxCalls: 5, concurrency: 5, extractAnswer: out => out.label,
  });
  await tick();
  for (const i of [3, 1, 2]) calls.get(i).resolve();
  const result = await task;
  assert.equal(result.winner, "A");
  assert.equal(result.certified, true);
  assert.equal(result.deterministicLock, true);
  assert.equal(result.scope, "deterministic_lock");
  assert.equal(result.logEvidence, 0);
  assert.deepEqual(result.rawOutputs.map(x => x.index), [3, 1, 2]);
  assert.equal(result.nCancelled, 2);
  assert.ok(calls.get(0).signal.aborted);
  assert.ok(calls.get(4).signal.aborted);
});

test("bounded lookahead and abort on a failed call", async () => {
  const cloture = await loadCloture(wasmBytes);
  const { calls, spawn, tick } = gatedWorkers(Array(100).fill("X"));
  const task = cloture.consensus(spawn, { maxCalls: 100, concurrency: 4 });
  await tick();
  calls.get(1).resolve();
  calls.get(2).resolve();
  await tick();
  assert.deepEqual([...calls.keys()], [0, 1, 2, 3]);
  calls.get(3).reject(new Error("worker lost"));
  await assert.rejects(task, /worker lost/);
  assert.ok(calls.get(0).signal.aborted);
});

test("a new tally leader must strictly beat every possible completion", async () => {
  const cloture = await loadCloture(wasmBytes);
  const { calls, spawn, tick } = gatedWorkers(["?", "A", "A", "B", "C", "C", "B", "B", "B", "B"]);
  let returned = false;
  const task = cloture.consensus(spawn, {
    maxCalls: 10, concurrency: 10, extractAnswer: out => out.label,
  }).then((result) => { returned = true; return result; });
  await tick();
  for (let i = 1; i <= 8; i++) calls.get(i).resolve();
  await tick();
  assert.equal(returned, false); // B has 4; A or C can still tie with two missing votes.
  calls.get(9).resolve();
  const result = await task;
  assert.equal(result.winner, "B");
  assert.equal(result.scope, "deterministic_lock");
  assert.equal(result.nSamples, 9);
  assert.equal(result.logEvidence, 0);
  assert.ok(Math.abs(result.logThreshold - Math.log(6 / 0.05)) < 1e-12);
  assert.ok(calls.get(0).signal.aborted);
});

test("a JSON-looking string and an object remain distinct in a 30–30 panel", async () => {
  const cloture = await loadCloture(wasmBytes);
  const result = await cloture.consensus(async i => i % 2 ? {"a": 1} : '{"a":1}', {
    maxCalls: 60, concurrency: 5,
  });
  assert.equal(result.nSamples, 60);
  assert.equal(result.certified, false);
});

test("equivalent nested JSON records form one category", async () => {
  const cloture = await loadCloture(wasmBytes);
  const first = {outer: [{b: 2, a: true}], value: null};
  const second = {value: null, outer: [{a: true, b: 2}]};
  const result = await cloture.consensus(async i => i % 2 ? first : second, {
    maxCalls: 8, concurrency: 1,
  });
  assert.equal(result.certified, true);
  assert.deepEqual(result.winner, first);
});

test("ambiguous and non-JSON labels require explicit extraction", async () => {
  const cloture = await loadCloture(wasmBytes);
  const cyclic = {}; cyclic.self = cyclic;
  const getter = Object.defineProperty({}, "a", { enumerable: true, get() { throw Error("read getter"); } });
  const cases = [NaN, Infinity, undefined, [undefined], {a: NaN}, 1n, new Map(), cyclic,
    new Date(0), Array(1), [Symbol()], getter, { [Symbol("extra")]: 1 }];
  for (const value of cases) {
    await assert.rejects(cloture.consensus(async () => value, {maxCalls: 1}), /extractAnswer/);
  }
  const result = await cloture.consensus(async () => new Date(0), {
    maxCalls: 1, extractAnswer: d => d.toISOString(),
  });
  assert.equal(result.winner, "1970-01-01T00:00:00.000Z");
});
