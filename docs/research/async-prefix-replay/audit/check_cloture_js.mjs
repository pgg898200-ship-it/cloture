// Usage: node check_cloture_js.mjs path/to/cloture.mjs path/to/cloture_core.wasm
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const { loadCloture } = await import(pathToFileURL(resolve(process.argv[2])).href);
const api = await loadCloture(fs.readFileSync(process.argv[3]));
const outcomes = { noCross:0, statistical:0, budget:0, unorderedBudget:0 };

function* permutations(items) {
  if (!items.length) yield [];
  for (const i of items) {
    for (const tail of permutations(items.filter(x => x !== i))) yield [i, ...tail];
  }
}

async function audit(labels, order, allowLock) {
  const n = labels.length;
  const resolver = [];
  const slots = Array.from({length:n}, (_,i) => new Promise(r => {resolver[i]=r;}));
  let done = false;
  const future = api.consensus(i => slots[i], {
    extractAnswer:i => labels[i], maxCalls:n, concurrency:n, deterministicLock:allowLock
  }).finally(() => {done=true;});
  for (const i of order) {
    resolver[i](i);
    await new Promise(r => setImmediate(r));
    if (done) break;
  }
  const got = await future;
  assert.equal(got.nSamples, got.rawOutputs.length);
  if (got.scope === 'deterministic_lock') {
    const scores = new Map();
    for (const i of got.rawOutputs) scores.set(labels[i],(scores.get(labels[i])??0)+1);
    const lead = scores.get(got.winner);
    scores.delete(got.winner);
    assert.ok(lead > Math.max(0,...scores.values()) + n-got.nSamples);
    if (got.rawOutputs.some((v,i) => v !== i)) {
      assert.equal(got.logEvidence,0);
      outcomes.unorderedBudget++;
    } else outcomes.budget++;
  } else {
    assert.deepEqual(got.rawOutputs, Array.from({length:got.nSamples}, (_,i)=>i));
    const ref = new api.CiteStopper(0.05, allowLock ? n : 0);
    let res, ids = new Map();
    for (const label of labels) {
      if (!ids.has(label)) ids.set(label,ids.size);
      res=ref.update(ids.get(label));
      if (res.certified) break;
    }
    ref.free();
    assert.equal(got.nSamples,res.nSamples);
    assert.equal(got.certified,res.certified);
    assert.equal(got.logEvidence,res.logEvidence);
    if (got.certified) assert.equal(got.winner,[...ids.keys()][res.winner]);
    outcomes[got.certified ? 'statistical':'noCross']++;
  }
}
for (let mask=0; mask<16; mask++) {
  const labels=Array.from({length:4}, (_,i) => (mask>>i)&1);
  for (const order of permutations([0,1,2,3]))
    for (const allowLock of [true,false]) await audit(labels,order,allowLock);
}
for (const labels of [[...Array(30).fill('x'),...Array(12).fill('y')],Array.from({length:48},(_,i)=>i%3)]) {
  const order=labels.map((_,i)=>i);
  for (const shuffled of [order, order.slice().reverse()])
    for (const allowLock of [true,false]) await audit(labels,shuffled,allowLock);
}
for (const maxCalls of [2**64+3,1.25,NaN,Infinity,0,-1,true]) {
  const never = () => { throw new Error('invalid window launched a trial'); };
  await assert.rejects(api.consensus(never,{maxCalls}),RangeError);
  await assert.rejects(api.consensus(never,{concurrency:maxCalls}),RangeError);
}
console.log(JSON.stringify(outcomes));
