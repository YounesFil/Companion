import test from "node:test";
import assert from "node:assert/strict";
import {Attention} from "../diagnostics/web/mind.js";
import {Flight} from "../diagnostics/web/flight.js";

const mind = () => new Attention(0, () => .5);
const portrait = (hands = []) => ({face: {x: .5, y: .3}, hands, span: .5, left: null, right: null});

test("interpreter advice is whitelisted, single-use and expires after two seconds", () => {
  const a = mind();
  for (const action of ["spin", "PLAY", "play now", "constructor", {action: "play"}, null]) {
    assert.equal(a.suggest(action, 9), false);
  }
  assert.equal(a.suggest("play", NaN), false);
  assert.equal(a.suggest("play", 9), true);
  const first = new Flight();
  a.decide(first, 9.1);
  assert.equal(first.command.kind, "spin");
  assert.equal(a.suggest("play", 9), false);
  const second = new Flight();
  a.decide(second, 26);
  assert.equal(second.command.kind, "chase");

  const b = mind();
  b.suggest("play", 7);
  const third = new Flight();
  b.decide(third, 9);
  assert.equal(third.command.kind, "chase");
});

test("repeated scene evidence loses novelty until the view resets",()=>{
  const a=new Attention(0,()=>.99);
  assert.equal(a.consider("person","approach",1),true);
  assert.equal(a.consider("person","approach",5),false);
  assert.equal(a.consider("book","observe",10),true);
  a.resetScene(11);
  assert.equal(a.consider("book","observe",12),true);
});

test("airborne rest and missing supports cannot be invented by a model", () => {
  for (const action of ["perch", "rest", "approach", "retreat"]) {
    const a = mind(), flight = new Flight(true);
    assert.equal(a.suggest(action, 1), true);
    a.decide(flight, 1);
    assert.equal(flight.landed, false);
    assert.equal(flight.command, null);
    assert.equal(a.focus, "Looking around");
    assert.ok(a.restUntil <= 1);
  }
});

test("a stale face cannot validate a proposed approach just before the next flight step", () => {
  const a = mind(), f = new Flight(true);
  f.observe(portrait(), 7, 7);
  a.suggest("approach", 7.3);
  a.decide(f, 7.3);
  assert.equal(f.command, null);
  assert.equal(a.focus, "Looking around");
  assert.ok(f.pose, "attention must not rewrite the incoming pose");
});

test("fatigue inhibits even a favorite maneuver until the glider recovers", () => {
  const a = mind(), f = new Flight();
  for (let i = 0; i < 8; i++) a.remember("spin", i);
  a.suggest("play", 16);
  a.decide(f, 16);
  assert.equal(a.summary().favorite, "Barrel rolls");
  assert.equal(a.focus, "Resting");
  assert.equal(f.command, null);
  const initialEnergy = a.summary().energy;
  for (let t = 16.1; t < 21; t += .1) a.decide(f, t);
  assert.ok(a.summary().energy > initialEnergy);
});

test("guidance and manual flight have priority over a new trip", () => {
  const a = mind(), flight = new Flight();
  flight.act("fly", 0);
  a.suggest("play", 11);
  a.decide(flight, 11);
  assert.equal(flight.mode, "fly");
  assert.equal(flight.command, null);
  flight.act("summon", 13);
  a.suggest("explore", 13);
  a.decide(flight, 13);
  assert.equal(flight.command.kind, "summon");
  assert.equal(a.focus, "Playing");
});

test("real movement wakes the glider and a stationary stimulus becomes familiar", () => {
  const a = mind(), flight = new Flight();
  a.suggest("rest", 1);
  a.decide(flight, 1);
  assert.ok(a.restUntil > 1);
  const before = a.summary().curiosity;
  flight.motionSpot = {x: .15, y: .63, energy: .9};
  a.decide(flight, 1.1);
  assert.equal(a.restUntil, 1.1);
  assert.ok(a.summary().curiosity > before);
  assert.equal(flight.pointer.x, .15);
  assert.equal(flight.command, null);
  const firstLook = flight.pointer;
  a.decide(flight, 1.3);
  assert.equal(flight.pointer, firstLook);
  flight.motionSpot = {x: .74, y: .2, energy: .8};
  a.decide(flight, 4.9);
  assert.equal(flight.pointer.x, .74);
});

test("a hand interruption costs trust once, safe contact recovers it", () => {
  const a = mind(), f = new Flight(true);
  const initial = a.summary().trust;
  const up = portrait([{x: f.x.p, y: f.y.p - f.scale * .4}]);
  f.observe(up, 11, 11);
  f.act("spin", 11);
  a.suggest("play", 11);
  a.decide(f, 11);
  const startled = a.summary();
  assert.equal(f.command, null);
  assert.ok(startled.trust < initial);
  f.observe(up, 11.1, 11.1);
  a.decide(f, 11.1);
  assert.equal(a.summary().trust, startled.trust);

  const safe = {...portrait(), right: {x: .72, y: .65, slope: .1, confidence: .98}};
  for (let i = 1; i < 150; i++) {
    const t = 11.1 + i / 30;
    f.observe(safe, t, t);
    a.decide(f, t);
    f.step(t, 1/30, 16/9);
  }
  assert.ok(f.landed);
  assert.ok(a.summary().trust > startled.trust);
  f.observe(null, 16.1, 16.1);
  a.decide(f, 16.1);
  assert.equal(a.summary().mood, "Startled");
});

test("a brief tracking gap is different from someone returning", () => {
  const a = mind(), f = new Flight(true);
  for (const [t, body] of [[0, portrait()], [.2, null], [.5, portrait()], [1, null]]) {
    f.observe(body, t, t);
    a.decide(f, t);
  }
  assert.ok(f.happyUntil < 1);
  f.observe(portrait(), 3, 3);
  a.decide(f, 3);
  assert.ok(f.happyUntil > 3);
  assert.equal(a.summary().mood, "Delighted");
});

test("prior play and company preferences change the outcome of identical choices", () => {
  const withHabit = kind => {
    const trained = mind();
    for (let i = 0; i < 12; i++) trained.remember(kind, i);
    const a = mind();
    assert.equal(a.importMemory(JSON.parse(JSON.stringify(trained.exportMemory()))), true);
    const f = new Flight(true);
    f.observe(portrait(), 12, 12);
    a.decide(f, 12);
    return {kind: f.command.kind, focus: a.focus, favorite: a.summary().favorite};
  };
  assert.deepEqual(withHabit("spin"), {kind: "spin", focus: "Rolling", favorite: "Barrel rolls"});
  assert.deepEqual(withHabit("summon"), {kind: "chase", focus: "Coming closer", favorite: "Company"});
  assert.equal(withHabit("fly").focus, "Exploring");
});

test("a quiet scene supports varied autonomous choices without model suggestions", () => {
  let seed = 54321;
  const random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2**32;
  const a = new Attention(0, random), f = new Flight();
  const moves = new Set();
  let grounded = 0;
  for (let i = 0; i < 120 * 30; i++) {
    const t = i / 30;
    if (i % 3 === 0) a.decide(f, t);
    f.step(t, 1/30, 16/9);
    if (f.command) moves.add(f.command.kind);
    if (f.landed) grounded++;
  }
  assert.deepEqual(moves, new Set(["chase", "spin"]));
  assert.ok(grounded > 60 * 30, "allow stretches of quiet contact between trips");
});

test("scene reset drops stimuli, greetings and proposed actions but keeps habits", () => {
  const a = mind(), f = new Flight(true);
  a.remember("auto", 0);
  f.motionSpot = {x: .1, y: .2, energy: .7};
  f.observe(portrait(), 1, 1);
  a.decide(f, 1);
  a.suggest("rest", 1.1);
  const saved = a.exportMemory();
  a.resetScene(1.2);
  const island = new Flight();
  a.decide(island, 1.3);
  assert.deepEqual(a.exportMemory(), saved);
  assert.ok(a.restUntil <= 1.3);
  assert.equal(island.pointer, null);
  assert.equal(a.suggest("play", 1.1), false);
});

test("preferences stay bounded and malformed imports cannot alter them", () => {
  const a = mind();
  const before = a.exportMemory();
  assert.equal(a.remember("unknown", 1), false);
  for (const value of [null, [], {...before, version: 2}, {...before, text: "extra"},
    {...before, trust: Infinity}, {...before, fly: -1}, {...before, spin: "1"}]) {
    assert.equal(a.importMemory(value), false);
    assert.deepEqual(a.exportMemory(), before);
  }
  for (let i = 0; i < 500; i++) a.remember("spin", i);
  const snapshot = a.exportMemory();
  assert.deepEqual(Object.keys(snapshot), ["version", "trust", "spin", "summon", "chase", "fly", "auto"]);
  for (const v of [...Object.values(snapshot), a.summary().energy, a.summary().curiosity]) {
    assert.ok(Number.isFinite(v) && v >= 0 && v <= 1);
  }
  snapshot.trust = 0;
  assert.ok(a.summary().trust > 0);
});

test("only voluntary interactions enter history or persisted trust", () => {
  const a = mind(), f = new Flight(true);
  const initial = [a.exportHistory(), a.exportMemory()];
  assert.equal(a.remember("person", 0), false);
  a.consider("book", "explore", 1);
  f.motionSpot = {x: .75, y: .6, energy: .9};
  f.observe(portrait([{x: f.x.p, y: f.y.p - f.scale * .4}]), 1, 1);
  a.decide(f, 1);
  assert.ok(a.summary().trust < initial[1].trust);
  assert.deepEqual([a.exportHistory(), a.exportMemory()], initial);
  a.resetScene(2);
  a.decide(new Flight(), 16);
  assert.deepEqual([a.exportHistory(), a.exportMemory()], initial);
  a.remember("chase", 17);
  const clean = mind();
  clean.remember("chase", 0);
  assert.deepEqual(a.exportMemory(), clean.exportMemory());
  assert.deepEqual(a.exportHistory(), clean.exportHistory());
});

test("only the last 24 control codes survive, with saturating counts and bounded affinities", () => {
  const a = mind();
  for (let i = 0; i < 65536; i++) a.remember("spin", i);
  for (const action of ["summon", "chase", "fly", "auto"]) a.remember(action, 65536);
  const saved = a.exportHistory();
  assert.deepEqual(Object.keys(saved), ["version", "recent", "counts", "affinities"]);
  assert.deepEqual(saved.counts, [65535, 1, 1, 1, 1]);
  assert.deepEqual(saved.recent, [...Array(20).fill(0), 1, 2, 3, 4]);
  assert.equal(saved.affinities.length, 5);
  assert.ok(saved.affinities.every(n => Number.isFinite(n) && n >= 0 && n <= 1));
  a.resetScene(65537);
  assert.deepEqual(a.exportHistory(), saved);
  const b = mind();
  assert.equal(b.importHistory(saved), true);
  saved.recent.fill(4);
  saved.counts.fill(0);
  saved.affinities.fill(0);
  assert.deepEqual(b.exportHistory(), a.exportHistory());
});

test("restored event order influences independent actions with identical counts and habits", () => {
  const alternating = mind(), grouped = mind();
  for (let i = 0; i < 23; i++) {
    alternating.remember(i % 2 ? "spin" : "summon", i);
    grouped.remember(i < 11 ? "spin" : "summon", i);
  }
  assert.deepEqual(alternating.exportHistory().counts, grouped.exportHistory().counts);
  const restore = previous => {
    const a = mind(), f = new Flight(true);
    assert.ok(a.importHistory(JSON.parse(JSON.stringify(previous.exportHistory()))));
    assert.equal(a.summary().recollection, previous.summary().recollection);
    f.observe(portrait(), 12, 12);
    a.decide(f, 12);
    return f.command.kind;
  };
  assert.equal(restore(alternating), "spin");
  assert.equal(restore(grouped), "chase");
});

test("history rejects unexpected fields, invalid codes and inconsistent summaries atomically", () => {
  const a = mind();
  a.remember("spin", 1);
  const saved = a.exportHistory();
  const sparse = Object.assign(new Array(1), {other: 0});
  for (const invalid of [null, [], {version: 1}, {...saved, version: 2}, {...saved, note: "extra"},
    {...saved, recent: sparse}, {...saved, recent: [1]}, {...saved, recent: [5]},
    {...saved, recent: ["spin"]}, {...saved, recent: Array(25).fill(0)},
    {...saved, counts: [65536, 0, 0, 0, 0]}, {...saved, counts: [1.5, 0, 0, 0, 0]},
    {...saved, affinities: [NaN, 0, 0, 0, 0]}, {...saved, affinities: [1, 0, 0, 0, 0]}]) {
    assert.equal(a.importHistory(invalid), false);
    assert.deepEqual(a.exportHistory(), saved);
  }
});
