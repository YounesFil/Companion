import test from "node:test";
import assert from "node:assert/strict";
import {observePose} from "../diagnostics/web/support.js";

const point = (x, y, visibility = 0.95) => ({x, y, visibility});

function portrait() {
  const pose = [];
  pose[0] = point(0.5, 0.26);
  pose[7] = point(0.59, 0.28);
  pose[8] = point(0.41, 0.28);
  pose[11] = point(0.75, 0.65);
  pose[12] = point(0.25, 0.65);
  return pose;
}

// Synthetic top edges with a two-pixel linear transition and a raised head.
function silhouette(top = x => 0.47 + 0.25 * Math.abs(x - 0.5), width = 320, height = 180) {
  const data = new Float32Array(width * height);
  for (let column = 0; column < width; column++) {
    const x = (column + 0.5) / width;
    if (x < 0.18 || x > 0.82) continue;
    const edge = height * (Math.abs(x - 0.5) < 0.1 ? 0.1 : top(x));
    for (let row = 0; row < height; row++) {
      data[row * width + column] = Math.max(0, Math.min(1, 0.5 + (row + 0.5 - edge) / 2));
    }
  }
  return {width, height, data};
}

test("a missing face, unreliable shoulders or collapsed span provides no observation", () => {
  assert.equal(observePose(undefined), null);
  assert.equal(observePose([]), null);
  for (const [index, replacement] of [
    [0, point(NaN, 0.3)], [0, point(0.5, 0.88)],
    [11, point(0.7, 0.65, 0.1)], [12, point(0.71, 0.65)],
  ]) {
    const pose = portrait();
    pose[index] = replacement;
    assert.equal(observePose(pose, silhouette()), null);
  }
});

test("a profile preserves body and wrist tracking without inventing a landing site", () => {
  const pose = portrait();
  pose[11] = {...point(.51,.65),z:.2};
  pose[12] = {...point(.49,.65),z:-.2};
  pose[15] = point(.3,.4);
  const body = observePose(pose,silhouette(),true);
  assert.equal(body.profile,true);
  assert.ok(Math.abs(body.span-.4)<.001);
  assert.deepEqual(body.hands,[{x:.3,y:.4}]);
  assert.equal(body.left,null);
  assert.equal(body.right,null);
  assert.equal(body.bands,undefined);
  pose[11].z=pose[12].z;
  assert.equal(observePose(pose,silhouette()),null);
});

test("only confident on-screen wrists reach the attention system", () => {
  const pose = portrait();
  pose[15] = point(0.81, 0.3);
  for (const wrist of [point(-0.1, 0.4), point(0.2, 0.4, 0.1), {...point(0.2, 0.4), presence: 0}]) {
    pose[16] = wrist;
    assert.deepEqual(observePose(pose), {
      face: {x: 0.5, y: 0.26}, span: 0.5,
      hands: [{x: 0.81, y: 0.3}], left: null, right: null,
    });
  }
});

test("finite shoulder fit follows the silhouette in normalized image axes", () => {
  for (const height of [180, 240]) {
    const pose = portrait();
    const mask = silhouette(undefined, 320, height);
    const observation = observePose(pose, mask);
    const {left, right} = observation;
    assert.ok(left.x < 0.5 && right.x > 0.5);
    for (const patch of [left, right]) {
      const expected = 0.47 + 0.25 * Math.abs(patch.x - 0.5);
      assert.ok(Math.abs(patch.y - expected) < 1e-6);
      assert.ok(patch.confidence > 0.8 && patch.confidence <= 1);
    }
    assert.ok(Math.abs(left.slope + 0.25) < 1e-6);
    assert.ok(Math.abs(right.slope - 0.25) < 1e-6);
    [pose[11], pose[12]] = [pose[12], pose[11]];
    assert.deepEqual(observePose(pose, mask), observation);
  }
});

test("changing only the mask moves the perch and missing evidence clears it", () => {
  const pose = portrait();
  const low = observePose(pose, silhouette(() => 0.6));
  const high = observePose(pose, silhouette(() => 0.5));
  assert.ok(Math.abs(low.left.y - high.left.y - 0.1) < 1e-6);
  for (const value of [0, 0.5, 1, NaN]) {
    const mask = silhouette();
    mask.data.fill(value);
    assert.equal(observePose(pose, mask).left, null);
  }
  assert.equal(observePose(pose, {width: 320, height: 180, data: new Float32Array(1)}).left, null);
  assert.equal(observePose(pose, silhouette(undefined, 80, 45)).right, null);
});

test("a narrow, steep, split or disconnected support fails on its own side", () => {
  for (const top of [
    x => Math.abs(x - 0.29) < 0.01 ? 0.54 : 1,
    x => 0.55 + (x - 0.29) * 1.5,
    x => x < 0.29 ? 0.53 : 0.61,
  ]) {
    const mask = silhouette(x => x < 0.5 ? top(x) : 0.54);
    const {left, right} = observePose(portrait(), mask);
    assert.equal(left, null);
    assert.ok(right);
  }
  const mask = silhouette();
  mask.data.fill(0, 108 * mask.width, 110 * mask.width);
  assert.equal(observePose(portrait(), mask).left, null);
});

test("reject a leaning face, nearby wrist or crossing forearm despite a smooth mask", () => {
  const mask = silhouette();
  for (const pose of [
    Object.assign(portrait(), {0: point(0.38, 0.3)}),
    Object.assign(portrait(), {8: point(0.32, 0.3)}),
    Object.assign(portrait(), {15: point(0.29, 0.55)}),
    Object.assign(portrait(), {14: point(0.08, 0.51), 16: point(0.49, 0.51)}),
  ]) {
    const {left, right} = observePose(pose, mask);
    assert.equal(left, null);
    assert.ok(right);
  }
});

test("finger landmarks must be visible and belong to the same wrist",()=>{
  const points=portrait();
  points[16]=point(.2,.2);
  for (const i of [18,20,22]) points[i]=point(.25,.3);
  const [hand]=observePose(points).hands;
  assert.equal(hand.tips.length,3);
  points[20].visibility=0;
  assert.equal(observePose(points).hands[0].tips,undefined);
});
