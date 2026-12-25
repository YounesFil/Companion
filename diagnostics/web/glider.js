// The sole plane is y = 0. +Z faces the viewer. The caller owns the root.
export function createGlider(THREE) {
  const { sin, cos, sqrt, PI, exp } = Math;
  const { clamp, lerp } = THREE.MathUtils;
  const root = new THREE.Group();
  root.name = "Glider";
  const satin = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.52 });
  const glass = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.22 });
  const glint = new THREE.MeshBasicMaterial({ vertexColors: true });
  const cream = 0xffedcb, yellow = 0xffc059, coral = 0xff8663, cocoa = 0x50242a;
  const jade = 0x138d89, mint = 0x81efcf, ink = 0x112038;
  const fade = (a, b) => {
    const low = new THREE.Color(a), high = new THREE.Color(b);
    return t => low.clone().lerp(high, t);
  };
  const rind = fade(0xe65327, 0xffab39);
  const velvet = fade(0x085a6b, 0x27bfae);
  const groups = new Map();

  // Shapes that move together share an indexed mesh, including small inlays.
  function joint(parent, name, x = 0, y = 0, z = 0) {
    const bone = new THREE.Group();
    bone.name = name;
    bone.position.set(x, y, z);
    parent.add(bone);
    return bone;
  }

  // Sample a closed surface from a unit sphere. Shared poles and a welded
  // meridian keep smooth normals across bends in the ears, toes and feathers.
  function sculpt(parent, color, shape, rows = 12, columns = 20, finish = satin) {
    if (!groups.has(parent)) groups.set(parent, new Map());
    const meshes = groups.get(parent);
    if (!meshes.has(finish)) meshes.set(finish, { positions: [], colors: [], triangles: [] });
    const { positions, colors, triangles } = meshes.get(finish);
    const solid = typeof color === "function" ? null : new THREE.Color(color);
    let previous;
    for (let i = 0; i <= rows; i++) {
      const angle = PI * (i / rows - 0.5);
      const v = sin(angle), radius = cos(angle);
      const row = positions.length / 3;
      const ring = i > 0 && i < rows;
      const rgb = solid || color((v + 1) / 2);
      for (let j = 0; j < (ring ? columns : 1); j++) {
        const a = 2 * PI * j / columns;
        positions.push(...shape(radius * cos(a), v, radius * sin(a)));
        colors.push(rgb.r, rgb.g, rgb.b);
      }
      if (i > 0) {
        for (let j = 0; j < columns; j++) {
          const k = (j + 1) % columns;
          const a = i === 1 ? previous : previous + j;
          const b = ring ? row + j : row;
          if (ring) triangles.push(a, b, row + k);
          if (i > 1) triangles.push(a, ring ? row + k : b, previous + k);
        }
      }
      previous = row;
    }
  }

  function oval(parent, color, x, y, z, w, h, d, finish = satin) {
    sculpt(parent, color, (u, v, t) => [x + u*w, y + v*h, z + t*d], 12, 20, finish);
  }

  const body = joint(root, "Chest");
  const head = joint(body, "Head", 0, 0.272, 0.044);
  const tail = joint(body, "Rudder", 0, -0.058, -0.139);
  const brush = joint(tail, "Tail fan", 0, 0.194, 0);
  const sides = [];

  // The pear-shaped torso nests under a broad, scalloped cream facial disk.
  sculpt(body, rind, (u, v, w) => [0.214*u*(1 - 0.15*v), 0.215*v, 0.188*w], 20, 32);
  oval(body, cream, 0, -0.066, 0.064, 0.16, 0.139, 0.139);
  oval(body, velvet, 0, 0.030, 0, 0.231, 0.058, 0.210);
  oval(body, yellow, 0, 0.003, 0.208, 0.040, 0.040, 0.023);
  oval(body, jade, 0, 0.004, 0.224, 0.021, 0.022, 0.012);
  oval(tail, rind, 0, 0.100, 0, 0.067, 0.129, 0.059);
  sculpt(brush, velvet, (u, v, w) => [0.081*u, 0.115*(1+v), 0.055*w + 0.054*v*v]);
  oval(brush, mint, 0, 0.190, 0.032, 0.059, 0.047, 0.041);

  const shellDepth = (x, y) => 0.263 * sqrt(Math.max(0, 1 - (x/0.35)**2 - (y/0.264)**2));
  const scallop = u => 0.058*exp(-17*u*u);
  function relief(x, y) {
    const bridge = 0.009*exp(-((x/0.044)**2) - ((y + 0.028)/0.060)**2);
    const muzzle = 0.021*exp(-((x/0.088)**2) - ((y + 0.065)/0.061)**2);
    return 0.014 + bridge + muzzle;
  }

  // Invert the scalloped mask so moving eyes, lids and brows follow the
  // actual cheek surface. The tangent rotates as each eye glances sideways.
  function faceDepth(x, y) {
    const u = x / 0.302, h = y + 0.024;
    const v = h < 0 ? h/0.194 : 2*h/(0.194 + sqrt(Math.max(0, 0.194**2 - 4*scallop(u)*h)));
    return shellDepth(x, y) + relief(x, y)*sqrt(Math.max(0, 1 - u*u - v*v));
  }
  function onFace(bone, x, y, roll) {
    const du = 0.001;
    const dx = (faceDepth(x + du,y) - faceDepth(x - du,y))/(2*du);
    const dy = (faceDepth(x,y + du) - faceDepth(x,y - du))/(2*du);
    bone.position.set(x, y, faceDepth(x,y));
    bone.rotation.set(Math.atan2(dy, Math.hypot(1,dx)), -Math.atan(dx), roll, "YXZ");
  }

  sculpt(head, rind, (u, v, w) => [0.35*u, 0.264*v, 0.263*w], 40, 64);
  sculpt(head, cream, (u, v, w) => {
    const x = 0.302*u;
    const y = 0.194*v - 0.024 - scallop(u)*Math.max(0, v)**2;
    return [x, y, shellDepth(x, y) + relief(x, y)*w];
  }, 42, 72);

  // Two windswept locks break up the silhouette between the ear fins.
  const crest = joint(head, "Crest", -0.024, 0.239, 0.037);
  for (const i of [0, 1]) {
    sculpt(crest, fade(0xf88c26, 0xffcf61), (u, v, w) => {
      const t = (1+v)/2;
      return [0.055*i + 0.043*u*(1 - 0.48*v) - 0.046*t*t,
        (0.090 - 0.017*i)*t - 0.013, 0.046*w - 0.089*t*t - 0.012*i];
    }, 16, 22);
  }

  // Mold the cheek and forehead details to the curvature of the face.
  function mark(color, x, y, width, height, depth, curve = 0) {
    sculpt(head, color, (u, v, w) => {
      const px = x + width*u, py = y + height*v + curve*u*u;
      return [px, py, shellDepth(px, py) + depth + 0.006*w];
    }, 10, 20);
  }
  mark(0xffdf8c, 0, 0.181, 0.020, 0.034, 0.002);
  const noseZ = faceDepth(0,-0.047);
  sculpt(head, fade(0x532533, 0x793833), (u, v, w) => [
    u*0.028*(1 + 0.33*v), -0.047 + v*0.018, noseZ + w*0.018 - 0.004*u*u
  ], 16, 24, glass);
  oval(head, 0xffc3a2, -0.008, -0.040, noseZ + 0.015, 0.007, 0.003, 0.002);
  const smile = joint(head, "Smile", 0, -0.087, 0);
  sculpt(smile, cocoa, (u, v, w) => {
    const x = 0.048*u, y = 0.007*v + 0.016*u*u;
    return [x, y, faceDepth(x, y - 0.087) + 0.002 + 0.006*w];
  }, 12, 32);

  for (const s of [-1, 1]) {
    const side = s < 0 ? "Left" : "Right";
    mark(0xffdf8c, s*0.046, 0.174, 0.011, 0.018, 0.002);
    mark(coral, s*0.204, -0.082, 0.045, 0.023, 0.009);
    mark(cream, s*0.194, -0.078, 0.006, 0.006, 0.015);
    mark(cream, s*0.214, -0.078, 0.004, 0.004, 0.015);

    const eye = joint(head, side + " eye");
    const brow = joint(head, side + " brow");
    const lid = joint(head, side + " eyelid");
    // A soft orbital rim rolls from the cream cheek into the darker iris.
    sculpt(eye, fade(0xffdb9b, 0xb35a34), (u, v, w) => [
      0.067*u, 0.085*v, 0.014*w - 0.006*u*u - 0.014*v*v - 0.001
    ], 18, 28);
    sculpt(eye, fade(0x168888, 0x100e22), (u, v, w) => [
      0.061*u, 0.079*v, 0.004 + 0.033*w - 0.005*u*u - 0.012*v*v
    ], 22, 36, glass);
    sculpt(eye, ink, (u, v, w) => [
      0.053*u, 0.010 + 0.065*v, 0.011 + 0.029*w - 0.006*v*v
    ], 18, 28, glass);
    oval(eye, 0xfffef6, -0.018, 0.034, 0.037, 0.016, 0.017, 0.007, glint);
    oval(eye, 0xabeaff, 0.020, -0.023, 0.034, 0.007, 0.007, 0.004, glint);
    sculpt(lid, cocoa, (u, v, w) => [0.058*u, 0.009*v - 0.015*u*u, w*0.009 - 0.005*u*u]);
    sculpt(brow, 0xae522b, (u, v, w) => [0.033*u, 0.008*v - 0.009*u*u, 0.008*w]);

    // Ear fins curve backwards near the tip. Their contrasting inset stays
    // readable when the head tilts or the ears fold out to the sides.
    const ear = joint(head, side + " pinna", s*0.177, 0.143, -0.047);
    sculpt(ear, rind, (u, v, w) => [
      0.086*u*(1 - 0.12*v) + s*0.033*v*v, 0.142 + 0.18*v, 0.064*w - 0.05*v*v
    ], 20, 28);
    sculpt(ear, velvet, (u, v, w) => [
      0.056*u + s*0.021*v*v, 0.160 + 0.129*v, 0.035 + 0.034*w - 0.040*v*v
    ], 18, 24);
    // Inlaid droplets follow the concave sweep of the ear, including the tip.
    for (const i of [0, 1]) {
      sculpt(ear, i ? cream : mint, (u, v, w) => {
        const py = 0.215 - i*0.042 + (i ? 0.021 : 0.039)*v;
        const t = (py - 0.160)/0.129;
        const px = (i ? 0.010 : 0.017)*u + s*(0.018*t - 0.014*i);
        const z = 0.035 + 0.034*sqrt(Math.max(0, 1 - t*t - (px/0.056)**2)) - 0.040*t*t;
        return [px + s*0.021*t*t, py, z + 0.005*w];
      });
    }

    const wing = joint(body, side + " shoulder", s*0.186, 0.048, -0.038);
    const fan = joint(wing, side + " wrist", 0, 0.133, -0.01);
    oval(wing, rind, 0, 0.068, 0, 0.094, 0.128, 0.081);
    const vanes = [
      [0.366, 0.063, 0.071, fade(0x065366, 0x20b9b2)],
      [0.328, -0.024, 0.068, fade(0x0a7384, 0x52d9be)],
      [0.272, -0.108, 0.062, fade(0x0a8c94, 0x84eacd)],
      [0.203, -0.161, 0.055, fade(0x1f9690, 0xc2f5cc)]
    ];
    vanes.forEach(([reach, sweep, width, color], i) => {
      function feather(u, v, w) {
        const t = (v + 1) / 2;
        const bend = sweep*t + 0.030*sin(PI*t) - 0.030*t**4;
        return [width*u*(1 - 0.39*v) - s*bend, reach*t - 0.044,
          0.040*w*(1 - 0.20*v) - 0.027*i - 0.084*t*t + 0.012*s*u];
      }
      sculpt(fan, color, feather, 22, 26);
      // Place a curved marking on the vane itself so that it turns edge-on
      // with the wing, even at the top of the recovery stroke.
      if (i < 3) sculpt(fan, i ? mint : 0xffefaf, (u, v, w) => {
        const along = 0.40 - 0.046*i + (0.27 - 0.041*i)*v;
        const across = 0.22*u*(1 - 0.37*v) + s*(i ? 0.24 : -0.13);
        const front = sqrt(Math.max(0, 1 - along*along - across*across));
        return feather(across, along, front + 0.10*w);
      }, 12, 16, glint);
    });
    oval(fan, yellow, 0, 0.008, 0.027, 0.052, 0.071, 0.042);

    const thigh = joint(root, side + " thigh");
    const shin = joint(root, side + " shin");
    const paw = joint(root, side + " ankle");
    oval(thigh, rind, 0, 0.042, 0, 0.062, 0.077, 0.065);
    oval(shin, yellow, 0, 0.042, 0, 0.043, 0.06, 0.044);
    oval(paw, rind, 0, 0, 0, 0.072, 0.042, 0.063);
    const toes = [-1, 0, 1].map(i => {
      const toe = joint(paw, side + " toe " + i, 0.039*i, -0.012, 0.030);
      toe.rotation.y = i * 0.23;
      oval(toe, yellow, 0, 0, 0.039, 0.027, 0.030, i ? 0.050 : 0.062);
      return toe;
    });
    sides.push({ s, eye, brow, lid, ear, wing, fan, thigh, shin, paw, toes });
  }

  for (const [bone, meshes] of groups) {
    for (const [material, { positions, colors, triangles }] of meshes) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
      geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
      geometry.setIndex(triangles);
      geometry.computeVertexNormals();
      const mesh = new THREE.Mesh(geometry, material);
      mesh.castShadow = mesh.receiveShadow = material !== glint;
      bone.add(mesh);
    }
  }
  groups.clear();

  const up = new THREE.Vector3(0, 1, 0);
  const hip = new THREE.Vector3(), knee = new THREE.Vector3(), axis = new THREE.Vector3();
  const bend = new THREE.Vector3();
  function link(bone, from, to) {
    bone.position.copy(from);
    bone.quaternion.setFromUnitVectors(up, axis.subVectors(to, from).normalize());
  }

  function legs({ s, thigh, shin, paw, toes }, flight, beat) {
    // Each equal-length link reaches a common knee on the front of the leg.
    // Ankle targets are independent of chest motion while the feet are planted.
    paw.position.set(s*(0.113 - 0.019*flight), 0.042 + 0.062*flight, 0.038 - 0.135*flight);
    paw.rotation.set(0.48*flight, s*0.14, -s*0.12*flight);
    toes.forEach((toe, i) => { toe.rotation.x = flight*(0.21 + 0.08*sin(beat + i)); });
    hip.set(s*0.104, -0.13, 0).applyQuaternion(body.quaternion).add(body.position);
    const distance = axis.subVectors(paw.position, hip).length();
    axis.normalize();
    bend.set(0, 0, 1).addScaledVector(axis, -axis.z).normalize();
    knee.lerpVectors(hip, paw.position, 0.5).addScaledVector(bend, sqrt(Math.max(0, 0.084**2 - distance**2/4)));
    link(thigh, hip, knee);
    link(shin, knee, paw.position);
  }

  // Eyes lead the head. A seek or an interrupted stream resets the short lag.
  let nextBlink = 2.7, blinkTime = -Infinity, doubleBlink = false;
  let interest = .5, tired = 0;
  let lastTime = -Infinity, turn = 0, lift = 0, joy = 0, alarm = 0, sleepy = 0;
  function pose({ time = 0, flight = 0, gazeX = 0, gazeY = 0, bank = 0, balance = 0, brace = 0, crouch = 0, mood = "curious", energy = .8, curiosity = .5 } = {}) {
    const dt = time - lastTime;
    lastTime = time;
    const follow = dt < 0 || dt > 0.3 ? 1 : 1 - exp(-10*dt);
    turn = lerp(turn, gazeX, follow);
    lift = lerp(lift, gazeY, follow);
    joy = lerp(joy, Number(mood === "happy"), follow);
    alarm = lerp(alarm, Number(mood === "alert"), follow);
    sleepy = lerp(sleepy, Number(mood === "sleepy"), follow);
    const beat = 2*PI*3.25*time + 0.24*sin(2.2*time);
    const breath = sin(time*2.7) + 0.27*sin(time*4.1);
    interest = lerp(interest, curiosity, follow);
    tired = lerp(tired, (1-energy)*(1-flight), follow);
    if (time >= nextBlink) {
      blinkTime = time;
      doubleBlink = Math.random() < .1+.18*tired;
      nextBlink = time + 1.9 + Math.random()*3.1 + interest - tired;
    }
    const pulse = offset => exp(-(((time-blinkTime-offset)/(.064+.036*tired))**2));
    const blink = Math.min(1, 1.2*(pulse(0) + (doubleBlink ? pulse(.29) : 0)));
    const openness = (1 - blink)*(1 - 0.68*sleepy - 0.18*joy + alarm*0.08);
    // The downstroke is faster. Fold and pitch the wrist during recovery
    // to present the leading edge, then unfurl just before the next beat.
    const phase = beat + 0.16*sin(beat);
    const flap = sin(phase);
    const recovery = (1 - cos(phase))/2;
    const lean = 0.06*bank + .16*balance - .05*turn*(1-flight);
    body.position.y = 0.30 + 0.006*breath - 0.047*crouch - .026*brace - 0.017*sleepy + 0.005*flap*flight;
    body.rotation.set(0.14*flight + 0.06*crouch, 0.16*turn, -lean);
    head.rotation.set(-0.32*lift - 0.12*flight + 0.15*sleepy + .08*tired + 0.016*breath,
      0.5*turn, 0.055*sin(time*1.32) - 0.10*turn + lean*0.7, "YXZ");
    tail.rotation.set(-1.35 + 0.13*sin(3*time), 0.26*sin(2.1*time)-.42*balance, -0.79 - 0.26*sin(1.8*time));
    brush.rotation.x = 0.70 + 0.19*sin(3*time - 0.6);
    crest.rotation.set(-0.06 - 0.075*flight*sin(phase - 0.65), 0, 0.10*turn + 0.036*breath);
    smile.scale.set(1 + 0.13*joy - 0.32*alarm, 1 + 0.42*joy - 0.4*sleepy, 1);

    for (const side of sides) {
      const { s, eye, brow, lid, ear, wing, fan } = side;
      const x = s*0.131 + 0.014*gazeX, y = -0.012 + 0.011*gazeY;
      onFace(eye, x, y, -s*0.05);
      eye.scale.set(1, Math.max(0.04, openness), clamp(1.7*openness, 0.3, 1));
      eye.visible = openness > 0.18;
      lid.visible = !eye.visible;
      lid.position.copy(eye.position);
      lid.position.z += 0.002;
      lid.rotation.copy(eye.rotation);
      const by = 0.091 + 0.014*alarm - 0.018*sleepy + 0.007*s*turn + 0.011*gazeY;
      onFace(brow, s*0.137, by, -s*(0.12 + 0.26*sleepy));
      brow.position.z += 0.002;
      ear.rotation.set(-0.1 + 0.042*sin(phase - 0.52)*flight, s*0.23,
        -s*(0.63 + 0.55*sleepy - .17*interest + .18*tired - 0.31*alarm + 0.08*sin(time*3 + s) + s*0.12*turn));
      const stroke = 1.46 + 0.57*flap + 0.16*s*bank;
      wing.rotation.set(-0.12 + 0.14*flight*cos(phase), s*0.13,
        -s*lerp(2.61 + 0.042*breath - joy*0.2 - .65*brace - s*.16*balance, stroke, flight), "ZYX");
      fan.rotation.set(lerp(-0.68, 0.13 - 0.55*recovery, flight),
        s*lerp(0.27, 0.08 + 0.55*recovery, flight),
        s*lerp(0.29, 0.29*cos(phase - 0.3) + 0.13*recovery, flight), "ZYX");
      legs(side, flight, beat);
    }
  }

  pose();
  return { root, pose, head, body };
}
