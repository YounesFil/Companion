import {cameraDistance as distance,plane,turnToward,unproject} from "./spatial.js";
import {contactDrift, compositeRect} from "./optics.js";
import * as THREE from "/assets/three.module.min.js";
import {createGlider} from "./glider.js";
import {CameraMatch, shadowState, validMatte} from "./optics.js";

const {sin, cos, PI} = Math;
const {lerp, clamp} = THREE.MathUtils;


function generator(seed) {
  return () => {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

// Only the distant sky and mountain silhouettes are painted. The near island,
// contact receiver, character and moving particles share the perspective camera.
function valley(canvas) {
  const rand = generator(379);
  const w = canvas.width = 1920;
  const h = canvas.height = 1080;
  const ctx = canvas.getContext("2d");
  const sky = ctx.createLinearGradient(0, 0, 0, h);
  for (const [at, color] of [[0,"#536da9"],[.28,"#938ed4"],[.53,"#f9b4b4"],
    [.66,"#ffd9ac"],[1,"#9570ac"]]) sky.addColorStop(at, color);
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h);
  function oval(x, y, a, b, color) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.ellipse(x, y, a, b, 0, 0, PI*2);
    ctx.fill();
  }
  for (let i=0; i<150; i++) {
    const r = rand()**4 * 1.8 + .4;
    oval(rand()*w, rand()*h*.5, r, r, "#fff8d8bb");
  }
  const glow = ctx.createRadialGradient(.765*w, .39*h, 90, .765*w, .39*h, 680);
  glow.addColorStop(0, "#ffdca6d9");
  glow.addColorStop(.47, "#ffc09c70");
  glow.addColorStop(1, "#ffc2aa00");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, w, h);
  oval(.765*w, .39*h, 96, 96, "#fff4cb");
  for (let i=0; i<13; i++) {
    const x = rand()*w, y = (rand()*.29 + .23)*h;
    const r = rand()*145 + 48;
    oval(x, y, r, r*.036, "#ffddd341");
    oval(x-r*.27, y-r*.03, r*.45, r*.061, "#ffdfd52e");
  }
  const colors = ["#d497b1","#b28fc2","#8e7cbc","#6d68a6","#485383","#293a62"];
  colors.forEach((color, i) => {
    const ridge = ctx.createLinearGradient(0, h*(.41+i*.069), 0, h*(.77+i*.067));
    ridge.addColorStop(0, color);
    ridge.addColorStop(1, i<4 ? "#efb5ce" : "#8786bc");
    ctx.fillStyle = ridge;
    ctx.beginPath();
    ctx.moveTo(0,h);
    for (let x=0; x<=w; x+=2) {
      const t = x/w;
      const a = .59+.084*i - .4*Math.pow(Math.abs(t-.5)*1.55,2.5);
      const b = .05*sin(13*t+i*4) + .036*cos(21*t+i*2.3) + .01*sin(57*t+i);
      const y = h*(a + b + .003*sin(x*.12) + .0015*cos(x*.26));
      ctx.lineTo(x,y);
      if (i>2 && rand()<.25) {
        const ht = (rand()+.2)*(i-2)*16;
        ctx.lineTo(x+ht*.12, y-ht);
        ctx.lineTo(x+ht*.24, y+3);
      }
    }
    ctx.lineTo(w,h);
    ctx.fill();
  });
}

function meadow() {
  const island = new THREE.Group();
  const random = generator(819);
  const up = new THREE.Vector3(0,1,0);
  const moss = new THREE.MeshStandardMaterial({color: 0x649c88, roughness: .93});
  const rock = new THREE.MeshStandardMaterial({color: 0x444163, flatShading: true});
  const base = new THREE.Mesh(new THREE.CylinderGeometry(.91, .63, .54, 14), rock);
  base.position.y = -.37;
  const grass = new THREE.Mesh(new THREE.CylinderGeometry(.89, .94, .135, 48), moss);
  grass.position.y = -.068;
  grass.receiveShadow = true;
  island.add(base, grass);

  // Batch the clumps, leaves, stones and small wildflowers into two draws.
  const pebbles = [];
  const blades = [];
  const add = (list, x, y, z, sx, sy, sz, tilt, color) =>
    list.push({x,y,z,sx,sy,sz,tilt,color});
  for (let i=0; i<86; i++) {
    const a = i*2.4;
    const x = .865*cos(a), z = .865*sin(a);
    const r = .05 + random()*.09;
    add(pebbles, x, -.076, z, r*1.2,r,r,0, random()>.5 ? 0x548c74 : 0x75aa7c);
    add(pebbles, x*.96, -.24, z*.96, r*1.3,r*1.6,r,0, random()>.5 ? 0x57516f : 0x4d4767);
  }
  for (let i=0; i<450; i++) {
    const a = random()*PI*2, r = .39+.5*random();
    const x = r*cos(a), z = r*sin(a);
    const big = Math.abs(x)>.49;
    const height = (.012+random()**2*.11)*(big ? 1 : .23);
    const green = [0x477874,0x8cc287,0x388073,0x91bb69][i%4];
    add(blades, x, height*.35, z, height*.21, height, height*.14, random()*1.9-.95,green);
    if (i%8 === 0 && big) {
      const top = .05 + random()*.155;
      add(blades,x,top/2,z,.004,top*.58,.004,0,green);
      for (let j=0; j<5; j++) {
        const phi = j*PI*.4;
        add(pebbles,x+.014*cos(phi),top+.014*sin(phi),z,.012,.013,.011,phi,
          i%3 ? 0xffe4a5 : 0xffa3a1);
      }
      add(pebbles,x,top,z+.007,.011,.011,.012,0,0xff9933);
    }
  }
  for (const parts of [pebbles,blades]) {
    const mesh = new THREE.InstancedMesh(
      new THREE.SphereGeometry(1, 8, 6),
      new THREE.MeshStandardMaterial({roughness: .85}), parts.length
    );
    const temp = new THREE.Object3D();
    parts.forEach(({x,y,z,sx,sy,sz,tilt,color}, i) => {
      temp.position.set(x,y,z);
      temp.scale.set(sx,sy,sz);
      temp.rotation.set(.12, i*.343, tilt);
      temp.updateMatrix();
      mesh.setMatrixAt(i, temp.matrix);
      mesh.setColorAt(i, new THREE.Color(color));
    });
    mesh.receiveShadow = true;
    island.add(mesh);
  }
  island.position.y = -.52;
  return island;
}

function softShadow() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext("2d");
  const gradient = ctx.createRadialGradient(64,64,0,64,64,64);
  gradient.addColorStop(0,"#170f27de");
  gradient.addColorStop(.35,"#190f27a2");
  gradient.addColorStop(1,"#24182d00");
  ctx.fillStyle = gradient;
  ctx.fillRect(0,0,128,128);
  const material = new THREE.MeshBasicMaterial({
    map: new THREE.CanvasTexture(canvas), transparent: true, depthWrite: false,
  });
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(1,1),material);
  shadow.rotation.x = -PI/2;
  return shadow;
}

// A small repeatable grain tile, mipmapped by the GPU. Triplanar projection
// keeps it attached across curved surfaces without seams or animated UVs.
function finishCoat(root) {
  const size = 256;
  const rng = generator(19);
  const texels = new Uint8Array(size*size);
  for (let i=0; i<texels.length; i++) texels[i] = Math.floor(256*rng());
  const texture = new THREE.DataTexture(texels, size, size, THREE.RedFormat);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  const seen = new Set();
  root.traverse(mesh => {
    const m = mesh.material;
    if (!m?.isMeshStandardMaterial || seen.has(m)) return;
    seen.add(m);
    if (m.roughness < .3) {
      m.roughness = .21;
      return;
    }
    m.roughness = .68;
    m.onBeforeCompile = shader => {
      shader.uniforms.coat = {value:texture};
      shader.vertexShader = "varying vec3 coatP, coatN;\n" + shader.vertexShader.replace(
        "#include <begin_vertex>",
        "#include <begin_vertex>\n coatP=position; coatN=normal;"
      );
      shader.fragmentShader = "uniform sampler2D coat; varying vec3 coatP, coatN;\n" +
        shader.fragmentShader.replace("#include <color_fragment>", `
          #include <color_fragment>
          vec3 w = pow(abs(normalize(coatN)), vec3(4.0));
          w /= max(0.001, w.x+w.y+w.z);
          vec3 p = coatP * vec3(2.0,0.59,2.0);
          vec3 fibre = vec3(texture2D(coat,p.zy).r,texture2D(coat,p.xz).r,
                            texture2D(coat,p.xy).r);
          float grain = dot(w, fibre)-0.5;
          float cloud = texture2D(coat, (coatP.xy+coatP.z*.36)*.16).r-.5;
          diffuseColor.rgb *= 1.0 + grain*.33 + cloud*.065;
        `).replace("#include <opaque_fragment>", `
          float grazing = 1.0 - max(0.0,dot(normal,normalize(vViewPosition)));
          vec3 velvet = mix(vec3(1.0,.79,.57), diffuseColor.rgb, .56);
          outgoingLight += velvet * pow(grazing, 3.0) * (.48 + .28*grain);
          #include <opaque_fragment>
        `);
    };
  });
  return texture;
}

// The desk falls toward the camera in the projection. The shoulder begins at
// the observed upper contour, rolls over the front and ends below the toes.
function receiverSurface(desk) {
  const geometry = new THREE.PlaneGeometry(desk ? 1.36 : .66, desk ? .94 : .40, 18, 16);
  const vertices = geometry.attributes.position;
  for (let i=0; i<vertices.count; i++) {
    const x = vertices.getX(i), z = -vertices.getY(i) + (desk ? 0 : .18);
    const y = desk ? -.17*z : -.19*z - .79*z*z - .68*Math.max(0,Math.abs(x)-.12)**2;
    vertices.setXYZ(i,x,y,z);
  }
  geometry.computeVertexNormals();
  return geometry;
}

function receiverMaterial() {
  const material = new THREE.ShadowMaterial({transparent:true, depthWrite:false});
  const settings = material.userData = {
    contactAmount:{value:0}, spread:{value:0}, footYaw:{value:new THREE.Vector2()},
    deskBounds:{value:new THREE.Vector4()}, slope:{value:0},
  };
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms,settings);
    const varying = "varying vec2 onSurface, marginUV; varying vec3 projected;\n";
    shader.vertexShader = varying + shader.vertexShader.replace("#include <begin_vertex>", `
      #include <begin_vertex>
      onSurface = position.xz;
      marginUV = uv;
    `).replace("#include <project_vertex>", `
      #include <project_vertex>
      projected = gl_Position.xyw;
    `);
    shader.fragmentShader = varying + `
      uniform float contactAmount, spread;
      uniform vec2 footYaw;
      uniform vec4 deskBounds;
      uniform float slope;
    ` + shader.fragmentShader.replace("#include <tonemapping_fragment>", `
      // Filter a wider neighborhood away from the feet. This is a bounded
      // approximation of a broad source, not a measured area light.
      #if defined(USE_SHADOWMAP) && NUM_DIR_LIGHT_SHADOWS > 0
        vec3 p = vDirectionalShadowCoord[0].xyz / vDirectionalShadowCoord[0].w;
        float radius = spread * mix(.19, 1., smoothstep(.05,.42,length(onSurface)));
        vec2 d = vec2(radius,0.);
        float covered = 0.;
        for (int i=0;i<12;i++) {
          vec2 q = p.xy + d * sqrt((float(i)+.5)/12.);
          covered += 1. - texture2DCompare(directionalShadowMap[0], q, p.z);
          d = mat2(-.73737, .67549, -.67549, -.73737) * d;
        }
        gl_FragColor.a = mix(gl_FragColor.a, opacity * covered / 12., .76);
      #endif
      vec2 sole = mat2(footYaw.x, footYaw.y, -footYaw.y, footYaw.x) * onSurface;
      vec2 delta = vec2(abs(sole.x) - .113, sole.y - .074) / vec2(.086,.125);
      float contact = contactAmount * exp(-dot(delta,delta));
      vec2 edge = smoothstep(vec2(.0),vec2(.19),min(marginUV,1.-marginUV));
      gl_FragColor.a = (gl_FragColor.a + contact*(1.-gl_FragColor.a))*edge.x*edge.y;
      if (deskBounds.z > 0.) {
        vec2 offset = .5 + vec2(.5,-.5)*projected.xy/projected.z - deskBounds.xy;
        offset.y -= slope*offset.x;
        vec2 margin = abs(offset)/deskBounds.zw;
        gl_FragColor.a *= 1.-smoothstep(.72,1.,max(margin.x,margin.y));
      }
      #include <tonemapping_fragment>
    `);
  };
  return material;
}

// Offscreen content contains only the virtual layer. Filter opacity and
// premultiplied radiance together, then apply the raw-image matte last.
class LiveComposite {
  constructor(renderer) {
    this.renderer = renderer;
    this.bounds = new THREE.Box3();
    this.camera = new THREE.OrthographicCamera(-1,1,1,-1,0,1);
    this.scene = new THREE.Scene();
    this.uniforms = {
      sceneDepth:{value:null}, virtualDepth:{value:null}, useDepth:{value:false},
      layer:{value:null}, foreground:{value:null}, useMask:{value:false},
      blur:{value:new THREE.Vector2()}, travel:{value:new THREE.Vector2()},
      balance:{value:new THREE.Vector3()}, contrast:{value:1}, saturation:{value:1},
      grain:{value:0}, tick:{value:0}, grainScale:{value:1},
    };
    const material = new THREE.ShaderMaterial({
      uniforms:this.uniforms, depthWrite:false, depthTest:false, blending:THREE.NoBlending,
      vertexShader:`
        varying vec2 at;
        void main() {
          at = uv;
          gl_Position = vec4(position.xy,0.,1.);
        }
      `,
      fragmentShader:`
        varying vec2 at;
        uniform sampler2D layer, foreground;
        uniform bool useMask, useDepth;
        uniform sampler2D sceneDepth, virtualDepth;
        uniform vec2 blur, travel;
        uniform vec3 balance;
        uniform float contrast, saturation, grain, tick, grainScale;
        float sampleNoise(vec2 pos) {
          vec3 p = fract(vec3(pos,tick)*vec3(.1031,.1030,.0973));
          p += dot(p,p.yzx+33.33);
          return fract((p.x+p.y)*p.z);
        }
        void main() {
          vec4 c = texture2D(layer,at)*.32;
          vec2 d = vec2(blur.x, -blur.y);
          c += .14*(texture2D(layer,at+blur) + texture2D(layer,at-blur)
                  + texture2D(layer,at+d) + texture2D(layer,at-d));
          c += .06*(texture2D(layer,at+travel) + texture2D(layer,at-travel));
          if (c.a < .001) { gl_FragColor = vec4(0.); return; }
          float cut = useMask ? texture2D(foreground,vec2(at.x,1.-at.y)).r : 0.;
          if (useDepth) {
            float z = texture2D(virtualDepth,at).r;
            float scene = texture2D(sceneDepth,vec2(at.x,1.-at.y)).r*255.;
            // Inverse perspective for the .05 to 20 camera frustum.
            float inverseRange = ${distance}*(20.-z*19.95);
            float surface = ${plane}. + 185.*(inverseRange-1.);
            if (z<.99999 && scene>0.) cut=max(cut,smoothstep(12.,26.,scene-surface));
          }
          vec3 rgb = c.rgb/c.a * balance;
          float source = smoothstep(.0,.012,max(rgb.r,max(rgb.g,rgb.b)));
          rgb = max(vec3(0.), rgb*contrast + .18*(1.-contrast)*source);
          vec3 high = max(vec3(0.),rgb-.74);
          rgb = min(rgb,vec3(.74)) + high/(1. + 3.85*high);
          gl_FragColor = vec4(rgb,c.a*(1. - cut));
          #include <colorspace_fragment>
          vec3 gray = vec3(dot(gl_FragColor.rgb,vec3(.21,.72,.07)));
          float n = sampleNoise(floor(gl_FragCoord.xy*grainScale))-.5;
          vec3 matched = mix(gray,gl_FragColor.rgb,saturation) + source*grain*n;
          gl_FragColor.rgb = clamp(matched,0.,1.) * gl_FragColor.a;
        }
      `,
    });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2,2),material);
    this.quad.frustumCulled = false;
    this.scene.add(this.quad);
  }

  occlusion(mask,depth) {
    const {sceneDepth,useDepth}=this.uniforms;
    let map=sceneDepth.value;
    if (map && (!depth || depth.width!==map.image.width || depth.height!==map.image.height)) {
      map.dispose();
      map=sceneDepth.value=null;
    }
    useDepth.value=!!depth;
    if (depth) {
      if (!map) map=sceneDepth.value=new THREE.DataTexture(depth.data,depth.width,depth.height,THREE.RedFormat);
      map.image.data=depth.data;
      map.needsUpdate=true;
    }
    const {foreground,useMask} = this.uniforms;
    const valid = validMatte(mask);
    let texture = foreground.value;
    if (texture && (!valid || mask.width !== texture.image.width || mask.height !== texture.image.height)) {
      texture.dispose();
      texture.image.data = null;
      texture = foreground.value = null;
    }
    useMask.value = valid;
    if (!valid) return;
    if (!texture) {
      texture = foreground.value = new THREE.DataTexture(mask.data,mask.width,mask.height,THREE.RedFormat);
      texture.magFilter = texture.minFilter = THREE.LinearFilter;
      texture.unpackAlignment = 1;
    }
    texture.image.data = mask.data;
    texture.needsUpdate = true;
  }

  render(scene,camera,settings,focus,time,pivot,contact) {
    const {renderer,uniforms:u} = this;
    const {width,height} = renderer.domElement;
    const ratio = Math.min(1,1920/width,1080/height);
    if (!this.target) {
      const hdr = renderer.extensions.has("EXT_color_buffer_float");
      this.target = new THREE.WebGLRenderTarget(1,1,{
        type:hdr ? THREE.HalfFloatType : THREE.UnsignedByteType,
      });
      this.target.depthTexture=new THREE.DepthTexture(1,1);
      u.virtualDepth.value=this.target.depthTexture;
      u.layer.value = this.target.texture;
    }
    this.target.setSize(Math.max(1,Math.round(width*ratio)),Math.max(1,Math.round(height*ratio)));
    const previous = this.previous;
    const dt = time - previous?.time;
    const radius = settings.softness/settings.sourceHeight;
    u.blur.value.set(radius*height/width,radius);
    u.travel.value.set(0,0);
    if (dt > 0 && dt < .1) {
      u.travel.value.set(focus.x-previous.x,previous.y-focus.y)
        .multiplyScalar(.005/dt).clampLength(0, .004);
    }
    this.previous = {...focus,time};
    const gain = .66 + .32*settings.level;
    u.balance.value.set(1 + settings.warmth*.55, 1 + settings.tint, 1 - settings.warmth*.55)
      .multiplyScalar(gain);
    u.contrast.value = settings.contrast;
    u.saturation.value = settings.saturation;
    u.grain.value = settings.grain;
    u.tick.value = Math.floor(time*30)%1024;
    u.grainScale.value = Math.min(1,settings.sourceHeight/height);
    renderer.setRenderTarget(this.target);
    try { renderer.render(scene,camera); }
    finally { renderer.setRenderTarget(null); }
    // Restrict the final filter to the projected character and shadow.
    // Clear the full previous frame so motion cannot leave a trail.
    const bounds = this.bounds.setFromObject(pivot);
    if (contact.visible) bounds.expandByObject(contact);
    bounds.applyMatrix4(camera.matrixWorldInverse);
    if (bounds.max.z >= -camera.near) return renderer.render(this.scene,this.camera);
    bounds.applyMatrix4(camera.projectionMatrix);
    const rect = compositeRect(bounds,width,height,u.blur.value,u.travel.value,ratio);
    renderer.clear();
    renderer.setScissor(...rect);
    renderer.setScissorTest(true);
    try { renderer.render(this.scene,this.camera); }
    finally { renderer.setScissorTest(false); }
  }

  reset() {
    this.occlusion(null);
    this.previous = null;
    this.uniforms.layer.value = null;
    this.target?.dispose();
    this.target = null;
  }

  dispose() {
    this.reset();
    this.quad.geometry.dispose();
    this.quad.material.dispose();
  }
}

export class Habitat {
  constructor(canvas, backdrop) {
    valley(backdrop);
    const scene = this.scene = new THREE.Scene();
    this.renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: true});
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.setClearColor(0,0);
    this.camera = new THREE.PerspectiveCamera(38,16/9,.05,20);
    this.camera.position.z = distance;
    this.model = createGlider(THREE);
    this.coat = finishCoat(this.model.root);
    this.match = new CameraMatch();
    this.composite = new LiveComposite(this.renderer);
    this.zoom = 1;
    this.turn = 0;
    this.model.root.traverse(node => {
      if (node.isMesh) node.castShadow = true;
    });
    this.pivot = new THREE.Group();
    this.sole = new THREE.Vector3();
    this.pivot.add(this.model.root);
    this.model.root.position.y = -.42;
    this.island = meadow();
    this.shadow = softShadow();
    this.desk = receiverSurface(true);
    this.shoulder = receiverSurface(false);
    this.receiver = new THREE.Mesh(this.shoulder, receiverMaterial());
    this.receiver.receiveShadow = true;
    this.contact = new THREE.Group();
    this.contact.add(this.receiver, this.shadow);
    this.shadow.position.y = .002;
    this.ambient = new THREE.HemisphereLight(0xfff7f4, 0xe6c6f4, 1.85);
    this.key = new THREE.DirectionalLight(0xffefd6, 2.1);
    this.key.position.set(-2.4,4,3.5);
    this.key.castShadow = true;
    Object.assign(this.key.shadow.camera, {left:-2,right:2,top:2,bottom:-2,near:.1,far:14});
    this.key.shadow.mapSize.set(1024,1024);
    this.key.shadow.normalBias = .006;
    const rim = new THREE.DirectionalLight(0xffdcaf,2.3);
    rim.position.set(3,2,-4);
    this.rim = rim;
    scene.add(this.island, this.pivot, this.contact, this.ambient, this.key, this.key.target, rim);
    const rand = generator(731);
    this.motes = new THREE.InstancedMesh(new THREE.SphereGeometry(1,6,4),
      new THREE.MeshBasicMaterial({color:0xffedb0}), 45);
    this.dots = Array.from({length:45}, () => ({
      x: (rand()-.5)*4.7, y: (rand()-.5)*2.5, z: -rand()*1.1,
      r: .002 + rand()**2*.009, phase:rand()*12,
    }));
    this.temp = new THREE.Object3D();
    this.motes.frustumCulled = false;
    scene.add(this.motes);
    this.lighting(null);
  }

  lighting(light) {
    if (light) this.light = light;
    else this.reset();
  }

  sampleImage(imageData, timeSeconds, detail, sourceHeight) {
    this.match.observe(imageData, timeSeconds, this.focus, detail, sourceHeight);
  }

  occlusion(mask,depth) {
    this.composite.occlusion(mask,depth);
  }

  reset() {
    this.bearingTime=this.focusTime=undefined;
    this.match.reset();
    this.composite.reset();
    this.light = {level:.55, direction:-.24, warmth:.12};
    this.focus = {x:.5, y:.5};
    this.bodyTurn = 0;
    this.lightX = -2.4;
    this.live = false;
  }

  dispose() {
    this.composite.dispose();
    this.match.reset();
    const resources = new Set([this.coat, this.desk, this.shoulder, this.shadow.material.map]);
    this.scene.traverse(node => {
      if (!node.isMesh) return;
      resources.add(node.geometry);
      resources.add(node.material);
      if (node.isInstancedMesh) node.dispose();
    });
    for (const resource of resources) resource.dispose();
    this.key.shadow.dispose();
    this.renderer.dispose();
  }

  resize(width,height,conserve=false) {
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    const scale = conserve ? Math.min(1,1280/width,720/height) :
      Math.min(Math.max(devicePixelRatio,1.6),2560/width,1440/height);
    this.renderer.setSize(Math.round(width*scale), Math.round(height*scale), false);
  }

  draw(state, live, dt, closeUp = false, turn = 0) {
    const {x,y,z,size,landed,angle,time} = state;
    const patch=state.receiver ?? state.patch;
    const aspect = this.camera.aspect;
    const zoom = closeUp && !live ? 1.48 : 1;
    if (!live && this.live) this.reset();
    this.live = live;
    this.zoom = live ? 1 : lerp(this.zoom, zoom, 1-Math.exp(-dt*8));
    this.turn = live ? 0 : lerp(this.turn, turn, 1-Math.exp(-dt*16));
    this.camera.zoom = this.zoom;
    this.camera.updateProjectionMatrix();
    this.island.visible = this.motes.visible = !live;
    const scale = size*2;
    const {x:wx,y:wy,z:wz}=unproject(state,aspect);
    this.pivot.scale.setScalar(scale);
    const tilt = landed ? angle : 0;
    this.pivot.position.set(wx-.42*scale*sin(tilt),wy+.42*scale*cos(tilt),wz);
    // Eyes can saccade immediately. Delay the heavier torso, especially over
    // planted feet, so a new gaze target cannot jerk the entire silhouette.
    this.bodyTurn = lerp(this.bodyTurn,state.gazeX,1-Math.exp(-dt*(landed ? 4 : 7)));
    const target=live && state.fixation;
    const yaw=target ? Math.atan2(target.x-wx,target.z-wz) :
      this.turn + (landed ? .11 : .23)*this.bodyTurn + .16*state.bank;
    const gap=time-this.bearingTime;
    if (target) this.focusTime=time;
    if (!state.spatial || !(gap>=0 && gap<.25)) this.bearing=yaw;
    else if (target || !(time-this.focusTime<.45)) this.bearing=turnToward(this.bearing,yaw,dt);
    this.bearingTime=time;
    this.pivot.rotation.set(0,this.bearing,angle,"ZXY");
    this.corrected=false;
    if (live && landed && patch) {
      this.camera.position.x=this.camera.position.y=0;
      this.camera.updateMatrixWorld();
      this.model.root.getWorldPosition(this.sole).project(this.camera);
      if (contactDrift(patch,this.sole,aspect)>.006) {
        this.corrected=true;
        // Rebuild shadow, lighting and articulation against the same corrected
        // transform, with a single retry if the camera itself is inconsistent.
        if (!state.realigned) {
          this.draw({...state,x:patch.x,y:patch.y,z:patch.range ?? z,realigned:true},live,dt);
          this.corrected=true;
          return;
        }
      }
    }
    this.model.pose(target ? {...state,gazeX:0,gazeY:0} : state);
    this.gazeError=null;
    if (target) {
      const {body,head}=this.model;
      const point=new THREE.Vector3(target.x,target.y,target.z);
      const ray=body.worldToLocal(point.clone()).sub(head.position).normalize();
      head.rotation.set(-Math.asin(clamp(ray.y,-.75,.75)),
        clamp(Math.atan2(ray.x,ray.z),-.88,.88),head.rotation.z,"YXZ");
      const desired=point.sub(head.getWorldPosition(new THREE.Vector3()));
      this.gazeError=head.getWorldDirection(new THREE.Vector3()).angleTo(desired)*180/PI;
    }
    const settings = this.match.settings(this.light,time);
    const {direction,level,warmth} = settings;
    const k = 1 - Math.exp(-dt*(live ? 9 : 4));
    this.ambient.intensity = lerp(this.ambient.intensity,.84+level*1.7,k);
    this.lightX = lerp(this.lightX,clamp(direction*12-.3,-4,4),1-Math.exp(-dt*4));
    if (live) this.key.target.position.copy(this.pivot.position);
    else this.key.target.position.set(0,0,0);
    this.key.position.set(this.lightX,4,live ? 2.15 : 3.5).add(this.key.target.position);
    this.key.color.g = lerp(this.key.color.g, .94-Math.abs(warmth)*.63,k);
    this.key.color.b = lerp(this.key.color.b, clamp(.9-warmth*1.8,.44,1.18),k);
    this.key.intensity = lerp(this.key.intensity,1+level*2.15,k);
    this.rim.intensity = lerp(this.rim.intensity,live ? .32+level*.49 : 2.3,k);
    const surface = state.receiver ? {
      desk:true,tilt:-Math.atan(patch.slope/aspect),height:patch.heightAbove,
      bounds:[patch.x,patch.y,patch.width/2,patch.height/2],
      strength:Math.exp(-patch.heightAbove),contact:0,
    } : live ? shadowState(state,aspect) : null;
    this.contact.visible = live ? Boolean(surface) : Boolean(patch);
    this.receiver.visible = live;
    this.shadow.visible = !live;
    if (this.contact.visible) {
      const anchor=unproject({...patch,z:patch.range ?? 1},aspect);
      this.contact.position.set(anchor.x,anchor.y+.002,anchor.z);
      this.contact.rotation.set(0, 0, surface?.tilt ?? tilt, "ZXY");
      this.contact.scale.setScalar(scale);
      if (surface) {
        const material = this.receiver.material;
        const {contactAmount,spread,footYaw,deskBounds,slope} = material.userData;
        const direct = clamp(Math.abs(this.lightX)/4,0,1);
        this.receiver.geometry = surface.desk ? this.desk : this.shoulder;
        material.opacity = surface.strength * (.10 + .13*level + .10*direct);
        contactAmount.value = surface.contact * (.22 + .16*level);
        spread.value = scale * (.038 + .10*surface.height - .017*direct) / 4;
        footYaw.value.set(cos(this.pivot.rotation.y),sin(this.pivot.rotation.y));
        if (surface.bounds) deskBounds.value.fromArray(surface.bounds);
        else deskBounds.value.set(0,0,0,0);
        slope.value = patch.slope;
      } else {
        this.shadow.material.opacity = .72 * Math.exp(-Math.abs(wy-this.contact.position.y)*6);
        this.shadow.scale.set(.7+.14*state.flight,.52+.1*state.flight,1);
        this.shadow.position.x = (wx - this.contact.position.x)/scale;
        this.shadow.position.z = wz / scale;
      }
    }
    if (!live) {
      this.dots.forEach(({x,y,z,r,phase},i) => {
        this.temp.position.set(x+.05*sin(time+phase),y+.08*cos(time*.73+phase),z);
        this.temp.scale.setScalar(r*(.64+.33*sin(phase+time*1.4)));
        this.temp.updateMatrix();
        this.motes.setMatrixAt(i,this.temp.matrix);
      });
      this.motes.instanceMatrix.needsUpdate = true;
    }
    // Keep the character centered in the turntable view without changing
    // its physical scale or moving its feet relative to the receiver.
    const close = (this.zoom-1) / .48;
    this.camera.position.x = close * this.pivot.position.x;
    this.camera.position.y = close * (this.pivot.position.y + scale*.06);
    if (live) {
      this.focus = {x,y:y-.42*size/z};
      this.composite.render(this.scene,this.camera,settings,this.focus,time,this.pivot,this.contact);
    } else {
      this.renderer.render(this.scene, this.camera);
    }
  }
}
