// The two previews share a grid and a pair of height textures for live sampling and gallery transitions.
// Talus 3 keeps its 1-bit contours. Earth64 uses hill shading and a water plane at the model's threshold.

const EARTH_LIGHT = [-1, 0.47, -0.5];
const BASE = -0.06;

function earthScale(h, world) {
  // Work in local coordinates so a high plateau stays in frame. Only the preview exaggerates relief.
  const floor = Math.max(world.sea_level, Math.min(...h)), peak = Math.max(floor, ...h);
  const relief = (peak - floor) * world.max_height_m;
  const span = Math.min(0.38, 0.036 + 0.009 * Math.sqrt(relief)) * Math.min(1, relief);
  const scale = peak > floor ? span / (peak - floor) : 1;
  const summit = peak * world.max_height_m - world.datum_offset_m;
  const alpine = Math.max(0, Math.min(1, (summit + relief * 0.75 - 650) / 1350));
  return { span, alpine, floor, scale };
}

const VS = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uA, uB;
uniform float uMix, uK, uSea, uBase;
uniform bool uEarth;
uniform mat4 uMVP;
uniform int uN;
out vec3 vNormal, vPosition;
out vec2 vExposure;
out float vH, vWater, vSide;
float H(ivec2 p) {
  p = clamp(p, ivec2(0), ivec2(uN - 1));
  return mix(texelFetch(uA, p, 0).r, texelFetch(uB, p, 0).r, uMix);
}
vec3 pos(ivec2 p, float h) { return vec3(vec2(p) / float(uN - 1) - 0.5, max(h, uSea) * uK).xzy; }
// Trace the skyline toward the setting sun. Extra samples across the slope darken narrow ravines.
float rise(ivec2 p, ivec2 offset, float h) {
  return (max(H(p + offset), 0.0) - h) * float(uN - 1) / length(vec2(offset));
}
vec2 exposure(ivec2 p, float h) {
  float horizon = -1.0;
  for (int d = 2; d <= 32; d *= 2) {
    horizon = max(horizon, rise(p, ivec2(-d, -d / 2), h));
  }
  float valley = rise(p, ivec2(3, 0), h) + rise(p, ivec2(-3, 0), h)
               + rise(p, ivec2(0, 3), h) + rise(p, ivec2(0, -3), h);
  return vec2(1.0 - smoothstep(0.25, 0.62, horizon), clamp(0.95 - 0.32 * valley, 0.37, 1.0));
}
void main() {
  int n = uN * uN, id = gl_VertexID;
  vExposure = vec2(1.0);
  if (id < n) {
    ivec2 p = ivec2(id % uN, id / uN);
    float h = H(p), step = 2.0 / float(uN - 1);
    float dx = (max(H(p + ivec2(1, 0)), uSea) - max(H(p - ivec2(1, 0)), uSea)) * uK / step;
    float dz = (max(H(p + ivec2(0, 1)), uSea) - max(H(p - ivec2(0, 1)), uSea)) * uK / step;
    vNormal = normalize(vec3(-dx, 1.0, -dz));
    vH = h; vWater = h < uSea ? 1.0 : 0.0; vSide = 0.0;
    vPosition = pos(p, h);
    if (uEarth) vExposure = exposure(p, max(h, 0.0));
    gl_Position = uMVP * vec4(vPosition, 1.0);
    return;
  }
  // skirt: the four sides of the block, top edge on the terrain, bottom edge at uBase
  int s = id - n, k = s / 2, side = k / uN, i = k % uN;
  ivec2 p = side == 0 ? ivec2(i, 0) : side == 1 ? ivec2(uN - 1, i) : side == 2 ? ivec2(uN - 1 - i, uN - 1) : ivec2(0, uN - 1 - i);
  vec3 q = pos(p, H(p));
  if (s % 2 == 1) q.y = uBase;
  vNormal = side == 0 ? vec3(0, 0, -1) : side == 1 ? vec3(1, 0, 0) : side == 2 ? vec3(0, 0, 1) : vec3(-1, 0, 0);
  vH = H(p); vWater = 0.0; vSide = 1.0;
  vPosition = q;
  gl_Position = uMVP * vec4(q, 1.0);
}`;

const FS = `#version 300 es
precision highp float;
uniform sampler2D uNoise;
uniform vec3 uInk, uBg, uLight;
uniform bool uEarth;
uniform vec3 uEye;
uniform float uSpan, uAlpine, uScale;
uniform float uMaxH, uSea;
in vec3 vNormal, vPosition;
in vec2 vExposure;
in float vH, vWater, vSide;
out vec4 color;
vec3 earth(vec3 n) {
  vec3 view = normalize(uEye - vPosition);
  float altitude = clamp(vPosition.y / max(0.001, uSpan), 0.0, 1.0);
  if (vSide > 0.5) {
    float depth = max(vH, 0.0) - vPosition.y;
    float strata = texture(uNoise, vec2(vPosition.x + vPosition.z, 7.0 * vPosition.y)).r;
    return vec3(0.045, 0.054, 0.076) + vec3(0.16, 0.14, 0.13) *
           exp(-depth * 14.0) * (0.52 + strata * 0.18 + 0.75 * max(dot(n, uLight), 0.0));
  }
  vec2 uv = vPosition.xz;
  // Interpolate signed heights, not the binary vertex mask, at the water's edge.
  float elevation = vH * uMaxH / uScale;
  float coast = 1.0 - smoothstep(0.0, max(0.001, fwidth(elevation) * 1.5), abs(elevation));
  if (elevation < 0.0) {
    float shallow = 1.0 - smoothstep(0.0, 0.8, -elevation);
    float grazing = pow(1.0 - max(view.y, 0.0), 3.0);
    float ripple = texture(uNoise, vec2(uv.x + uv.y, 7.0 * (uv.y - uv.x))).r;
    vec3 water = mix(vec3(0.062, 0.13, 0.20), vec3(0.19, 0.36, 0.42), shallow);
    float reflection = pow(max(dot(normalize(-view.xz), normalize(uLight.xz)), 0.0), 32.0);
    vec3 glint = vec3(1.0, 0.76, 0.47) * reflection * (0.07 + grazing) * (0.1 + 1.45 * ripple);
    return (water + glint) * (0.65 + 0.35 * vExposure.x) + vec3(0.57, 0.71, 0.83) *
           (grazing + 0.043 * ripple + 0.22 * coast);
  }
  float fleck = texture(uNoise, uv * 6.1).r - 0.5;
  float ledge = texture(uNoise, vec2(uv.x + 0.41 * uv.y, uv.y - 0.41 * uv.x) + n.xz * 0.08).r - 0.5;
  float rockFace = smoothstep(0.16, 0.55, 1.0 - n.y - 0.2 * ledge - 0.12 * fleck);
  float snow = uAlpine * smoothstep(0.2, 0.78,
      altitude + 0.84 * (n.y - 0.76) + 0.18 * ledge + 0.16 * fleck) * (1.0 - 0.83 * rockFace);
  vec3 rock = mix(vec3(0.28, 0.27, 0.26), vec3(0.75, 0.72, 0.67), n.y * 0.6 + altitude * 0.4);
  vec3 mineral = mix(rock, vec3(1.0, 0.99, 0.97), snow);
  float sun = max(dot(n, uLight), 0.0) * vExposure.x;
  float rim = pow(1.0 - clamp(dot(view, n), 0.0, 1.0), 3.0);
  vec3 sky = vec3(0.29, 0.43, 0.59) * (0.54 + 0.46 * n.y) * vExposure.y;
  vec3 lit = mineral * (sky + vec3(1.14, 0.79, 0.51) * sun);
  lit *= 0.95 + 0.10 * altitude + (0.06 + 0.25 * rockFace) * ledge + 0.09 * fleck;
  lit += rim * vec3(0.10, 0.14, 0.20) * vExposure.y;
  // Roll off sunlit snow without clipping the warm highlights to white.
  float high = max(lit.r, max(lit.g, lit.b));
  return high < 0.75 ? lit : lit * (1.0 - 0.25 * exp(-4.0 * (high - 0.75))) / high;
}
void main() {
  float t = texelFetch(uNoise, ivec2(gl_FragCoord.xy) & 63, 0).r;
  vec3 n = normalize(vNormal);
  if (uEarth) {
    color = vec4(earth(n) + (t - 0.5) * 0.022, 1.0);
    return;
  }
  float lum;
  if (vSide > 0.5) {
    lum = 0.06 + 0.32 * max(dot(n, uLight), 0.0);
  } else if (vWater > 0.5) {
    float depth = clamp((uSea - vH) * 12.0, 0.0, 1.0);
    lum = mix(0.30, 0.04, depth);
  } else {
    lum = 0.05 + 0.95 * pow(max(dot(n, uLight), 0.0), 1.4);
    float m = vH * uMaxH / 50.0, w = fwidth(m);
    float line = abs(fract(m + 0.5) - 0.5) / max(w, 1e-4);
    if (line < 0.6 && w < 0.5) lum = mix(lum, lum > 0.5 ? 0.0 : 1.0, 0.85);
    float shore = (vH - uSea) * uMaxH;
    if (shore < 6.0) lum = 1.0;
  }
  color = vec4(lum > t ? uInk : uBg, 1.0);
}`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}

// Project a bounding cylinder around the square tile. Its radius covers every camera yaw,
// so the orbit keeps the entire model in view without zooming in and out at each corner.
function fitTile(span, target, pitch, fov, aspect) {
  const radius = Math.SQRT1_2, f = 1 / (0.9 * Math.tan(fov / 2));
  const s = Math.sin(pitch), c = Math.cos(pitch), high = span - target, low = BASE - target;
  const top = high * (s + c * f) + radius * Math.abs(s * f - c);
  const bottom = (s - c * f) * (s > c * f ? high : low) + radius * (s * f + c);
  const sides = high * s + radius * Math.hypot(c, f / aspect);
  return Math.max(top, bottom, sides);
}
function lookAt(eye, at) {
  const sub = (a, b) => a.map((v, i) => v - b[i]), norm = (a) => { const l = Math.hypot(...a); return a.map((v) => v / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const z = norm(sub(eye, at)), x = norm(cross([0, 1, 0], z)), y = cross(z, x);
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
}
function mul(a, b) {
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}

export class TerrainView {
  constructor(canvas, { noise, world, exaggeration = 2.2, autoRotate = true, texels = 480, target = [0, 0.05, 0], dist = null, panorama, detail }) {
    this.canvas = canvas;
    this.world = world;
    this.N = world.resolution;
    this.exaggeration = exaggeration;
    this.texels = texels;
    this.panorama = panorama;
    this.detail = detail;
    this.target = target;
    this.reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.autoRotate = autoRotate && !this.reduce;
    // On a phone the gallery fills the full width, with no copy occupying its left side.
    const opening = matchMedia("(max-width: 699px)").matches ? 1.96 : 1.25;
    this.yaw = panorama && world.datum_offset_m ? opening : -0.75;
    this.pitch = 0.62; this.dist = dist;
    this.mix = 1; this.morph = null; this.visible = true; this.dirty = true;
    // Pausing, dragging or reduced motion can leave a single frame on screen indefinitely.
    const gl = canvas.getContext("webgl2", { antialias: !!world.datum_offset_m, alpha: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error("WebGL2 is not available");
    this.gl = gl;
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    this.u = Object.fromEntries(["uA", "uB", "uMix", "uK", "uSea", "uBase", "uMVP", "uN", "uNoise", "uInk", "uBg", "uLight", "uMaxH",
      "uEarth", "uEye", "uSpan", "uAlpine", "uScale"]
      .map((n) => [n, gl.getUniformLocation(prog, n)]));
    const N = this.N, idx = [];
    for (let y = 0; y < N - 1; y++) for (let x = 0; x < N - 1; x++) {
      const a = y * N + x, b = a + 1, c = a + N, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
    for (let k = 0; k < 4 * N - 1; k++) {
      const t0 = N * N + 2 * k, t1 = t0 + 2;
      idx.push(t0, t0 + 1, t1, t1, t0 + 1, t1 + 1);
    }
    this.count = idx.length;
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.STATIC_DRAW);
    const tex = (format, type, w, data, internal) => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, w, 0, format, type, data);
      return t;
    };
    const flat = new Float32Array(N * N).fill(world.datum_offset_m ? 0 : world.sea_level);
    this.texA = tex(gl.RED, gl.FLOAT, N, flat, gl.R32F);
    this.texB = tex(gl.RED, gl.FLOAT, N, flat, gl.R32F);
    this.texNoise = tex(gl.RED, gl.UNSIGNED_BYTE, 64, noise, gl.R8);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    this.current = this.previous = { heights: flat, span: 0, alpine: 0, scale: 1 };
    this.setColors([242, 242, 242], [4, 4, 4]);
    this.bindPointer();
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
    this.visibility = new IntersectionObserver(([e]) => {
      this.visible = e.isIntersecting;
      if (this.visible) this.kick();
      else { cancelAnimationFrame(this.raf); this.raf = this.last = 0; }
    });
    this.visibility.observe(canvas);
    this.resize();
  }

  disconnect() {
    this.observer.disconnect();
    this.visibility.disconnect();
    this.visible = false;
    cancelAnimationFrame(this.raf);
  }

  setColors(ink, bg) { this.ink = ink.map((v) => v / 255); this.bg = bg.map((v) => v / 255); this.dirty = true; this.kick(); }

  resize() {
    // Keep an integer number of display pixels per dot for the 1-bit preview.
    const r = this.canvas.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1);
    const wide = this.panorama, fine = this.detail?.matches;
    const earth = !!this.world.datum_offset_m;
    const across = earth ? 1600 : wide ? 1024 : fine ? 740 : this.texels;
    // Width alone overallocates on tall tablets and high-density phones in landscape.
    // Keep an integer number of display pixels per dot even when limiting the area.
    const pixelLimit = matchMedia("(pointer: coarse)").matches ? 600_000 : 1_500_000;
    const minScale = Math.ceil(dpr * Math.sqrt(r.width * r.height / pixelLimit));
    const scale = Math.max(minScale, earth || wide || fine ? 1 : 2, Math.round(r.width * dpr / across));
    const w = Math.max(1, Math.round((r.width * dpr) / scale)), h = Math.max(1, Math.round((r.height * dpr) / scale));
    if (this.canvas.width === w && this.canvas.height === h) return;
    this.canvas.width = w;
    this.canvas.height = h;
    this.dirty = true;
    this.kick();
  }

  upload(tex, h) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.N, this.N, gl.RED, gl.FLOAT, h);
  }

  // Show heights immediately, or morph to them over `ms` milliseconds.
  set(h, ms = 0, world = this.world) {
    const changed = !!world.datum_offset_m !== !!this.world.datum_offset_m;
    this.world = world;
    if (changed) {
      this.resize();
      ms = 0;
    }
    const next = world.datum_offset_m ? earthScale(h, world) : { span: 0, alpine: 0, scale: 1 };
    next.heights = world.datum_offset_m ? Float32Array.from(h, (v) => (v - next.floor) * next.scale)
      : h instanceof Float32Array ? h : Float32Array.from(h);
    if (!ms || this.reduce) {
      this.previous = next;
      this.mix = 1; this.morph = null;
    } else {
      this.previous = this.current;
      this.upload(this.texA, this.previous.heights);
      this.mix = 0; this.morph = { t0: performance.now(), ms };
    }
    this.upload(this.texB, next.heights);
    this.current = next;
    this.dirty = true;
    this.kick();
  }

  bindPointer() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener("pointerdown", (e) => {
      if (!e.isPrimary || e.button !== 0) return;
      drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch };
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointermove", (e) => {
      if (!drag || !e.isPrimary) return;
      this.autoRotate = false;
      this.yaw = drag.yaw - (e.clientX - drag.x) * 0.008;
      this.pitch = Math.min(1.35, Math.max(0.18, drag.pitch + (e.clientY - drag.y) * 0.006));
      this.dirty = true; this.kick();
    });
    const end = () => { drag = null; };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);
    c.addEventListener("lostpointercapture", end);
    c.addEventListener("keydown", (e) => {
      const d = { ArrowLeft: [0.12, 0], ArrowRight: [-0.12, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] }[e.key];
      if (!d) return;
      e.preventDefault();
      this.autoRotate = false;
      this.yaw += d[0]; this.pitch = Math.min(1.35, Math.max(0.18, this.pitch + d[1]));
      this.dirty = true; this.kick();
    });
  }

  kick() {
    if (this.visible && !this.raf) this.raf = requestAnimationFrame((t) => this.frame(t));
  }

  frame(time) {
    this.raf = 0;
    // Keep pointer and sampler updates immediate. A slow idle orbit needs only 30 fps.
    if (!this.dirty && this.last && time - this.last < 1000 / 30 - 1) { this.kick(); return; }
    const dt = this.last ? Math.min(0.1, (time - this.last) / 1000) : 0;
    this.last = time;
    if (this.morph) {
      const p = Math.max(0, Math.min(1, (time - this.morph.t0) / this.morph.ms));
      this.mix = this.world.datum_offset_m ? p * p * (3 - 2 * p) : Math.floor(p * 12) / 12;
      if (p >= 1) this.morph = null;
      this.dirty = true;
    }
    if (this.autoRotate) { this.yaw += dt * (this.panorama ? 0.045 : 0.12); this.dirty = true; }
    if (this.dirty) this.draw();
    this.dirty = false;
    if (this.morph || this.autoRotate) this.kick(); else this.last = 0;
  }

  draw() {
    const gl = this.gl, u = this.u, w = this.canvas.width, h = this.canvas.height, world = this.world;
    gl.viewport(0, 0, w, h);
    gl.clearColor(...this.bg, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);
    const wide = this.panorama;
    const earth = !!world.datum_offset_m;
    const blend = (key) => this.previous[key] * (1 - this.mix) + this.current[key] * this.mix;
    const span = blend("span");
    const k = earth ? 1 : (world.max_height_m / world.extent_m) * (wide ? 2.85 : this.exaggeration);
    // Leave room for the near corner of the block as the camera tilts overhead.
    const pitch = wide ? this.pitch * 0.6 : this.pitch;
    const aspect = w / h, fov = aspect < 1 ? 0.62 / aspect ** 0.5 : 0.62;
    let dist = wide ? 1.1 : this.dist ?? 1.98 + 0.64 * Math.sin(pitch) ** 2;
    let target = wide ? [0, 0.33, 0] : this.detail?.matches ? [0, -0.035, 0] : this.target;
    if (earth) {
      target = [0, wide ? span * 0.56 : span * 0.4 - 0.156, 0];
      dist = wide ? 0.89 : fitTile(span, target[1], pitch, fov, aspect);
    }
    const eye = [Math.cos(this.yaw) * Math.cos(pitch) * dist, Math.sin(pitch) * dist + (wide || earth ? target[1] : 0), Math.sin(this.yaw) * Math.cos(pitch) * dist];
    gl.uniformMatrix4fv(u.uMVP, false, mul(perspective(fov, aspect, 0.1, 10), lookAt(eye, target)));
    gl.uniform1f(u.uMix, this.mix);
    gl.uniform1f(u.uK, k);
    gl.uniform1f(u.uSea, earth ? 0 : world.sea_level);
    gl.uniform1i(u.uEarth, earth);
    gl.uniform1f(u.uSpan, span);
    gl.uniform1f(u.uScale, blend("scale"));
    gl.uniform1f(u.uAlpine, blend("alpine"));
    gl.uniform3fv(u.uEye, eye);
    gl.uniform1f(u.uBase, BASE);
    gl.uniform1f(u.uMaxH, world.max_height_m);
    gl.uniform1i(u.uN, this.N);
    gl.uniform3fv(u.uInk, this.ink);
    gl.uniform3fv(u.uBg, this.bg);
    const L = earth ? EARTH_LIGHT : [-0.5, 0.75, -0.42], l = Math.hypot(...L);
    gl.uniform3fv(u.uLight, L.map((v) => v / l));
    [this.texA, this.texB, this.texNoise].forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); });
    gl.uniform1i(u.uA, 0); gl.uniform1i(u.uB, 1); gl.uniform1i(u.uNoise, 2);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
  }
}

// The step strip and browsers without WebGL use the same top-down hill shade.
export function drawFallback(canvas, h, world, noise, scale = 3) {
  const N = world.resolution, M = N * scale, sea = world.sea_level;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  if (canvas.width !== M || canvas.height !== M) canvas.width = canvas.height = M;
  const img = ctx.createImageData(M, M);
  const earth = world.datum_offset_m ? earthScale(h, world) : null;
  const at = (x, y) => h[Math.min(N - 1, Math.max(0, y)) * N + Math.min(N - 1, Math.max(0, x))];
  const L = earth ? EARTH_LIGHT : [-0.55, 0.62, -0.56], length = Math.hypot(...L);
  const k = earth ? earth.scale * (N - 1) : (world.max_height_m / (world.extent_m / N)) * 1.6;
  for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
    const gx = (x + 0.5) / scale - 0.5, gy = (y + 0.5) / scale - 0.5, ix = Math.floor(gx), iy = Math.floor(gy), fx = gx - ix, fy = gy - iy;
    const v = (a, b) => at(ix + a, iy + b);
    const sample = (a, b) => (v(a, b) * (1 - fx) + v(a + 1, b) * fx) * (1 - fy)
      + (v(a, b + 1) * (1 - fx) + v(a + 1, b + 1) * fx) * fy;
    const hv = sample(0, 0), i = (y * M + x) * 4, grain = noise[(y & 63) * 64 + (x & 63)];
    const point = earth ? sample : v;
    const dx = (Math.max(sea, point(1, 0)) - Math.max(sea, point(-1, 0))) * k / 2;
    const dy = (Math.max(sea, point(0, 1)) - Math.max(sea, point(0, -1))) * k / 2;
    const l = Math.hypot(dx, 1, dy), sun = Math.max(0, (-dx * L[0] + L[1] - dy * L[2]) / l / length);
    if (!earth) {
      let lum = 0.05 + 0.95 * Math.pow(sun, 1.4);
      if (hv < sea) lum = 0.3 - Math.min(1, (sea - hv) * 12) * 0.26;
      else if ((hv - sea) * world.max_height_m < 6) lum = 1;
      img.data[i] = img.data[i + 1] = img.data[i + 2] = lum * 255 > grain ? 242 : 4;
    } else if (hv < sea) {
      const shallow = Math.max(0, 1 - (sea - hv) * world.max_height_m / 3);
      img.data[i] = 18 + 34 * shallow;
      img.data[i + 1] = 41 + 56 * shallow;
      img.data[i + 2] = 57 + 58 * shallow;
    } else {
      const altitude = (hv - earth.floor) * earth.scale / Math.max(earth.span, 0.001);
      const albedo = 0.34 + 0.25 / l + altitude * (0.12 + 0.31 * earth.alpine) + grain / 2500;
      img.data[i] = (59 + 278 * sun) * albedo;
      img.data[i + 1] = (85 + 187 * sun) * albedo;
      img.data[i + 2] = (113 + 115 * sun) * albedo;
    }
    img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

export function drawProfile(canvas, heights, N, sea, world) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  canvas.width = 352;
  canvas.height = 112;
  const earth = world?.datum_offset_m ? earthScale(heights, world) : null;
  const floor = earth?.floor ?? Math.max(sea, Math.min(...heights));
  const scale = earth ? earth.scale * 178 : 135;
  ctx.strokeStyle = "#f2f2f2";
  ctx.fillStyle = "#040404";
  ctx.lineWidth = 1.5;
  for (let y = 0; y < N; y += 3) {
    ctx.beginPath();
    for (let x = 0; x < N; x++) {
      const h = Math.max(sea, heights[y * N + x]) - floor;
      ctx.lineTo(x * canvas.width / (N - 1), 68 + y * 0.65 - h * scale);
    }
    ctx.stroke();
    ctx.lineTo(canvas.width, canvas.height);
    ctx.lineTo(0, canvas.height);
    ctx.fill();
  }
}

// Stretch Earth64 thumbnails locally so low-relief tiles remain legible at 8 bits.
export function drawHeightmap(canvas, h, N, world) {
  canvas.width = N; canvas.height = N;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(N, N);
  const low = world?.datum_offset_m ? Math.min(...h) : 0;
  const range = world?.datum_offset_m ? Math.max(...h) - low : 1;
  for (let i = 0; i < N * N; i++) {
    const value = range ? (h[i] - low) / range : h[i];
    const v = Math.round(Math.min(1, Math.max(0, value)) * 255);
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}
