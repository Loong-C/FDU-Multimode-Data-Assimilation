/* Metric Z-up scene. The view transform changes; the source XYZ never does. */
const TAU = 2 * Math.PI;
const COLORS = ["#f4d56a", "#89ded9", "#efad86", "#a7c8fe", "#ebbad4", "#c0dc8d"];
const COMPARE = "#be94ef";
const CONFLICT = "#ff8e76";
const UNCERTAIN = "#e5bd76";
const NONFLIGHT = "#aeb9bb";
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const finiteXYZ = p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite);
const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
const plus = (p, v, scale) => p.map((x, i) => x + scale * v[i]);
const strokeOf = s => s?.stroke ?? s?.shot;

function bounds(replay, court) {
  const min = [Infinity, Infinity, 0], max = [-Infinity, -Infinity, 0];
  const include = (x, y, z) => {
    min[0] = Math.min(min[0], x); max[0] = Math.max(max[0], x);
    min[1] = Math.min(min[1], y); max[1] = Math.max(max[1], y);
    min[2] = Math.min(min[2], z); max[2] = Math.max(max[2], z);
  };
  const lab = replay.space === "lab";
  if (!lab) {
    include(-court.half_length, -court.doubles_half_width, 0);
    include(court.half_length, court.doubles_half_width, court.lines.net_top[0][2]);
  }
  for (const v of replay.variants) for (const s of v.segments) {
    for (const [, x, y, z] of s.points) include(x, y, z);
  }
  if (!Number.isFinite(min[0])) { include(-1, -1, 0); include(1, 1, 1); }
  if (lab) {
    // A world-aligned measuring grid, without assigning laboratory XY to a court.
    for (const i of [0, 1]) {
      min[i] = Math.floor(min[i] - .3); max[i] = Math.ceil(max[i] + .3);
    }
  }
  return {min, max};
}

function line(ctx, coords, color, width, dash = []) {
  ctx.beginPath();
  let connected = false;
  for (const p of coords) {
    if (!p) { connected = false; continue; }
    if (connected) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]);
    connected = true;
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.stroke();
  ctx.setLineDash([]);
}

function polygon(ctx, pts, fill) {
  if (!pts.length || pts.some(p => !p)) return;
  ctx.beginPath(); ctx.moveTo(...pts[0]);
  for (const p of pts.slice(1)) ctx.lineTo(...p);
  ctx.closePath(); ctx.fillStyle = fill; ctx.fill();
}

function glyph(ctx, p, kind, color, radius = 4) {
  if (!p) return;
  const [x, y] = p;
  ctx.beginPath();
  if (kind === "apex") {
    ctx.moveTo(x, y - radius); ctx.lineTo(x + radius, y + radius); ctx.lineTo(x - radius, y + radius);
  } else if (kind === "net") {
    ctx.moveTo(x, y - radius); ctx.lineTo(x + radius, y); ctx.lineTo(x, y + radius); ctx.lineTo(x - radius, y);
  } else if (kind === "landing") {
    ctx.rect(x - radius, y - radius, 2 * radius, 2 * radius);
  } else { ctx.arc(x, y, radius, 0, TAU); }
  ctx.closePath(); ctx.fillStyle = color; ctx.fill();
  ctx.strokeStyle = "#203633"; ctx.lineWidth = 1.25; ctx.stroke();
}

function trackStyle(segment, compare) {
  if (segment.quality === "nonflight") return [compare ? "#c0b5cd" : NONFLIGHT, [1, 5]];
  const color = compare ? COMPARE : COLORS[Math.abs((strokeOf(segment) || 1) - 1) % COLORS.length];
  if (segment.quality === "conflict") return [color, compare ? [6, 2, 1, 2] : [6, 3]];
  if (segment.quality === "uncertain") return [color, [2, 4]];
  return [color, compare ? [6, 4] : []];
}

function speedColor(a, b) {
  const v = Math.hypot(b[1] - a[1], b[2] - a[2], b[3] - a[3]) / (b[0] - a[0]);
  return `hsl(${163 - 112 * clamp(v / 35, 0, 1)} 82% 67%)`;
}

export class ReplayScene {
  constructor(canvas, onFreeView = () => {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.layer = document.createElement("canvas");
    this.onFreeView = onFreeView;
    this.pointers = new Map();
    canvas.addEventListener("contextmenu", event => event.preventDefault());
    canvas.addEventListener("pointerdown", e => {
      if (e.button > 2) return;
      canvas.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, [e.clientX, e.clientY]);
    });
    canvas.addEventListener("pointermove", e => this.drag(e));
    const release = e => this.pointers.delete(e.pointerId);
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) canvas.addEventListener(type, release);
    canvas.addEventListener("wheel", e => {
      if (!this.replay) return;
      e.preventDefault();
      this.zoom = clamp(this.zoom * Math.exp(-clamp(e.deltaY, -200, 200) * .0025), .18, 12);
      this.redrawView();
    }, {passive: false});
    this.resizeObserver = new ResizeObserver(() => {
      if (this.replay) this.redrawView();
    });
    this.resizeObserver.observe(canvas);
  }

  load(replay, court) {
    this.replay = replay;
    this.court = court;
    this.bounds = bounds(replay, court);
    this.frame = null;
    this.setView("free");
  }

  setView(view) {
    if (!this.replay) return;
    this.view = view;
    const {min, max} = this.bounds;
    this.target = min.map((v, i) => (v + max[i]) / 2);
    this.distance = Math.max(3, Math.hypot(...max.map((v, i) => v - min[i])) * 1.55);
    this.pan = [0, 0]; this.zoom = 1;
    this.ortho = ["side", "top"].includes(view);
    const lab = this.replay.space === "lab";
    this.az = view === "baseline" || view === "camera" ? Math.PI :
      view === "side" && lab ? 0 : view === "free" ? -2.1 : -Math.PI / 2;
    this.el = view === "top" ? Math.PI / 2 : view === "side" ? 0 :
      view === "baseline" ? .16 : view === "camera" ? .26 : .48;
    this.calibration = view === "camera" ? (this.frame?.primary || this.replay.variants[0])?.camera : null;
    if (this.calibration && finiteXYZ(this.calibration.center_world_m)) {
      const cam = this.calibration;
      const eye = cam.center_world_m;
      const delta = this.target.map((v, i) => v - eye[i]);
      const norm = Math.hypot(...delta) || 1;
      const forward = finiteXYZ(cam.R?.[2]) ? cam.R[2] : delta.map(v => v / norm);
      this.distance = Math.max(.1, dot(delta, forward));
      this.target = plus(eye, forward, this.distance);
      this.az = Math.atan2(-forward[1], -forward[0]);
      this.el = Math.asin(clamp(-forward[2], -1, 1));
    } else { this.calibration = null; }
    this.fitAngles = [this.az, this.el];
    this.redrawView();
  }

  drag(e) {
    const prev = this.pointers.get(e.pointerId);
    if (!prev || !this.replay) return;
    const next = [e.clientX, e.clientY];
    this.pointers.set(e.pointerId, next);
    const dx = next[0] - prev[0], dy = next[1] - prev[1];
    if (!dx && !dy) return;
    if (this.pointers.size > 1) {
      const other = [...this.pointers].find(([id]) => id !== e.pointerId)[1];
      const before = Math.hypot(prev[0] - other[0], prev[1] - other[1]);
      const after = Math.hypot(next[0] - other[0], next[1] - other[1]);
      if (before > 3 && after > 3) this.zoom = clamp(this.zoom * after / before, .18, 12);
      this.pan[0] += dx / 2; this.pan[1] += dy / 2;
    } else if ((e.buttons & 6) || e.shiftKey) {
      this.pan[0] += dx; this.pan[1] += dy;
    } else {
      this.az -= dx * .008;
      this.el = clamp(this.el + dy * .007, -1.48, Math.PI / 2);
      this.ortho = false;
      this.view = "free";
      this.onFreeView();
    }
    this.redrawView();
  }

  redrawView() {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    this.width = rect.width; this.height = rect.height;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    this.ratio = ratio;
    for (const c of [this.canvas, this.layer]) {
      const w = Math.round(this.width * ratio), h = Math.round(this.height * ratio);
      if (c.width !== w) c.width = w;
      if (c.height !== h) c.height = h;
    }
    this.setProjection();
    const g = this.layer.getContext("2d");
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.fillStyle = "#273631";
    g.fillRect(0, 0, this.width, this.height);
    this.drawGround(g);
    this.paint();
  }

  basis(az, el) {
    const [c, s, ce, se] = [Math.cos(az), Math.sin(az), Math.cos(el), Math.sin(el)];
    return {right: [-s, c, 0], up: [-se * c, -se * s, ce], back: [ce * c, ce * s, se]};
  }

  setProjection() {
    const {min, max} = this.bounds;
    const {width, height, calibration: cam} = this;
    const hasIntrinsics = cam?.image_size?.length === 2 && cam?.K?.[0]?.[0] > 0;
    this.axes = this.basis(this.az, this.el);
    let cx = width / 2, cy = height / 2, scale, syScale;
    if (hasIntrinsics) {
      const [w, h] = cam.image_size;
      const contain = Math.min(width / w, height / h);
      cx += (cam.K[0][2] - w / 2) * contain; cy += (cam.K[1][2] - h / 2) * contain;
      scale = cam.K[0][0] * contain; syScale = cam.K[1][1] * contain;
      if (this.view === "camera" && finiteXYZ(cam.R?.[0]) && finiteXYZ(cam.R?.[1])) {
        this.axes.right = cam.R[0]; this.axes.up = cam.R[1].map(x => -x);
      }
    } else {
      const fitBasis = this.basis(...this.fitAngles);
      const corners = [];
      for (const x of [min[0], max[0]]) for (const y of [min[1], max[1]]) {
        for (const z of [min[2], max[2]]) corners.push([x,y,z]);
      }
      const offsets = corners.map(p => this.cameraXY(p, fitBasis)).filter(Boolean);
      // Measured against the preset only. Orbit and pan keep a fixed scale.
      const span = i => Math.max(.001, ...offsets.map(p => Math.abs(p[i])));
      scale = Math.min(width * .45 / span(0), height * .42 / span(1));
      syScale = scale;
    }
    this.project = p => {
      const uv = this.cameraXY(p, this.axes);
      return uv && [cx + this.pan[0] + uv[0] * scale * this.zoom,
                    cy + this.pan[1] - uv[1] * syScale * this.zoom];
    };
  }

  cameraXY(p, basis) {
    const offset = p.map((v,i) => v - this.target[i]);
    const depth = this.distance - dot(offset, basis.back);
    if (depth < .02) return null;
    const divisor = this.ortho ? 1 : depth;
    return [dot(offset, basis.right) / divisor, dot(offset, basis.up) / divisor];
  }

  drawGround(ctx) {
    const {min, max} = this.bounds;
    const lab = this.replay.space === "lab";
    const {half_length: length, doubles_half_width: width, lines, line_width: paintWidth} = this.court;
    const plane = (x0,y0,x1,y1,z=0) => [[x0,y0,z],[x1,y0,z],[x1,y1,z],[x0,y1,z]].map(this.project);
    const mark = (a,b,c,w) => line(ctx, [this.project(a),this.project(b)],c,w);
    const x0 = lab ? min[0] : -length - 4, x1 = lab ? max[0] : length + 4;
    const y0 = lab ? min[1] : -width - 4, y1 = lab ? max[1] : width + 4;
    const step = Math.max(1, Math.ceil(Math.max(x1-x0, y1-y0)/30));
    const ix = Math.ceil(x0 / step), iy = Math.ceil(y0 / step);
    for (let i = 0; i <= Math.min(32, Math.floor(x1/step) - ix); i++) {
      const x = (ix+i)*step;
      mark([x,y0,0], [x,y1,0], x === 0 ? "#637d71" : "#3b4c44", 1);
    }
    for (let i = 0; i <= Math.min(32, Math.floor(y1/step) - iy); i++) {
      const y = (iy+i)*step;
      mark([x0,y,0], [x1,y,0], y === 0 ? "#637d71" : "#3b4c44", 1);
    }
    if (lab) return;
    polygon(ctx, plane(-length-.65,-width-.52,length+.65,width+.52), "#386f5b");
    polygon(ctx, plane(-length,-width,length,width), "#417e66");
    // The nominal 40 mm painted bands use world-space width. A hairline keeps
    // otherwise subpixel markings legible when the court is viewed end-on.
    for (const [name, points] of Object.entries(lines)) {
      if (/^(post_|net_)/.test(name)) continue;
      const a = points[0], b = points.at(-1), d = paintWidth / 2;
      const dx = a[0] === b[0] ? d : 0, dy = a[1] === b[1] ? d : 0;
      polygon(ctx, plane(Math.min(a[0],b[0])-dx,Math.min(a[1],b[1])-dy,
                         Math.max(a[0],b[0])+dx,Math.max(a[1],b[1])+dy), "#f0f4e9");
      mark(a,b,"#e5eee1",.65);
    }
    const top = lines.net_top, bottom = lines.net_bottom;
    polygon(ctx,[...top,...[...bottom].reverse()].map(this.project),"rgba(196,213,204,.28)");
    for (let i=0; i<top.length; i+=2) mark(top[i],bottom[i],"rgba(219,234,224,.36)",.65);
    for (let j=1; j<6; j++) {
      line(ctx, top.map((p,i) => this.project([p[0],p[1],p[2]+j/6*(bottom[i][2]-p[2])])),
           "rgba(212,227,216,.35)",.6);
    }
    line(ctx,bottom.map(this.project),"#c0ccc0",.8);
    line(ctx,top.map(this.project),"#f3f3e7",2);
    for (const post of [lines.post_left,lines.post_right]) {
      line(ctx,post.map(this.project),"#d1cdc0",2.6);
    }
  }

  render(frame) {
    const cameraChanged = this.frame?.primary !== frame.primary;
    this.frame = frame;
    if (this.view === "camera" && cameraChanged) this.setView("camera");
    else this.paint();
  }

  paint() {
    if (!this.project) return;
    const ctx = this.ctx;
    ctx.setTransform(1,0,0,1,0,0);
    ctx.drawImage(this.layer,0,0);
    ctx.setTransform(this.ratio,0,0,this.ratio,0,0);
    if (this.frame) {
      const f = this.frame;
      const players = f.primary?.players?.[f.frame];
      if (Array.isArray(players)) {
        if (finiteXYZ(players[0])) glyph(ctx,this.project(players[0]),"hit","#a3cbd9",4.5);
        if (finiteXYZ(players[1])) glyph(ctx,this.project(players[1]),"hit","#e0b38a",4.5);
      }
      this.drawTracks(ctx,f.primary,f.active,false);
      this.drawTracks(ctx,f.comparison,f.compActive,true);
      if (f.comparison && finiteXYZ(f.compPosition)) {
        const p = this.project(f.compPosition);
        if (p) {
          ctx.beginPath(); ctx.arc(...p,6,0,TAU); ctx.lineWidth=2; ctx.strokeStyle=COMPARE; ctx.stroke();
        }
      }
      if (finiteXYZ(f.position)) {
        const p = this.project(f.position);
        const floor = this.project([f.position[0],f.position[1],0]);
        line(ctx,[p,floor],"rgba(239,238,209,.55)",.8,[2,3]);
        glyph(ctx,floor,"hit","rgba(30,47,39,.48)",2.5);
        const quality = f.active?.quality;
        if (p && quality === "nonflight") {
          ctx.beginPath(); ctx.arc(...p,5.3,0,TAU); ctx.setLineDash([2,2]);
          ctx.lineWidth = 2; ctx.strokeStyle = NONFLIGHT; ctx.stroke(); ctx.setLineDash([]);
        } else {
          const fill = quality === "conflict" ? CONFLICT : quality === "uncertain" ? UNCERTAIN : "#ffffed";
          glyph(ctx,p,"hit",fill,5.3);
        }
      }
    }
    this.drawAxes(ctx);
  }

  drawTracks(ctx, variant, active, compare) {
    if (!variant) return;
    const f = this.frame;
    const visible = s => f.mode === "rally" ||
      (f.mode === "stroke" && active && (s === active || (strokeOf(active) != null && strokeOf(s) === strokeOf(active)))) ||
      (f.mode === "trail" && s.end >= f.time - .45 && s.start <= f.time);
    ctx.lineCap = "round";
    if (f.mode !== "point") for (const segment of variant.segments) {
      if (!visible(segment) || segment.quality === "missing") continue;
      let pts = segment.points;
      if (f.mode === "trail") pts = pts.filter(p => p[0] >= f.time - .45 && p[0] <= f.time);
      if (!pts.length) continue;
      const projected = pts.map(p => this.project(p.slice(1,4)));
      const width = compare ? 2.1 : 2.5;
      const [color,dash] = trackStyle(segment,compare);
      const rim = segment.quality === "conflict" ? CONFLICT : segment.quality === "uncertain" ? UNCERTAIN : null;
      if (rim && !compare) line(ctx,projected,rim,width+1.7,dash);
      if (pts.length === 1) {
        glyph(ctx,projected[0],"hit",rim || color,2.1);
      } else if (!compare && f.color === "speed" && segment.quality !== "nonflight") {
        let length = 0;
        for (let i=1; i<pts.length; i++) {
          const a = projected[i-1], b = projected[i];
          if (!a || !b) { length = 0; continue; }
          ctx.lineDashOffset = -length;
          line(ctx,[a,b],speedColor(pts[i-1],pts[i]),width,dash);
          length += Math.hypot(b[0]-a[0],b[1]-a[1]);
        }
        ctx.lineDashOffset = 0;
      } else {
        line(ctx,projected,color,width,dash);
      }
    }
    if (!f.markers || compare || f.mode === "point") return;
    for (const m of variant.markers || []) {
      if (!finiteXYZ(m.xyz)) continue;
      if (f.mode === "trail" && (m.time < f.time - .45 || m.time > f.time)) continue;
      if (f.mode === "stroke" && (!active || (m.stroke != null && strokeOf(active) != null ?
          m.stroke !== strokeOf(active) : m.time < active.start - 1e-8 || m.time > active.end + 1e-8))) continue;
      glyph(ctx,this.project(m.xyz),m.kind,"#f4e3bc",4.1);
    }
  }

  drawAxes(ctx) {
    const x = 34, y = this.height - 29;
    const colors = ["#edada1","#aed9ae","#a6ccef"];
    ctx.font = "bold 10px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const [i, name] of ["X","Y","Z"].entries()) {
      const dx = this.axes.right[i], dy = -this.axes.up[i];
      if (Math.hypot(dx,dy) < .12) continue;
      line(ctx,[[x,y],[x+17*dx,y+17*dy]], colors[i],1.6);
      ctx.fillStyle=colors[i]; ctx.fillText(name,x+24*dx,y+24*dy);
    }
  }
}
