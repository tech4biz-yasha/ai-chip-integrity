// The orbital site's own behaviour.
//
// The top of the home page is one continuous scene drawn on a canvas and driven by the scroll position: the Earth,
// a small satellite, and the satellite's computer coming apart part by part as the reader reaches each column of the
// table. The satellite is described once, in orbital_scene.py, and arrives here as JSON. Everything is drawn with
// the 2D canvas API and a few lines of projection maths, so there is no library to load.
//
// The page works without this file. With scripts off, or when the reader has asked for reduced motion, the same
// steps are shown with a still drawing.
(function () {
  var root = document.documentElement;
  var still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  root.classList.add('ojs');

  // ---- count-up figures --------------------------------------------------------------------------------------
  [].forEach.call(document.querySelectorAll('[data-count]'), function (el) {
    var to = parseInt(el.getAttribute('data-count'), 10);
    if (still || !('IntersectionObserver' in window)) return;
    el.textContent = '0';
    new IntersectionObserver(function (es, io) {
      if (!es[0].isIntersecting) return;
      io.disconnect();
      var t0 = null;
      var tick = function (t) {
        if (!t0) t0 = t;
        var k = Math.min((t - t0) / 1100, 1);
        el.textContent = Math.round(to * (1 - Math.pow(1 - k, 3)));
        if (k < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    }, { threshold: 0.6 }).observe(el);
  });

  // ---- the steps beside the scene ----------------------------------------------------------------------------
  var stage = document.querySelector('.o-stage');
  if (!stage) return;
  var steps = [].slice.call(stage.querySelectorAll('.o-step'));
  var chips = [].slice.call(stage.querySelectorAll('.o-chips span'));
  var N = steps.length;
  var setStep = function (i) {
    if (stage.getAttribute('data-step') === String(i) && steps[i].classList.contains('on')) return;
    stage.setAttribute('data-step', i);
    steps.forEach(function (el, k) { el.classList.toggle('on', k === i); });
    chips.forEach(function (el, k) { el.classList.toggle('on', k === i); el.classList.toggle('done', k < i); });
  };
  stage.style.height = (N * 90 + 100) + 'vh';
  var stageProgress = function () {
    var r = stage.getBoundingClientRect(), span = r.height - window.innerHeight;
    return span > 0 ? Math.min(Math.max(-r.top / span, 0), 0.9999) : 0;
  };

  var film = document.querySelector('.o-film'), cv = document.querySelector('.o-3d'), data = document.getElementById('o-model');
  var ctx = cv && cv.getContext ? cv.getContext('2d') : null;
  if (still || !film || !ctx || !data) {              // the still drawing, one step per screen
    var plain = function () { setStep(Math.floor(stageProgress() * N)); };
    window.addEventListener('scroll', plain, { passive: true });
    window.addEventListener('resize', plain);
    plain();
    return;
  }
  root.classList.add('o3d');

  // ---- the model ---------------------------------------------------------------------------------------------
  var M = JSON.parse(data.textContent), CEN = M.centre;
  var boxes = [];
  M.parts.forEach(function (p) {
    p.boxes.forEach(function (b) { boxes.push({ part: p.name, drop: p.drop, x: b[0], y: b[1], z: b[2], w: b[3], d: b[4], h: b[5], nx: b[6], ny: b[7] }); });
  });
  var LIFT = {};
  M.parts.forEach(function (p) { LIFT[p.name] = p.drop; });
  var labelPart = { compute: 'compute', memory: 'memory', weights: 'weights', power: 'power', heat: 'heat', energy: 'wings' };

  // What the camera does at each point of the scroll. t runs 0 (top of page), 1 (the statement), then 2.5, 3.5 ...
  // for the middle of each step. cx, cy and the globe are fractions of the viewport; zoom is relative.
  var wide = function () { return window.innerWidth > 900; };
  var keys = function () {
    var W = wide();
    var sx = W ? 0.66 : 0.5, sy = W ? 0.52 : 0.27, sz = W ? 1 : 0.62;
    return [
      { t: 0,   cx: W ? 0.79 : 0.62, cy: W ? 0.4 : 0.76, zoom: W ? 0.8 : 0.56, yaw: -0.9, pitch: 0.42, ex: 0, gx: 0.3, gy: 2.02, gr: 1.34, lit: 'all' },
      { t: 1,   cx: W ? 0.66 : 0.7, cy: W ? 0.3 : 0.84, zoom: W ? 0.42 : 0.3, yaw: -0.2, pitch: 0.5, ex: 0, gx: W ? 0.86 : 0.8, gy: W ? 0.7 : 0.95, gr: W ? 0.44 : 0.24, lit: 'all', ray: 1 },
      { t: 2.5, cx: sx, cy: sy - 0.04, zoom: 0.95 * sz, yaw: -0.75, pitch: 0.5, ex: 0, gx: 1.25, gy: 1.5, gr: 0.9, lit: 'all' },
      { t: 3.5, cx: sx, cy: sy, zoom: 0.84 * sz, yaw: -0.55, pitch: 0.56, ex: 1, gx: 1.3, gy: 1.6, gr: 0.9, lit: 'compute', lab: 'compute', ray: 2 },
      { t: 4.5, cx: sx, cy: sy, zoom: 0.84 * sz, yaw: -1.0, pitch: 0.5, ex: 1, gx: 1.3, gy: 1.6, gr: 0.9, lit: 'memory', lab: 'memory' },
      { t: 5.5, cx: sx, cy: sy, zoom: 0.84 * sz, yaw: 0.35, pitch: 0.62, ex: 1, gx: 1.3, gy: 1.6, gr: 0.9, lit: 'weights', lab: 'weights' },
      { t: 6.5, cx: sx, cy: sy - 0.03, zoom: 0.84 * sz, yaw: -0.3, pitch: 0.4, ex: 1, gx: 1.3, gy: 1.6, gr: 0.9, lit: 'power', lab: 'power' },
      { t: 7.5, cx: sx, cy: sy + 0.05, zoom: 0.84 * sz, yaw: -0.8, pitch: 0.78, ex: 1, gx: 1.3, gy: 1.6, gr: 0.9, lit: 'heat', lab: 'heat' },
      { t: 8.5, cx: W ? 0.6 : 0.42, cy: W ? 0.2 : 0.1, zoom: 0.3 * sz, yaw: -0.6, pitch: 0.36, ex: 0, gx: W ? 0.7 : 0.6, gy: W ? 1.72 : 1.3, gr: W ? 1.1 : 0.86, lit: 'all', alt: 1 },
      { t: 9.5, cx: sx, cy: sy - 0.02, zoom: 0.8 * sz, yaw: -0.45, pitch: 0.5, ex: 1, gx: 1.3, gy: 1.6, gr: 0.9, lit: 'energy', lab: 'energy', flow: 1 }
    ];
  };
  var K = keys();
  var ease = function (u) { return u * u * (3 - 2 * u); };
  var num = ['cx', 'cy', 'zoom', 'yaw', 'pitch', 'ex', 'gx', 'gy', 'gr'];
  var camAt = function (t) {
    var i = 0;
    while (i < K.length - 2 && t > K[i + 1].t) i++;
    var a = K[i], b = K[i + 1], u = ease(Math.min(Math.max((t - a.t) / (b.t - a.t), 0), 1)), c = {};
    num.forEach(function (k) { c[k] = a[k] + (b[k] - a[k]) * u; });
    c.near = u < 0.5 ? a : b;                       // the key the camera is closest to
    c.focus = Math.max(0, 1 - Math.abs(t - c.near.t) * 2.2);   // 1 at a key, 0 half-way to the next
    c.alt = (a.alt || 0) + ((b.alt || 0) - (a.alt || 0)) * u;
    c.flow = (a.flow || 0) + ((b.flow || 0) - (a.flow || 0)) * u;
    return c;
  };

  // ---- where the scroll is in the film -----------------------------------------------------------------------
  var say = document.querySelector('.o-say');
  var filmT = function () {
    var sr = stage.getBoundingClientRect();
    if (sr.top > 0) {
      var y = window.scrollY, sayMid = say ? say.getBoundingClientRect().top + y + say.offsetHeight / 2 - window.innerHeight / 2 : (sr.top + y) / 2;
      var stageTop = sr.top + y;
      if (y <= sayMid) return sayMid > 0 ? y / sayMid : 0;
      return 1 + 1.2 * (y - sayMid) / Math.max(stageTop - sayMid, 1);      // 1 to 2.2 on the way into the stage
    }
    return 2.2 + stageProgress() * (N - 0.2);                         // 2.2 to 10 across the steps
  };

  // ---- projection --------------------------------------------------------------------------------------------
  var W = 0, H = 0, DPR = 1, cam = null, now = 0, F = 900, DIST = 900;
  var project = function (p) {                       // p in model units; returns [screen x, screen y, depth]
    var x = p[0] - CEN[0], y = p[1] - CEN[1], z = p[2] - CEN[2];
    var cy = Math.cos(cam.yawNow), sy = Math.sin(cam.yawNow), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    var x1 = x * cy - y * sy, y1 = x * sy + y * cy;
    var y2 = y1 * cp - z * sp, z2 = y1 * sp + z * cp, d = y2 + DIST;
    var s = F / d * cam.scale;
    return [cam.px + x1 * s, cam.py - z2 * s, d];
  };
  var FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];   // bottom, top, and four sides
  var EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  var corners = function (b, lift) {
    var z0 = b.z - lift, z1 = z0 + b.h;
    return [[b.x, b.y, z0], [b.x + b.w, b.y, z0], [b.x + b.w, b.y + b.d, z0], [b.x, b.y + b.d, z0],
            [b.x, b.y, z1], [b.x + b.w, b.y, z1], [b.x + b.w, b.y + b.d, z1], [b.x, b.y + b.d, z1]];
  };

  // ---- the Earth, as dots on a sphere -------------------------------------------------------------------------
  var DOTS = [];
  (function () {
    var n = 2600, g = Math.PI * (3 - Math.sqrt(5));
    for (var i = 0; i < n; i++) {
      var y = 1 - (i / (n - 1)) * 2, r = Math.sqrt(1 - y * y), th = g * i;
      // a rough pattern of land and sea, made from a few waves so that some regions are denser than others
      var lon = th % (2 * Math.PI), land = Math.sin(lon * 2 + y * 3) + Math.sin(lon * 5 - y * 4) * 0.6 + Math.sin(y * 7 + lon) * 0.5;
      DOTS.push([Math.cos(th) * r, y, Math.sin(th) * r, land > 0.35 ? 1 : 0.32]);
    }
  })();
  var drawGlobe = function () {
    var gx = cam.gx * W, gy = cam.gy * H, R = cam.gr * H;
    if (gx + R < -50 || gx - R > W + 50 || gy - R > H + 50) return;
    var glow = ctx.createRadialGradient(gx, gy, R * 0.96, gx, gy, R * 1.16);
    glow.addColorStop(0, 'rgba(40,130,255,.55)'); glow.addColorStop(0.25, 'rgba(30,110,255,.2)'); glow.addColorStop(1, 'rgba(20,80,255,0)');
    ctx.fillStyle = glow; ctx.beginPath(); ctx.arc(gx, gy, R * 1.16, 0, 6.283); ctx.fill();
    ctx.fillStyle = '#000'; ctx.beginPath(); ctx.arc(gx, gy, R, 0, 6.283); ctx.fill();
    var rot = now / 26000, cr = Math.cos(rot), sr = Math.sin(rot), tilt = 0.4, ct = Math.cos(tilt), st = Math.sin(tilt);
    var size = Math.max(1, R / 420);
    for (var i = 0; i < DOTS.length; i++) {
      var p = DOTS[i], x = p[0] * cr + p[2] * sr, z = -p[0] * sr + p[2] * cr, y = p[1] * ct - z * st;
      z = p[1] * st + z * ct;
      if (z <= 0.02) continue;
      var sx = gx + x * R, sy = gy - y * R;
      if (sx < -4 || sx > W + 4 || sy < -4 || sy > H + 4) continue;
      var light = Math.max(0, x * -0.55 + y * 0.45 + z * 0.7);
      ctx.fillStyle = 'rgba(120,180,255,' + (p[3] * (0.12 + light * 0.75) * Math.min(1, z * 3)).toFixed(3) + ')';
      ctx.fillRect(sx, sy, size, size);
    }
    ctx.strokeStyle = 'rgba(90,170,255,.55)'; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(gx, gy, R, 0, 6.283); ctx.stroke();
  };

  // ---- stars and passing particles ---------------------------------------------------------------------------
  var STARS = [], seed = 11;
  var rnd = function () { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  for (var s = 0; s < 420; s++) STARS.push([rnd(), rnd(), rnd() * 1.2 + 0.2, rnd() * 6.283, rnd() * 0.55 + 0.2, rnd() * 0.5 + 0.15]);
  var drawStars = function (t) {
    for (var i = 0; i < STARS.length; i++) {
      var p = STARS[i], y = ((p[1] - t * 0.035 * p[5]) % 1 + 1) % 1;
      ctx.fillStyle = 'rgba(210,225,255,' + (p[4] * (0.6 + 0.4 * Math.sin(now / 1500 + p[3]))).toFixed(3) + ')';
      ctx.fillRect(p[0] * W, y * H, p[2], p[2]);
    }
  };
  var RAYS = [];
  var drawRays = function (dt) {
    if (RAYS.length < 5 && Math.random() < dt / 700) {
      var a = 2.2 + Math.random() * 0.5;
      RAYS.push({ x: Math.random() * W * 1.2, y: -40, vx: Math.cos(a) * 2.4, vy: Math.sin(a) * 2.4, life: 0 });
    }
    for (var i = RAYS.length - 1; i >= 0; i--) {
      var r = RAYS[i];
      r.x += r.vx * dt; r.y += r.vy * dt; r.life += dt;
      var g = ctx.createLinearGradient(r.x, r.y, r.x - r.vx * 70, r.y - r.vy * 70);
      g.addColorStop(0, 'rgba(255,255,255,.75)'); g.addColorStop(1, 'rgba(120,180,255,0)');
      ctx.strokeStyle = g; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(r.x, r.y); ctx.lineTo(r.x - r.vx * 70, r.y - r.vy * 70); ctx.stroke();
      if (r.y > H + 200 || r.x < -200) RAYS.splice(i, 1);
    }
  };

  // ---- the satellite -----------------------------------------------------------------------------------------
  var litOf = function (part) {                       // 0 (a faint white outline) to 1 (lit blue)
    var want = cam.near.lit;
    var on = want === 'all' || want === part || (want === 'power' && part === 'wings') || (want === 'energy' && (part === 'wings' || part === 'compute'));
    if (want === 'all') return 1;
    return on ? 0.25 + 0.75 * cam.focus : 0.25 * (1 - cam.focus) ;
  };
  var drawModel = function () {
    var list = boxes.map(function (b) {
      var lift = LIFT[b.part] * (1 - cam.ex), c = corners(b, lift).map(project), d = 0;
      for (var i = 0; i < 8; i++) d += c[i][2];
      return { b: b, c: c, d: d / 8, lit: litOf(b.part) };
    }).sort(function (p, q) { return q.d - p.d; });
    ctx.lineJoin = 'round';
    list.forEach(function (o) {
      var c = o.c, k = o.lit, i, f;
      var stroke = 'rgba(' + Math.round(255 - 144 * k) + ',' + Math.round(255 - 63 * k) + ',255,' + (0.2 + 0.75 * k).toFixed(3) + ')';
      ctx.lineWidth = 1;
      ctx.strokeStyle = 'rgba(' + Math.round(255 - 144 * k) + ',' + Math.round(255 - 63 * k) + ',255,' + (0.07 + 0.12 * k).toFixed(3) + ')';
      ctx.beginPath();                                // every edge, faintly, so the far side shows through
      for (i = 0; i < 12; i++) { ctx.moveTo(c[EDGES[i][0]][0], c[EDGES[i][0]][1]); ctx.lineTo(c[EDGES[i][1]][0], c[EDGES[i][1]][1]); }
      ctx.stroke();
      for (f = 0; f < 6; f++) {
        var q = FACES[f].map(function (n) { return c[n]; });
        if ((q[0][2] + q[1][2] + q[2][2] + q[3][2]) / 4 >= o.d) continue;      // the far faces are not filled
        ctx.beginPath(); ctx.moveTo(q[0][0], q[0][1]);
        for (i = 1; i < 4; i++) ctx.lineTo(q[i][0], q[i][1]);
        ctx.closePath();
        ctx.fillStyle = 'rgba(30,155,255,' + ((f === 1 ? 0.16 : f % 2 ? 0.1 : 0.05) * k + 0.012).toFixed(3) + ')';
        ctx.fill();
        if (k > 0.6) { ctx.strokeStyle = 'rgba(60,165,255,' + (0.22 * k).toFixed(3) + ')'; ctx.lineWidth = 4; ctx.stroke(); }
        ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke();
        if (f === 1 && (o.b.nx > 1 || o.b.ny > 1)) {    // the lines across the top
          ctx.strokeStyle = 'rgba(' + Math.round(255 - 144 * k) + ',' + Math.round(255 - 63 * k) + ',255,' + (0.1 + 0.35 * k).toFixed(3) + ')';
          ctx.beginPath();
          var u, m0, m1;
          for (u = 1; u < o.b.nx; u++) {
            m0 = mix(c[4], c[5], u / o.b.nx); m1 = mix(c[7], c[6], u / o.b.nx); ctx.moveTo(m0[0], m0[1]); ctx.lineTo(m1[0], m1[1]);
          }
          for (u = 1; u < o.b.ny; u++) {
            m0 = mix(c[4], c[7], u / o.b.ny); m1 = mix(c[5], c[6], u / o.b.ny); ctx.moveTo(m0[0], m0[1]); ctx.lineTo(m1[0], m1[1]);
          }
          ctx.stroke();
        }
      }
    });
  };
  var mix = function (a, b, u) { return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]; };

  var drawGuides = function () {
    if (cam.ex < 0.05) return;
    ctx.strokeStyle = 'rgba(255,255,255,' + (0.2 * cam.ex).toFixed(3) + ')'; ctx.lineWidth = 1; ctx.setLineDash([3, 6]);
    [[0, 120], [120, 120], [120, 0], [0, 0]].forEach(function (g) {
      var a = project([g[0], g[1], 68]), b = project([g[0], g[1], 68 + (322 - 68) * cam.ex]);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    });
    ctx.setLineDash([]);
  };

  var drawLabel = function () {
    var key = cam.near.lab, a = cam.focus;
    if (!key || a < 0.05 || !wide()) return;
    var L = M.labels[key], at = key === 'energy' ? [-45, 60, 37] : L.at;     // the near solar panel has room beside it
    var p = project([at[0], at[1], at[2] - LIFT[labelPart[key]] * (1 - cam.ex)]);
    var left = key === 'energy' || p[0] > W - 330, tx = p[0] + (key === 'energy' ? -60 : left ? -120 : 120), ty = p[1] + (key === 'energy' ? 70 : -46);
    ctx.globalAlpha = a; ctx.textAlign = left ? 'right' : 'left';
    ctx.fillStyle = '#1E9BFF'; ctx.beginPath(); ctx.arc(p[0], p[1], 3.5, 0, 6.283); ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,.6)'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(p[0] + (tx - p[0]) * 0.5, ty); ctx.lineTo(tx, ty); ctx.stroke();
    ctx.fillStyle = '#fff'; ctx.font = '600 13px "IBM Plex Sans", sans-serif'; ctx.textBaseline = 'middle';
    ctx.fillText(L.title, tx + (left ? -10 : 10), ty - 1);
    ctx.fillStyle = '#9AA6B8'; ctx.font = '400 13px "IBM Plex Sans", sans-serif';
    ctx.fillText(L.sub, tx + (left ? -10 : 10), ty + 18);
    ctx.globalAlpha = 1; ctx.textAlign = 'left';
  };

  var drawHit = function () {                          // a particle that ends at the chip, then a ring
    var kind = cam.near.ray;
    if (!kind || cam.focus < 0.1) return;
    var target = project([60, 57, 246 - LIFT.compute * (1 - cam.ex)]), ph = (now % 2800) / 2800;
    var sx = target[0] + W * 0.34, sy = target[1] - H * 0.62, u = Math.min(ph / 0.42, 1);
    var hx = sx + (target[0] - sx) * u, hy = sy + (target[1] - sy) * u;
    ctx.globalAlpha = cam.focus;
    if (ph < 0.5) {
      var g = ctx.createLinearGradient(hx, hy, hx + (sx - target[0]) * 0.3, hy + (sy - target[1]) * 0.3);
      g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(1, 'rgba(120,180,255,0)');
      ctx.strokeStyle = g; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(hx, hy);
      ctx.lineTo(hx + (sx - target[0]) * 0.3, hy + (sy - target[1]) * 0.3); ctx.stroke();
    }
    if (ph > 0.42) {
      var v = (ph - 0.42) / 0.58;
      ctx.strokeStyle = 'rgba(255,255,255,' + (1 - v).toFixed(3) + ')'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(target[0], target[1], 4 + v * 46 * cam.scale, 0, 6.283); ctx.stroke();
      ctx.strokeStyle = 'rgba(242,109,109,' + (0.9 * (1 - v)).toFixed(3) + ')';
      ctx.beginPath(); ctx.arc(target[0], target[1], 3 + v * 14 * cam.scale, 0, 6.283); ctx.stroke();
    }
    ctx.globalAlpha = 1;
  };

  var drawFlow = function () {                         // power moving from the solar array to the chip
    if (cam.flow < 0.05) return;
    var pts = M.flow.map(function (p, i) { return project([p[0], p[1], p[2] - (i >= 4 ? LIFT.board : i >= 2 ? LIFT.power : 0) * (1 - cam.ex)]); });
    ctx.globalAlpha = cam.flow; ctx.strokeStyle = '#1E9BFF'; ctx.lineWidth = 2.2; ctx.setLineDash([7, 9]); ctx.lineDashOffset = -now / 28;
    ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
    for (var i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
  };

  var drawLadder = function () {                       // ground, edge, altitude, orbit, from the Earth up to the satellite
    if (cam.alt < 0.05) return;
    var x = cam.px + (wide() ? 0.17 * W : 0.3 * W), top = cam.py, R = cam.gr * H, gy = cam.gy * H, gx = cam.gx * W;
    var dx = x - gx, base = gy - Math.sqrt(Math.max(R * R - dx * dx, 0));
    ctx.globalAlpha = cam.alt;
    ctx.strokeStyle = 'rgba(255,255,255,.6)'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, base); ctx.lineTo(x, top); ctx.stroke();
    var where = [1, 0.46, 0.15, 0];
    M.rungs.forEach(function (r, i) {
      var y = base + (top - base) * where[i];
      ctx.strokeStyle = i === 0 ? '#1E9BFF' : 'rgba(255,255,255,.8)'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x - 10, y); ctx.lineTo(x + 10, y); ctx.stroke();
      ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
      ctx.fillStyle = '#fff'; ctx.font = '600 13px "IBM Plex Sans", sans-serif'; ctx.fillText(r[0], x + 20, y - 8);
      if (wide()) { ctx.fillStyle = '#9AA6B8'; ctx.font = '400 12.5px "IBM Plex Sans", sans-serif'; ctx.fillText(r[1], x + 20, y + 10); }
    });
    ctx.textAlign = 'left'; ctx.globalAlpha = 1;
  };

  // ---- the loop ----------------------------------------------------------------------------------------------
  var size = function () {
    DPR = Math.min(window.devicePixelRatio || 1, 2);
    W = cv.clientWidth; H = cv.clientHeight;
    cv.width = Math.round(W * DPR); cv.height = Math.round(H * DPR);
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    K = keys();
  };
  var last = 0, running = false, spin = 0;
  var frame = function (ts) {
    if (!running) return;
    var dt = Math.min(ts - last || 16, 60); last = ts; now = ts;
    var t = filmT();
    setStep(Math.min(N - 1, Math.max(0, Math.floor(t - 2))));
    cam = camAt(t);
    spin += dt * 0.00009 * Math.max(0, 1 - t);          // the satellite turns slowly at the top of the page
    cam.yawNow = cam.yaw + spin + Math.sin(ts / 5200) * 0.05;
    cam.scale = cam.zoom * Math.min(W, H * 1.5) / 900;
    cam.px = cam.cx * W; cam.py = cam.cy * H + Math.sin(ts / 3100) * 6;
    ctx.clearRect(0, 0, W, H);
    drawStars(t);
    drawGlobe();
    drawRays(dt);
    drawLadder();
    drawGuides();
    drawModel();
    drawFlow();
    drawHit();
    drawLabel();
    requestAnimationFrame(frame);
  };
  var start = function () { if (!running) { running = true; requestAnimationFrame(frame); } };
  var stop = function () { running = false; };
  size();
  window.addEventListener('resize', size);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) { es[0].isIntersecting ? start() : stop(); }, { rootMargin: '100px' }).observe(film);
  } else start();
})();
