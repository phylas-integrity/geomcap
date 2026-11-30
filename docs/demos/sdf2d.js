// geomcap 2D demo: scrub phi / chi frames precomputed with geomcap.bridges.cfdlab
// (scripts/figures/make_frames2d.py -> frames2d.json). Plain JS, no dependencies.
(function () {
  'use strict';
  const root = document.getElementById('sdf2d');
  if (!root) return;
  const $ = (sel) => root.querySelector(sel);
  const canvas = $('canvas');
  const ctx = canvas.getContext('2d');
  const status = $('.sdf2d-status');
  const readout = $('.sdf2d-readout');
  const slider = $('input[type=range]');
  const dsSel = $('select[name=dataset]');
  const viewSel = $('select[name=view]');
  const playBtn = $('button[name=play]');
  const showB = $('input[name=boundary]');

  // Diverging blue <-> grey <-> red (phi), sequential blue (chi): dataviz reference ramps.
  const DIV_NEG = [[0, 14, 61, 126], [0.5, 51, 140, 237], [1, 239, 239, 239]];
  const DIV_POS = [[0, 239, 239, 239], [0.5, 236, 70, 71], [1, 156, 28, 29]];
  const SEQ = [[0, 245, 249, 255], [0.35, 157, 200, 247], [0.7, 37, 125, 224], [1, 14, 61, 126]];
  const BND = '#f47230';

  function ramp(stops, t) {
    t = Math.min(1, Math.max(0, t));
    for (let i = 1; i < stops.length; i++) {
      if (t <= stops[i][0]) {
        const a = stops[i - 1], b = stops[i], s = (t - a[0]) / (b[0] - a[0]);
        return [a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2]), a[3] + s * (b[3] - a[3])];
      }
    }
    const l = stops[stops.length - 1];
    return [l[1], l[2], l[3]];
  }

  function decode(b64, Type) {
    const bin = atob(b64), n = bin.length, buf = new ArrayBuffer(n), u8 = new Uint8Array(buf);
    for (let i = 0; i < n; i++) u8[i] = bin.charCodeAt(i);
    return new Type(buf);  // little-endian on every platform browsers ship on
  }

  let doc = null, ds = null, frame = 0, timer = null;
  const cache = new Map();
  const off = document.createElement('canvas');
  const octx = off.getContext('2d');

  function fields(key, i) {
    const id = `${key}:${i}`;
    if (!cache.has(id)) {
      const d = doc.datasets[key], f = d.frames[i];
      const q = decode(f.phi, Uint16Array), phi = new Float32Array(q.length);
      for (let k = 0; k < q.length; k++) phi[k] = d.phi_min + q[k] * d.phi_step;
      const c8 = decode(f.chi, Uint8Array), chi = new Float32Array(c8.length);
      for (let k = 0; k < c8.length; k++) chi[k] = c8[k] / 255;
      cache.set(id, { phi, chi });
    }
    return cache.get(id);
  }

  function toCanvas(x, y) {
    const b = ds.grid.box;
    return [(x - b[0]) / (b[1] - b[0]) * canvas.width,
            (1 - (y - b[2]) / (b[3] - b[2])) * canvas.height];
  }

  function legend() {
    const view = viewSel.value;
    const bar = $('.sdf2d-bar');
    let css;
    if (view === 'phi') {
      const z = -ds.phi_min / (ds.phi_max - ds.phi_min);
      const st = DIV_NEG.map(([t, r, g, b]) => `rgb(${r},${g},${b}) ${(t * z * 100).toFixed(2)}%`)
        .concat(DIV_POS.map(([t, r, g, b]) => `rgb(${r},${g},${b}) ${((z + t * (1 - z)) * 100).toFixed(2)}%`));
      css = st.join(',');
      $('.sdf2d-min').textContent = `${ds.phi_min.toFixed(3)} m`;
      $('.sdf2d-mid').textContent = 'φ (0 = boundary)';
      $('.sdf2d-max').textContent = `${ds.phi_max.toFixed(3)} m`;
    } else {
      css = SEQ.map(([t, r, g, b]) => `rgb(${r},${g},${b}) ${t * 100}%`).join(',');
      $('.sdf2d-min').textContent = '0 (fluid)';
      $('.sdf2d-mid').textContent = `χ, ε = 1.5h = ${(ds.eps * 1e3).toFixed(1)} mm`;
      $('.sdf2d-max').textContent = '1 (solid)';
    }
    bar.style.background = `linear-gradient(to right, ${css})`;
  }

  function draw() {
    const g = ds.grid, f = fields(dsSel.value, frame), view = viewSel.value;
    off.width = g.nx; off.height = g.ny;
    const img = octx.createImageData(g.nx, g.ny);
    const lo = ds.phi_min, hi = ds.phi_max;
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) {
        const k = j * g.nx + i, p = (g.ny - 1 - j) * g.nx + i;  // row 0 = top = max y
        let c;
        if (view === 'phi') {
          const v = f.phi[k];
          c = v < 0 ? ramp(DIV_NEG, 1 - v / lo) : ramp(DIV_POS, v / hi);
        } else {
          c = ramp(SEQ, f.chi[k]);
        }
        img.data[4 * p] = c[0]; img.data[4 * p + 1] = c[1]; img.data[4 * p + 2] = c[2];
        img.data[4 * p + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = view === 'phi';
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
    if (showB.checked) {
      const pts = ds.frames[frame].boundary;
      ctx.beginPath();
      pts.forEach(([x, y], n) => { const [u, v] = toCanvas(x, y); n ? ctx.lineTo(u, v) : ctx.moveTo(u, v); });
      ctx.closePath();
      ctx.lineWidth = 2; ctx.strokeStyle = BND; ctx.stroke();
    }
    const th = ds.frames[frame].theta;
    const pv = ds.param.values[frame];
    status.textContent = `${ds.param.label} = ${pv.toFixed(4)} ${ds.param.unit}` +
      (ds.param.unit === 'rad' ? ` (${(pv * 180 / Math.PI).toFixed(1)}°)` : '') +
      `   θ = (${ds.theta_names.map((n, k) => `${n} ${th[k].toFixed(4)}`).join(', ')})` +
      `   frame ${frame + 1}/${ds.frames.length}`;
  }

  function setDataset() {
    ds = doc.datasets[dsSel.value];
    const g = ds.grid, b = g.box;
    const w = Math.min(root.clientWidth || 720, 900);
    canvas.width = Math.round(w);
    canvas.height = Math.round(w * (b[3] - b[2]) / (b[1] - b[0]));
    slider.max = String(ds.frames.length - 1);
    frame = Math.min(frame, ds.frames.length - 1);
    if (Number(slider.value) > ds.frames.length - 1) slider.value = String(frame);
    frame = Number(slider.value);
    $('.sdf2d-title').textContent = `${ds.title}; grid ${g.nx} × ${g.ny}, h = ${g.h * 1e3} mm`;
    legend();
    draw();
  }

  function stop() { if (timer) { clearInterval(timer); timer = null; playBtn.textContent = 'Play'; } }

  canvas.addEventListener('mousemove', (e) => {
    const r = canvas.getBoundingClientRect(), b = ds.grid.box, g = ds.grid;
    const x = b[0] + (e.clientX - r.left) / r.width * (b[1] - b[0]);
    const y = b[3] - (e.clientY - r.top) / r.height * (b[3] - b[2]);
    const i = Math.floor((x - b[0]) / g.h), j = Math.floor((y - b[2]) / g.h);
    if (i < 0 || j < 0 || i >= g.nx || j >= g.ny) return;
    const f = fields(dsSel.value, frame), k = j * g.nx + i;
    readout.textContent = `x = ${x.toFixed(3)} m, y = ${y.toFixed(3)} m:  φ = ${f.phi[k].toFixed(4)} m,  χ = ${f.chi[k].toFixed(3)}`;
  });
  canvas.addEventListener('mouseleave', () => { readout.textContent = 'Hover over the field to read φ and χ.'; });
  slider.addEventListener('input', () => { stop(); frame = Number(slider.value); draw(); });
  dsSel.addEventListener('change', () => { stop(); slider.value = '0'; frame = 0; setDataset(); });
  viewSel.addEventListener('change', () => { legend(); draw(); });
  showB.addEventListener('change', draw);
  playBtn.addEventListener('click', () => {
    if (timer) { stop(); return; }
    playBtn.textContent = 'Pause';
    timer = setInterval(() => {
      frame = (frame + 1) % ds.frames.length;
      slider.value = String(frame);
      draw();
    }, 220);
  });
  window.addEventListener('resize', () => { if (ds) setDataset(); });

  fetch(root.getAttribute('data-src'))
    .then((r) => { if (!r.ok) throw new Error(`${r.status} ${r.statusText}`); return r.json(); })
    .then((d) => {
      doc = d;
      slider.disabled = false; dsSel.disabled = false; viewSel.disabled = false; playBtn.disabled = false;
      setDataset();
    })
    .catch((e) => { status.textContent = `Could not load the frames: ${e.message || e}`; });
})();
