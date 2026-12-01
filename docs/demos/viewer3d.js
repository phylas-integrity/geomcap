// geomcap 3D demo viewer (plain ES module, three.js r170 vendored in ./vendor/).
// Reads ../assets/models/models.json and the GLB files written by geomcap.viz.gltf.write_glb:
// per-vertex fields are custom attributes _NAME (+ residual _NAME_LO); their names, min/max
// and the colormap stops come from asset.extras.geomcap.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const MODELS_URL = '../assets/models/models.json';
const MODEL_DIR = '../assets/models/';
// Categorical slots (dataviz reference palette, fixed order).
const CATS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'];

const $ = (id) => document.getElementById(id);
const statusEl = $('status');

function hasWebGL() {
  try {
    const c = document.createElement('canvas');
    return !!(window.WebGLRenderingContext && (c.getContext('webgl2') || c.getContext('webgl')));
  } catch (e) { return false; }
}

// Follow the parent MkDocs Material page's colour scheme when embedded (same origin),
// otherwise the OS preference.
function parentScheme() {
  try {
    const b = window.parent !== window && window.parent.document.body;
    const s = b && b.getAttribute('data-md-color-scheme');
    if (s) return s === 'slate' ? 'dark' : 'light';
  } catch (e) { /* cross-origin or no parent */ }
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

if (!hasWebGL()) {
  $('fallback').style.display = 'flex';
  $('panel').hidden = true;
} else {
  main();
}

function main() {
  const view = $('view');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  view.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 1e-4, 1e4);
  camera.up.set(0, 0, 1);  // geomcap: z is the extrusion axis
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x777777, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.3);
  sun.position.set(1, -1, 2);
  scene.add(sun);

  function applyTheme() {
    const t = parentScheme();
    document.documentElement.setAttribute('data-theme', t);
    scene.background = new THREE.Color(getComputedStyle(document.documentElement)
      .getPropertyValue('--bg').trim());
  }
  applyTheme();
  try {
    if (window.parent !== window) {
      new MutationObserver(applyTheme).observe(window.parent.document.body,
        { attributes: true, attributeFilter: ['data-md-color-scheme'] });
    }
  } catch (e) { /* not same-origin */ }
  if (window.matchMedia) {
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', applyTheme);
  }

  function resize() {
    const w = window.innerWidth, h = window.innerHeight;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    applyViewOffset();
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  let current = null;  // { root, meta, mesh, info, catMeshes }
  let catalog = [];
  const loader = new GLTFLoader();
  const modelSel = $('model'), fieldSel = $('field');

  function cmap(stops, t) {
    t = Math.min(1, Math.max(0, t));
    for (let i = 1; i < stops.length; i++) {
      if (t <= stops[i][0]) {
        const [t0, r0, g0, b0] = stops[i - 1], [t1, r1, g1, b1] = stops[i];
        const s = t1 > t0 ? (t - t0) / (t1 - t0) : 0;
        return [r0 + s * (r1 - r0), g0 + s * (g1 - g0), b0 + s * (b1 - b0)];
      }
    }
    const l = stops[stops.length - 1];
    return [l[1], l[2], l[3]];
  }

  function fieldValues(geom, f) {
    const hi = geom.getAttribute(f.attribute.toLowerCase());
    const lo = geom.getAttribute(f.residual_attribute.toLowerCase());
    if (!hi) return null;
    const v = new Float64Array(hi.count);
    for (let i = 0; i < hi.count; i++) v[i] = hi.getX(i) + (lo ? lo.getX(i) : 0);
    return v;
  }

  function fmt(x) {
    const a = Math.abs(x);
    return (a !== 0 && (a < 1e-3 || a >= 1e4)) ? x.toExponential(3) : x.toPrecision(5);
  }

  function clearCats() {
    if (current && current.catMeshes) {
      for (const m of current.catMeshes) current.root.remove(m);
    }
    if (current) { current.catMeshes = null; current.mesh.visible = true; }
    $('cats').hidden = true;
    $('cats').innerHTML = '';
  }

  function showContinuous(f) {
    const { meta, mesh } = current;
    const g = mesh.geometry;
    const v = fieldValues(g, f);
    if (!v) { statusEl.textContent = `attribute ${f.attribute} not found`; return; }
    const stops = meta.colormap_stops, span = f.max - f.min;
    const col = new Float32Array(v.length * 3);
    for (let i = 0; i < v.length; i++) {
      const c = span > 0 ? cmap(stops, (v[i] - f.min) / span) : cmap(stops, 0.5);
      col.set(c, i * 3);
    }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    mesh.material.vertexColors = true;
    mesh.material.needsUpdate = true;
    const css = stops.map(([t, r, gg, b]) =>
      `rgb(${Math.round(r * 255)},${Math.round(gg * 255)},${Math.round(b * 255)}) ${t * 100}%`);
    $('bar').style.background = `linear-gradient(to right, ${css.join(',')})`;
    $('tmin').textContent = fmt(f.min);
    $('tmax').textContent = fmt(f.max);
    $('tunit').textContent = f.name;
    $('legend').hidden = false;
  }

  function showCategorical(f, names) {
    const { mesh, root } = current;
    const g = mesh.geometry;
    const v = fieldValues(g, f);
    const idx = g.getIndex();
    const groups = names.map(() => []);
    for (let t = 0; t < idx.count; t += 3) {
      const k = Math.round(v[idx.getX(t)]);
      if (k >= 0 && k < groups.length) groups[k].push(idx.getX(t), idx.getX(t + 1), idx.getX(t + 2));
    }
    mesh.visible = false;
    current.catMeshes = [];
    const list = $('cats');
    names.forEach((name, k) => {
      if (!groups[k].length) return;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', g.getAttribute('position'));
      if (g.getAttribute('normal')) geo.setAttribute('normal', g.getAttribute('normal'));
      geo.setIndex(groups[k]);
      if (!geo.getAttribute('normal')) geo.computeVertexNormals();
      const colour = CATS[k % CATS.length];
      const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
        color: colour, roughness: 0.8, metalness: 0, side: THREE.DoubleSide,
        transparent: name === 'front', opacity: name === 'front' ? 0.35 : 1 }));
      root.add(m);
      current.catMeshes.push(m);
      const li = document.createElement('li');
      const cb = document.createElement('input');
      cb.type = 'checkbox'; cb.checked = true; cb.id = `cat-${k}`;
      cb.addEventListener('change', () => { m.visible = cb.checked; });
      const sw = document.createElement('span');
      sw.className = 'sw'; sw.style.background = colour;
      const lab = document.createElement('label');
      lab.htmlFor = cb.id; lab.style.margin = '0'; lab.style.color = 'inherit';
      lab.textContent = `${name} (${groups[k].length / 3} triangles)`;
      li.append(cb, sw, lab);
      list.appendChild(li);
    });
    list.hidden = false;
    $('legend').hidden = true;
  }

  function colourBy(i) {
    clearCats();
    const f = current.meta.fields[i];
    const cats = current.info.categories && current.info.categories[f.name];
    if (cats) showCategorical(f, cats); else showContinuous(f);
  }

  // Width in CSS px covered by the control panel on the left (0 on narrow screens, where the
  // panel is drawn over the model anyway).
  function panelWidth() {
    const w = window.innerWidth;
    if (w <= 520) return 0;
    const rect = $('panel').getBoundingClientRect();
    return Math.min(rect.right + 10, 0.45 * w);
  }

  // Shift the projection centre right by half the panel width, so the model is centred in
  // the part of the viewport the panel does not cover.
  function applyViewOffset() {
    const w = window.innerWidth, h = window.innerHeight, p = panelWidth();
    if (p > 0) camera.setViewOffset(w, h, -p / 2, 0, w, h); else camera.clearViewOffset();
    return p / w;
  }

  // Place the camera along a fixed oblique direction, at the smallest distance at which all
  // eight bounding-box corners project into the uncovered part of the viewport with a margin.
  // A fixed multiple of the bounding radius put the cylinder of the 2.2 m channel model under
  // the control panel.
  function frame(box, c, r) {
    const pf = applyViewOffset();
    const xmin = -1 + 2 * pf + 0.06 * (1 - pf), xmax = 1 - 0.06 * (1 - pf);
    const dir = new THREE.Vector3(0.5, -1.7, 0.9).normalize();
    const corners = [];
    for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y])
      for (const z of [box.min.z, box.max.z]) corners.push(new THREE.Vector3(x, y, z));
    const fits = (d) => {
      camera.position.copy(c).addScaledVector(dir, d);
      camera.lookAt(c);
      camera.updateMatrixWorld();
      return corners.every((p) => {
        const q = p.clone().project(camera);
        return q.z < 1 && q.x >= xmin && q.x <= xmax && Math.abs(q.y) <= 0.88;
      });
    };
    let lo = 0.1 * r, hi = 0.1 * r;
    while (!fits(hi) && hi < 1e3 * r) { lo = hi; hi *= 2; }
    for (let i = 0; i < 40; i++) { const m = 0.5 * (lo + hi); if (fits(m)) hi = m; else lo = m; }
    fits(hi);
  }

  function show(gltf, info) {
    if (current) scene.remove(current.root);
    const root = gltf.scene;
    let mesh = null;
    root.traverse((o) => {
      if (o.isMesh && !mesh) {
        mesh = o;
        o.material.side = THREE.DoubleSide;
        if (!o.geometry.getAttribute('normal')) o.geometry.computeVertexNormals();
      }
    });
    const meta = (gltf.asset && gltf.asset.extras && gltf.asset.extras.geomcap) || null;
    if (!mesh || !meta) { statusEl.textContent = 'not a geomcap GLB (no extras.geomcap)'; return; }
    current = { root, meta, mesh, info, catMeshes: null };
    scene.add(root);
    const box = new THREE.Box3().setFromObject(root);
    const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
    const r = Math.max(size.length() / 2, 1e-6);
    controls.target.copy(c);
    camera.near = r / 1000; camera.far = r * 1000;
    camera.updateProjectionMatrix();
    frame(box, c, r);
    controls.update();
    fieldSel.innerHTML = '';
    meta.fields.forEach((f, i) => fieldSel.add(new Option(info.fields && info.fields[f.name]
      ? `${f.name}: ${info.fields[f.name]}` : f.name, String(i))));
    fieldSel.disabled = !meta.fields.length;
    $('title').textContent = info.title || info.file;
    $('src').textContent = `Source: ${info.source}. File: assets/models/${info.file} ` +
      `(${(info.bytes / 1024).toFixed(0)} KiB).`;
    statusEl.textContent = `${meta.n_points} points, ${meta.n_triangles} triangles. ` +
      'Drag to orbit, scroll to zoom, right-drag to pan.';
    if (meta.fields.length) { fieldSel.value = '0'; colourBy(0); }
  }

  function load(file) {
    const info = catalog.find((m) => m.file === file) || catalog[0];
    statusEl.textContent = `Loading ${info.file}…`;
    loader.load(MODEL_DIR + info.file, (g) => show(g, info), undefined,
      (e) => { statusEl.textContent = `could not load ${info.file}: ${e.message || e}`; });
    const u = new URL(location.href);
    u.searchParams.set('model', info.file);
    history.replaceState(null, '', u);
  }

  fieldSel.addEventListener('change', () => colourBy(Number(fieldSel.value)));
  modelSel.addEventListener('change', () => load(modelSel.value));

  fetch(MODELS_URL)
    .then((r) => { if (!r.ok) throw new Error(`${r.status} ${r.statusText}`); return r.json(); })
    .then((doc) => {
      catalog = doc.models;
      for (const m of catalog) modelSel.add(new Option(m.title, m.file));
      const want = new URLSearchParams(location.search).get('model');
      const first = catalog.some((m) => m.file === want) ? want : catalog[0].file;
      modelSel.value = first;
      load(first);
    })
    .catch((e) => { statusEl.textContent = `could not load ${MODELS_URL}: ${e.message || e}`; });

  renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
}
