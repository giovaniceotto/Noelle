// Per-chapter shot logic. Each function(S, t, T) sets up one frame at time t (s) of a chapter lasting T s.
import { clamp, ss, lerp, interp1, ELEMS, cssmap } from './stage.js';

const ALL = ['chamber', 'faceplate', 'inserts', 'plugs', 'seals', 'dome', 'dome_screws', 'bolts'];
const RIGHT = { left: '1090px', top: '170px', width: '740px' };
const cardR = (top, extra = {}) => Object.assign({ left: '1100px', top: top + 'px', width: '720px' }, extra);
const cardL = (top, extra = {}) => Object.assign({ left: '90px', top: top + 'px', width: '640px' }, extra);

// ---- temperature field (temperature_distribution tab tables) ----
let tempCache = {};
function tempField(S, cs, tau) {
  const key = cs + ':' + tau.toFixed(3); if (tempCache.key === key) return tempCache.f;
  const D = S.data.temp; const times = D.Twall.axes[1]; const zs = D.Twall.axes[2];
  let i = 1; while (i < times.length - 1 && times[i] < tau) i++; const f = clamp((tau - times[i - 1]) / (times[i] - times[i - 1]));
  const A = D.Twall.values[cs][i - 1], B = D.Twall.values[cs][i];
  const tab = A.map((row, zi) => row.map((v, di) => v + (B[zi][di] - v) * f));
  const rin = z => interp1(zs, D.Rgas.values, z);
  const fn = (x, y, z) => { const zc = clamp(z, 0, zs[zs.length - 1]); let zi = 0; while (zi < zs.length - 1 && zs[zi + 1] < zc) zi++;
    const r = Math.hypot(x, y); const d = r - rin(zc); const di = clamp(Math.round((d - 0.062) / 0.125), 0, 43);
    return tab[zi][di]; };
  const prof = zs.map((z, zi) => tab[zi][0]);
  tempCache = { key, f: { fn, prof, zs } }; return tempCache.f;
}
function colorTemp(S, cs, tau, lo = 20, hi = 420) {
  const F = tempField(S, cs, tau);
  S.colorChamber((x, y, z) => S.cmap(S.INFERNO, (F.fn(x, y, z) - lo) / (hi - lo) * 0.92 + 0.04));
  return F;
}

function turntable(S, t, o = {}) {
  S.cam(Object.assign({ target: [0, 0, 190], dist: 1500, az: -70 + t * 4, el: 14 }, o));
}

export const SEGS = {
  // ------------------------------------------------------------------ 1
  s01(S, t, T) {
    const u = t / T;
    S.cam({ target: [0, 0, lerp(420, 150, ss(0, 0.8, u))], dist: lerp(1100, 1650, ss(0, 0.8, u)), az: -120 + t * 5, el: lerp(25, 12, u) });
    const ign = S.cue('s01', 'One thing', T * 0.8);
    if (t > ign - 3) S.plume(t, ss(ign - 3, ign - 1.5, t) * 0.9);
    const a = ss(0.5, 1.6, t) * (1 - ss(ign - 5, ign - 4, t));
    S.el(`<div style="font-size:120px;font-weight:800;letter-spacing:6px;color:#fff">NOELLE <span style="color:#d08850">v2</span></div>
      <div style="font-size:34px;color:#c5d0de;margin-top:10px">A 3 kN nitrous oxide / ethanol, regeneratively cooled rocket engine</div>
      <div style="font-size:24px;color:#8ea0b8;margin-top:18px">design · simulation · manufacturing</div>`, { top: '90px', textShadow: '0 4px 24px rgba(0,0,0,.8)' }, a, 0, 'title');
    S.chip(t - (ign - 4), T, '00', 'Overview');
    S.card(t, ign, T + 1, `<h3>Status</h3>Design study. <b>Not yet built or hot-fired.</b><div class="m">All numbers are engineering estimates.</div>`, cardR(640, { width: '600px' }), 'card warn');
  },
  // ------------------------------------------------------------------ 2
  s02(S, t, T) {
    turntable(S, t, { shift: -380, dist: 1150, az: -60 + t * 5 });
    S.chip(t, T, '01', 'Mission and requirements');
    const items = [['three thousand', '<b>3 kN</b> thrust at sea level'], ['total impulse', '<b>5 s</b> burn → <b>15 kN·s</b> (O-class)'],
      ['Chamber pressure', '<b>15 bar</b> chamber pressure'], ['without any pumps', 'Pressure-fed: <b>no turbopumps</b>'],
      ['oxidizer', 'Oxidizer: <b>liquid nitrous oxide</b>'], ['fuel is ethanol', 'Fuel: <b>ethanol 92 % / water 8 %</b> by mass'],
      ['second question', 'Can a university team <b>make, test and fly</b> it?']];
    items.forEach(([w, h], i) => S.card(t, S.cue('s02', w, 3 + i * 5), T + 1, `<div class="row"><div class="num">${i + 1}</div><div>${h}</div></div>`, cardR(150 + i * 98, { padding: '12px 22px' })));
  },
  // ------------------------------------------------------------------ 3
  s03(S, t, T) {
    turntable(S, t, { shift: 420, dist: 1200, az: -40 + t * 4 });
    S.chip(t, T, '02', 'Why nitrous oxide and ethanol');
    const c1 = S.cue('s03', 'Nitrous oxide is storable'), c2 = S.cue('s03', 'Ethanol is cheap'), c3 = S.cue('s03', 'The chart');
    S.card(t, c1, c3, `<h3>Nitrous oxide</h3>Self-pressurising: <b>~56 bar</b> vapour pressure at 25 °C<br>Storable, non-toxic, easy to buy`, cardL(180));
    S.card(t, c2, c3, `<h3>Ethanol + 8 % water</h3>Cheap, safe to handle<br>Excellent coolant: high heat capacity, low freezing point`, cardL(400));
    const d = S.data.chart.isp_of; const p = ss(c3, c3 + 4, t);
    if (t > c3 - 0.5) S.chart([90, 160, 900, 620], { title: 'Ideal sea-level Isp vs O/F  (Pc 15 bar, ε 3.5, Cantera)', x: [2, 6], y: [180, 220], xt: [2, 3, 4, 5, 6], yt: [180, 190, 200, 210, 220],
      xl: 'oxidizer / fuel mass ratio', yl: 'Isp (s)', series: [{ x: d.of, y: d.isp, color: '#d08850' }],
      marks: [{ vx: 3.52, at: 0.6, text: 'design O/F 3.52 (φ 1.5)', dy: 30 }, { vx: 5.28, at: 0.9, color: '#8ea0b8', text: 'stoichiometric', dx: -10, align: 'right', dy: 30 }] }, p, ss(c3 - 0.5, c3, t));
  },
  // ------------------------------------------------------------------ 4
  s04(S, t, T) {
    S.show(['chamber']); S.section(0); colorTemp(S, 2, 5);
    S.cam({ target: [0, 0, 170], dist: 1150, az: -90 + Math.sin(t * 0.15) * 25, el: 8, shift: 420 });
    S.chip(t, T, '03', 'Thermochemistry, corrected');
    const c1 = S.cue('s04', 'flame temperature'), c2 = S.cue('s04', 'The real problem'), c3 = S.cue('s04', 'Once that'), c4 = S.cue('s04', 'To keep three');
    S.card(t, S.cue('s04', 'recomputed'), c2, `<h3>Cantera, shifting equilibrium</h3>Reactants at injection state<br>Ethanol from the jacket · saturated liquid N₂O`, cardL(170));
    S.card(t, c1, c2, `<div class="row"><div><div class="big">2881 K</div><div class="m">flame temperature</div></div><div style="width:40px"></div><div><div class="big">1537 m/s</div><div class="m">ideal c*</div></div></div>`, cardL(380));
    S.card(t, c2, c3, `<h3>Real-engine losses</h3>c* efficiency <b>η ≈ 0.93</b> (mixing, film)<br>15° cone divergence loss <b>≈ 1.7 %</b>`, cardL(380));
    const p = ss(c3, c3 + 3, t);
    if (t > c3 - 0.5) S.chart([90, 170, 860, 560], { title: 'Thesis vs v2', x: [0, 4], y: [0, 240], yt: [0, 60, 120, 180, 240], xl: '', yl: 'Isp (s)', reveal: false,
      bars: [{ x: 0.7, w: 0.9, y: 216.7, color: '#8ea0b8', label: '216.7 s', cat: 'thesis (ideal)' }, { x: 1.8, w: 0.9, y: 191, color: '#d08850', label: '191 s', cat: 'v2 (real)', delay: 0.2 }] }, p, ss(c3 - 0.5, c3, t));
    S.card(t, c4, T + 1, `<h3>Consequence</h3>Mass flow <b>1.41 → 1.60 kg/s</b><br>Throat <b>Ø 44.1 mm</b> · ox 1.25 + fuel 0.35 kg/s`, cardL(760, { width: '860px' }));
  },
  // ------------------------------------------------------------------ 5
  s05(S, t, T) {
    S.cam({ target: [0, 0, 200], dist: 1200, az: -100 + t * 3, el: 12, shift: -420 });
    S.chip(t, T, '04', 'What we found in the thesis');
    const rows = [['First', 'Ideal performance', '216.7 s → ~191 s real'], ['Second', 'N₂O injector undersized', '10 × Ø1.5 mm passes 0.56 kg/s, needs 1.10'],
      ['Third', 'Self-pressurised N₂O', 'flashes in the feed line, flow drifts'], ['Fourth', '33 % film → core near stoichiometric', 'hottest possible core gas'],
      ['Fifth', 'One central swirl element', 'cannot mix a 108 mm chamber'], ['sixth', 'Resonators tuned on core gas', 'the cavity gas is far cooler']];
    rows.forEach(([w, a, b], i) => S.card(t, S.cue('s05', w, 4 + i * 7), T + 1, `<div class="row"><div class="num">${i + 1}</div><div><b>${a}</b><div class="m">${b}</div></div></div>`, cardR(110 + i * 112, { padding: '10px 22px' })));
    S.card(t, S.cue('s05', 'To be fair', T - 8), T + 1, `<h3>Confirmed from the thesis</h3>Throat sizing · 1T frequency 6009 Hz (we get 5990 Hz with core gas)`, cardR(800, { padding: '12px 22px' }), 'card ok');
  },
  // ------------------------------------------------------------------ 6
  s06(S, t, T) {
    const u = t / T;
    S.show(['chamber']); S.section(lerp(120, 0, ss(0.5, 4, t)));
    const dive = ss(S.cue('s06', 'Inside the copper', T * 0.85) - 1, S.cue('s06', 'Inside the copper', T * 0.85) + 4, t);
    S.cam({ target: [0, 0, lerp(170, 72, dive)], dist: lerp(1050, 220, dive), az: lerp(-115, -95, u) + 10 * Math.sin(t * 0.2), el: lerp(10, 4, dive) });
    S.chip(t, T, '05', 'Chamber and nozzle');
    const c0 = S.cue('s06', 'throat is forty'), c1 = S.cue('s06', 'The converging'), c2 = S.cue('s06', 'At sea level'), c3 = S.cue('s06', 'A cone was');
    const end = S.cue('s06', 'Inside the copper', T) - 0.5;
    S.label(t, c0, end, [22, 0, 72], 'Throat <b>Ø 44 mm</b>', 300, 0);
    S.label(t, c0 + 2, end, [-54, 0, 230], 'Chamber <b>Ø 108 mm</b> · CR 6<div class="m">200 mm cylinder · L* ≈ 1.4 m</div>', -330, -60);
    S.label(t, c1, end, [-36, 0, 105], '30° convergent', -300, 20);
    S.label(t, c1 + 2, end, [41, 0, 2], '15° cone · ε 3.5<div class="m">exit Ø 82.5 mm</div>', 260, 30);
    S.card(t, c2, end, `<h3>Sea-level expansion</h3>Exit pressure <b>0.74 bar</b> — attached flow<br>Cone vs bell: <b>~1.5 % thrust</b>, far easier to make`, cardR(170, { width: '640px', left: '1180px' }));
    S.card(t, end, T + 1, `<h3>Regenerative cooling</h3><b>40 channels</b> · Ø1.2 → Ø1.0 (throat) → Ø1.3 mm<br>Hot wall <b>1.0–1.25 mm</b> of CuCrZr`, cardR(640, { width: '640px', left: '1180px' }));
  },
  // ------------------------------------------------------------------ 7
  s07(S, t, T) {
    const sw = S.cue('s07', 'We sized', T * 0.45);
    const one = ['main.asm#inserts[0]', 'main.asm#plugs[0]', 'main.asm#seals[0]'];
    if (t < sw) {
      S.show(one); S.section(lerp(20, 0, ss(1, 4, t)));
      const e = ss(1, 5, t) * (1 - ss(sw - 4, sw - 1, t));
      for (const b of S.bodies) { if (b.id === 'main.asm#plugs[0]') b.offset[2] += 18 * e; if (b.id === 'main.asm#seals[0]') b.offset[2] += 30 * e; }
      S.cam({ target: [0, 0, 356 + 8 * e], dist: 165, az: -90 + 20 * Math.sin(t * 0.3), el: 10, shift: -330 });
      S.label(t, S.cue('s07', 'three tangential'), sw, [0, 0, 336.3 + 20.5], '3 tangential ports <b>0.9 mm</b>', 220, -60);
      S.label(t, S.cue('s07', 'exits the'), sw, [0, 0, 336.3 + 0.5], 'orifice <b>Ø 1.36 mm</b>', 220, 40);
    } else {
      S.show(['faceplate', ...one]); S.section(0, ['faceplate', ...one]);
      S.spray(t, ss(sw, sw + 1.5, t), [0]);
      S.cam({ target: [0, 0, 318], dist: lerp(330, 270, ss(sw, T, t)), az: -90 + 18 * Math.sin(t * 0.25), el: 4, shift: -330 });
    }
    S.chip(t, T, '06', 'The ethanol swirl elements');
    S.card(t, S.cue('s07', 'Each element passes'), T + 1, `<h3>Per element (×7)</h3><b>43 g/s</b> · Cd <b>0.36</b> · ΔP <b>45 bar</b><br>Cone half-angle <b>~28°</b> (VOF-calibrated)<br>SMD <b>~24 µm</b>`, cardR(150, { width: '560px', left: '1270px' }));
    S.card(t, S.cue('s07', 'Every insert'), T + 1, `<h3>Sealing</h3>Bonded FKM washer · seal-welded back plug<br>Each insert water-flow tested`, cardR(470, { width: '560px', left: '1270px' }));
  },
  // ------------------------------------------------------------------ 8
  s08(S, t, T) {
    S.show(['faceplate', 'inserts']); S.jets(t, 1);
    S.cam({ target: [0, 0, 330], dist: 560, az: -90 + t * 3, el: -42, shift: -440 });
    S.chip(t, T, '07', 'Nitrous oxide and flash boiling');
    const d = S.data.chart.n2o; const c1 = S.cue('s08', 'The chart', 14); const p = ss(c1, c1 + 4, t);
    if (t > c1 - 0.5) S.chart([1000, 140, 840, 470], { title: 'N₂O flow, 42 × Ø1.05 mm, 58 bar / 20 °C inlet', x: [5, 45], y: [0, 3.5], xt: [5, 15, 25, 35, 45], yt: [0, 1, 2, 3], xl: 'chamber (downstream) pressure, bar', yl: 'mass flow (kg/s)',
      series: [{ x: d.p2, y: d.spi, color: '#8ea0b8', dash: [8, 6], label: 'incompressible (SPI)' }, { x: d.p2, y: d.hem, color: '#4fc3f7', dash: [3, 5], label: 'equilibrium (HEM)' }, { x: d.p2, y: d.dyer, color: '#d08850', label: 'Dyer (NHNE)' }],
      marks: [{ vx: 15, at: 0.3, text: 'Pc 15 bar' }] }, p, ss(c1 - 0.5, c1, t));
    S.card(t, S.cue('s08', 'Stored near'), c1, `<h3>Flash boiling</h3>Near saturation, N₂O starts to boil <b>inside the orifice</b><br>Dyer blends incompressible and equilibrium flow`, cardR(170, { width: '700px', left: '1120px' }));
    const c2 = S.cue('s08', 'supercharges'), c3 = S.cue('s08', 'forty two orifices');
    S.card(t, c2, c3, `<h3>Supercharged tank</h3>N₂ to <b>60 bar</b>, liquid at <b>20 °C</b> → subcooled <b>58 bar</b> at the injector`, cardR(630, { width: '820px', left: '1010px' }));
    S.card(t, c3, T + 1, `<h3>Sizing (Dyer)</h3><b>42 × Ø 1.05 mm</b> · 20° · L/D 6 · 3× the original area · ΔP <b>43 bar</b> ≈ 2.9 × Pc`, cardR(630, { width: '820px', left: '1010px' }));
  },
  // ------------------------------------------------------------------ 9
  s09(S, t, T) {
    const lp = S.cue('s09', 'The faceplate itself', T * 0.8);
    if (t < lp) {
      S.show(['faceplate', 'inserts', 'chamber']); S.section(0, ['chamber']);
      S.spray(t, ss(0.5, 3, t)); S.jets(t, ss(S.cue('s09', 'surrounded'), S.cue('s09', 'surrounded') + 2, t)); S.film(t, ss(S.cue('s09', 'Around the outside'), S.cue('s09', 'Around the outside') + 2, t));
      S.cam({ target: [0, 0, 305], dist: 680, az: -90 + 25 * Math.sin(t * 0.12), el: -26 });
    } else {
      S.show(['faceplate']); S.section(0);
      S.cam({ target: [0, 0, 350], dist: 400, az: -100 + (t - lp) * 6, el: 22, shift: -250 });
      S.card(t, lp, T + 1, `<h3>Laser powder bed fusion, 316L</h3>Fuel galleries and resonator cavities enclosed in the print — no plugs to leak`, cardR(700, { width: '700px' }));
    }
    S.chip(t, T, '08', 'Injector layout');
    S.card(t, S.cue('s09', 'Instead of one'), lp, `<h3>7 elements</h3>1 on axis + 6 on a <b>Ø 52 mm</b> ring`, cardL(170, { width: '520px' }));
    S.card(t, S.cue('s09', 'surrounded'), lp, `<h3>Like-impinging mix</h3>6 N₂O jets per element, <b>20° inward</b><br>cross the fuel sheet ~1 cm below the face`, cardL(360, { width: '520px' }));
    S.card(t, S.cue('s09', 'Around the outside'), lp, `<h3>Film cooling</h3><b>12 holes</b> · <b>15 %</b> of the fuel (was 33 %)<br>metered by one replaceable <b>Ø1.06 mm</b> jet`, cardR(170, { width: '560px', left: '1270px' }));
  },
  // ------------------------------------------------------------------ 10
  s10(S, t, T) {
    const w0 = S.cue('s10', 'Watch the wall', T * 0.5), nf = S.cue('s10', 'Without any', T * 0.8);
    const tau = 5 * ss(w0, w0 + 9, t); const cs = t > nf ? 0 : 2;
    S.show(['chamber']); S.section(0);
    const F = colorTemp(S, cs, t < w0 ? 5 : tau);
    S.cam({ target: [0, 0, 160], dist: 1000, az: -90 + 18 * Math.sin(t * 0.12), el: 6, shift: -400 });
    S.chip(t, T, '09', 'Regenerative cooling and heat transfer');
    const ch = S.cue('s10', 'we chained');
    const steps = ['Spray evaporation', 'Cantera equilibrium along z', 'Bartz h<sub>g</sub> + film gas', '2-D transient wall conduction', 'Real ethanol coolant'];
    S.card(t, ch, w0, steps.map((s, i) => `<div class="row"><div class="num">${i + 1}</div><div>${s}</div></div>`).join(''), cardR(170, { width: '600px', left: '1220px' }));
    S.card(t, S.cue('s10', 'Every gram'), ch, `<h3>Counter-flow jacket</h3>Fuel in at the nozzle exit, out at the injector<br>Throat channels Ø1.0 mm → <b>~15 m/s</b>`, cardR(170, { width: '600px', left: '1220px' }));
    if (t >= w0 - 0.5) {
      const zs = F.zs; S.chart([1120, 150, 740, 470], { title: `Hot-wall temperature · t = ${(t < w0 ? 5 : tau).toFixed(1)} s · ${cs === 0 ? 'no film credit' : 'film mixes over 50 mm'}`, x: [0, 330], y: [0, 450], xt: [0, 72, 150, 250, 330], yt: [0, 100, 200, 300, 400], xl: 'axial position z (mm)  ·  throat at 72', yl: '°C',
        series: [{ x: zs, y: F.prof, color: cs === 0 ? '#ff7043' : '#ffb74d' }] }, 1, ss(w0 - 0.5, w0, t));
      S.colorbar(1140, 680, 26, 180, 20, 420, ' °C', 'wall temperature', 'inf');
    }
    S.card(t, S.cue('s10', 'With our best'), nf, `<div class="big">≈ 280 °C</div>peak hot wall, best-estimate film<div class="m">CuCrZr softens near 500 °C</div>`, cardR(660, { width: '460px', left: '1370px' }), 'card ok');
    S.card(t, nf, T + 1, `<div class="big" style="color:#ff8a65">≈ 400 °C</div>with no film credit — coking risk<div class="m">first hot fires must measure the film</div>`, cardR(660, { width: '460px', left: '1370px' }), 'card warn');
  },
  // ------------------------------------------------------------------ 11
  s11(S, t, T) {
    const W = S.data.wall; const n = W.TWG0.values.length; const zs = W.TWG0.values.map((_, i) => 340 * i / (n - 1));
    const dT = W.TWG0.values.map((v, i) => v - W.TC0.values[i]);
    const fl = S.cue('s11', 'The flange joint', T * 0.8);
    if (t < fl) {
      S.show(['chamber']); S.section(0);
      S.colorChamber((x, y, z) => { const r = Math.hypot(x, y); const rin = interp1(zs, W.RW.values, clamp(z, 0, 340)); const d = r - rin;
        const v = interp1(zs, dT, clamp(z, 0, 340)) / 340; return S.cmap(S.INFERNO, d < 2.2 ? 0.08 + v * 0.88 : 0.12); });
      S.cam({ target: [0, 0, 140], dist: 980, az: -90 + 15 * Math.sin(t * 0.13), el: 6, shift: -400 });
      S.colorbar(1140, 680, 26, 180, 0, 340, ' K', 'hot wall − coolant (no film)', 'inf');
    } else {
      S.show(['chamber', 'faceplate', 'bolts']); S.glowGroup('bolts', 0.6 * (0.6 + 0.4 * Math.sin(t * 4)));
      S.cam({ target: [0, 0, 330], dist: 700, az: -60 + (t - fl) * 5, el: 30, shift: -400 });
    }
    S.chip(t, T, '10', 'Wall stress and fatigue');
    S.card(t, S.cue('s11', 'Pressure is not'), S.cue('s11', 'The real load'), `<h3>Pressure</h3>75 bar coolant outside · 15 bar gas inside<br>Safety factor <b>≥ 5.3</b> everywhere`, cardR(170, { width: '640px', left: '1200px' }), 'card ok');
    S.card(t, S.cue('s11', 'The real load'), S.cue('s11', 'Our estimate'), `<h3>Thermal stress at the throat</h3><b>448–645 MPa</b> vs yield <b>235–259 MPa</b><div class="m">liner yields a little each firing → low-cycle fatigue</div>`, cardR(170, { width: '640px', left: '1200px' }), 'card warn');
    const c3 = S.cue('s11', 'Our estimate');
    if (t > c3 - 0.5 && t < fl + 0.5) { const L = W.LIFE; const ex = L.values.map((_, i) => Math.exp(Math.log(L.axes[0][0]) + (Math.log(L.axes[0][1]) - Math.log(L.axes[0][0])) * i / (L.values.length - 1)) * 100);
      S.chart([1120, 150, 740, 470], { title: 'CuCrZr fatigue life (wall-stress tab)', x: [0.05, 3], y: [1, 1e8], logx: true, logy: true, xt: [0.1, 0.3, 1, 3], yt: [10, 1e3, 1e5, 1e7], xl: 'total strain range (%)', yl: 'cycles to crack',
        series: [{ x: ex, y: L.values.map(v => Math.pow(10, v)), color: '#d08850' }], marks: [{ hy: 300, at: 0.5, color: '#ff8a65', text: '~300 firings (no film)', tx: 0.9, dy: 26 }, { hy: 780, at: 0.7, color: '#81c784', text: '~780 (film)', tx: 0.9, dy: -10 }] },
        ss(c3, c3 + 3, t), ss(c3 - 0.5, c3, t) * (1 - ss(fl, fl + 0.5, t))); }
    S.card(t, fl, T + 1, `<h3>Injector flange</h3><b>16 × M8 A4-80</b> in helical inserts<br>clamp <b>~220 kN</b> vs <b>~60 kN</b> at MEOP<br>margin <b>~4</b> (3.0 with a 30 bar hard start)`, cardR(170, { width: '640px', left: '1200px' }));
  },
  // ------------------------------------------------------------------ 12
  s12(S, t, T) {
    const cL = S.cue('s12', 'first longitudinal', T * 0.25), cT = S.cue('s12', 'first tangential', T * 0.35), cR = S.cue('s12', 'The new faceplate', T * 0.6), cO = S.cue('s12', 'The original design', T * 0.5);
    const w = t * 2 * Math.PI * 0.9; const zt = 72, zf = 336;
    if (t < cR) {
      S.show(['chamber']); S.section(0); S.fade(['chamber'], 0.25);
      const tang = t > cT - 0.5;
      const ax = z => z > zt ? 1 : Math.max(0, 1 - (zt - z) / 40);
      if (!tang) S.gasColor((x, y, z) => { const p = Math.cos(Math.PI * (zf - Math.max(z, zt)) / (zf - zt)) * Math.sin(w) * (z > zt ? 1 : 0.7); return S.cmap(S.DIVERG, 0.5 + 0.48 * p * ss(cL - 1, cL, t)); });
      else { S.gasColor((x, y, z) => { const r = Math.hypot(x, y), th = Math.atan2(y, x); const p = S.besselJ1(1.8412 * r / 54) / 0.5819 * Math.cos(th - w) * ax(z); return S.cmap(S.DIVERG, 0.5 + 0.48 * p); }, 0.35); S.X.gas.material.depthWrite = false; }
      if (tang) S.discColor(250, (x, y) => { const r = Math.hypot(x, y), th = Math.atan2(y, x); const p = S.besselJ1(1.8412 * r / 54) / 0.5819 * Math.cos(th - w); return S.cmap(S.DIVERG, 0.5 + 0.48 * p); });
      S.cam({ target: [0, 0, 190], dist: 1050, az: -90 + 25 * Math.sin(t * 0.1), el: tang ? 28 : 8, shift: -380 });
      S.colorbar(1140, 700, 26, 160, '−p′', '+p′', '', 'acoustic pressure', 'div');
    } else {
      S.show(['faceplate']); S.X.res.visible = true; S.X.res.children.forEach((m, k) => m.material.opacity = 0.5 + 0.45 * Math.sin(t * 5 + k));
      S.cam({ target: [0, 0, 336], dist: 480, az: -90 + (t - cR) * 5, el: -55, shift: -380 });
    }
    S.chip(t, T, '11', 'Combustion acoustics');
    S.card(t, cL, cO, `<h3>Chamber modes (real contour + temperature)</h3>1L <b>2.14 kHz</b> · 1T <b>5.03 kHz</b><br>2T 7.77 kHz · 1R 9.60 kHz`, cardR(170, { width: '640px', left: '1200px' }));
    const cD = S.cue('s12', 'Crocco', T * 0.8);
    if (t > cO - 0.5) S.chart([1120, 150, 740, 440], { title: 'Resonator damping of the 1T mode', x: [0, 3], y: [0, 1600], yt: [0, 400, 800, 1200, 1600], xl: '', yl: 'damping rate (1/s)', reveal: false,
      bars: [{ x: 0.8, w: 0.9, y: 75, color: '#8ea0b8', label: '≈75', cat: 'thesis: 6 kHz, 0.5 % open' }, { x: 2.1, w: 0.9, y: 1450, color: '#4fc3f7', label: '≈1450', cat: 'v2: 12 tuned, 6.6 % open', delay: 0.3 }] }, ss(cR, cR + 3, t), ss(cO - 0.5, cO, t));
    S.card(t, cD, T + 1, `<h3>Stability (n-τ model + Rayleigh)</h3>1T net growth <b>−1426 /s</b> at n = 1 → damped for n ≲ 1.5<br>Chugging margin <b>5.8×</b><div class="m">confirm with a ≥ 20 kHz Pc transducer</div>`, cardR(640, { width: '640px', left: '1200px' }), 'card ok');
  },
  // ------------------------------------------------------------------ 13
  s13(S, t, T) {
    const sq = S.cue('s13', 'So the start sequence', T * 0.55); const sd = S.cue('s13', 'On shutdown', T * 0.9);
    S.show(['chamber', 'faceplate', 'inserts']); S.section(0, ['chamber', 'faceplate', 'inserts']);
    // sequence time tau (s) from -0.6 to 0.8 over [sq, sd]
    const tau = t < sq ? -1 : lerp(-0.6, 0.8, clamp((t - sq) / (sd - sq)));
    const torch = t < sq ? 0 : (tau > -0.5 && tau < 0.6 ? 1 : 0);
    const fuel = tau >= 0 ? 1 : 0, ox = tau >= 0.06 ? 1 : 0; const lit = ss(0.06, 0.3, tau);
    if (t < sq) { S.X.recirc.visible = t > S.cue('s13', 'recirculates') - 0.5; S.X.recirc.material.opacity = 0.35 + 0.1 * Math.sin(t * 3); S.spray(t, 0.6); S.jets(t, 0.6); }
    else { if (torch) S.torch(t, 1); if (fuel) S.spray(t, ss(0, 0.05, tau)); if (ox) S.jets(t, ss(0.06, 0.1, tau)); if (lit > 0) { S.X.glow.visible = true; S.X.glow.material.opacity = 0.18 * lit; S.plume(t, lit * 0.9); } }
    S.cam({ target: [0, 0, t < sq ? 290 : lerp(290, 200, ss(sq + 6, sd, t))], dist: t < sq ? 520 : lerp(520, 900, ss(sq + 6, sd, t)), az: -90 + 20 * Math.sin(t * 0.12), el: 6, shift: -380 });
    S.chip(t, T, '12', 'Ignition and start-up');
    S.card(t, S.cue('s13', 'recirculates'), sq, `<h3>Recirculation zone (PSR)</h3>residence <b>0.75 ms</b> vs blow-out <b>3.2 µs</b><br><b>236×</b> margin → self-sustaining once lit<div class="m">San Diego mechanism + N chemistry</div>`, cardR(170, { width: '660px', left: '1180px' }), 'card ok');
    const cc = S.cue('s13', 'Cold propellants', T * 0.4);
    if (t > cc - 0.5 && t < sq + 0.5) { const I = S.data.ign; S.chart([1120, 420, 740, 420], { title: 'Autoignition delay, 15 bar', x: [800, 1800], y: [1e-6, 1], logy: true, xt: [800, 1000, 1200, 1400, 1600, 1800], yt: [1e-6, 1e-4, 1e-2, 1], xl: 'gas temperature (K)', yl: 'delay (s)',
      series: [{ x: I.Ts, y: I['tau_ign_P15_phi1.5'], color: '#d08850', label: 'φ 1.5' }, { x: I.Ts, y: I.tau_ign_P15_phi1, color: '#4fc3f7', label: 'φ 1.0', dash: [6, 5] }] }, ss(cc, cc + 3, t), ss(cc - 0.5, cc, t) * (1 - ss(sq, sq + 0.5, t))); }
    S.card(t, S.cue('s13', 'four and a half grams'), sq, `<h3>Hard-start limit</h3><b>4.6 g</b> unburnt ≈ <b>2.8 ms</b> of flow`, cardL(760, { width: '520px' }), 'card warn');
    if (t > sq - 0.5) { // timeline
      const evs = [[-0.5, 'torch on'], [-0.2, 'torch proven'], [0, 'fuel'], [0.06, 'N₂O'], [0.3, 'Pc > 7.5 bar?'], [0.6, 'igniter off']];
      const x0 = 1110, x1 = 1830, y = 260; const fx = v => x0 + (v + 0.6) / 1.4 * (x1 - x0); const op = ss(sq - 0.5, sq, t);
      let s = `<g opacity="${op}"><rect x="${x0 - 30}" y="${y - 110}" width="${x1 - x0 + 60}" height="360" rx="14" fill="rgba(14,24,44,.86)" stroke="rgba(208,136,80,.45)"/>
        <text x="${x0}" y="${y - 70}" fill="#d08850" font-size="24" font-weight="600">Start sequence</text>
        <line x1="${x0}" y1="${y}" x2="${x1}" y2="${y}" stroke="#8ea0b8" stroke-width="3"/>`;
      evs.forEach(([v, l], i) => { const on = tau >= v; s += `<circle cx="${fx(v)}" cy="${y}" r="9" fill="${on ? '#ffb74d' : '#26324a'}" stroke="#ffb74d" stroke-width="2"/>
        <text x="${fx(v)}" y="${y + (i % 2 ? 50 : -24)}" fill="${on ? '#fff' : '#8ea0b8'}" font-size="19" text-anchor="middle">${l}</text>
        <text x="${fx(v)}" y="${y + (i % 2 ? 76 : -48) + (i % 2 ? 0 : 0)}" fill="#8ea0b8" font-size="16" text-anchor="middle">${v === 0 ? 'T0' : (v > 0 ? 'T+' : 'T−') + Math.abs(v * 1000) + ' ms'}</text>`; });
      if (tau > -0.6) s += `<line x1="${fx(tau)}" y1="${y - 30}" x2="${fx(tau)}" y2="${y + 30}" stroke="#fff" stroke-width="3"/>`;
      s += `<text x="${x0}" y="${y + 150}" fill="#c5d0de" font-size="19">No Pc by T+0.3 s → close both valves, N₂ purge</text>
        <text x="${x0}" y="${y + 180}" fill="#c5d0de" font-size="19">Shutdown: fuel first, N₂O +0.1 s, purge 2 s</text></g>`;
      S.svg(s);
    }
  },
  // ------------------------------------------------------------------ 14
  s14(S, t, T) {
    S.explode(0.6 * ss(0, 3, t));
    S.cam({ target: [0, 0, 330], dist: 1500, az: -70 + t * 3, el: 14, shift: -400 });
    const hl = [['bonded washer', 'seals'], ['back plug', 'plugs'], ['two O-rings', 'dome'], ['thrust lugs', 'chamber'], ['dome screws', 'dome_screws'], ['sixteen M8', 'bolts'], ['igniter was moved', 'chamber'], ['modelling bug', 'chamber']];
    const cues = hl.map(([w]) => S.cue('s14', w, -1));
    hl.forEach(([w, g], i) => { const c = cues[i]; if (c < 0) return; const nx = cues.slice(i + 1).find(x => x > c) ?? T; const a = ss(c, c + 0.6, t) * (1 - ss(nx, nx + 0.6, t)); if (a > 0) S.glowGroup(g, a * 0.8, 0xffa040); });
    S.chip(t, T, '13', 'Safety review fixes');
    const rows = [['bonded washer', 'Bonded seal + seal-welded back plug at every insert'], ['two O-rings', 'Dome: double O-ring with a vent between'], ['thrust lugs', '4 thrust lugs — thrust never through the N₂O fitting'],
      ['dome screws', '12 × M8 dome screws · 16 × M8 flange bolts'], ['spot faces', 'Spot faces on every port · igniter at the face'], ['modelling bug', 'Bosses no longer fill cooling channels']];
    rows.forEach(([w, h], i) => S.card(t, S.cue('s14', w, 4 + i * 6), T + 1, `<div class="row"><div class="num">${i + 1}</div><div>${h}</div></div>`, cardR(130 + i * 110, { padding: '12px 22px' })));
  },
  // ------------------------------------------------------------------ 15
  s15(S, t, T) {
    const cue = w => S.cue('s15', w, -1);
    const cs = [['single part', 'chamber'], ['faceplate is printed', 'faceplate'], ['swirl inserts are turned', 'inserts'], ['oxygen-cleaned', 'dome'], ['pressure tests', 'bolts']].map(([w, g]) => [cue(w), g]);
    const groupT = { chamber: cs[0][0], faceplate: cs[1][0], inserts: cs[2][0], plugs: cs[2][0] + 3, seals: cs[2][0] + 5, dome: cs[3][0], dome_screws: cs[3][0] + 3, bolts: cs[4][0] };
    const per = {}; const vis = [];
    for (const g of ALL) { const t0 = groupT[g] < 0 ? 0 : groupT[g]; if (t >= t0 - 0.2) vis.push(g); per[g] = 1 - ss(t0 + 0.5, t0 + 3.5, t); }
    per.chamber = 0; S.show(vis); S.explode(0, Object.fromEntries(Object.entries(per).map(([k, v]) => [k, v * 1.1])));
    for (const b of S.bodies) if (b.grp === 'inserts' || b.grp === 'plugs') b.rot = per[b.grp] * 12;
    const u = t / T; S.cam({ target: [0, 0, 260], dist: 1500, az: -60 + t * 3.5, el: 16, shift: -400 });
    S.chip(t, T, '14', 'How to build it');
    const steps = [[cs[0][0], 'Chamber: LPBF CuCrZr, one piece', 'depowder · borescope · age · flow-test channels · finish-machine'],
      [cs[1][0], 'Faceplate: LPBF 316L', 'finish-machine faces, EDM N₂O orifices'],
      [cs[2][0], 'Dome & swirl inserts: turned 316L', 'make 10 inserts, flow-test all, keep the best 7'],
      [cs[3][0], 'Oxygen-clean all N₂O-wetted parts', 'assemble with PFPE grease only'],
      [cs[4][0], 'Water proof tests, behind a barrier', 'each part 1.5 × MEOP → injector on its screws → assembled engine → full-pressure cold flow']];
    steps.forEach(([c, a, b], i) => S.card(t, c < 0 ? 3 + i * 8 : c, T + 1, `<div class="row"><div class="num">${i + 1}</div><div><b>${a}</b><div class="m">${b}</div></div></div>`, cardR(120 + i * 140, { padding: '12px 22px' })));
  },
  // ------------------------------------------------------------------ 16
  s16(S, t, T) {
    const f0 = S.cue('s16', 'During the five', T * 0.3);
    S.X.stand.visible = true;
    const burn = t - f0; const amp = burn < 0 ? 0 : ss(0, 0.4, burn) * (1 - ss(T - 4, T - 2, t));
    S.plume(t, amp, 1.5); if (amp > 0.01) { S.X.glow.visible = true; S.X.glow.material.opacity = 0.25 * amp; }
    S.cam({ target: [0, 130, -200], dist: lerp(3000, 2500, t / T), az: -75 + t * 1.2, el: 10, shift: -330 });
    S.chip(t, T, '15', 'On the test stand');
    S.card(t, 1, T + 1, `<h3>Stand</h3>Hung from <b>4 thrust lugs</b> on a load cell, nozzle down<br>Fuel in at <b>±X</b> near the exit · N₂O in at the dome`, cardR(140, { width: '640px', left: '1200px' }));
    S.card(t, f0, T + 1, `<h3>5 s burn (predicted)</h3><b>3.0 kN</b> · <b>1.60 kg/s</b><br><b>6.2 kg</b> N₂O + <b>1.8 kg</b> fuel`, cardR(380, { width: '640px', left: '1200px' }));
    S.card(t, S.cue('s16', 'Instrumentation', T * 0.6), T + 1, `<h3>Instrumentation</h3>Pc · jacket-outlet TC (abort > <b>430 K</b>)<br>manifold pressures · ≥ 20 kHz Pc for acoustics`, cardR(600, { width: '640px', left: '1200px' }));
  },
  // ------------------------------------------------------------------ 17
  s17(S, t, T) {
    S.show(['chamber']); S.section(0); colorTemp(S, 0, 5);
    S.cam({ target: [0, 0, 170], dist: 1150, az: -90 + 20 * Math.sin(t * 0.1), el: 8, shift: 420 });
    S.chip(t, T, '16', 'Open risks');
    const rows = [['First', 'Hot fuel may flash in the swirl elements', 'hot-fuel insert flow tests · 430 K redline'], ['Second', 'Film effectiveness and η<sub>c*</sub> are estimates', 'calibrate on the first firings'],
      ['Third', 'Combustion response unknown', 'measure with a high-speed Pc transducer'], ['fourth', '13 kg engine', 'first a heavily instrumented test article']];
    rows.forEach(([w, a, b], i) => S.card(t, S.cue('s17', w, 4 + i * 8), T + 1, `<div class="row"><div class="num">${i + 1}</div><div><b>${a}</b><div class="m">${b}</div></div></div>`, cardL(160 + i * 150, { width: '680px', padding: '12px 22px' }), 'card warn'));
  },
  // ------------------------------------------------------------------ 18
  s18(S, t, T) {
    const pr = S.cue('s18', 'Please remember', T * 0.4); const th = S.cue('s18', 'Thanks for watching', T - 3);
    turntable(S, t, { target: [0, 0, lerp(190, 30, ss(pr - 1, pr + 1, t))], dist: lerp(1250, 1700, ss(pr - 1, pr + 1, t)), az: -50 + t * 5, shift: lerp(-380, 0, ss(pr - 1, pr + 1, t)) });
    S.chip(t, T, '17', 'Summary');
    S.card(t, 1, pr - 0.5, `<h3>NOELLE v2</h3>Thesis corrected · injector, chamber, nozzle redesigned<br>Heat transfer · stress · acoustics · ignition<br>Step-by-step build and test plan`, cardR(200, { width: '640px', left: '1200px' }));
    S.card(t, pr, T + 2, `<div style="font-size:40px;font-weight:800;color:#ff8a65">Never hot-fired</div>
      <div style="margin-top:10px">This is a design study. Nothing here has been built or fired.</div>
      <div style="margin-top:10px"><b>A qualified propulsion engineer must review the design before any build or firing</b>, and every test must follow proper range-safety procedures.</div>`, { left: '460px', top: '560px', width: '1000px', padding: '28px 36px' }, 'card warn');
    S.card(t, th, T + 2, `<div style="font-size:30px;font-weight:700">Thanks for watching</div><div class="m">Project NOELLE · based on Ceotto &amp; Tavares (USP, 2020)</div>`, { left: '1250px', top: '150px', width: '560px', textAlign: 'center' });
  },
};
