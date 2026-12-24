// Renders chapters of the NOELLE explainer to H.264 clips (no audio) or stills.
// node render.mjs WORK seg[,seg...] [--stills u1,u2,...] [--fps 30]
//   WORK holds built.json, data.json, narration (audio/narration.json), node_modules/three
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { chromium } = require('/opt/node-tools/node_modules/playwright');

const WORK = path.resolve(process.argv[2]);
const SEGS = process.argv[3].split(',');
const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const FPS = +arg('--fps', 30); const stills = arg('--stills', null);
const SRC = path.dirname(new URL(import.meta.url).pathname);
const narr = JSON.parse(fs.readFileSync(path.join(WORK, 'audio/narration.json')));

const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.html': 'text/html', '.json': 'application/json' };
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  let f;
  if (u === '/' || u === '/stage.html') f = path.join(SRC, 'stage.html');
  else if (u.startsWith('/src/')) f = path.join(SRC, u.slice(5));
  else if (u.startsWith('/three/')) f = path.join(WORK, 'node_modules/three', u.slice(7));
  else if (u === '/built.json' || u === '/data.json') f = path.join(WORK, u.slice(1));
  if (!f || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'Content-Type': types[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(res);
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
page.on('pageerror', e => console.error('PAGEERR', e.message));
page.on('console', m => { if (m.type() === 'error') console.error('CONSOLE', m.text()); });
await page.goto(`http://127.0.0.1:${port}/stage.html`);
await page.waitForFunction(() => window.STAGE_READY || window.STAGE_ERR, null, { timeout: 120000 });
const err = await page.evaluate(() => window.STAGE_ERR); if (err) { console.error(err); process.exit(1); }
await page.evaluate(() => document.fonts.ready);

for (const seg of SEGS) {
  const T = narr.find(m => m.id === seg).dur;
  if (stills) {
    for (const u of stills.split(',').map(Number)) {
      await page.evaluate(([s, t, T]) => window.STAGE.frame(s, t, T), [seg, u * T, T]);
      await page.screenshot({ path: path.join(WORK, 'stills', `${seg}_${String(Math.round(u * 100)).padStart(3, '0')}.jpg`), type: 'jpeg', quality: 85 });
    }
    console.log('stills', seg); continue;
  }
  const N = Math.round(T * FPS);
  const out = path.join(WORK, 'clips', `${seg}.mp4`);
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-',
    '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', String(FPS), out], { stdio: ['pipe', 'inherit', 'inherit'] });
  const t0 = Date.now();
  for (let i = 0; i < N; i++) {
    await page.evaluate(([s, t, T]) => window.STAGE.frame(s, t, T), [seg, i / FPS, T]);
    const buf = await page.screenshot({ type: 'jpeg', quality: 92 });
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
    if (i % 300 === 0) console.log(seg, i, '/', N, ((Date.now() - t0) / (i + 1)).toFixed(0), 'ms/frame');
  }
  ff.stdin.end(); await new Promise(r => ff.on('close', r));
  console.log('done', seg, N, 'frames', ((Date.now() - t0) / 1000).toFixed(0), 's');
}
await browser.close(); server.close();
