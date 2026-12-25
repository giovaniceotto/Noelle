"""Joins rendered chapter clips + narration into the final video with burned-in subtitles,
and writes a contact sheet.  Usage: python3 assemble.py WORK OUTDIR"""
import json, os, subprocess, sys, wave
import numpy as np

work, outdir = sys.argv[1], sys.argv[2]
FPS = 30
os.makedirs(outdir, exist_ok=True)
meta = json.load(open(f'{work}/audio/narration.json'))


def probe_frames(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0', '-show_entries',
                        'stream=nb_read_packets', '-of', 'csv=p=0', p], capture_output=True, text=True, check=True)
    return int(r.stdout.strip())


def chunks(s, e, txt, limit=130):
    """Split a long sentence into caption pieces of <= limit chars (two lines), timed by length."""
    words, parts, cur = txt.split(), [], ''
    n_parts = max(1, -(-len(txt) // limit))
    target = len(txt) / n_parts
    for w_ in words:
        if cur and len(cur) + len(w_) + 1 > target + 12 and len(parts) < n_parts - 1:
            parts.append(cur); cur = w_
        else:
            cur = (cur + ' ' + w_).strip()
    parts.append(cur)
    out, t, total = [], s, sum(len(x) for x in parts)
    for x in parts:
        d = (e - s) * len(x) / total
        out.append((t, t + d - (0.05 if x is not parts[-1] else 0), x)); t += d
    return out


pcm, t0, events, lst = [], 0.0, [], []
for m in meta:
    clip = f'{work}/clips/{m["id"]}.mp4'
    n = probe_frames(clip); dur = n / FPS
    with wave.open(f'{work}/audio/{m["id"]}.wav') as w:
        rate = w.getframerate(); a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    ns = int(round(dur * rate))
    a = np.concatenate([a, np.zeros(max(0, ns - len(a)), np.int16)])[:ns]
    pcm.append(a)
    for s, e, txt in m['subs']:
        for cs, ce, ct in chunks(s, e, txt):
            events.append((t0 + cs, t0 + ce, ct))
    lst.append(f"file '{os.path.abspath(clip)}'")
    t0 += dur
audio = np.concatenate(pcm)
with wave.open(f'{work}/narration_full.wav', 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(audio.tobytes())
open(f'{work}/clips.txt', 'w').write('\n'.join(lst) + '\n')


def ts(x):
    h = int(x // 3600); m = int(x % 3600 // 60); s = x % 60
    return f'{h}:{m:02d}:{s:05.2f}'


def wrap(txt, n=70):
    words, lines, cur = txt.split(), [], ''
    for w_ in words:
        if len(cur) + len(w_) + 1 > n and cur:
            lines.append(cur); cur = w_
        else:
            cur = (cur + ' ' + w_).strip()
    lines.append(cur)
    if len(lines) > 2:  # rebalance into two lines
        half = len(txt) // 2; cut = txt.rfind(' ', 0, half + 10)
        lines = [txt[:cut], txt[cut + 1:]]
    return r'\N'.join(lines)


ass = ['[Script Info]', 'ScriptType: v4.00+', 'PlayResX: 1920', 'PlayResY: 1080', '',
       '[V4+ Styles]',
       'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
       'Style: Sub,Inter,38,&H00FFFFFF,&H00FFFFFF,&H00000000,&H9A0B0F18,0,0,0,0,100,100,0,0,3,10,0,2,200,200,46,1',
       '', '[Events]', 'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text']
srt = []
for i, (s, e, txt) in enumerate(events):
    ass.append(f'Dialogue: 0,{ts(s)},{ts(e + 0.12)},Sub,,0,0,0,,{wrap(txt)}')
    f = lambda x: f'{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{int(x % 60):02d},{int(round(x % 1 * 1000)) % 1000:03d}'
    srt.append(f'{i + 1}\n{f(s)} --> {f(e + 0.15)}\n{txt}\n')
open(f'{work}/subs.ass', 'w').write('\n'.join(ass) + '\n')
open(f'{outdir}/noelle_explainer.srt', 'w').write('\n'.join(srt))

final = f'{outdir}/noelle_explainer_1080p.mp4'
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', f'{work}/clips.txt',
                '-i', f'{work}/narration_full.wav', '-vf', f"ass={work}/subs.ass", '-c:v', 'libx264', '-preset', 'medium',
                '-crf', '21', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '160k', '-ar', '44100', '-movflags', '+faststart',
                '-metadata', 'title=NOELLE v2 - N2O/ethanol rocket engine explainer', final], check=True)
size = os.path.getsize(final) / 1e6
print('final', final, f'{size:.0f} MB', f'{t0 / 60:.2f} min')
if size > 400:
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', final, '-vf', 'scale=1280:720', '-c:v', 'libx264', '-crf', '23',
                    '-preset', 'medium', '-c:a', 'copy', '-movflags', '+faststart', f'{outdir}/noelle_explainer_720p.mp4'], check=True)
# contact sheet: one frame per chapter at 60 % of its length
tiles, t = [], 0.0
os.makedirs(f'{work}/sheet', exist_ok=True)
for i, m in enumerate(meta):
    n = probe_frames(f'{work}/clips/{m["id"]}.mp4'); d = n / FPS
    p = f'{work}/sheet/{i:02d}.jpg'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{t + 0.6 * d:.2f}', '-i', final, '-frames:v', '1', '-vf', 'scale=640:360', p], check=True)
    tiles.append(p); t += d
args = sum([['-i', p] for p in tiles], [])
n = len(tiles); cols = 3; rows = (n + cols - 1) // cols
layout = '|'.join(f'{(k % cols) * 640}_{(k // cols) * 360}' for k in range(n))
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *args, '-filter_complex', f'xstack=inputs={n}:layout={layout}:fill=black',
                '-frames:v', '1', f'{outdir}/contact_sheet.jpg'], check=True)
print('sheet', f'{outdir}/contact_sheet.jpg')
