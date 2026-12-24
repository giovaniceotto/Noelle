"""TTS narration per segment (piper, offline) + sentence-level subtitle timings.
Usage: python3 narrate.py OUTDIR VOICE.onnx"""
import json, os, re, subprocess, sys, wave
import numpy as np
from script import SEGMENTS

out, voice = sys.argv[1], sys.argv[2]
ONLY = set(sys.argv[3:])  # optional: re-voice only these segment ids
os.makedirs(out, exist_ok=True)
RATE = 22050
GAP = 0.28      # silence between sentences
LEAD, TAIL = 0.6, 0.9


def tts(text, path):
    subprocess.run([sys.executable, '-m', 'piper', '-m', voice, '-f', path, '--length-scale', '0.94'],
                   input=text.encode(), check=True, capture_output=True)
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16), w.getframerate()


old = {m['id']: m for m in json.load(open(f'{out}/narration.json'))} if ONLY else {}
meta = []
for sid, title, text in SEGMENTS:
    if ONLY and sid not in ONLY:
        meta.append(old[sid]); continue
    text = ' '.join(text.split())
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    pcm = [np.zeros(int(LEAD * RATE), np.int16)]
    t = LEAD
    subs = []
    for i, s in enumerate(sents):
        a, r = tts(s, f'{out}/_tmp.wav')
        assert r == RATE, r
        # trim piper's own leading/trailing silence
        nz = np.where(np.abs(a) > 300)[0]
        if len(nz):
            a = a[max(nz[0] - 400, 0): nz[-1] + 1200]
        d = len(a) / RATE
        subs.append((round(t, 3), round(t + d, 3), s))
        pcm += [a, np.zeros(int(GAP * RATE), np.int16)]
        t += d + GAP
    pcm.append(np.zeros(int(TAIL * RATE), np.int16))
    allpcm = np.concatenate(pcm)
    with wave.open(f'{out}/{sid}.wav', 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(allpcm.tobytes())
    dur = len(allpcm) / RATE
    meta.append(dict(id=sid, title=title, dur=round(dur, 3), subs=subs))
    print(sid, f'{dur:.1f}s', flush=True)
os.remove(f'{out}/_tmp.wav')
json.dump(meta, open(f'{out}/narration.json', 'w'), indent=1)
print('total', sum(m['dur'] for m in meta) / 60, 'min')
