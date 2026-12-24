# NOELLE v2 explainer video

A ~15-minute narrated explainer of the NOELLE v2 engine, rendered from the 3D Builds design
(per-part meshes exported from the artifact) and the simulation tables in `EngineDesign/`.

Outputs (not tracked in git, rebuild them with `src/build.sh`):

- `noelle_explainer_1080p.mp4` – 1920×1080, 30 fps, H.264 + AAC, subtitles burned in
- `noelle_explainer.srt` – the same subtitles as a sidecar file
- `contact_sheet.jpg` – one frame from each chapter

Sources (`src/`):

| file | what it does |
|---|---|
| `script.py` | narration text, one entry per chapter |
| `narrate.py` | offline TTS (piper) per sentence → chapter WAVs + subtitle timings |
| `chart_data.py` | Isp-vs-O/F sweep and N₂O orifice models, reusing `noelle_engine_v2.py` |
| `stage.html`, `stage.js` | three.js stage: CAD bodies, section cuts, colour maps, sprays, plume, overlays |
| `segments.js` | the shot list: what each chapter shows, cued to the narration |
| `render.mjs` | headless Chromium renders each chapter frame by frame into H.264 clips |
| `assemble.py` | joins clips + narration, burns subtitles, writes the contact sheet |
| `build.sh` | runs everything |

Sprays, jets, the torch and the plume are illustrations, not CFD. The temperature, wall-stress,
acoustic and ignition visuals are driven by the tables the analysis scripts produce.

The video says it plainly and so does this file: the engine has never been built or hot-fired, and a
qualified propulsion engineer must review the design before any build or firing.
