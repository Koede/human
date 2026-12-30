# Anime figure

An original young woman in a cel-shaded anime style, standing in an A-pose (about 1.63 m).

The model holds flat vertex colours and softened shading normals. The cel shading and ink outlines are drawn by `index.html`; another tool needs its own toon shader to get the same look. The earlier painterly, hand-sculpted version is in git at commit `c4224d9`.

| File | What it is |
| --- | --- |
| `character.glb` | The model: separate named parts, colour stored as vertex colours, about 839k triangles (21 MB) |
| `sculpt.py` | Rebuilds the model from scratch. Shapes, colours and proportions are all edited here |
| `index.html` | Turntable viewer (cel shading with outlines, soft light and clay modes) |
| `renders/` | Turnaround sheet, face close-up and face options |

Rebuild:

```bash
pip install numpy scikit-image scipy fast-simplification
python sculpt.py
```

Face options (see `renders/face_options.png`): C Cool is the default, A Sweet, B Doll, D Cheeky. Build another one with:

```bash
FACE=A OUT=face_a.glb python sculpt.py
```

View locally with `python -m http.server`, then open the address it prints.

Not yet done: no skeleton or facial rig, no UVs or texture maps, and the topology is not retopologised for animation.
