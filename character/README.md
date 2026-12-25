# Painterly figure

An original, stylized young woman in a painterly, hand-sculpted style, standing in an A-pose (about 1.63 m).

| File | What it is |
| --- | --- |
| `character.glb` | The model: separate named parts, colour painted into vertex colours, about 724k triangles (20 MB) |
| `sculpt.py` | Rebuilds the model from scratch. Shapes, colours and proportions are all edited here |
| `index.html` | Turntable viewer (paint, clay and outline modes) |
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
