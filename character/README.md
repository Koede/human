# Painterly figure

An original, stylized young woman in a painterly, hand-sculpted style, standing in an A-pose (about 1.64 m).

| File | What it is |
| --- | --- |
| `character.glb` | The model: separate named parts, colour painted into vertex colours, about 491k triangles |
| `sculpt.py` | Rebuilds the model from scratch. Shapes, colours and proportions are all edited here |
| `index.html` | Turntable viewer (paint, clay and outline modes) |
| `renders/` | Turnaround sheet, face close-up and face options |

Rebuild:

```bash
pip install numpy scikit-image scipy fast-simplification
python sculpt.py
```

Face options (see `renders/face_options.png`): A Sweet is the default, B Doll, C Cool, D Cheeky. Build another one with:

```bash
FACE=C OUT=face_c.glb python sculpt.py
```

View locally with `python -m http.server`, then open the address it prints.

Not yet done: no skeleton or facial rig, no UVs or texture maps, and the topology is not retopologised for animation.
