# Painterly figure

An original semi-real woman in a painterly, hand-sculpted style, standing in an A-pose (about 1.73 m).

| File | What it is |
| --- | --- |
| `character.glb` | The model: separate named parts, colour painted into vertex colours, about 427k triangles |
| `sculpt.py` | Rebuilds the model from scratch. Shapes, colours and proportions are all edited here |
| `index.html` | Turntable viewer (paint, clay and outline modes) |
| `renders/` | Turnaround sheet and face close-up |

Rebuild:

```bash
pip install numpy scikit-image scipy fast-simplification
python sculpt.py
```

View locally with `python -m http.server`, then open the address it prints.

Not yet done: no skeleton or facial rig, no UVs or texture maps, and the topology is not retopologised for animation.
