# Using the GenerationFill node

## Adding the node

**Nodes menu → GenerationFill** (registered at Nuke startup by the installer). The node is a self-contained Group with its own internal Read/Write/Colorspace plumbing — connect it anywhere in your tree.

## Inputs

| Input | What to connect | Notes |
|---|---|---|
| 0 — plate | Read of a still, EXR sequence, or Movie/clip — or any upstream node (Grade, Reformat, …) | The node renders the **current timeline frame** of the incoming stream, so upstream grades bake in. |
| 1 — matte | Roto / RotoPaint / any node carrying an alpha | Contract: 0–1 grayscale (the engine reads channel 0), binarised at 0.5, same pixel dimensions as the plate. A mismatched-resolution matte is resized by the node's internal Reformat (`to box`). |

## Knobs

| Knob | Default | Notes |
|---|---|---|
| Prompt | (woodland example) | **Describe the scene that should appear in the masked area.** The model performs an anchored edit: a concrete target-scene caption repaints the subject away; a vague instruction ("fix this") leaves it. |
| Colour space | aces | `aces` → result written as true ACES2065-1 (displayed via aces_interchange). `scene-linear` → result shares the plate's own space. |
| Steps | 5 | Distilled model — 5 steps is the validated sweet spot (range 1–20). |
| Seed | random | Same seed + prompt = reproducible result. **Randomise seed** rerolls. |
| Output folder | `<repo>/outputs` | Result EXR is written here as `genfill_<colorspace>_<stamp>.exr`. |

## Buttons + indicators

- **Generate** — renders the plate frame, writes the matte, runs the engine with a real progress bar (per denoise step), then loads the result and flips the internal Switch to it.
- **Randomise seed** — new random seed.
- Tile colour: **teal** = plate + matte connected, **amber** = plate only, **red** = no plate, **dark green** = result loaded.
- Before Generate, the node's output shows the plate; after, the inpainted result.

## Workflow notes

- **Clips / sequences**: move the playhead — the node freezes the playhead frame, inpaints that still, and returns a full-frame result. Sequence work is per-frame: step the playhead and press Generate for each frame you need.
- **Matte resolution**: keep the Roto close to the plate resolution for the cleanest edges; the node resizes a mismatched matte automatically.
- **Reproducibility**: same seed + prompt + steps + plate → same result.
- **Max resolution**: designed for ≤ 2560×1440.

## Standalone app (no Nuke)

```bash
.venv/bin/python engine/genfill_ui.py
```

Same engine, same settings: plate EXR + matte EXR + prompt + colour space + steps + seed → before/after preview. The model loads once at launch and stays warm.

## Limitations

- Denoising drifts unmasked regions slightly (~0.038) — the node **re-composites the generation over the original plate**, so outside the mask you get bit-exact source pixels.
- One generation at a time (double-launch guard).
- 2560×1440 ≈ 2–2.5 min/frame (estimate, not benchmarked).