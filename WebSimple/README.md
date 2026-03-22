# WebSimple

Minimal web UI: left prompt input, right 3D model preview.

## Run

```bash
python WebSimple/web_app.py
```

Default port: `7861`

## Dependencies

Uses existing environment packages: `torch`, `transformers`, `gradio`, `cadquery`.

If `cadquery` is missing, install it first.

## Notes

- Automatically extracts code from ```python ... ``` blocks.
- Generated STL files are saved to `WebSimple/output/`.
