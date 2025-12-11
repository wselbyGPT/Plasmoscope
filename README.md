# plasmoscope

plasmoscope — a tiny "plasmid language model" lab.

Goal:
- Learn the "language" of plasmid DNA with a neural network
- Visualize what the model finds interesting/surprising about different regions
- Eventually build a curses/TUI "scope" to explore plasmids interactively

Project layout:
- data/
  - raw/        — GenBank (.gb/.gbk) plasmid files
  - processed/  — preprocessed tensors + metadata
- scripts/      — helper scripts (download, preprocess, analyze)
- models/       — saved model checkpoints
- notebooks/   — optional Jupyter experiments
- plasmid_lm.py — main model + training script (to be filled in)

