# Hierarchical place-value columns (HPVC)
Code and results for "Hierarchical Place-Value Columns: One-Shot Sequence Memory with Provable Finite-Precision Recall".

Mu-Chun Su, National Central University; Yi-Zeng Hsieh, National Taiwan University of Science and Technology

Try it in your browser: [Hugging Face Space](https://huggingface.co/spaces/yzhsieh/neural-column-memory) or [GitHub Pages](https://yizenghsieh.github.io/neural-column-memory/en.html)

- `pvc/core.py` flat columns, precision law, noise horizon, hierarchy
- `pvc/similarity.py` aligned, elastic, adaptive, place-value and fragment read-outs; next-symbol prediction
- `pvc/baselines.py`, `pvc/nets.py` compared methods (HTM, HDC, Hopfield, DTW, edit distance, LSTM, Transformer, Mamba)
- `pvc/data.py` data loading and the error channel
- `experiments/e01..e17` one script per experiment; each writes `results/eNN.json`
- `experiments/e11c_cl.py` EWC and replay baselines with the penalty search; `experiments/htm_search.py` HTM parameter search
- `experiments/e15_devices.py`, `e16_joint.py`, `e17_stream.py` distance to a lifelong memory and the ten-year projections
- `make_figures.py`, `make_tables.py` build all figures and tables from `results/` and write them to `output/`
- `tests/` checks of the theorems against brute force

## Reproduce
1. Setup: `pip install -r requirements.txt && bash get_data.sh`
2. Check the theorems (under a minute): `python3 -m pytest -q tests`
3. Redraw all figures and tables from the supplied results: `python3 make_figures.py && python3 make_tables.py`
4. One experiment, for example the length and noise test: `python3 experiments/e03_hierarchy.py`
5. Everything, including training (about 6 h on two CPU cores): `bash run_all.sh`

| Main claim | Script | In the article |
|---|---|---|
| Precision law | `e01_precision.py` | Fig. 2(a) |
| Exact recall at any length, noise bound | `e03_hierarchy.py` | Fig. 2(c), (d) |
| Retrieval of melodies from distorted cues | `e07_melody.py` (trains networks) | Fig. 3(d), Table II |
| No loss in sequential storage | `e11_continual.py`, `e11b_htm.py`, `e11c_cl.py` | Fig. 4(a), Table III |
| Distance to a lifelong memory | `e15_devices.py`, `e16_joint.py`, `e17_stream.py` | Fig. 5 |

The supplied `results/*.json` are the outputs used in the paper, and running a script overwrites its file. All seeds are fixed. Run times (E13, E17, learning times) depend on the machine.

## Citation
Paper: [arXiv:2612.50076](https://arxiv.org/abs/2612.50076). If you use this code, please cite:

```bibtex
@misc{su2026hpvc,
  author        = {Su, Mu-Chun and Hsieh, Yi-Zeng},
  title         = {Hierarchical Place-Value Columns: {One}-Shot Sequence Memory with Provable Finite-Precision Recall},
  year          = {2026},
  month         = dec,
  howpublished  = {arXiv:2612.50076},
  eprint        = {2612.50076},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.50076}
}
```

## License
MIT, see [LICENSE](LICENSE). The public data sets fetched by `get_data.sh` keep their own licenses.
