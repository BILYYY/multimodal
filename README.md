# Does the poster add anything to the plot?

**Multimodal movie genre prediction on MM-IMDb: IKT466 final project (Track C, Multimodal learning)**

Elias Bouchabti, University of Agder, autumn 2026

Each movie has a plot summary and a poster, and one or more genres. This project
compares a TF-IDF baseline, a text-only network, an image-only network and a
fusion network that gets both, and then tests what happens to the fusion
network when the poster or the plot is missing at test time, with and without
modality dropout during training.

`docs/DESIGN.md` explains the question, the experiments and the reasoning.

## Run it

The dataset is expected in `data/mmimdb/` (`split.json` and `dataset/`):

```bash
wget -c https://archive.org/download/mmimdb/mmimdb.tar.gz
mkdir -p data && tar -xzf mmimdb.tar.gz -C data
```

Then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # on an older GPU such as a V100, install torch from the cu126 index first

nohup bash scripts/run_all.sh > run_all.log 2>&1 &
tail -f run_all.log
```

| Step | Command | Roughly |
|---|---|---|
| Metric checks | `python tests/test_metrics.py` | seconds |
| 1. Frozen encoders -> `features/` | `python scripts/extract_features.py` | the slow step: 26,000 posters and plots, once |
| 2. Baseline | `python scripts/run_baseline.py` | minutes, CPU |
| 3. One model, five seeds | `python scripts/run_neural.py --config configs/fusion.yaml` | seconds per seed |
| 4. Tables and figures | `python scripts/aggregate.py` | seconds |
| 5. Error analysis | `python scripts/error_analysis.py` | seconds |
| 6. Reproduce a checkpoint | `python scripts/evaluate.py results/runs/fusion/seed0` | seconds |

`run_all.sh` skips finished steps, so it can be restarted.

## Data and splits

MM-IMDb (Arevalo et al., 2017), raw release from
<https://archive.org/download/mmimdb/mmimdb.tar.gz>. The official
`split.json` is used unchanged: 15,552 train, 2,608 dev, 7,799 test movies.

- **Text:** the longest plot summary of each movie.
- **Image:** the poster, resized to 224 x 224 without cropping.
- **Labels:** every genre with at least 100 training movies. The rule looks only
  at the training split; it removes genres too rare to learn or evaluate
  (News, Talk-Show, Reality-TV in this release). No movie is removed.

`features/genres.json` (written by step 1) records the kept and dropped genres,
their training counts, the encoders, the size of each split, a checksum of each
id list, and how many posters or plots were unreadable or empty. Submit it: it
is the split definition.

## What gets saved

```
features/                     frozen-encoder vectors, labels, titles and plots per split; genres.json
results/runs/<model>/seed<k>/ config.json, metrics.json, history.json, predictions.npz, model.pt
results/                      per_seed.csv, summary.md, tables/*.tex, figures/*.png, error_analysis.md
```

## Layout

```
configs/   one YAML file per model
mm/        data.py  models.py  train.py  metrics.py
scripts/   extract_features  run_baseline  run_neural  aggregate  error_analysis  evaluate  run_all.sh
tests/     test_metrics.py
docs/      DESIGN.md
```

## Status of this code

Written against the folder layout of the real dataset. The whole pipeline was
run end to end on a small stand-in with random encoder weights, because the
machine it was written on could reach neither the dataset nor the pretrained
encoders. The first run on the real data is yours; check the lines printed by
step 1 (23 genres kept, split sizes as above, few unreadable posters).

## References

- Arevalo, Solorio, Montes-y-Gómez and González (2017). Gated Multimodal Units for Information Fusion. ICLR workshop.
- He, Zhang, Ren and Sun (2016). Deep Residual Learning for Image Recognition. CVPR. Weights: torchvision `ResNet50_Weights.IMAGENET1K_V2`.
- Reimers and Gurevych (2019). Sentence-BERT. EMNLP. Checkpoint: `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face Hub).
- Neverova, Wolf, Taylor and Nebout (2016). ModDrop: Adaptive Multi-modal Gesture Recognition. IEEE TPAMI.
