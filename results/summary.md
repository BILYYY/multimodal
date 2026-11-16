# Test results (percent, mean ± standard deviation over seeds)

One threshold per model, chosen on the dev split. Macro-AP needs no threshold.

## Investigation 1: which inputs help?

| Model | Seeds | Micro-F1 | Macro-F1 | Samples-F1 | Macro-AP |
|---|---|---|---|---|---|
| TF-IDF + LR (plot) | 1 | 61.2 | 46.7 | 60.6 | 54.1 |
| Text only | 5 | 61.9 ± 0.1 | 53.0 ± 0.4 | 61.7 ± 0.1 | 53.9 ± 0.1 |
| Image only | 5 | 50.4 ± 0.6 | 31.7 ± 1.0 | 49.8 ± 0.5 | 32.5 ± 0.2 |
| Fusion | 5 | 63.1 ± 0.2 | 54.0 ± 0.6 | 62.9 ± 0.2 | 56.9 ± 0.2 |
| Fusion + modality dropout | 5 | 63.1 ± 0.3 | 53.9 ± 0.5 | 62.8 ± 0.5 | 56.7 ± 0.1 |

## Investigation 2: what happens when one input is missing at test time?

| Model | Metric | Both inputs | Poster missing | Plot missing |
|---|---|---|---|---|
| Fusion | Micro-F1 | 63.1 ± 0.2 | 53.1 ± 1.1 | 47.5 ± 0.5 |
| Fusion | Macro-AP | 56.9 ± 0.2 | 51.5 ± 0.3 | 29.2 ± 0.6 |
| Fusion + modality dropout | Micro-F1 | 63.1 ± 0.3 | 60.5 ± 0.3 | 48.1 ± 0.4 |
| Fusion + modality dropout | Macro-AP | 56.7 ± 0.1 | 51.6 ± 0.5 | 30.2 ± 0.2 |

Reference points: Text only macro-AP 53.9 ± 0.1; Image only macro-AP 32.5 ± 0.2.

## Computing resources

| Model | Device | Trainable parameters | Train time per seed (s) |
|---|---|---|---|
| TF-IDF + LR (plot) | cpu | 2,300,000 | 24 |
| Text only | Tesla V100-SXM3-32GB | 241,943 | 5 |
| Image only | Tesla V100-SXM3-32GB | 667,927 | 4 |
| Fusion | Tesla V100-SXM3-32GB | 897,559 | 4 |
| Fusion + modality dropout | Tesla V100-SXM3-32GB | 897,559 | 5 |
