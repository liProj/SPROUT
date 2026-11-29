# SPROUT

**Calibrating Symptom Priors with Unlabelled Images for Few-Shot Leaf Disease Diagnosis**

SPROUT combines fixed symptom descriptions, an unlabelled image pool and a small labelled support set. It freezes the vision-language encoder and adapts class prototypes and a linear classifier. This repository provides the research implementation, English reproduction instructions, the frozen paper configuration and archived experiment outputs.

![SPROUT framework](assets/framework.png)

[Vector framework (PDF)](assets/framework.pdf) · [Dataset preparation](docs/DATASETS.md) · [Evaluation protocol](docs/PROTOCOL.md) · [Reproduction guide](docs/REPRODUCING.md)

## Method

1. **Prior calibration:** centre image and text embeddings, average three symptom prompts per class, and standardise pool scores for prototype selection.
2. **Visual prototype induction:** average confident pool features within each predicted class.
3. **Support fusion:** combine induced prototypes with the means of labelled support features.
4. **Head self-training:** fit a weighted logistic-regression head with selected pseudo-labels and true support labels for three rounds.

The same framework is applied separately to eight image collections: Neem, Tulsi, Jujube, Camphor, Sojina, Haritaki, Kalanchoe and Neem-2. The framework illustration uses Neem photographs as examples. The collections are not merged into one classification task.

## Installation

Use Python 3.10 or later. From the repository directory:

~~~bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:    .venv\Scripts\activate
python -m pip install -r requirements.txt
~~~

For image/text feature extraction, also install the encoder dependencies. A CUDA-enabled PyTorch installation is recommended for the full dataset runs; CPU extraction is available with --device cpu.

~~~bash
python -m pip install -r requirements-encoders.txt
~~~

Data, cached model files and outputs default to this repository directory. Set the SPROUT_ROOT environment variable to use another experiment root. HF_HOME can override the model cache location.

## Quick checks without downloading a dataset or model

~~~bash
python -m unittest discover -s tests -v
python code/summarize_results.py
~~~

The first command tests the algorithm and split behaviour on synthetic features. The second summarizes recorded experimental outputs; it does not run a new evaluation.

## Run an experiment

Download the source data and prepare the folders described in [DATASETS.md](docs/DATASETS.md), then run:

~~~bash
python code/prepare_data.py neem
python code/extract.py neem siglip_b16_224 --view leaf
python code/textfeats.py siglip_b16_224
python code/evaluate.py --datasets neem --shots 1 3 5 10 --seeds 620 621 622 623 624 --output neem_main
~~~

The output is results/neem_main.csv. To evaluate a second collection, prepare its manifest and image features, rerun textfeats.py to include its prompts, and select its dataset key in evaluate.py. See [REPRODUCING.md](docs/REPRODUCING.md) for all eight collections, the disjoint-pool control, baselines and ablations.

The published configuration is stored in results/tune_pick.json:

| Setting | Value |
|---|---:|
| Encoder and view | SigLIP B/16, 224 px, leaf-centred |
| Prototype selection fraction | 0.5 |
| Prior strength, kappa | 8 |
| Self-training rounds | 3 |
| Pseudo-label selection fraction | 0.9 |
| Logistic-regression C | 3 |
| True-support weight | 5 |

Use evaluate.py to load this configuration. The diagnostic defaults in core.py are not the final selected paper configuration.

## Recorded main results

Accuracy (%), mean ± sample standard deviation, five support seeds 620–624, transductive protocol:

| Dataset | 1-shot | 3-shot | 5-shot | 10-shot |
|---|---:|---:|---:|---:|
| Neem | 84.85 ± 0.49 | 85.31 ± 1.00 | 86.01 ± 1.24 | 84.28 ± 3.47 |
| Tulsi | 91.33 ± 0.88 | 93.32 ± 1.77 | 94.84 ± 0.82 | 96.83 ± 0.87 |
| Jujube | 66.22 ± 0.85 | 67.59 ± 2.14 | 68.23 ± 1.32 | 67.67 ± 1.95 |

These values come from reference_results/main.csv. Jujube uses 1,009 available images; the source publication reports 1,260, so its published comparison is not a matched-cohort reproduction. The main pool includes query images without their labels. Neem validation-support identities can overlap final query identities across runs; details and limits are recorded in [PROTOCOL.md](docs/PROTOCOL.md).

## Repository contents

| Path | Contents |
|---|---|
| code/core.py | Four-stage feature-space method |
| code/knowledge.py | Fixed class symptom prompts and symptom bank |
| code/leafview.py | Deterministic segmentation, rotation and crop |
| code/prepare_data.py | Portable manifest creation |
| code/extract.py, code/textfeats.py | Frozen image and text embeddings |
| code/evaluate.py, code/runner.py | Evaluation entry point and support/query splits |
| code/main_exp.py, code/ablate.py, code/baselines.py | Original experiment grids |
| code/analysis.py, code/symptoms.py, code/timing.py | Diagnostics and timing |
| results/tune_pick.json | Frozen paper configuration |
| reference_results/ | Archived experiments, separated from new outputs |
| tests/ | Synthetic method/protocol checks |

The release checks cover code syntax, synthetic method tests, portable manifest creation, the cached-feature evaluation entry point and agreement with the archived result summaries. Full image extraction and the benchmark grids were not rerun while preparing this release. Original dataset images and pretrained weights are obtained from their source repositories, with attribution and use terms provided there.

## References

SPROUT manuscript: *SPROUT: Calibrating Symptom Priors with Unlabelled Images for Few-Shot Leaf Disease Diagnosis*.

Reference method and published comparison: [LUCID, Horticulturae 2026, 12(10), 1241](https://www.mdpi.com/2311-7524/12/10/1241). Dataset sources are linked in [DATASETS.md](docs/DATASETS.md). No SPROUT publication DOI is asserted by this code release.
