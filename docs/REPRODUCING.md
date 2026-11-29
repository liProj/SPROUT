# Reproduction guide

## Prepare all eight collections

Download and arrange the datasets as described in DATASETS.md. From the repository root, the following shell loop builds manifests and leaf-centred SigLIP features:

~~~bash
for ds in neem tulsi jujube camphor sojina haritaki kalanchoe neem2; do
  python code/prepare_data.py "$ds"
  python code/extract.py "$ds" siglip_b16_224 --view leaf
done
python code/textfeats.py siglip_b16_224
~~~

On Windows, run the two commands separately for each dataset key, or use an equivalent PowerShell loop. The image extractor can use --device cpu. textfeats.py uses the frozen text encoder on CPU. No generative API is required; the first model load downloads pretrained weights.

## Main experiment

~~~bash
python code/evaluate.py --datasets neem tulsi jujube camphor sojina haritaki kalanchoe neem2 --shots 1 3 5 10 --seeds 620 621 622 623 624 --output all_eight
~~~

Each output row records dataset, encoder tag, support size, seed, mode, stage, query count, accuracy, macro precision, macro recall and macro F1. Percent units are used for all four metrics. Mean ± standard deviation in the paper uses sample standard deviation over support seeds.

Use a new output name for a different run. runner.grid skips an existing results/<output>.csv by design. To intentionally recompute it, set FORCE=1 in your environment.

## Disjoint-pool control

~~~bash
python code/evaluate.py --datasets neem tulsi --mode inductive --shots 1 3 5 10 --seeds 620 621 622 623 624 --output inductive
~~~

## Original extended grids

~~~bash
python code/main_exp.py
python code/ablate.py components sensitivity pool_size pool_shift pool_shift_nostd colstd encoders species
~~~

main_exp.py evaluates six collections with 20 seeds and transductive/inductive modes. ablate.py species includes the additional Kalanchoe and Neem-2 collections. The generic evaluate.py entry point accepts all eight.

The component and encoder ablations also need plain-image features, CLIP features and SigLIP2 features. For each applicable dataset:

~~~bash
python code/extract.py neem siglip_b16_224
python code/extract.py neem clip_b16
python code/extract.py neem clip_b16 --view leaf
python code/extract.py neem siglip2_b16_224
python code/extract.py neem siglip2_b16_224 --view leaf
python code/textfeats.py clip_b16
python code/textfeats.py siglip2_b16_224
~~~

Repeat for Tulsi. For baselines, extract plain SigLIP/CLIP features and text prompts for Neem, Tulsi and Jujube. ResNet-50 and ViT features additionally require requirements-optional.txt, then use the resnet50 and vit_b16_in21k encoder tags. Finally run code/baselines.py. Missing image-feature files cause the corresponding optional baseline rows to be skipped.

## Parameter selection and diagnostics

The release includes the final selected configuration, so retuning is not necessary to use it. code/tune.py and code/tune2.py retain the original parameter-search procedure and overwrite results/tune_pick.json; preserve the frozen file before deliberately retuning.

code/symptoms.py computes optional image measurements. code/analysis.py uses completed experiments and, for symptom diagnostics, those measurements. code/timing.py retains the original CUDA timing procedure. These scripts need their dataset features and inputs; the quick-check tests do not substitute for a full experiment.

## Recorded outputs

reference_results/ keeps original result CSVs separate from the results/ directory for new runs. This prevents an archived CSV from silently causing a new experiment to be skipped. Run code/summarize_results.py to inspect the archived main means; additional species are recorded in abl_species.csv. See PROTOCOL.md for the evaluation qualifications.
