# Evaluation protocol

## Support, validation and query images

- Support size: 1, 3, 5 or 10 labelled images per class.
- Main reported seeds: 620–624. Extended experiments use 620–639 unless a script specifies a smaller range.
- Neem only: a fixed validation set of 125 images per class, generated with seed 0. The reference paper does not disclose its validation seed; this is an independent split following the same rule.
- The other seven collections have no held-out validation set.
- Support examples are sampled per class from non-validation images. The remaining non-validation images form the query set.

The recorded main experiment uses a transductive unlabelled pool containing support and query images. Current-query labels are not supplied to core.run; only support labels enter stages 3 and 4. Stages 1 and 2 use image/text features and pool statistics.

## Validation and overlap qualification

runner.split(..., mode='val') draws support images outside the Neem validation set, then uses support plus validation images as the adaptation pool and evaluates on validation images. Tuning-support identities can become final-query identities under another support seed. The original protocol is preserved rather than relabelled as a completely disjoint nested validation design. Report this qualification when interpreting the archived numbers.

## Inductive control

mode='inductive' splits non-support queries into two deterministic halves using seed 10000 + support_seed. One half joins the support images in the adaptation pool; the other half is scored and is disjoint from the pool. The same frozen parameter configuration is used.

## Zero-support entries

The historical runner first makes a one-shot split for k=0 and then removes support supervision. It keeps the original query indices for consistency with the archived experiments. Thus k=0 denotes zero support labels, not evaluation on every possible image. In transductive mode, the reserved support-image features remain in the unlabelled pool.

## Fixed method configuration

results/tune_pick.json is the final selected configuration. core.DEFAULT contains exploratory defaults and is overridden by evaluate.py, main_exp.py and ablate.py. Per-class selection uses the top-two score margin, a minimum of five items when available, and a fallback to the centred text prototype if no pool image is assigned to a class. Support images are excluded from pseudo-label rows before their true labels are added with a larger weight.

## Interpretation of comparison results

- Published LUCID numbers in common.py are reference-paper summaries, not LUCID reruns.
- The ResNet-50 and ViT-B/16 baselines are frozen linear-probe proxies because the reference paper does not specify a reproducible supervised training recipe.
- Jujube results use 1,009 images, not the 1,260 reported in the source description.
- Class-proportion stress tests use labels to construct the artificial pool mix; labels are not passed to the adaptation method as pool supervision.
- The reported approximately 45 ms per image is an archived NVIDIA GB10 measurement with its original workload. It is not a hardware-independent guarantee.
- Exact original package/model revision pins were not stored. Numerical results can vary with model revisions, library versions, device and floating-point precision. CPU extraction uses float32; the original CUDA extraction uses float16.

All numerical benchmark outputs in reference_results/ were copied from the research workspace. Release checks are synthetic and do not represent a fresh full-data benchmark.
