# UNSUP_DimReduction_ClassicCollection

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `representation.feature_embedding (m-PCE: prediction surrogate)` |
| Learning paradigm (method) | unsupervised (m-PCE: supervised regression) |
| weights_origin | workshop (trained here) |
| evidence_level | smoke (fitted here) |
| S verdict | **13/14 pass** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3). One repository for a collection of classic
algorithms (registry v1.3 decision 12); every algorithm is a `--model` of `code/classic_unsup.py`.

| | |
| --- | --- |
| Check level | **S - first-pass check** on a small benchmark: it runs and its output beats a trivial reference. Not a performance claim; the detailed verification follows later. |
| Data | Crop36 ResNet-18 features (3000 crops); m-PCE: Ishigami function on a 3-d manifold in 20-d |
| Pass rule | 5-NN accuracy (5-fold) in the embedding > the same for a Gaussian random projection; m-PCE: test RMSE / std(y) < 0.5 |
| Compute | CPU |

## Results (algorithms that passed)

| Algorithm | Metric | Value | Reference | Verdict | Run |
| --- | --- | --- | --- | --- | --- |
| hessian_lle | 5-NN accuracy (5-fold) | **0.2523** | 0.1754 | pass | `python code/classic_unsup.py --model hessian_lle` |
| ica | 5-NN accuracy (5-fold) | **0.4782** | 0.3082 | pass | `python code/classic_unsup.py --model ica` |
| incremental_pca | 5-NN accuracy (5-fold) | **0.4849** | 0.3082 | pass | `python code/classic_unsup.py --model incremental_pca` |
| isomap | 5-NN accuracy (5-fold) | **0.5284** | 0.3082 | pass | `python code/classic_unsup.py --model isomap` |
| kernel_pca | 5-NN accuracy (5-fold) | **0.4936** | 0.3082 | pass | `python code/classic_unsup.py --model kernel_pca` |
| laplacian_eigenmaps | 5-NN accuracy (5-fold) | **0.5412** | 0.3082 | pass | `python code/classic_unsup.py --model laplacian_eigenmaps` |
| lle | 5-NN accuracy (5-fold) | **0.4819** | 0.3082 | pass | `python code/classic_unsup.py --model lle` |
| m_pce | test RMSE / std(y) | **0.1807** | 1.0 | pass | `python code/classic_unsup.py --model m_pce` |
| nmf | 5-NN accuracy (5-fold) | **0.3223** | 0.3082 | pass | `python code/classic_unsup.py --model nmf` |
| pca | 5-NN accuracy (5-fold) | **0.493** | 0.3082 | pass | `python code/classic_unsup.py --model pca` |
| robust_pca | 5-NN accuracy (5-fold) | **0.5141** | 0.3082 | pass | `python code/classic_unsup.py --model robust_pca` |
| tsne | 5-NN accuracy (5-fold) | **0.6506** | 0.0753 | pass | `python code/classic_unsup.py --model tsne` |
| umap | 5-NN accuracy (5-fold) | **0.6399** | 0.3082 | pass | `python code/classic_unsup.py --model umap` |

Per-algorithm details (implementation notes, sample sizes) are in `results/<algorithm>.json`.

Not included (S check not passed, kept in the S table only): diffusion_maps (fail: 5-NN accuracy not above random projection)

## Method and Workshop deviations

See the docstring and the NOTES table at the top of `code/classic_unsup.py`: it names the paper of every algorithm,
the library used or the own implementation, and every simplification.

## Licence

Code of this repository: MIT (see LICENSE). Datasets and third-party libraries keep their own licences.
