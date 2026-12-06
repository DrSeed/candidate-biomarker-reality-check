# Candidate Biomarker Reality Check

> Three core genes with AUC > 0.85, confirmed by four machine-learning methods. Also: 243 other genes with AUC > 0.85, and a different set every time you resample the patients.

## Demo Output

![Demo](figures/demo.png)

Produced by `demo.py`. A simulated tumour-vs-normal discovery cohort (60 + 60) and a validation cohort (200 tumours with survival, plus 40 normals). Left: how many genes clear the AUC bar. Middle: how stable the "core genes" are under resampling. Right: tumour-vs-normal discrimination against survival prediction.

## Why This Exists

A large share of recent translational papers follow one recipe, which this repo calls "multi-omics plus ML". Several in the October 2026 single-cell feeds fit it: CLDN1 in colorectal cancer (*Transl. Oncol.*), MMP7 in pulmonary fibrosis (*J. Adv. Res.*), ANXA3 in stroke and colitis (*Br. J. Pharmacol.*). The recipe:

1. Find differentially expressed genes (DEGs) in public GEO cohorts and intersect them with TCGA DEGs.
2. Run several feature selectors, for example LASSO, SVM-RFE, XGBoost and Boruta, and keep the genes they all pick.
3. Report each core gene's ROC AUC for tumour vs normal, then show its survival association, single-cell location and drug predictions.

The good papers then validate experimentally, and the CLDN1 authors themselves call for independent prospective validation. This repo checks the *computational* part. It runs the same recipe on data where the truth is known, and asks three questions the recipe doesn't.

## The Pipeline (as published)

- **DEGs:** t-test with BH FDR < 0.05 and |log2FC| ≥ 1, in both cohorts.
- **Selectors:** LASSO (L1 on the 0/1 label, via `LassoCV`), SVM-RFE (linear SVM, top 20), gradient boosting (top 20 by importance) and a Boruta-like rule (beat the best shuffled "shadow" feature).
- **Core genes:** the intersection of all four.

## The Three Checks

| Question | Result |
|----------|--------|
| How rare is "AUC > 0.85, tumour vs normal"? | **246 genes** pass. The 3 core genes are not special |
| Do the core genes survive resampling the patients? | Mean Jaccard between bootstrap core sets: **0.03**. None of the original core genes reappear in ≥ 80% of reruns |
| Does tumour-vs-normal discrimination imply prognosis? | Core genes' survival C-index **0.51** (chance). The real 10-gene prognostic programme: 0.62, but **none of its genes were DEGs**, so the pipeline could never find them |

## When NOT to Use This

- **As a verdict on any specific paper.** Real tumour biology isn't this simulation, and wet-lab validation can rescue a weak computational step. Use this to calibrate how much the computational step *alone* proves.
- **For discovering biomarkers.** Do that with pre-registered endpoints, a held-out cohort, and models fitted to the outcome you care about (survival, response), not to tumour vs normal.

## The Uncomfortable Truth

Intersecting four selectors feels like four confirmations. But all four see the same samples, so they share every sampling accident. A gene is a robust biomarker when *new patients* agree, not when *more algorithms* do. Report bootstrap selection frequencies, and test the clinical question directly.

## Further Reading

- Shan W. et al. "Machine learning and multi-omics analyses reveal CLDN1 as a candidate marker associated with colorectal cancer invasion and nutlin-3a (-) response." Translational Oncology (2026). doi:10.1016/j.tranon.2026.103078
- Bi W. et al. "Integrative multiomics and machine learning identify uridine as a candidate modulator of MMP7-mediated immune cell infiltration in pulmonary fibrosis." Journal of Advanced Research (2026). doi:10.1016/j.jare.2026.10.008
- Ein-Dor L. et al. "Outcome signature genes in breast cancer: is there a unique set?" Bioinformatics (2005).
- Venet D., Dumont J. E. & Detours V. "Most random gene expression signatures are significantly associated with breast cancer outcome." PLoS Computational Biology (2011).
