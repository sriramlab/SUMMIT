# Real-data results

Published and preprint UK Biobank analyses illustrate heritability estimation and
gene–environment interaction. These figures contain aggregate estimates only.

## SNP heritability

SUM-RHE, the heritability method underlying SUMMIT, was applied to 291,273
unrelated white British participants and 454,207 common array SNPs. The figure
shows 15 traits selected by the largest SUM-RHE estimate-to-standard-error
ratios. SUM-RHE estimates closely follow those of randomized Haseman–Elston
regression (RHE), which needs individual-level data.

![Published heritability estimates for 15 UK Biobank traits, comparing SUM-RHE, RHE, LDSC, and SumHer.](assets/sum-rhe-published-ukb.jpg)

Reproduced without modification from Figure 5 of
[Jeong et al., Genome Research (2024)](https://doi.org/10.1101/gr.279207.124),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
These are results from the published SUM-RHE implementation.

### Across ancestries

The SUMMIT preprint estimated total SNP heritability for 40 UK Biobank traits and
compared SUMMIT with cov-LDSC and SumHer-LDAK. Its four cohorts were about
300,000 unrelated white British participants (EUR 300k), a subset of 10,000 of them
(EUR), and participants of South Asian (SAS) and admixed African-European (AFR)
ancestry.

![SNP heritability estimates for UK Biobank traits in four cohorts from SUMMIT, cov-LDSC and SumHer-LDAK, comparison with whole-genome sequencing estimates, and differences between cohorts.](assets/summit-preprint-ukb-h2.png)

Panel A shows estimates by method and cohort for 20 of the 40 traits, two from
each of ten broad trait categories. Panel B compares each method's estimates with
common-variant heritability from whole-genome sequencing, and panel C shows
standardized differences between cohorts in SUMMIT's estimates.

Reproduced from Figure 4 of
[Jeong et al., bioRxiv (2026)](https://doi.org/10.64898/2026.10.20.760508) under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/), resized but
otherwise unmodified. These estimates used LD scores computed with covariates but
without the `V` column of SNP-variance weights
([`summit ldscore`](LD-scores.md#covariates-and-snp-variance-weights)). The weights
matter most in the admixed AFR cohort. In simulations on its genotypes with 10
principal components as covariates, LD scores without the weights estimated an h²
of 0.5 at about 0.48. With the weights, which `summit ldscore --covar` writes by
default, estimates in that cohort are expected to be slightly higher than those shown.

For commands, see [`summit fit`](Heritability-and-genetic-correlation.md).

## Gene–environment interaction

GENIE estimates additive genetic variance, G×E variance, and environment-dependent
residual variance. Its published UK Biobank analysis used 291,273 unrelated white
British participants and 454,207 common array SNPs. Each exposure was fitted
separately, standardized, and included among the fixed effects.

![Published GENIE interaction-heritability estimates for twelve traits across smoking, sex, age, and statin use.](assets/genie-published-gxe.png)

The plot redraws published GENIE estimates for 12 traits spanning body size, blood pressure, lipids, and
biomarkers. The same traits appear in every panel. They were selected for illustration, without a significance
threshold. Bars show ±2 standard errors. Horizontal scales differ between panels, and negative estimates are
retained. These associations do not establish causal effects of the exposures.

The results come from the individual-level GENIE implementation described in
[Pazokitoroudi et al., AJHG (2024)](https://doi.org/10.1016/j.ajhg.2024.05.015).
SUMMIT's summary-based implementation of the one-environment model is described
in [G×E models](GxE-models.md). The figure shows estimates from the published
GENIE model and none from SUMMIT.

### Plot data and reproduction

The [GENIE result tables](https://github.com/sriramlab/GENIE/tree/fd47d9265fae093b1fbc6aaec3086d99c3b9bad8/results/real_data/array_snps)
provide the `h2gxe` and `h2gxe.se` columns used here. We used `all.age.norm.txt`
and the `all.{smok,sex,statin}.norm.def.txt` tables.

- [Plotted estimates and standard errors (CSV)](assets/genie-published-gxe.csv)
- [Vector figure (SVG)](assets/genie-published-gxe.svg)
- [Plotting script](https://github.com/sriramlab/SUMMIT/blob/main/example/plot_published_results.py)

From the repository root, with Matplotlib installed, run

```bash
python example/plot_published_results.py
```

This writes PNG and SVG files to `example/out/published-results/` using only the
supplied aggregate table. It does not require participant data.
