# `summit ldmatrix`

`summit ldmatrix` computes regional LD matrices for fine-mapping. At present it
has one keyword, `admixed`, for admixed GWAS samples whose genotypes the analyst
cannot read. The matrix is the correlation of the covariate-adjusted genotypes of
the GWAS sample over a region. SUMMIT builds it from the LD of each source
population, measured in a reference panel of that population, and from the
cohort's admixture. The status is experimental. The matrices have been checked in
simulations only.

| Step | Makes | Status |
|---|---|---|
| (default) | the regional LD matrix, the GWAS z-scores aligned to it and the predicted variance of the error of each entry | experimental |
| `--step variance` | the residual variance of a second SuSiE fit | experimental |

## Before the matrix

The matrix needs three outputs of `summit ldscore admixed`
([Admixed samples](Admixed-cohorts-without-in-sample-LD.md)).

1. `--step panel` and then `--step clean` build the cleaned reference panels of
   the source populations, which `--ref` reads.
2. The cohort's data holder, who can read its genotypes, runs `--step release`
   where the genotypes are. The release is a folder of aggregate statistics that
   the data holder shares with the analyst, who has the summary statistics. It
   holds the curve, the cohort's weighted LD curve, which describes the decay of
   admixture LD with genetic distance. `--curve` reads its prefix, `release/cohort` in the example below.
   `--step curve` makes the curve alone.
3. The analyst runs `--step compose` to combine the panels and the release. Its
   output `OUT.admixed_ld.json` is the file that `--params` reads.

## Example

```bash
summit ldmatrix admixed --ref ref/afr_eur_clean --params ld/cohort.admixed_ld.json \
  --curve release/cohort --region 4:1000000-4000000 --sumstats gwas/height.tsv \
  --error-variance --out fm/region1
Rscript example/finemap_two_stage.R fm/region1
```

`--region` takes `CHR:START-END` in base pairs, and `--snps` takes a file of SNP IDs
instead. Use the same model of admixture LD as `--step compose`, either the
cohort's curve (`--curve`) or `--admixture-generations`, a published estimate of
the number of generations since admixture.

The matrix is written as `fm/region1.ld`, a plain-text square matrix with
space-separated entries, and as `fm/region1.ld.npz`. Both are exactly symmetric.
`fm/region1.snps.tsv` lists its SNPs with the counted allele of each. With
`--sumstats` the matrix keeps the region's SNPs in the summary statistics, and
`fm/region1.z.tsv` holds their z-scores on the matrix's counted allele. A/T and C/G
SNPs are left out unless `--keep-ambiguous` is given. `--error-variance` writes W,
the predicted variance of the error of every entry, as `fm/region1.ld_var` and
`fm/region1.ld_var.npz`. W is computed for a GWAS of `--n` people, by default the
median N of `--sumstats`.

## Two SuSiE fits

The errors of a composed matrix are correlated across entries, in a pattern that
follows the matrix. SuSiE treats LD error as independent noise, and this model
does not fit such errors. Fine-mapping therefore uses two SuSiE fits. The first
assumes a residual variance s² of 1. The second uses the s² that the first fit's
posterior and W give. `example/finemap_two_stage.R` (R with susieR) runs both fits.
The script is in the SUMMIT repository, which a Bioconda installation does not
include. Clone it with `git clone https://github.com/sriramlab/SUMMIT.git` and run
the script from its root.

For a first fit made with other software, `--step variance` computes s². It reads
the matrix files of `--matrix` and a table of the first fit's posterior with the
columns `SNP` and `EB2`. EB2 is the posterior mean of the squared effect of the
SNP on the z-score scale, which susieR gives as `colSums(alpha * mu2)` for a fit
of z on the matrix.

```bash
summit ldmatrix admixed --step variance --matrix fm/region1 \
  --posterior fit1.posterior.tsv --out fm/region1
```

The step writes `fm/region1.s2.json`, whose field `s2` holds s². Give this value
to the second fit as a fixed residual variance, for example `residual_variance`
with `estimate_residual_variance = FALSE` in susieR's `susie_suff_stat`.

[Admixed samples, details](SUMMIT-MIX-details.md#regional-ld-matrices-and-fine-mapping)
gives the formula for s², how the reference-panel term is down-weighted, and the
limits of composed matrices at strongly differentiated loci.
