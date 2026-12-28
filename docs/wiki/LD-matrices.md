# `summit ldmatrix`

`summit ldmatrix` computes the LD matrix of a region for fine-mapping. Without a
keyword it reads the genotypes of the GWAS sample. With the keyword `admixed` it
builds the matrix of an admixed sample whose genotypes the analyst cannot read.

| Command | Output | Status |
|---|---|---|
| `summit ldmatrix` | the LD matrix of the people of a GWAS, with the statistics of the same people | validated |
| `summit ldmatrix local` | the LD of every region of the genome, for `summit fit local` ([Local genetic correlation](Local-genetic-correlation.md)) | experimental |
| `summit ldmatrix admixed` | the regional LD matrix composed from reference panels, the GWAS z-scores aligned to it and the predicted variance of the error of each entry | experimental |
| `summit ldmatrix admixed --step variance` | the residual variance of a second SuSiE fit | experimental |

## From the genotypes of the GWAS

```bash
summit ldmatrix --geno data/chr6 --region 6:25000000-27000000 \
  --pheno pheno.tsv --trait ldl --covar covar.tsv --out fm/region1
```

The matrix contains the correlations of the genotypes after adjustment for the covariates, with missing calls
replaced by the mean of the called genotypes. With `--pheno`, the command also writes the association
statistics, computed under the same rules, and the matrix and the statistics therefore agree. Traits given
together share one matrix, which is computed in the people who have all of the traits and covariates. Run traits
measured in different people separately. With related people in the sample, `--pairs FILE` or `--pairs auto`
corrects the statistics for them, as in `summit sumstats` ([Related individuals](Related-individuals.md)). The
matrix is the same with and without this option.

| File | Contents |
|---|---|
| `OUT.ld.npz` | the matrix `R` in single precision, and the variant names `snps` |
| `OUT.snps.tsv` | the variants, with the counted allele, its frequency, the minor-allele count and the number of called genotypes |
| `OUT.z.tsv` | `BETA`, `SE`, `Z` and `N` of each trait and variant |
| `OUT.matrix.json` | the region, the number of people and the variants left out |

Every variant that varies among these people is kept, including the rarest ones. If a causal variant is missing
from the matrix, its signal is attributed to the variants correlated with it, and fine-mapping can assign a high
probability to the wrong variant. Only variants without variation are left out, because their correlations are
not defined, and `OUT.matrix.json` records their number. The matrix takes 4 bytes per pair of variants, 40 GB
for 100,000 variants.

The rows of a variant with a few carriers can disclose information about those people. Before the files leave
the environment that holds the genotypes, run the [release check](Reports.md#release-check):

```bash
summit report fm/region1.matrix.json --release-check --min-count 20
```

The command counts the variants with a minor-allele count below the minimum. `--min-mac 20` computes a matrix
without them. For fine-mapping, fit on every variant first and withhold rows from the results.

[`summit finemap`](Fine-mapping.md) reads the files. `--device cuda` runs the
genotype products on a GPU ([GPUs](Installation.md#gpus)).

## Admixed samples without genotypes

With the keyword `admixed` the matrix is the correlation of the covariate-adjusted genotypes of an
admixed GWAS sample over a region. SUMMIT builds it from the LD of each source population, measured in a
reference panel of that population, and from the cohort's admixture. The status is experimental. The
matrices have been evaluated in simulations only.

### Required inputs

The matrix requires three outputs of `summit ldscore admixed` ([Admixed
samples](Admixed-cohorts-without-in-sample-LD.md)).

1. `--step panel` and then `--step clean` build the cleaned reference panels of the source populations,
   which `--ref` reads.
2. The cohort's data holder, who can read its genotypes, runs `--step release` where the genotypes are.
   The release is a folder of aggregate statistics that the data holder shares with the analyst, who has
   the summary statistics. It holds the curve, the cohort's weighted LD curve, which describes the decay
   of admixture LD with genetic distance. `--curve` reads its prefix, `release/cohort` in the example
   below. `--step curve` writes only the curve.
3. The analyst runs `--step compose` to combine the panels and the release. Its output
   `OUT.admixed_ld.json` is the file that `--params` reads.

### Example

```bash
summit ldmatrix admixed --ref ref/afr_eur_clean --params ld/cohort.admixed_ld.json \
  --curve release/cohort --region 4:1000000-4000000 --sumstats gwas/height.tsv \
  --error-variance --out fm/region1
Rscript example/finemap_two_stage.R fm/region1
```

`--region` accepts `CHR:START-END` in base pairs, and `--snps` accepts a file of SNP IDs instead. Use the same
model of admixture LD as `--step compose`, either the cohort's curve (`--curve`) or `--admixture-generations`, a
published estimate of the number of generations since admixture.

The matrix is written as `fm/region1.ld`, a plain-text square matrix with
space-separated entries, and as `fm/region1.ld.npz`. Both are exactly symmetric.
`fm/region1.snps.tsv` lists its SNPs with the counted allele of each. With
`--sumstats` the matrix keeps the region's SNPs in the summary statistics, and
`fm/region1.z.tsv` holds their z-scores on the matrix's counted allele. A/T and C/G
SNPs are left out unless `--keep-ambiguous` is given. `--error-variance` writes W,
the predicted variance of the error of every entry, as `fm/region1.ld_var` and
`fm/region1.ld_var.npz`. W is computed for a GWAS of `--n` people, by default the
median N of `--sumstats`.

### Two SuSiE fits

The errors of a composed matrix are correlated across entries, in a pattern that follows the matrix. SuSiE
treats LD error as independent noise, and this model does not fit such errors. Fine-mapping therefore uses two
SuSiE fits. The first assumes a residual variance s² of 1. The second uses the s² computed from the first fit's
posterior and W. `example/finemap_two_stage.R` (R with susieR) runs both fits. The script is in the SUMMIT
repository, which a Bioconda installation does not include. Clone it with `git clone
https://github.com/sriramlab/SUMMIT.git` and run the script from its root.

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
