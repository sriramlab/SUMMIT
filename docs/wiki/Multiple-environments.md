# Multiple environments

This page shows how to run [SUMMIT-GxE](GxE-models.md#summit-gxe-many-exposures),
the joint G×E model of several contexts for a quantitative trait. The contexts
are called exposures below. [G×E models](GxE-models.md#summit-gxe-many-exposures)
states the model and defines Ω, the amplification `a`, the effect
heterogeneity `S` and the G×E heritability. This page covers the input
tables, the saved files, the outputs and their standard errors, traits
measured in some of the reference's people and the reading of a fitted Ω.
Exposures can be continuous or categorical, and
[Contextual Python API](Contextual-Python-API.md#context-coding) describes
the coding of categorical contexts. No command fits the quantitative joint
model.

For binary traits, `summit fit binary gxe` fits several contexts on the
liability scale from the command line
([Generalized G×E PCGC](Generalized-GxE-PCGC.md), experimental). The
[cross-trait response models](Cross-trait-analysis.md) estimate the
covariance of these effects between two traits measured in sets of people that
may overlap. [Chromosome LD and annotation
prediction](Chromosome-LD-and-annotation-prediction.md) describes the
chromosome estimator, which computes LD within chromosomes.

## Running SUMMIT-GxE

`summit reference plan` sizes the reference step without reading genotypes.
Its `--nvecs` is the `probes` argument of `run_reference` below, and its
`--memory-gib` is the `memory_bytes` budget in GiB. It takes `--num-threads`
in place of `--threads`. `--basis` counts the basis columns with the
intercept, and nine exposures therefore give 10. For nine exposures and four
[SNP classes](#snp-classes) in 300,000 people and 450,000 SNPs, the following
command prints the plan as JSON.

```bash
summit reference plan --samples 300000 --variants 450000 --basis 10 \
  --annotations 4 --nvecs 128 --memory-gib 64 --genotype-format bed \
  --num-threads 8
```

For a run on GPUs, add their number with `--device-count` and the free memory
of each in GiB with `--device-memory-gib`.

Its `work_plan` gives the expected peak memory (`peak_resident_bytes`), which
the plan keeps within the budget, and the size of the written reference
(`output_size_bytes`). The fit uses the per-SNP directional LD scores only
through their sums within the jackknife blocks. By default the reference step
adds each SNP's scores to the sums of its block as it computes them and never
holds the per-SNP scores, so the reference takes about 77 MB in this case
(200 blocks, set with `--njack`) and the plan peaks at about 37 GB.
`--per-variant-panel` keeps the per-SNP scores as well and raises the peak to
about 69 GB. They take about 44 GB here, one value for each SNP, pair of basis
columns and component. A component is one pair of basis columns in one SNP
class. Keep the per-SNP scores for [composable
references](#reusing-annotation-columns), which always store them, or when a
later analysis reads the scores themselves.

The largest product of the reference step, of the genotypes with the random
vectors, runs in single precision by default, over blocks of people
(`--target-person-chunk`, default 16,384) whose results are summed in double
precision. A checksum checks every block, and a column that fails it is
computed again in double precision. With the same random vectors, the fitted
coefficients and their standard errors differ from a double-precision build by
less than 1e-6 of a standard error, and the step takes about 40% less time.
`--target-precision fp64` keeps the whole step in double precision. Single
precision needs the OpenBLAS build of the native module, and other builds run
in double precision ([Installation](Installation.md#optional-blis-build-linux)).
`run_reference` takes the same choices as `target_precision` and
`target_person_chunk`. It also saves the numerators of each random vector
(`probe_column_diagnostic=True`, the default, or `--probe-column-diagnostic`
in the plan), from which the fit estimates the error that the random vectors
add ([Outputs and standard errors](#outputs-and-standard-errors)). They take
about 50 MB with 128 random vectors.

Both steps take `device`, with the values of `--device`
([GPUs](Installation.md#gpus)): `"cpu"` (the default), `"cuda"`, `"cuda:0,1"`
or `"auto"`. The results are the same up to rounding. On GPUs the memory of the
process stays small, because the genotypes are decoded there.

The steps read a PLINK 1 file (`.bed`, `.bim`, `.fam`) or a PLINK 2 file
(`.pgen`, `.pvar`, `.psam`) with hard calls, either of them also split by
chromosome (`geno/chr@`), and need the native module
described in [Installation](Installation.md). Keep every SNP of the file. One
that does not vary among the people of the model carries no information. It
keeps its row in the reference with annotation weight 0, and the estimates are
those of the other SNPs. The run prints how many there are.

The helpers below are in
`scripts/generalized_gxe/workflow.py`. The installed package does not include
this file, and the code below runs from the root of a SUMMIT checkout. It
reads the genotypes `geno/cohort.bed`, `.bim` and `.fam` and three tables,
`exposures.tsv`, `covariates.tsv` and `phenotypes.tsv`. Each table begins
with the columns `FID IID`, with FID equal to IID, followed by numeric columns
without missing values, and covers every person of the FAM file. Prepare the
inputs as follows.

- **Exposures.** `exposures.tsv` holds one column per exposure. The code
  centers each exposure and scales it to unit variance in the people of the
  model with `standardized`, which uses the sample standard deviation. Code
  binary exposures 0/1 before this step.
- **Covariates.** `covariates.tsv` holds the covariates other than the
  exposures, such as genotype principal components (PCs) in columns named
  `PC1`, `PC2` and so on. The code adds the intercept, the exposures, their
  squares, their pairwise products and the product of each exposure with
  each PC column. `fixed_basis(design)` returns an orthonormal basis of the
  whole design, which both steps project out of the genotypes and phenotypes.
  It drops collinear columns, such as the square of a binary exposure.
  Exposure terms left out of the design can be mistaken for G×E, and
  exposure-by-PC terms left out can be mistaken for effect heterogeneity.
- **Phenotypes.** `phenotypes.tsv` holds one column per trait. The trait step
  projects the design out of each phenotype and scales the result to squared
  norm N − F. N is the number of people and F the rank of the design.
- **Residual variance.** `rank_reduced_symmetric_context_residual_basis`
  returns the products of basis columns used by the residual-variance model.
  It drops the square of a binary exposure, which the other terms span.
- **SNP classes and blocks.** One column of ones gives a single class of SNPs
  ([SNP classes](#snp-classes)). `balanced_inference_block_ids(M, 200)`
  assigns 200 contiguous jackknife blocks in BIM order whose sizes differ by
  at most one SNP. Other contiguous blocks, for example blocks of equal size
  within each chromosome, also work, and the fit then weights the jackknife
  by block size (`fit.manifest["jackknife_weighting"]`). The passes over
  the genotypes compute per-SNP directional LD scores that do not depend on
  the blocks. `run_reference` adds them to the sums of these blocks as the
  second pass computes them and keeps only the sums, and the trait step and
  the fit use the same blocks. `include_directional_panel=True` also keeps
  the per-SNP scores in the reference.

```python
import sys
from itertools import combinations
from pathlib import Path
import numpy as np

sys.path.insert(0, "scripts/generalized_gxe")  # from the repository root
from workflow import (
    align_table, balanced_inference_block_ids, fixed_basis, read_id_table,
    read_plink_axes, rank_reduced_symmetric_context_residual_basis,
    run_reference, run_trait_batch, standardized,
)
from summit import gxeldcore
from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1

axes = read_plink_axes("geno/cohort")  # cohort.bed, .bim and .fam, or cohort.pgen, .pvar and .psam


def table(path):  # the columns of an FID IID table, in FAM order
    ids, columns = read_id_table(path)
    return align_table(axes.sample_ids, ids, columns)


exposure_table = table("exposures.tsv")
exposure_names = tuple(exposure_table)
contexts = np.column_stack([standardized(exposure_table[k]) for k in exposure_names])
covariate_table = table("covariates.tsv")
covariates = np.column_stack(list(covariate_table.values()))
pc_names = [name for name in covariate_table if name.startswith("PC")]
phenotype_table = table("phenotypes.tsv")
trait_names = tuple(phenotype_table)
phenotypes = np.column_stack([phenotype_table[t] for t in trait_names])

K = contexts.shape[1]
basis = np.column_stack([np.ones(axes.n), contexts])
basis_names = ("intercept", *exposure_names)
products = [contexts[:, a] * contexts[:, b] for a, b in combinations(range(K), 2)]
pc_products = [contexts[:, k] * covariate_table[pc] for k in range(K) for pc in pc_names]
design = np.column_stack([basis, contexts**2, *products, covariates, *pc_products])
fixed = fixed_basis(design)
residual, residual_names, _ = rank_reduced_symmetric_context_residual_basis(
    basis, basis_names
)
annotations, annotation_names = np.ones((axes.m, 1)), ("all",)
blocks, labels = balanced_inference_block_ids(axes.m, 200)
shared = dict(
    axes=axes, basis=basis, fixed=fixed, annotations=annotations,
    annotation_names=annotation_names, inference_block_ids=blocks,
    inference_block_labels=labels, residual_names=residual_names,
)

# Reference: 128 random vectors over the SNPs, two passes over the genotypes.
reference = run_reference(
    **shared, basis_names=basis_names, probes=128, seed=1, threads=8,
    memory_bytes=64 * 2**30, native_module=gxeldcore,
    output=Path("results/reference"),
)
# Interaction statistics of all traits in one pass over the genotypes.
traits, _, _ = run_trait_batch(
    **shared, reference_run=reference, phenotypes=phenotypes,
    trait_names=trait_names, residual_basis=residual,
    output=Path("results/traits"),
)
fit = fit_generalized_gxe_variant_model_v1(
    reference.artifact, traits, trait_selector=trait_names[0]
)
omega = fit.raw_omegas.sum(axis=0)  # (K+1) x (K+1), summed over SNP classes
```

Phenotypes must be finite in every selected person.
[Traits measured in some people](#transferring-the-reference-to-the-traits-people)
covers the other case.

With related people in the sample, pass a table of the related pairs, `pairs="FILE"`, to `run_trait_batch`, and the fit
leaves these pairs out ([Related individuals](Related-individuals.md)). `summit relatives find --geno geno/cohort --out FILE` makes the table
`FILE.relatives.tsv`. Pass the same table to `run_reference` when the reference serves traits measured in some of its people or in other
people.

## Reference and trait files

The two steps write their outputs to separate files, here
`results/reference.generalized-gxe-variant-ldscore-v1.npz` and
`results/traits.generalized-gxe-trait-summary-v1.npz`.

- `NAME.generalized-gxe-variant-ldscore-v1.npz` holds the reference LD-score
  moments.
- `NAME.generalized-gxe-trait-summary-v1.npz` holds the trait statistics and
  moments.

Traits can be added later from the saved reference. Pass the `reference`
below as `reference_run` to `run_trait_batch`, with a new `output`.

```python
from workflow import ReferenceRun
from summit.ldscore.generalized_gxe_reference_v1 import (
    load_generalized_gxe_variant_reference_v1,
)

path = Path("results/reference.generalized-gxe-variant-ldscore-v1.npz")
reference = ReferenceRun(load_generalized_gxe_variant_reference_v1(path), None, path)
```

The following code fits a trait from the saved files.

```python
from summit.ldscore.generalized_gxe_trait_summary import (
    load_generalized_gxe_trait_summary,
)

reference = load_generalized_gxe_variant_reference_v1(path)
trait = load_generalized_gxe_trait_summary(
    "results/traits.generalized-gxe-trait-summary-v1.npz"
)
fit = fit_generalized_gxe_variant_model_v1(reference, trait, trait_selector="ldl")  # a column of phenotypes.tsv
```

`trait_selector` takes a trait name saved in the summary. The fit checks that
the two files agree in the number of SNPs, the components, the residual terms,
the annotation masses and the jackknife blocks, and it uses the blocks saved
with the reference. The annotation mass of a class is the sum of its SNP
weights, which may be fractional. The fit does not check that both files use
the same exposures, fixed effects and genotype scaling, which the steps that
write them must share. A reference can be reused for every trait measured in its people with
the same scaling, exposures and fixed effects. For binary traits,
`summit fit binary gxe` also saves separate reference and trait files,
`.binary.ldscores.npz` and `.binary.sumstats.npz`, and fits a trait summary
only with the reference it was prepared with
([Generalized G×E PCGC](Generalized-GxE-PCGC.md)).

## Fitting on some of the SNPs

A fit can leave out target SNPs that a study lacks, that fail its quality
control or that an analysis excludes, such as the MHC region. Give their IDs
(as in the BIM file) or a boolean mask over the reference's SNPs.

```python
fit = fit_generalized_gxe_variant_model_v1(
    reference, trait, trait_selector="ldl", exclude_snps=missing_ids,
)
# or keep only these SNPs
fit = fit_generalized_gxe_variant_model_v1(reference, trait, snps=study_ids)
```

As in LD score regression, only the SNPs whose statistics enter the fit
change. Heritability stays defined over the reference's SNPs, and the LD
scores of the SNPs that remain still count every reference SNP, including
the ones left out. IDs that the reference does not have are ignored and
counted in `fit.manifest["target_matching"]`.

The reference needs its variant layer, a small per-SNP table that
`run_reference` stores by default (`variant_layer=False` leaves it out). It
holds, for each SNP, K intercept LD scores and a minor-allele-frequency
stratum, and for each chromosome, SNP class and stratum a few small matrices.
For 450,000 SNPs, 10 basis columns and 4 classes it adds about 60 MB to the
reference file and nothing noticeable to the run. `summit reference plan`
budgets it (`--no-variant-layer`, `--variant-strata`, `--chromosomes`), and
`summit reference inspect` reports it. A reference built without it says so
when a fit asks to drop SNPs.

The trait summary must cover the same SNPs. Passing the same `snps` or
`exclude_snps` to `run_trait_batch` forms the trait statistics on the kept
SNPs, with every term of the standard errors. A summary made on all SNPs can
also be summed again over the kept SNPs when it holds its per-SNP statistics,
which is exact, but its person-level sums belong to all SNPs, so the N×E
coefficients then get no standard error. `run_trait_batch` keeps the per-SNP
statistics when they take at most 4 GiB, and `per_variant=True` or `False`
decides otherwise.

The rows of the SNPs left out are estimated from the variant layer, and the
fit's `target_matching` record gives the share of each block's sum that they
make up. In simulated sequence data (8,000 people, 114,000 SNPs, 69% of them
with MAF below 0.01), the estimates stayed within 0.25 standard errors of
those from the exact rows when SNPs were left out at random, below a MAF
threshold, or mostly among rare SNPs as after imputation. Leaving out the 60%
of rare SNPs with the lowest LD scores moved one component of the rare class
by 1.1 standard errors. When a study lacks most of a SNP class and what it
lacks depends on LD, leave that class out of the interpretation or build the
reference from the study's SNPs.

The jackknife keeps the reference's blocks, each weighted by the SNPs it
keeps; a block left without SNPs leaves the jackknife, with a
`TargetRestrictionNote`. `jackknife_blocks` merges blocks for any fit: a
number of blocks (runs of whole consecutive blocks), `"chromosome"`, or one
label per block. Merging is exact, because it adds the stored block sums.

`restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=...)`
and `merge_generalized_gxe_reference_blocks_v1(reference, "chromosome")`
(module `summit.ldscore.generalized_gxe_variant_layer`) return the restricted
or merged reference, which can be written and reused like any other.
[Methods](Methods.md#fits-on-some-of-the-snps) describes how the reference
sums of the kept SNPs are formed and why their normal equations are not
symmetric.

## Outputs and standard errors

The fit's fields start with `raw_` because they hold the estimates as
solved, without the optional positive-semidefinite projection.

| Output | Field |
|---|---|
| Ω of each SNP class | `fit.raw_omegas`, classes × (K+1) × (K+1) |
| Genome-wide Ω | `fit.raw_omegas.sum(axis=0)` |
| Residual-variance coefficients Ψ | `fit.raw_residual_coefficients`, in the order of `residual_names` |
| Coefficients and their covariance | `fit.raw_coefficients`, `fit.raw_covariance` |
| Coefficients with one jackknife block deleted | `fit.raw_loo_coefficients`, one row per block |
| Standard errors | `fit.raw_standard_errors`; jackknife alone in `fit.raw_jackknife_standard_errors` |
| Covariance of the between-block term | `fit.raw_crossblock_covariance` |
| Covariance of the person-level term | `fit.raw_person_level_covariance` |
| Covariance from the random vectors | `fit.raw_probe_covariance` |
| How the standard errors were formed | `fit.manifest["uncertainty"]`, with one record per added term and their names in `added_terms` |
| Standard errors from the random vectors alone | `fit.raw_probe_standard_errors`; details in `fit.manifest["probe_noise"]` |
| How the reference was built | `fit.manifest["reference_build"]`: precision, random vectors, seed |

Standard errors use a delete-one jackknife over the reference's SNP blocks,
with the directional LD scores held fixed. Each block's moments also contain
products of its genetic values with those of every other block, which the
jackknife does not capture. The fit therefore adds the between-block signal
covariance ([Methods](Methods.md#between-block-signal-covariance)). The
jackknife alone understates the variance of the amplification, increasingly
so at higher heritability. The added term is the default and uses only sums
saved with the reference and trait summary.
`fit_generalized_gxe_variant_model_v1(..., standard_errors="jackknife")`
keeps the jackknife alone. The term needs the second and fourth moments of
the exposures in the trait's people. `run_trait_batch` records them, and a
trait summary without them falls back to the jackknife with a
`CrossBlockSignalUnavailableWarning`.

The jackknife deletes SNPs, so it also misses the variation that comes from
the people themselves. This is most of the variance of the N×E (residual
exposure-by-exposure) coefficients and part of that of the residual variance,
the intercept-by-exposure residual terms and h². The fit adds a person-level
term computed from three small sums per trait that `run_trait_batch` stores
([Methods](Methods.md#person-level-variance)). It costs under 1% of the trait
pass. `person_level="auto"` (the default) adds it when the trait summary has
the sums, `"on"` requires them and `"off"` leaves the term out. Without it, the
N×E coefficients have no standard error or P value, and the fit warns. The
trait statistics of the [chromosome
estimator](Chromosome-LD-and-annotation-prediction.md) do not have the sums.

The genetic variance realized in a sample enters the genetic moments, and also
the normalization `yᵀy` and the residual moments. The terms above ignore this
link. It lowers the true variance of ω_00 (the first entry of Ω), of the
residual constant and of the intercept-by-exposure residual terms. The
reduction depends on N/M_e, with M_e the effective number of independent SNPs.
It is about 3% of the variance at N/M_e near 1, and about 16% at N/M_e near 5
with h² = 0.25, values typical of UK Biobank array data. An optional
normalization term accounts for it, computed from the reference's three-person
LD moments ([Methods](Methods.md#normalization-term)).
`normalization_term="off"` (the default) leaves it out, and these standard
errors are then somewhat conservative at biobank scale. `"auto"` adds it when
the reference has the three-person moments, which `run_reference` stores with
`third_moments=True` and which suit samples of one ancestry. `"on"` requires
it. The fit also reports effective degrees of freedom for t intervals in
`raw_degrees_of_freedom`.

The reference uses the same random vectors in every jackknife replicate, so
the jackknife also misses the error that the random vectors add. When the
reference saved the numerators of each random vector, the default, the fit
estimates that error by deleting one random vector at a time
([Methods](Methods.md#random-vector-variance)) and adds it to the covariance
(`probe_covariance="auto"`; `"on"` requires the numerators and `"off"` leaves
the term out). With a reference without the numerators, the standard errors do
not include this error, and the fit records that. When this error exceeds 10% of the variance of a G×E coefficient, the fit says so with a
`ProbeNoiseWarning`; a reference with more random vectors reduces it. The
error is largest for exposures with heavy tails, and the reference step warns
(`HeavyTailedContextWarning`) when a standardized exposure φ has E[φ⁴] above 5.

Derived quantities are recomputed in each jackknife replicate, and the
between-block term is propagated by the delta method. The code below uses
`fit` and `contexts` from [Running SUMMIT-GxE](#running-summit-gxe) and works
for one exposure or several.

```python
from summit.context import coefficients_to_omegas
from summit.context.crossblock_signal import derived_variance

n_genetic = len(fit.component_index)  # number of genetic coefficients
sigma_c = np.atleast_2d(np.cov(contexts, rowvar=False))  # K x K, held fixed

def omega_of(theta):
    return coefficients_to_omegas(theta[:n_genetic], fit.component_index).sum(axis=0)

def amplification(k):
    return lambda theta: omega_of(theta)[0, k] / omega_of(theta)[0, 0]

def heterogeneity(k):  # diagonal entry S_kk
    return lambda theta: (
        omega_of(theta)[k, k] - omega_of(theta)[0, k] ** 2 / omega_of(theta)[0, 0]
    )

def h2_gxe_ratio(theta):  # G×E heritability relative to omega_00
    om = omega_of(theta)
    return np.trace(sigma_c @ om[1:, 1:]) / om[0, 0]

for name, f in [("a_1", amplification(1)), ("S_11", heterogeneity(1)),
                ("h2gxe_over_h2", h2_gxe_ratio)]:
    result = derived_variance(f, fit.raw_coefficients, fit.raw_loo_coefficients,
                              fit.raw_crossblock_covariance)
    print(name, result["estimate"], result["standard_error"])
```

`derived_variance` takes the added terms as one matrix or as a mapping from
names to matrices, for example `{"crossblock": fit.raw_crossblock_covariance,
"person_level": fit.raw_person_level_covariance, "probe":
fit.raw_probe_covariance}`, and returns the jackknife part as
`jackknife_variance` and each added part in `added_variances`. When the
jackknife blocks differ in size by more than one SNP, also give it
`block_sizes=reference.artifact.group_variant_counts`. A fit saved for
[`summit propagate`](Propagate.md#example) keeps the between-block term when
`fit.raw_crossblock_covariance` is saved with it as `crossblock_covariance`.

## Transferring the reference to the trait's people

A reference is computed once in all people of the model, and a trait may be
measured in only some of them, or in a separate group of people of the same
ancestry. The fit uses the cross-products of the genotype-by-exposure columns
among the trait's people, which the reference holds for its own people. These
cross-products have two parts. The same-person part pairs each person with
themselves, and the different-person part pairs two different people. Both
depend on the exposures and covariates of the people included, and the fit
therefore recomputes both for the trait's people
([Methods](Methods.md#reference-transfer-and-fitting)). Residualizing on
covariates leaves the different-person part with a term that does not grow
with the number of people, and the fit carries each group's term exactly
([Methods](Methods.md#covariate-projection)). Trait summaries record the second
and fourth moments of the trait's people's exposures and the projection
moments of their covariates. References record the same moments for the
reference's people when the basis and covariates are given, as `run_reference`
does.

For a trait measured in some of the people, pass their FAM row indices
`rows`, in increasing order, as `row_selection` to `run_trait_batch`, with
`basis[rows]`, `residual[rows]`, `phenotypes[rows]` and
`fixed_basis(design[rows])`. Keep the exposures standardized in all people.

`run_reference(..., mode=...)` chooses what the reference keeps, `summary`
(the default) or `composable` ([Reusing annotation
columns](#reusing-annotation-columns)). The fit records its choice for each
part in `fit.manifest` as `same_person_transport` and
`different_person_transport`.

| Reference | Same-person part | Different-person part |
|---|---|---|
| `summary` | recomputed from the projected moments of both groups of people (`projection_moment_difference`) | the reference's LD with the trait's exposures and covariates (`factorized`) |
| `summary` or `composable`, fit with `study_rows=rows` | exact for `composable`, from each person's stored values (`own_rows_exact`), else as above | as above, plus the reference's departure from it for the pairs of people the two share (`projection_corrected`) |
| without projection moments, with second and fourth moments of the exposures | recomputed from the fourth moments of both groups of people (`fourth_moment_difference`) | corrected for the trait's exposures only (`composition_corrected`), with a warning |
| without fourth moments | scaled by sample size, with a warning | scaled by sample size, with a warning |

`rows` are the trait's people as indices into the reference's people, as in
`fit_generalized_gxe_variant_model_v1(reference, trait, study_rows=rows)`.
A reference fitted to traits measured in all of its people keeps its own
cross-products exactly. For a trait measured in other people, the
different-person part uses only the reference's LD scalars. These hold one
number for each jackknife block and pair of SNP classes, from the entries that
pair the intercept with itself. The other entries would add only noise, the
fluctuation of the reference's own pairs of people and the error of its random
vectors, which is large in references of a few thousand people
([Methods](Methods.md#covariate-projection)).
The terms scaled by sample size are biased when whether a person is measured
depends on the exposures. The `composition_corrected` form is biased when the
trait's people differ from the reference's in number or covariates, most of
all for a small reference.

A reference or trait summary without projection moments can gain them without
another pass over the genotypes, from the basis and the orthonormal covariate
basis it was computed with.

```python
from dataclasses import replace
from summit.context.spec import context_projection_moments
from summit.ldscore.generalized_gxe_reference_v1 import add_reference_projection_moments_v1

reference = add_reference_projection_moments_v1(reference, basis, fixed)
trait = replace(trait, context_projection=context_projection_moments(basis[rows], fixed_rows))
```

Here `fixed` is the reference's covariate basis and `fixed_rows` the trait's,
as passed to `run_reference` and `run_trait_batch`.

## Reusing annotation columns

A reference written with `mode="summary"` stores sums over people only. These
include the same-person matrix, the second and fourth moments of the
reference's exposures and the projection moments of its covariates. It stores the per-SNP directional LD scores only with
`include_directional_panel=True`, and otherwise only their sums within its
jackknife blocks, which are then fixed. A reference written with
`mode="composable"` also keeps the annotation columns, the per-SNP directional
LD scores and one value per person for each component, the diagonal of its
kernel. With these values
the fit computes the same-person part exactly for any subset of people. They
describe individuals, and composable references belong in storage with the
same access rules as the genotypes.

`compose_generalized_gxe_variant_references_v1`, from
`summit.ldscore.generalized_gxe_reference_v1`, combines annotation columns of
composable references without reading genotypes again. The per-SNP scores make
these references large, 44 GB for 450,000 SNPs, 10 basis columns and 4
classes, and about 970 GB for ten million SNPs. For sequence data, build one
reference with all annotation columns instead. It takes a list of
pairs of a reference and the names of the columns to keep, with new
jackknife blocks (`variant_block_ids`, `block_labels`) and the output `mode`.
Blocks can therefore be changed after a composable reference is built, and the
trait statistics must then use the new blocks. The sources must share the
ordered people, SNPs, exposure definitions and genotype scaling. Check these
against the run records of the source references, because files of equal
dimensions can still differ in them. The composed reference keeps the
exposure and projection moments when every source carries them.

## SNP classes

Each annotation column gives a class of SNPs its own covariance, and the
genome-wide Ω is their sum. Amplification, effect heterogeneity and G×E
heritability are computed from the sum, as `omega_of` does above. A common
choice is four classes, MAF below or at least 0.05, each split at the median
LD score within the MAF class. The code below builds them from per-SNP `maf`
and `ldscore` vectors in BIM order, for example the `MAF` column of a PLINK
frequency file and SUMMIT LD scores of the same genotypes
([LD scores](LD-scores.md)).

```python
common = maf >= 0.05
high_ld = np.zeros(maf.size, dtype=bool)
for group in (~common, common):
    high_ld[group] = ldscore[group] > np.median(ldscore[group])
annotations = np.column_stack(
    [g & h for g in (~common, common) for h in (~high_ld, high_ld)]
).astype(float)
annotation_names = ("maf_low_ld_low", "maf_low_ld_high",
                    "maf_common_ld_low", "maf_common_ld_high")
```

Pass these to `run_reference` and `run_trait_batch` in place of the single
column. With the chromosome estimator,
`combine_chromosome_annotations(chunk, np.ones((4, 1)), ("all",))` merges the
four classes into one without reading genotypes again.
`build_maf_ld_partition` of [Contextual Python API](Contextual-Python-API.md)
builds such classes for the in-memory functions of that page.

## Single-exposure analyses

A single-exposure analysis of exposure k reduces the genetic basis to
`(1, c_k)` and keeps the same people, covariates and residual-variance terms.
It is a restricted fit of the joint system. Comparing it with the joint model
needs the standard error of their difference.
`fit_transferred_chromosome_models` of the
[chromosome estimator](Chromosome-LD-and-annotation-prediction.md#fitting-with-standard-errors)
gives it. That estimator computes directional LD scores between SNPs of the
same chromosome. It fits the joint and restricted models on the same jackknife
blocks, with one shared between-block term, and `chromosome_paired_contrast`
gives the standard error of a joint-minus-single difference. The code below
uses `basis_names`, `annotation_names` and `residual_names` from above, and
the chromosome inputs `reference_chunks`, `trait_chunks`, `transport`, `rows`,
`fixed_rows` and `moments` built as on that page.

```python
from summit.context.spec import ContextComponentIndex, ContextPairIndex
from summit.ldscore.generalized_gxe_chromosome import (
    chromosome_paired_contrast, fit_transferred_chromosome_models)

index = ContextComponentIndex(annotation_names, ContextPairIndex(len(basis_names)))
n_genetic = len(index)
total = n_genetic + len(residual_names)  # genetic coefficients, then residual

def single(k):
    genetic = [e.index for e in index.entries if {e.q, e.r} <= {0, k}]
    return np.array(genetic + list(range(n_genetic, total)))

fits = fit_transferred_chromosome_models(
    reference_chunks, trait_chunks, transport=transport, study_rows=rows, study_fixed_basis=fixed_rows,
    models={"joint": np.arange(total), "single_1": single(1)}, **moments)
a1 = lambda om: om.sum(axis=0)[0, 1] / om.sum(axis=0)[0, 0]
fits["joint"].derived(a1)
chromosome_paired_contrast(fits["joint"], a1, fits["single_1"], a1)
```

For a reference built with `run_reference`, whose LD scores cover SNP pairs
across the whole genome, `restricted_genetic_fit` in `workflow.py` fits a
restricted model with one SNP class and jackknife standard errors only. Use
the chromosome estimator when restricted and joint fits must be compared, and
`run_reference` with `fit_generalized_gxe_variant_model_v1` otherwise.

## Synthetic reference example

The commands below run from the root of a SUMMIT checkout. They build a
reference for the synthetic data of [Quick start](Quick-start.md) and describe
it.

```bash
python example/prepare_example_inputs.py --out work/data
env BLIS_NUM_THREADS=2 OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 \
  python example/estimate_generalized_gxe_variant_ldscore.py \
  --prefix work/data/small --output work/generalized --probes 16 --njack 20 \
  --threads 2
summit report work/generalized.generalized-gxe-variant-ldscore-v1.npz
```

The script draws one exposure from its seed and uses the basis of the
intercept, the exposure and its centered square. `--probes` sets the number of
random vectors and `--njack` the number of jackknife blocks. `--threads` must
equal the thread count set by the three environment variables. The script
writes the reference only, with no trait statistics or fit. Like
`run_reference`, it keeps the block sums and leaves out the per-SNP panel
unless `--per-variant-panel` is given.
`summit report FILE`, or `summit report gxe FILE`, prints a JSON description
of the reference. It gives the numbers of people (`N`), SNPs (`M`), basis
columns (`Q`), SNP classes (`K`), random vectors (`B`) and jackknife blocks
(`J`), and `"valid": true` when the file's checks pass.

## Reading a joint fit

The genetic covariance between exposure values c and d is
`phi(c)^T Omega phi(d)`, where `phi(c)` is the basis evaluated at c. With
c = d it is the genetic variance at c. The estimate of Ω can have negative
eigenvalues. A positive-semidefinite projection, such as the
`project_psd=True` option of the in-memory fits of
[Contextual Python API](Contextual-Python-API.md), should be reported
separately from the estimate.

Eigenvalues of Ω depend on how the exposures were scaled in the reference
cohort. Repeated eigenvalues identify a subspace, and the individual
eigenvectors within it should not receive separate biological
interpretations. With overlapping annotations, report the total Ω, summed
over SNP classes, before interpreting the coefficients of single annotations.

[Methods](Methods.md#model-of-genetic-effects-across-contexts) gives the
equations. [Contextual Python API](Contextual-Python-API.md) covers
categorical contexts, phenotype transformations and the remaining functions.
