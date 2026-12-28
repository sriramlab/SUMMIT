# `summit pgs`

`summit pgs` fits polygenic-score weights that can depend on a person's
context, such as age, sex or a treatment, and computes the scores of new
people.

With the keyword `loco`, the command instead predicts each trait from the
variants of each chromosome. These predictions increase the power of a GWAS
([Whole-genome predictors](Whole-genome-predictors.md)).

## The model

Person i has a vector φ_i of Q context values whose first entry is 1, the
baseline. SNP j has Q coefficients b_j, one per entry of φ_i, and the genetic
score of person i is

```math
g_i=\sum_{j=1}^{M} x_{ij}\,\phi_i^{T} b_j .
```

Here M is the number of SNPs and x_ij the genotype of person i at SNP j,
standardized with the genotype scale described below. The phenotype is
y_i = g_i + z_iᵀα + e_i, with fixed-effect covariates z_i and a normal residual
e_i of variance r_i. The coefficients have the prior b_j ~ N(0, Λ/M), and
the Q × Q matrix Λ is called the prior covariance. `summit pgs` computes the
posterior mean of every b_j ([Methods](Methods.md#pgs-posterior-mean)). One
run can do this for several traits and several candidate priors Λ, and they
share the genotype reads.

The candidates are derived from one Q × Q matrix Ω, an estimate of M times the
covariance of each b_j. Ω usually comes from a fit of SUMMIT-GxE, the joint G×E
model of several contexts ([G×E
models](GxE-models.md#summit-gxe-many-exposures)), to the same trait in the
discovery people, the sample whose genotypes and phenotypes train the score
([Context recipe and prior](#context-recipe-and-prior)). [Mixture
priors](Mixture-priors.md) replaces the normal prior by a mixture of two normal
distributions.

Fitting needs discovery genotypes and phenotypes. The Python function
`select_and_calibrate` chooses among the candidates in a separate calibration
sample, and the chosen calibration is then evaluated in a third sample
([PGS API](PGS-API.md#calibration-and-evaluation)). `summit pgs` has no
command for these two steps.

| Step | Output | Input |
|---|---|---|
| `--step fit` (default) | weights of every candidate model (`--out` directory) | discovery genotypes and phenotypes |
| `--step score`, or `--weights` | scores of the people to be scored (participant-level) | their genotypes, contexts and covariates |
| `--step scale` | the genotype scale (SNP means and inverse standard deviations) of a sample | genotypes |
| `--step plan` | the memory a fit would need, without reading genotypes | the fit specification |

The status of all steps is validated. A fit or a scoring run reads a JSON
specification given with `--config`. `summit report MODELS` describes saved
weights and their convergence.

## Try the synthetic example

From the root of a SUMMIT source checkout, run

```bash
python scripts/prediction/checkout.py demo --out example/out/pgs-demo
```

The installed package does not include the `scripts` folder. The example fits
three candidate priors for each of two synthetic traits and scores 24 held-out
synthetic people. It writes the model directory `models/`, the predictions
`heldout_predictions.tsv` with one column per model, and `summary.json` with
sample counts and convergence. The output directory must be new.

## Inputs

A fit reads the files below. The fit specification ([Fit](#fit)) names them,
and its paths are relative to the specification file.

| File | Specification field | Contents |
|---|---|---|
| genotypes | `genotypes` | PLINK 1 (`.bed`) or PLINK 2 (`.pgen`) files of biallelic autosomal SNPs |
| keep file | `samples` | `FID IID` of the discovery people |
| phenotype table | `phenotype` | `FID IID` and one column per trait |
| context table | `contexts` | `FID IID` and one column per context |
| context recipe | `context_spec` | how each context is coded, a JSON file written with Python (below) |
| covariate table | `covariates` | `FID IID` and covariates |
| fixed-effect recipe | `fixed_spec` | the fixed-effect terms (below) |
| genotype scale | `genotype_scale` | directory written by `summit pgs --step scale` |
| prior | `architecture_prior` | Ω and the identities of the context recipe and the scale, a JSON file written with Python (below) |
| residual variances | `residual_spec` | JSON file that names a table column holding r_i (below) |

Tables are whitespace-delimited text with a header line. They have the
columns `FID` and `IID`, read as text, and each pair appears once. The keep
file has the same header. Every person in the keep file needs a row in each
table, and the tables may hold other people too.

### Genotype scale

The genotype scale holds the mean and the inverse standard deviation of each
SNP's allele count, and x_ij is (allele count − mean) × inverse standard
deviation. A missing call gets x_ij = 0, the mean. Ω describes effects on one
particular scale, and the fit must use the same one. SUMMIT-GxE standardizes
each SNP by its mean and its standard deviation (divisor N − 1) in the people
of its fit. `summit pgs --step scale` on the same people and SNPs gives the
same values. Compute the scale in the people of the G×E fit, which are usually
the discovery people, and use it both for the estimate of Ω and for the fit.

```bash
summit pgs --step scale --geno discovery --keep discovery.keep \
  --out discovery.scale --threads 8
```

`--keep` lists the people, and the optional `--variants` file lists SNP IDs
without a header. The command writes the directory `discovery.scale` and
prints its identity. `--genome-build GRCh37` stores a build label with the
scale. The label then becomes part of the SNP identity, and the fit
specification must repeat it as
`"genotypes": {"geno": "discovery.bed", "genome_build": "GRCh37"}`.

### Context recipe and prior

The context recipe fixes how raw contexts become the columns of φ. A
continuous context is centered and scaled to unit variance in the discovery
people. A categorical context has one column for each level other than the
reference level, the indicator of that level centered at its discovery
frequency. The Python script below writes the recipe `contexts.json` and the
prior file `prior.json`.

Ω usually comes from a SUMMIT-GxE fit of the same trait in the discovery
people ([G×E models](GxE-models.md#summit-gxe-many-exposures)). Ω must then
use the coding and the column order of the recipe. The script ensures this by
fitting SUMMIT-GxE with φ itself as its basis. Run it from the root of a
SUMMIT source checkout, because the SUMMIT-GxE helpers in
`scripts/generalized_gxe/workflow.py` are not installed with the package. Here
`discovery.bed` holds the discovery people only.

```python
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/generalized_gxe")  # from the repository root
from workflow import (
    balanced_inference_block_ids, fixed_basis, read_plink_axes,
    rank_reduced_symmetric_context_residual_basis, run_reference, run_trait_batch,
)
from summit import gxeldcore
from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1
from summit.prediction import fit_contexts, load_genotype_scale, write_prior

def table(path):
    return pd.read_csv(path, sep=r"\s+", dtype={"FID": str, "IID": str}).set_index(["FID", "IID"])

fam = pd.read_csv("discovery.fam", sep=r"\s+", header=None, dtype=str)
people = list(zip(fam[0], fam[1]))  # the discovery people in genotype-file order
phi, context_spec, metric = fit_contexts(table("contexts.tsv").loc[people], [
    {"name": "age", "kind": "continuous"},
    {"name": "group", "kind": "categorical", "categories": [0, 1, 2],
     "reference_category": 0}])

# SUMMIT-GxE with the columns of phi as its basis
axes = read_plink_axes("discovery")
fixed = fixed_basis(np.column_stack([phi, table("covariates.tsv").loc[people, ["pc1"]]]))
residual, residual_names, _ = rank_reduced_symmetric_context_residual_basis(
    phi, context_spec["names"])
blocks, labels = balanced_inference_block_ids(axes.m, 200)
shared = dict(axes=axes, basis=phi, fixed=fixed, annotations=np.ones((axes.m, 1)),
              annotation_names=("all",), inference_block_ids=blocks,
              inference_block_labels=labels, residual_names=residual_names)
reference = run_reference(**shared, basis_names=context_spec["names"], probes=128,
                          seed=1, threads=8, memory_bytes=16 * 2**30,
                          native_module=gxeldcore, output=Path("results/reference"))
y = table("traits.tsv").loc[people, "trait1"].to_numpy()
traits, _, _ = run_trait_batch(**shared, reference_run=reference, phenotypes=y[:, None],
                               trait_names=("trait1",), residual_basis=residual,
                               output=Path("results/traits"))
fit = fit_generalized_gxe_variant_model_v1(reference.artifact, traits,
                                           trait_selector="trait1")

# Omega and the residual variances in the units of trait1
r = y - fixed @ (fixed.T @ y)
s2 = r @ r / (len(y) - fixed.shape[1])
omega = s2 * fit.raw_omegas.sum(axis=0)
w, v = np.linalg.eigh(omega)
omega = (v * np.maximum(w, 0)) @ v.T
resvar = s2 * residual @ fit.raw_residual_coefficients
pd.DataFrame({"trait1_resvar": resvar},
             index=pd.MultiIndex.from_tuples(people, names=["FID", "IID"])
             ).to_csv("resvar.tsv", sep="\t")

with open("contexts.json", "w") as f:
    json.dump(context_spec, f)
write_prior("prior.json", omega, context_spec=context_spec,
            scale=load_genotype_scale("discovery.scale"),
            provenance={"source": "SUMMIT-GxE fit of trait1 in the discovery people"},
            geometry={"metric": metric[1:, 1:], "reference": "discovery",
                      "anchor": "context_zero"})
```

`fit_contexts` returns φ of the discovery people, the recipe and the matrix of
second moments of φ. Here φ has the Q = 4 columns `intercept`, `age`,
`group.level1` and `group.level2`, in the order of `context_spec["names"]`.
Because SUMMIT-GxE uses φ as its basis, the rows and columns of its Ω follow
the same order. Its mean model holds the columns of φ and `pc1`, and
`fixed.json` below lists the same terms.
[Multiple environments](Multiple-environments.md#running-summit-gxe) describes the further mean
terms that a real analysis may need, and how to size and run the fit.

`fit.raw_omegas` holds one Ω for each SNP class, and their sum is the Ω of
all SNPs ([outputs](Multiple-environments.md#outputs-and-standard-errors)). SUMMIT-GxE
removes the fixed effects from the phenotype and scales the remainder to
unit variance. Its Ω is therefore in units of the residual variance
s2 = RSS/(N − F), where RSS is the residual sum of squares and F the number
of columns of the fixed-effect basis. Multiplying by s2 gives Ω in the units
of the phenotype, which `summit pgs` fits. A raw estimate can have negative
eigenvalues. The script sets them to zero, since a prior covariance must be
positive semidefinite. `resvar` holds the residual variance r_i of each
discovery person under the same fit ([Residual variances](#residual-variances)),
and `resvar.tsv` is participant-level.

A G×E fit made earlier with another coding of the contexts can still be used
if each column differs from the recipe's only by a factor. If column k of
that fit equals column k of φ divided by d_k, divide row k and column k of
its Ω by d_k. A standardized level indicator, for example, has d_k equal to
the standard deviation of the indicator.

`write_prior` writes `prior.json`. It records Ω and the identities of the
recipe and of the genotype scale, and SUMMIT refuses a prior whose identities
differ from those of the files in the fit specification. `provenance`, a
nonempty dictionary, records where Ω came from. `write_prior` refuses an
existing file and an Ω whose size differs from the number of recipe columns.

The optional `geometry` entry is needed only by the candidates
`spectral_shrinkage` and `spectral_rank`. Its `metric` is H, the covariance of
the context columns other than the baseline in the discovery people. Its
`reference` names that population, and `anchor` names the context values at
which the first coefficient is the baseline effect.

### Fixed effects

```json
{
  "kind": "summit.prediction.fixed", "schema_version": 1,
  "terms": [
    {"name": "intercept", "factors": []},
    {"name": "age", "factors": [{"source": "context", "name": "age", "power": 1}]},
    {"name": "group.level1", "factors": [{"source": "context", "name": "group.level1", "power": 1}]},
    {"name": "group.level2", "factors": [{"source": "context", "name": "group.level2", "power": 1}]},
    {"name": "pc1", "factors": [{"source": "covariate", "name": "pc1", "power": 1}]}
  ]
}
```

Each term of `fixed.json` is the product of its factors, and each factor is a
column raised to an integer power from 1 to 8. A factor with
`"source": "context"` names a column of φ, and one with
`"source": "covariate"` names a column of the covariate table. A term without
factors is the intercept. The fixed effects are fitted together with the
weights and enter the predictions. When Ω comes from a G×E fit, use the terms
of that fit's mean model. Ω and r_i then refer to the same residual phenotype.

### Residual variances

```json
{
  "kind": "summit.prediction.residual", "schema_version": 1,
  "file": "resvar.tsv", "column": "trait1_resvar",
  "units": "model_phenotype_variance", "floor": 0.1,
  "provenance": {"source": "residual variance model of the G×E fit"}
}
```

The column `trait1_resvar` holds r_i for each discovery person. It is the
variance of the phenotype that the score and the fixed effects leave
unexplained, in the units of the modeled phenotype after any `center` and
`scale` of the phenotype. Values below `floor` are raised to it. The script
above writes `resvar.tsv` from the residual-variance model of the G×E fit, in
which the residual variance can change with the contexts. A constant, such as
(1 − h²) times the phenotype variance, is the simplest alternative. The path
in `file` is relative to `residual.json`, and `units` must be
`model_phenotype_variance`. All candidates of a trait use these residual
variances.

## Fit

```json
{
  "kind": "summit.prediction.fit_spec",
  "schema_version": 1,
  "genotypes": {"geno": "discovery.bed"},
  "traits": [{
    "id": "trait1",
    "phenotype": {"file": "traits.tsv", "column": "trait1", "units": "mmol/L"},
    "samples": "discovery.keep",
    "contexts": "contexts.tsv",
    "context_spec": "contexts.json",
    "covariates": "covariates.tsv",
    "fixed_spec": "fixed.json",
    "genotype_scale": "discovery.scale",
    "architecture_prior": "prior.json",
    "residual_spec": "residual.json",
    "candidates": [
      {"id": "full", "operation": "common_scale", "kappa": 1.0},
      {"id": "half", "operation": "common_scale", "kappa": 0.5},
      {"id": "amplification", "operation": "separate_scales", "kappa_a": 1.0, "kappa_h": 0.0},
      {"id": "top1", "operation": "spectral_rank", "rank": 1, "kappa": 1.0}
    ]
  }],
  "solver": {"rtol": 0.0005, "max_iterations": 150}
}
```

Each trait has an `id`, the files of [Inputs](#inputs) and a list of
candidates. `phenotype` names the table, the column and a label of the units.
Optional `"center"` and `"scale"` in `phenotype` fit (y − center)/scale in
place of y. An optional `variants` file restricts the trait to the listed SNP
IDs. `"shards": ["chr1.bed", "chr2.bed"]` in place of `geno` reads ordered
chromosome files that hold the same people in the same order. `solver` sets
the relative tolerance `rtol` of the solver and its `max_iterations`.

```bash
summit pgs --step plan --config fit.json --genotype-storage compact \
  --memory-gib 16 --threads 8
summit pgs --config fit.json --out models \
  --genotype-storage compact --memory-gib 16 --threads 8
summit report models
```

The plan step reads the tables and model inputs without reading genotypes. It
prints the estimated peak memory, its parts, the block size and the number of
models. The fit writes the model directory `models` and the run record
`models.run.json`. `summit report models` prints, for every model, the trait,
the candidate, the number of SNPs, the number of context terms and the
convergence of the solver. `--checkpoint` and `--resume` save and restart long
fits ([PGS API](PGS-API.md#long-fits-and-restart-state)).

### Candidate priors

Each candidate defines one prior covariance Λ. The candidates are described
with the partition of Ω in
[Methods](Methods.md#amplification-and-residual-response).

```math
\Omega=\begin{pmatrix}\omega_{00}&\omega_{0E}^T\\ \omega_{0E}&\Omega_{EE}\end{pmatrix},\qquad
a=\omega_{0E}/\omega_{00},\qquad S=\Omega_{EE}-\omega_{0E}\,\omega_{0E}^T/\omega_{00} .
```

Here ω_00 is the variance of the baseline coefficients, ω_0E the vector of
their covariances with the context coefficients and Ω_EE the covariance
matrix of the context coefficients. A SNP with baseline coefficient b_j0 has
expected coefficient a_k b_j0 for context k, and a is called the
amplification. S is the covariance of the context coefficients around that
expectation, the residual response.

| `operation` | Fields | Λ |
|---|---|---|
| `common_scale` | `kappa` (κ) | κΩ |
| `separate_scales` | `kappa_a` (κ_A), `kappa_h` (κ_H) | the amplification part ω_00 (1, aᵀ)ᵀ(1, aᵀ) times κ_A, plus S times κ_H in the context block |
| `spectral_shrinkage` | `tau` (τ), `kappa` | κ times Ω with S shrunk. Each eigenvalue w_k of H^(1/2) S H^(1/2) is multiplied by w_k/(w_k + τ w_1), where w_1 is the largest |
| `spectral_rank` | `rank`, `kappa` | κ times Ω with S kept along its `rank` leading eigen-directions of H^(1/2) S H^(1/2) |
| `supplied` | `covariance`, `provenance` | the Q × Q matrix `covariance`, estimated elsewhere |
| `annotation` | `annotation_design`, `covariances`, `provenance` | one covariance per SNP class ([Chromosome LD and annotation prediction](Chromosome-LD-and-annotation-prediction.md#annotation-dependent-prediction)) |

The spectral candidates need the `geometry` entry of the prior. A rank that
would split eigen-directions with equal eigenvalues is refused. Each
candidate is fitted separately.

## Score new people

```bash
summit pgs --weights models --config score.json --out predictions \
  --memory-gib 16 --threads 8
```

Giving `--weights` selects the score step. The score specification names the
genotypes and, for every trait, the people to score and their tables. The
context and fixed-effect recipes come from the model directory.

```json
{
  "kind": "summit.prediction.score_spec",
  "schema_version": 1,
  "genotypes": {"geno": "evaluation.bed"},
  "traits": [{"id": "trait1", "samples": "evaluation.keep",
              "contexts": "contexts.tsv", "covariates": "covariates.tsv"}]
}
```

Scoring matches the model SNPs to the genotypes by SNP ID, chromosome,
position and allele pair. A SNP whose counted and other alleles are exchanged in
the genotypes is flipped and counted as an allele swap. Strand is never inferred, and other allele
mismatches stop the run. A missing call gets the mean stored in the
genotype scale of the model. An unknown
level of a categorical context is refused. An optional `genome_build` inside
`genotypes` is compared with the label of the model when both have one.

A model SNP absent from the genotypes is an error by default. The top-level
field `"missing_variants": "mean_impute"` gives such SNPs that mean.
They then add nothing to the score, and the run reports how many were missing.

`predictions/` holds three arrays per model, numbered in the order of
`manifest.json`.

| File | Contents |
|---|---|
| `components-K.npy` | people × Q, the score of each context coefficient, c_iq = Σ_j x_ij b_jq |
| `genetic-K.npy` | the genetic score g_i = φ_iᵀ c_i |
| `prediction-K.npy` | g_i plus the fixed effects |
| `manifest.json` | the order of the people (`FID IID`), the models and the SNP alignment counts |

All of these files are participant-level and must be kept with the data.
Predictions are in the units of the modeled phenotype. After a `center` and
`scale` of the phenotype, convert back with scale × prediction + center.

## Memory and speed

| `--genotype-storage` | Use when |
|---|---|
| `stream` (default) | the genotypes do not fit in RAM |
| `compact` | calls or dosages fit in RAM; avoids repeated decoding |
| `packed` | PLINK 1 calls fit in two-bit storage; reduces cache memory |
| `standardized` | more RAM is available; avoids repeated standardization |

All computation is in double precision. Compact PGEN keeps fractional dosages
and uses more memory than compact BED. `--block-size` sets the number of SNPs
read per block (default 512). `--rhs-columns` sets how many model columns,
candidates times Q, enter one matrix product (default 160 for fitting and 64
for scoring). Smaller values of both lower the temporary memory. The plan step
estimates memory, and the peak resident memory of a full run should still be
measured on a short run.

Each solver round of a streamed fit reads the SNP blocks once, for all traits
and candidates. Cached modes read the genotypes once and then reuse memory.
Scoring reads the genotypes once for all models that fit its memory budget.

[Benchmarks](Benchmarks.md#pgs-synthetic-benchmark) reports measured timings
of small runs. [PGS API](PGS-API.md) describes the Python interface,
calibration and model files, and [Mixture priors](Mixture-priors.md) describes
the non-normal priors.
