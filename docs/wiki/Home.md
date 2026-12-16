# SUMMIT user guide

SUMMIT estimates heritability and genetic correlation, computes reference LD
scores, and fits gene–environment interaction models and polygenic scores.

Start with [Installation](Installation.md), try the synthetic
example below, then choose an analysis guide. [Input files](Input-files.md)
describes the formats needed for your own data.
[Commands and options](Commands-and-options.md) lists the commands and shared controls.

```bash
python example/prepare_example_inputs.py
bash example/estimate_partitioned_gwldscore.sh
bash example/h2_ldscore.sh
```

Run these commands from an installed SUMMIT checkout. Generated inputs and
results go to `example/out/`.

## Choose an analysis

| Analysis | Guide |
|---|---|
| Genome-wide or windowed LD scores | [LD scores](LD-scores.md) |
| Total or partitioned h² and rg | [Heritability and genetic correlation](Heritability-and-genetic-correlation.md) |
| h² and rg keeping related individuals | [Related individuals](Related-individuals.md) |
| SNP and local-ancestry heritability in admixed samples | [Local ancestry](Local-ancestry.md) |
| LD scores, fine-mapping matrices and local-ancestry correlations of an admixed GWAS sample from summary statistics and source panels (SUMMIT-MIX) | [Admixed cohorts without in-sample LD](Admixed-cohorts-without-in-sample-LD.md) |
| Many traits or annotation models | [Batch analyses](Batch-analyses.md) |
| One environment, including heterogeneous residual variance | [G×E models](GxE-models.md) |
| Joint continuous and categorical environments | [Multiple environments](Multiple-environments.md) |
| Supplied epistasis targets and backgrounds | [Quantitative epistasis](Epistasis.md) |
| Shared genetic responses across traits | [Cross-trait response models](Cross-trait-analysis.md) |
| Genetic covariance across quantiles of one trait (tails, spread) | [Quantile genetics](Quantile-genetics.md) |
| Genetic covariance of a derived phenotype (a tail, a ratio, another scale) predicted from a fitted model | [Propagating genetic models](Propagate.md) |
| Context-dependent covariance involving binary traits | [Generalized cross-trait PCGC](Generalized-cross-trait-PCGC.md) |
| Binary traits with case–control ascertainment | [Additive PCGC](Binary-traits-and-PCGC.md), [generalized G×E PCGC](Generalized-GxE-PCGC.md) |
| Context-dependent genetic prediction | [Polygenic scores](Polygenic-scores.md) |
| Python model construction and mathematical details | [PGS API](PGS-API.md), [Methods](Methods.md) |
| Research extensions | [Contextual Python API](Contextual-Python-API.md) |

## Results and background

- [Real-data results](Real-data-results.md): genetic-variance estimates from
  UK Biobank, with aggregate figures and downloadable plot data.
- [Benchmarks](Benchmarks.md): runtime, memory, and reproduction commands.
- [Methods](Methods.md): model definitions and estimating equations.
- [Troubleshooting](Troubleshooting.md): input, installation, and fitting errors.

The main `summit` command supports LD scores, h²/rg, one-environment G×E,
and additive or generalized G×E PCGC. Quantitative generalized G×E fitting
uses Python; `summit reference` provides planning and inspection. Epistasis
uses `summit epistasis`, quantile genetics `summit quantile`, propagation of
a fitted model `summit propagate`, and PGS uses `summit pgs`. Each guide
describes the available interfaces and statistical assumptions.
