# SUMMIT development rules

Before changing generalized contextual/G×E reference code, read
[Methods](docs/wiki/Methods.md) and the relevant implementation and tests.

## Generalized per-SNP reference estimator

- Use variant-axis probes with shape M×B.
- Complete all global source sketches in pass 1, then score targets in pass 2.
- Estimate fixed full-genome per-SNP directional LD scores in exactly two
  complete reference-genotype traversals.
- Keep block IDs and jackknife counts out of reference estimation. Pass 2
  may add each finished per-SNP row to the sum of its block (native
  `configure_variant_outputs`); the rows, sources and totals never depend on
  the blocks.
- By default a reference keeps only these block sums (J×C×C) and the run never
  holds the M×P×C per-SNP panel. `include_directional_panel=True`,
  `summit reference plan --per-variant-panel` and composable references keep it.
  Each block sum adds its SNPs in order, so the summation adds no dependence
  on tiles or threads.

- The reference also keeps a variant layer (per SNP: K intercept LD scores and
  a minor-allele-frequency stratum; per chromosome, class and stratum: ratio
  matrices), formed in pass 2 (native `configure_variant_layer`). Fits on some
  target SNPs (`snps`, `exclude_snps`) subtract the layer's rows of the dropped
  SNPs as a control variate around each block's mean row
  (`summit.ldscore.generalized_gxe_variant_layer`). Their normal equations keep
  kept-SNP rows and every-SNP columns (`target_source_gram`) and are solved
  without symmetrizing; full fits on every SNP stay symmetric. Delete-block
  replicates are fits on the SNPs outside the block and are solved the same
  way (`deletion_normalization="target_source"`, the default of the variant
  and chromosome routes; `"full_source"` averages the orientations as fits on
  19 and 20 December 2026 did). Their residual rows keep the full system's.
- Pass 1 also keeps per-chromosome third-moment traces of the unprojected
  sketches (native `configure_third_moments`; Gram over distinct probes, same
  probe zeroed across annotations). `summit.ldscore.generalized_gxe_third_moments`
  turns them into the three-person LD moments lambda3, a population constant
  independent of the sample size; restricted fits keep whole chromosomes
  exactly and take the kept annotation-weight share of partly kept ones. The
  fit's normalization term (`summit.context.normalization_term`, the LD part of
  the variance of the squared phenotypes) needs lambda3, the LD scalars and
  only the fit's own normal matrix and residual traces; keep the moment
  kernels' diagonals read from the residual columns (`B_m = A[m, h(q,r)] / kappa`)
  and `Phi2P` (the y'y row) between the three people. Pass 1 also stores the
  three-person sums with each probe deleted (`third_moment_probe_deleted`, at
  least 4 probes); the fit pushes those lambda3 replicates through the term
  (it is linear in lambda3) to bound each SE's probe error. The floor
  `max(total - probe, bound) + probe` keeps the probe variance outside the
  bound, and its increments go into `raw_normalization_covariance` so that
  `raw_covariance` and model files give the fit's SEs; a variance still
  negative leaves a blank SE (never 0). Target restrictions record
  `source_partition_masses` (each partition's weight over all SNPs), which
  the kept-middle lambda3 divides by; restricted references keep only the
  kept SNPs' weights in `annotations`. Trait summaries keep `residual_gram_same_person` for the projection
  guard rho_h on the N×E rows (warn above 0.01, unreliable above 0.05).
- References and trait summaries record covariate-projection moments
  (`summit.context.spec.ContextProjectionMoments`: the squared projection means
  of different people, the projected same-person moments and leverage-weighted
  second moments). Transported fits then carry each group's projection term
  exactly and scale only the LD-driven rest (`projection_corrected`,
  `projection_moment_difference`); artifacts without them keep the earlier
  transport, with a warning when the study is not the reference.

After the per-SNP reference and trait rows exist, `--njack` groups target rows
and forms full/delete-block normal equations. Each replicate subtracts the
block contribution, rescales retained annotation mass, and reuses the other
quantities. It never recomputes retained-SNP LD scores or source sketches.
The method name is `frozen_full_genome_variant_ldscore_delete_block_v1`.

The sample-probe contextual estimator in `src/summit/context/reference_v1.py`
and `src/native/contextual_streamed_reference_v1.inc` estimates aggregate
kernel actions and grouped numerators. Keep its formats and calculation
separate from the generalized per-SNP estimator.

## Feature definitions and reuse

Generalized features are `F_q = P diag(phi_q) G`, using one genotype scale
across contexts. Preserve the order of multiplication and projection. Do not
add context-specific post-projection column normalization.

Reuse existing genotype descriptors, decoding, imputation, scaling, and
numerical kernels. Keep the scientific layout specific to the estimator;
do not add an independent genotype decoder.
