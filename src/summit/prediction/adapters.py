"""Explicit adapters from architecture artifacts; no hidden re-estimation."""
import numpy as np

from ._validation import closed, digest, psd
from .artifacts import read_json, write_json
from .spec import GenotypeScale


def scale_from_generalized_reference(reference, variants, samples, *, sample_identity,
                                     variant_identity, provenance):
    """Attach independently authenticated axes to a legacy generalized reference.

    Current reference bundles carry affine arrays but not authenticated sample
    and allele axes. The caller must resolve these from the reference's original
    manifest; matching dimensions alone is deliberately insufficient.
    """
    if digest(samples) != sample_identity or variants.identity != variant_identity:
        raise ValueError("reference axis authentication failed")
    if reference.affine_mean is None or reference.affine_inverse_scale is None:
        raise ValueError("reference lacks sealed affine parameters; recover the original scale artifact")
    return GenotypeScale(reference.affine_mean, reference.affine_inverse_scale,
                         variant_identity, sample_identity, provenance)


def context_identity(context_spec):
    """The identity of a context recipe (the second value returned by fit_contexts), as prior files record it."""
    return digest(context_spec)


def write_prior(path, covariance, *, context_spec, scale, provenance, geometry=None):
    """Write the prior file that summit pgs reads (prior.json).

    covariance is the Q x Q prior covariance of each SNP's effects across the columns of the context basis, in the
    order of context_spec["names"]. context_spec is the recipe from fit_contexts and scale the GenotypeScale of the
    training people (load_genotype_scale); the file records the identity of both, and summit pgs refuses a prior made
    with another recipe or scale. provenance is a nonempty dict saying where the covariance came from. geometry, which
    the spectral candidates need, is a dict with the context metric (the covariance of the non-intercept context
    columns), the reference sample and the anchor. The file must not exist yet.
    """
    omega = psd(covariance, name="prior covariance")
    names = context_spec.get("names") if isinstance(context_spec, dict) else None
    if names is not None and len(names) != omega.shape[0]:
        raise ValueError(f"the prior covariance is {omega.shape[0]} x {omega.shape[0]}, and the context recipe has "
                         f"{len(names)} columns ({', '.join(map(str, names))})")
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("a prior needs a provenance: a nonempty dict saying where the covariance came from")
    value = {"kind": "summit.prediction.prior", "schema_version": 1, "covariance": omega.tolist(),
             "context_identity": context_identity(context_spec), "scale_identity": scale.identity,
             "provenance": provenance}
    if geometry is not None:
        closed(geometry, ("metric", "reference", "anchor"), name="prior geometry")
        value["geometry"] = dict(geometry, metric=np.asarray(geometry["metric"], dtype=float).tolist())
    write_json(path, value)
    return path


def load_prior(path, *, context_spec, scale):
    value = read_json(path)
    closed(value, ("kind", "schema_version", "covariance", "context_identity", "scale_identity", "provenance"),
           ("raw_covariance", "coefficient_covariance", "geometry"), name="architecture prior")
    if value["kind"] != "summit.prediction.prior" or value["schema_version"] != 1:
        raise ValueError("unsupported architecture prior")
    if value["context_identity"] != digest(context_spec) or value["scale_identity"] != scale.identity:
        raise ValueError("prior context or exact genotype scale identity mismatch")
    if not value["provenance"]:
        raise ValueError("architecture prior requires fitting/PSD provenance")
    return psd(value["covariance"]), value
