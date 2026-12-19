import json
import numpy as np
import pytest
from bed_reader import to_bed

from summit.context.reference_zpass_cli import run_zpass,file_sha256,authenticated_reference
from summit.context.cross_trait_zpass import load_array_artifact,ZMomentAccumulator
from summit.context.spec import array_sha256


def _sealed_reference(tmp_path,trait_sources):
    """A one-chromosome sealed reference whose manifest lists trait_sources (name -> checksum, or None for the
    master input's checksum)."""
    rng=np.random.default_rng(29);n,m,q,c=27,23,3,4
    raw=rng.integers(0,3,size=(n,m)).astype(float);raw[2,1]=np.nan
    prefix=tmp_path/'geno';to_bed(str(prefix)+'.bed',raw)
    rows=np.arange(n,dtype=np.uint32);phi=np.c_[np.ones(n),rng.normal(size=(n,q-1))]
    u=np.linalg.qr(np.c_[phi,rng.normal(size=n)])[0]
    master=tmp_path/'master.npz';np.savez(master,rows=rows,phi=phi,fixed=u)
    a=rng.uniform(size=(m,2));annotations=tmp_path/'annotations.npy';np.save(annotations,a)
    mean=np.nanmean(raw,axis=0);x=np.nan_to_num(raw-mean);inverse=1/np.sqrt(np.sum(x*x,axis=0)/(n-1))
    root=tmp_path/'ref';root.mkdir();chrom=root/'chr22';chrom.mkdir()
    np.savez(chrom/'reference_aux.npz',affine_mean=mean,affine_inverse_scale=inverse)
    (chrom/'reference.npz').write_bytes(b'authenticated payload for Z-only test')
    panel=dict(chromosome=22,m=m,global_start=0,bed_size=(tmp_path/'geno.bed').stat().st_size,
        bim_sha256=file_sha256(str(prefix)+'.bim'),fam_sha256=file_sha256(str(prefix)+'.fam'),annotation_sha256=array_sha256(a))
    sources={name:(file_sha256(master) if checksum is None else checksum) for name,checksum in trait_sources.items()}
    manifest=root/'MANIFEST.json'
    manifest.write_text(json.dumps(dict(panels=[panel],trait_sources=sources,
        annotation_names=['a','b'],njack=4,variants=m)))
    (chrom/'REFERENCE_COMPLETE.json').write_text(json.dumps(dict(passed=True,manifest_sha256=file_sha256(manifest),
        files={name:file_sha256(chrom/name) for name in ('reference.npz','reference_aux.npz')})))
    expected_z=np.einsum('nj,na,nc->jac',x*inverse,phi,u)
    return dict(manifest=manifest,root=root,master=master,prefix=prefix,annotations=annotations,a=a,m=m,q=q,c=c,
                expected_z=expected_z)


def _native_threads(gxeldcore):
    """The native runtime fixes its BLAS thread count at first use in a process: reuse it when an earlier test in the
    session configured one (the live BLAS count may since have been changed by threadpoolctl), else the live count."""
    build=gxeldcore.build_info()
    if build.get('blas_runtime_environment_immutable'):
        return int(build['blas_runtime_threads'])
    return int(gxeldcore.configured_blas_threads()) or int(build['blas_runtime_threads'])


def test_native_zpass_bed_scaling_ledger_and_hashes(tmp_path):
    from summit import gxeldcore
    ref=_sealed_reference(tmp_path,{'height_raw':None})
    output=tmp_path/'z.npz'
    threads=_native_threads(gxeldcore)
    run_zpass(manifest_path=ref['manifest'],reference_root=ref['root'],chromosome=22,master_input=ref['master'],
        bed_prefix=ref['prefix'],annotations_path=ref['annotations'],output=output,threads=threads,width=7)
    arrays,provenance=load_array_artifact(output,kind='summit.cross_trait.z_moments')
    m=ref['m'];groups=np.arange(m)*4//m
    expected=ZMomentAccumulator(np.unique(groups),2,ref['q'],ref['c'])
    expected.add(ref['expected_z'],ref['a'],groups)
    np.testing.assert_allclose(arrays['block_products'],expected.products,atol=1e-10,rtol=1e-11)
    assert provenance['execution_ledger']['observed_genotype_passes']==1
    assert provenance['execution_ledger']['retained_variant_visits']==m
    assert provenance['execution_ledger']['protected_tn_calls']==4
    assert provenance['master_trait']=='height_raw'


def test_zpass_master_input_may_be_any_trait_source(tmp_path):
    from summit import gxeldcore
    ref=_sealed_reference(tmp_path,{'ldl_direct':None,'other_trait':'0'*64})
    threads=_native_threads(gxeldcore)
    found=tmp_path/'found.npz';named=tmp_path/'named.npz'
    common=dict(manifest_path=ref['manifest'],reference_root=ref['root'],chromosome=22,master_input=ref['master'],
                bed_prefix=ref['prefix'],annotations_path=ref['annotations'],threads=threads,width=7)
    run_zpass(output=found,**common)
    run_zpass(output=named,master_trait='ldl_direct',**common)
    products=[]
    for path in (found,named):
        arrays,provenance=load_array_artifact(path,kind='summit.cross_trait.z_moments')
        assert provenance['master_trait']=='ldl_direct'
        products.append(arrays['block_products'])
    np.testing.assert_array_equal(products[0],products[1])


def test_zpass_refuses_a_master_input_that_is_not_the_named_trait(tmp_path):
    ref=_sealed_reference(tmp_path,{'ldl_direct':None,'other_trait':'0'*64})
    args=(ref['manifest'],ref['root'],22,ref['master'])
    with pytest.raises(ValueError,match="checksum differs from that of trait source 'other_trait'"):
        authenticated_reference(*args,master_trait='other_trait')
    with pytest.raises(ValueError,match="master trait 'height_raw' is not among the manifest trait sources"):
        authenticated_reference(*args,master_trait='height_raw')


def test_zpass_refuses_a_master_input_outside_the_trait_sources(tmp_path):
    ref=_sealed_reference(tmp_path,{'other_trait':'0'*64})
    with pytest.raises(ValueError,match='master cohort checksum differs from every manifest trait source'):
        authenticated_reference(ref['manifest'],ref['root'],22,ref['master'])
