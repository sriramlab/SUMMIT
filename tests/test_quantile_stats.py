"""summit.quantile.stats: values against the reference implementation of the cross-quantile analysis, identities of the
liability-scale profile, rank-one matrices, the pooled analysis, and synthetic individual-level validation."""
import numpy as np
import pytest

from summit.quantile.matrix import GeneticCovariance, jack_se
from summit.quantile.phenotypes import INDICATORS, SUFFIXES, TAILS4, phenotype_names, rank_phenotypes
from summit.quantile.stats import (PREVALENCE, analyze, beyond, cutoffs, liab_conv, onefactor, partial_matrix, parts,
                                   pool)


def _synthetic(p=13, B=20):
    """Deterministic positive-definite matrix and replicates: 11 phenotypes of a trait and two partners."""
    i = np.arange(p)[:, None]
    k = np.arange(3)[None, :]
    L = np.sin(1.3 * i + 0.7 * k + 0.1) * np.array([0.5, 0.12, 0.05])
    G = L @ L.T + 0.002 * np.eye(p)
    Gr = np.empty((B, p, p))
    for b in range(B):
        Lb = L * (1 + 0.03 * np.cos(0.9 * b + 0.4 * i + 0.2 * k))
        Gr[b] = Lb @ Lb.T + 0.002 * (1 + 0.05 * np.sin(b)) * np.eye(p)
    return G, Gr


# Computed with the reference implementation of the analysis (onefactor, beyond, partial_matrix, the liability-scale parts) on
# _synthetic(); synthetic numbers only.
EXPECTED = {
    'onefactor.z.h2': 0.01438940495116463,
    'onefactor.z.h2_se': 0.0024458903679269776,
    'onefactor.lo01.h2': 0.2557882131490975,
    'onefactor.lo01.h2_se': 0.04624935258536885,
    'onefactor.lo01.rg_ref': 0.5661519711281108,
    'onefactor.lo01.rg_ref_se': 0.004561417962429709,
    'onefactor.lo01.P': 0.17380091484683263,
    'onefactor.lo01.P_se': 0.0306674765106483,
    'onefactor.lo01.P_z': 5.667271475254439,
    'onefactor.lo01.P_jackbias_corrected': 0.18050032095820434,
    'onefactor.lo01.frac_off': 0.6794719455877549,
    'onefactor.lo01.h2ratio': 247.74713692287486,
    'onefactor.lo01.h2ratio_se': 12.789837947774327,
    'onefactor.lo01.proj': 8.911223697343322,
    'onefactor.lo01.proj_se': 0.24668515261287643,
    'onefactor.lo05.h2': 0.050277672152881724,
    'onefactor.lo05.h2_se': 0.00870050264911411,
    'onefactor.lo05.rg_ref': 0.2225652656695457,
    'onefactor.lo05.rg_ref_se': 0.011471163759239143,
    'onefactor.lo05.P': 0.04778715270605833,
    'onefactor.lo05.P_se': 0.008306200786819441,
    'onefactor.lo05.P_z': 5.753190168709693,
    'onefactor.lo05.P_jackbias_corrected': 0.0498777148789904,
    'onefactor.lo05.frac_off': 0.9504647025174445,
    'onefactor.lo05.h2ratio': 15.603010385156395,
    'onefactor.lo05.h2ratio_se': 1.800098414037249,
    'onefactor.lo05.proj': 0.8791471782654622,
    'onefactor.lo05.proj_se': 0.016377256944471355,
    'onefactor.lo20.h2': 0.16107820651179933,
    'onefactor.lo20.h2_se': 0.028661815649690402,
    'onefactor.lo20.rg_ref': -0.6469117791089709,
    'onefactor.lo20.rg_ref_se': 0.004076285338146702,
    'onefactor.lo20.P': 0.09366780664743937,
    'onefactor.lo20.P_se': 0.016606028880566726,
    'onefactor.lo20.P_z': 5.640590373599465,
    'onefactor.lo20.P_jackbias_corrected': 0.09740495024105345,
    'onefactor.lo20.frac_off': 0.5815051500500659,
    'onefactor.lo20.h2ratio': 22.851568007201067,
    'onefactor.lo20.h2ratio_se': 4.260024915470328,
    'onefactor.lo20.proj': 3.092452671310318,
    'onefactor.lo20.proj_se': 0.2901730230380015,
    'onefactor.hi50.h2': 0.17670128398916293,
    'onefactor.hi50.h2_se': 0.032012014732650265,
    'onefactor.hi50.rg_ref': -0.44916251616358577,
    'onefactor.hi50.rg_ref_se': 0.005778442573651622,
    'onefactor.hi50.P': 0.14105233606904954,
    'onefactor.hi50.P_se': 0.02621119790666783,
    'onefactor.hi50.P_z': 5.381376943217366,
    'onefactor.hi50.P_jackbias_corrected': 0.14531475564030716,
    'onefactor.hi50.frac_off': 0.7982530340735965,
    'onefactor.hi50.h2ratio': 19.28931243314923,
    'onefactor.hi50.h2ratio_se': 4.672441813748728,
    'onefactor.hi50.proj': 1.9727037938307688,
    'onefactor.hi50.proj_se': 0.21767696198709685,
    'onefactor.hi20.h2': 0.03912627086351621,
    'onefactor.hi20.h2_se': 0.006710223916909672,
    'onefactor.hi20.rg_ref': 0.8019196164940735,
    'onefactor.hi20.rg_ref_se': 0.00806646551728635,
    'onefactor.hi20.P': 0.01396514143755306,
    'onefactor.hi20.P_se': 0.0021290658342368912,
    'onefactor.hi20.P_z': 6.559281170635339,
    'onefactor.hi20.P_jackbias_corrected': 0.01400192097298586,
    'onefactor.hi20.frac_off': 0.356924928681998,
    'onefactor.hi20.h2ratio': 5.55069899813117,
    'onefactor.hi20.h2ratio_se': 1.5858327331573652,
    'onefactor.hi20.proj': 1.889316319224487,
    'onefactor.hi20.proj_se': 0.28098448253381,
    'onefactor.hi05.h2': 0.25927615637005647,
    'onefactor.hi05.h2_se': 0.04842704816535423,
    'onefactor.hi05.rg_ref': 0.5374636426311,
    'onefactor.hi05.rg_ref_se': 0.00621183477078313,
    'onefactor.hi05.P': 0.18437978756982243,
    'onefactor.hi05.P_se': 0.03584049009050417,
    'onefactor.hi05.P_z': 5.144454975482417,
    'onefactor.hi05.P_jackbias_corrected': 0.18285148603710688,
    'onefactor.hi05.frac_off': 0.7111328328497091,
    'onefactor.hi05.h2ratio': 80.46292493741782,
    'onefactor.hi05.h2ratio_se': 26.273062066525487,
    'onefactor.hi05.proj': 4.821109539027129,
    'onefactor.hi05.proj_se': 0.7543336503989674,
    'onefactor.hi01.h2': 0.019563247603671716,
    'onefactor.hi01.h2_se': 0.0030325709557126102,
    'onefactor.hi01.rg_ref': -0.08728699430720295,
    'onefactor.hi01.rg_ref_se': 0.004015394807765558,
    'onefactor.hi01.P': 0.019414194841137787,
    'onefactor.hi01.P_se': 0.0029963847458513507,
    'onefactor.hi01.P_z': 6.479206272831866,
    'onefactor.hi01.P_jackbias_corrected': 0.018862327468384454,
    'onefactor.hi01.frac_off': 0.9923809806248143,
    'onefactor.hi01.h2ratio': 18.94824833033969,
    'onefactor.hi01.h2ratio_se': 6.0656846326057705,
    'onefactor.hi01.proj': 0.3799566701015891,
    'onefactor.hi01.proj_se': 0.0779388808736655,
    'onefactor.hz2.h2': 0.21022795321567478,
    'onefactor.hz2.h2_se': 0.038238123765916565,
    'onefactor.hz2.rg_ref': -0.6111228866589881,
    'onefactor.hz2.rg_ref_se': 0.008039189187887392,
    'onefactor.hz2.P': 0.1317138709129726,
    'onefactor.hz2.P_se': 0.02506185485333366,
    'onefactor.hz2.P_z': 5.255551581628141,
    'onefactor.hz2.P_jackbias_corrected': 0.12542905076911648,
    'onefactor.hz2.frac_off': 0.6265288174015857,
    'onefactor.hz3.h2': 0.1231839781754061,
    'onefactor.hz3.h2_se': 0.021878066885424156,
    'onefactor.hz3.rg_ref': -0.3923335900159279,
    'onefactor.hz3.rg_ref_se': 0.00543670790164825,
    'onefactor.hz3.P': 0.10422280477579483,
    'onefactor.hz3.P_se': 0.01850143449993064,
    'onefactor.hz3.P_z': 5.633228319468177,
    'onefactor.hz3.P_jackbias_corrected': 0.09831132294602196,
    'onefactor.hz3.frac_off': 0.8460743541452138,
    'onefactor.expz.h2': 0.08169327908446995,
    'onefactor.expz.h2_se': 0.014284287016048064,
    'onefactor.expz.rg_ref': 0.7226031494736952,
    'onefactor.expz.rg_ref_se': 0.009328353192298699,
    'onefactor.expz.P': 0.039036699486098884,
    'onefactor.expz.P_se': 0.0070884774220695045,
    'onefactor.expz.P_z': 5.50706409313807,
    'onefactor.expz.P_jackbias_corrected': 0.036459658576801335,
    'onefactor.expz.frac_off': 0.4778446883706965,
    'omnibus.ind7.z': 8.340853254521992,
    'omnibus.ind7.sumZ': 40.62537137973059,
    'omnibus.tails4.z': 11.231078888922793,
    'omnibus.tails4.sumZ': 23.044122892278416,
    'omnibus.hermite2.z': 5.576205557223182,
    'omnibus.hermite2.sumZ': 10.888779901096317,
    'omnibus.all10.z': 11.968198814723982,
    'omnibus.all10.sumZ': 57.02121537396497,
    'b2.lo01.P_z': 3.208874238844053,
    'b2.lo05.P_z': 7.053132630514802,
    'b2.lo20.P_z': 4.837388300518169,
    'b2.hi50.P_z': 7.050536946554718,
    'b2.hi20.P_z': 12.590913442256051,
    'b2.hi05.P_z': 7.993991416884206,
    'b2.hi01.P_z': 8.422900334058372,
    'b2.hz3.P_z': 6.0563976530592,
    'b2.expz.P_z': 5.99305906127149,
    'b2.omnibus.ind7.z': 9.192221459705394,
    'b2.omnibus.tails4.z': 8.911133582167318,
    'b3.lo01.P_z': 3.824201507586225,
    'b3.lo05.P_z': 5.8821695376230405,
    'b3.lo20.P_z': 5.828806926029527,
    'b3.hi50.P_z': 5.680210733133681,
    'b3.hi20.P_z': 10.38360676616761,
    'b3.hi05.P_z': 7.000397776427554,
    'b3.hi01.P_z': 9.950071883928345,
    'b3.expz.P_z': 5.911850341891072,
    'b3.omnibus.ind7.z': 7.355817544578801,
    'b3.omnibus.tails4.z': 7.140523253975857,
    'partial.lo01.hi01': 0.05194740849788892,
    'partial.lo01.hi01.se': 0.003446540501896142,
    'parts.lo01.H': 247.74713692287486,
    'parts.lo01.H.se': 12.789837947774327,
    'parts.lo01.T': 79.40990778409318,
    'parts.lo01.T.se': 4.3930024872399915,
    'parts.lo01.S': 163.65320137987186,
    'parts.lo01.S.se': 9.095417536918713,
    'parts.lo01.R': 4.684027758909821,
    'parts.lo01.R.se': 0.7445318013688687,
    'parts.lo01.rg': -0.5661519711281108,
    'parts.lo01.rg.se': 0.004561417962429709,
    'parts.lo01.proj': -8.911223697343322,
    'parts.lo01.proj.se': 0.24668515261287643,
    'parts.lo01.qlevel': -1.0689533760833339,
    'parts.lo01.qlevel.se': 0.1019547495727386,
    'parts.lo01.qspread': 1.5345592807739525,
    'parts.lo01.qspread.se': 0.13367956506685244,
    'parts.lo05.H': 15.603010385156395,
    'parts.lo05.H.se': 1.800098414037249,
    'parts.lo05.T': 0.7728997610521244,
    'parts.lo05.T.se': 0.0287760061225527,
    'parts.lo05.S': 13.302756197214611,
    'parts.lo05.S.se': 1.8048647596252065,
    'parts.lo05.R': 1.5273544268896586,
    'parts.lo05.R.se': 0.12371212540996931,
    'parts.lo05.rg': -0.2225652656695457,
    'parts.lo05.rg.se': 0.011471163759239143,
    'parts.lo05.proj': -0.8791471782654622,
    'parts.lo05.proj.se': 0.016377256944471355,
    'parts.lo05.qlevel': -0.10545884338659037,
    'parts.lo05.qlevel.se': 0.010010006473711766,
    'parts.lo05.qspread': 0.43751428078216587,
    'parts.lo05.qspread.se': 0.04057099210024159,
    'parts.lo20.H': 22.851568007201067,
    'parts.lo20.H.se': 4.260024915470328,
    'parts.lo20.T': 9.563263524294324,
    'parts.lo20.T.se': 1.7949935150078669,
    'parts.lo20.S': 12.792446016899493,
    'parts.lo20.S.se': 2.4828644541776854,
    'parts.lo20.R': 0.4958584660072489,
    'parts.lo20.R.se': 0.03656255626202943,
    'parts.lo20.rg': 0.6469117791089709,
    'parts.lo20.rg.se': 0.004076285338146702,
    'parts.lo20.proj': 3.092452671310318,
    'parts.lo20.proj.se': 0.2901730230380015,
    'parts.lo20.qlevel': 0.3709577759068717,
    'parts.lo20.qlevel.se': 0.03333698779527004,
    'parts.lo20.qspread': -0.4290404247306771,
    'parts.lo20.qspread.se': 0.03893354553759281,
    'parts.hi50.H': 19.28931243314923,
    'parts.hi50.H.se': 4.672441813748728,
    'parts.hi50.T': 3.8915602581943083,
    'parts.hi50.T.se': 0.8591923289518233,
    'parts.hi50.S': 14.758692890430908,
    'parts.hi50.S.se': 3.7884702902650833,
    'parts.hi50.R': 0.6390592845240146,
    'parts.hi50.R.se': 0.051847040619812663,
    'parts.hi50.rg': -0.44916251616358577,
    'parts.hi50.rg.se': 0.005778442573651622,
    'parts.hi50.proj': -1.9727037938307688,
    'parts.hi50.proj.se': 0.21767696198709685,
    'parts.hi50.qlevel': -0.2366373521805395,
    'parts.hi50.qlevel.se': 0.019412534209017805,
    'parts.hi50.qspread': 0.4608349037890736,
    'parts.hi50.qspread.se': 0.044475697117303974,
    'parts.hi20.H': 5.55069899813117,
    'parts.hi20.H.se': 1.5858327331573652,
    'parts.hi20.T': 3.569516154087964,
    'parts.hi20.T.se': 1.062742872947167,
    'parts.hi20.S': 1.5218378861830286,
    'parts.hi20.S.se': 0.46916958549214877,
    'parts.hi20.R': 0.4593449578601778,
    'parts.hi20.R.se': 0.08206312483652048,
    'parts.hi20.rg': 0.8019196164940735,
    'parts.hi20.rg.se': 0.00806646551728635,
    'parts.hi20.proj': 1.889316319224487,
    'parts.hi20.proj.se': 0.28098448253381,
    'parts.hi20.qlevel': 0.22663453713169024,
    'parts.hi20.qlevel.se': 0.020882681182217984,
    'parts.hi20.qspread': -0.14798088259742198,
    'parts.hi20.qspread.se': 0.014876626046029564,
    'parts.hi05.H': 80.46292493741782,
    'parts.hi05.H.se': 26.273062066525487,
    'parts.hi05.T': 23.243097187298382,
    'parts.hi05.T.se': 7.281854351390539,
    'parts.hi05.S': 55.555586383204925,
    'parts.hi05.S.se': 18.911353590050485,
    'parts.hi05.R': 1.664241366914517,
    'parts.hi05.R.se': 0.16354740989482403,
    'parts.hi05.rg': 0.5374636426311,
    'parts.hi05.rg.se': 0.00621183477078313,
    'parts.hi05.proj': 4.821109539027129,
    'parts.hi05.proj.se': 0.7543336503989674,
    'parts.hi05.qlevel': 0.578320272640785,
    'parts.hi05.qlevel.se': 0.04882836065168753,
    'parts.hi05.qspread': -0.8940983333880805,
    'parts.hi05.qspread.se': 0.09041876367263602,
    'parts.hi01.H': 18.94824833033969,
    'parts.hi01.H.se': 6.0656846326057705,
    'parts.hi01.T': 0.1443670711546878,
    'parts.hi01.T.se': 0.0593612937856428,
    'parts.hi01.S': 14.602733873410509,
    'parts.hi01.S.se': 5.097836519753165,
    'parts.hi01.R': 4.201147385774496,
    'parts.hi01.R.se': 1.0667998959966545,
    'parts.hi01.rg': -0.08728699430720295,
    'parts.hi01.rg.se': 0.004015394807765558,
    'parts.hi01.proj': -0.3799566701015891,
    'parts.hi01.proj.se': 0.0779388808736655,
    'parts.hi01.qlevel': -0.045578023744546024,
    'parts.hi01.qlevel.se': 0.005568196045219441,
    'parts.hi01.qspread': -0.4583935548179017,
    'parts.hi01.qspread.se': 0.043225872646445465,
    'liab_conv.0.01': 13.937052981393231,
    'liab_conv.0.5': 1.5707963267948966,
}


def _close(key, value):
    assert value == pytest.approx(EXPECTED[key], rel=1e-10, abs=1e-14), key


def test_values_equal_the_reference_implementation():
    G, Gr = _synthetic()
    o = list(range(11))
    Go, Gro = G[np.ix_(o, o)], Gr[:, o][:, :, o]
    per, om = onefactor(SUFFIXES, Go, Gro, ref="z", prev=PREVALENCE)
    for key in EXPECTED:
        part = key.split(".")
        if part[0] == "onefactor":
            _close(key, per[part[1]][part[2]])
        elif part[0] == "omnibus":
            _close(key, om[part[1]][part[2]])
    for tag, ref in (("b2", ("z", "hz2")), ("b3", ("z", "hz2", "hz3"))):
        pb, ob = beyond(SUFFIXES, Go, Gro, ref=ref)
        for n, d in pb.items():
            _close(f"{tag}.{n}.P_z", d["P_z"])
        for k, d in ob.items():
            _close(f"{tag}.omnibus.{k}.z", d["z"])
    nm, P, Pse, _ = partial_matrix(SUFFIXES, Go, Gro, ref=("z",))
    _close("partial.lo01.hi01", P[nm.index("lo01"), nm.index("hi01")])
    _close("partial.lo01.hi01.se", Pse[nm.index("lo01"), nm.index("hi01")])
    nm = list(SUFFIXES) + ["p1", "p2"]
    f, r = parts(nm, G), parts(nm, Gr)
    for k in INDICATORS:
        for q in ("H", "T", "S", "R", "rg", "proj", "qlevel", "qspread"):
            _close(f"parts.{k}.{q}", f[k][q])
            _close(f"parts.{k}.{q}.se", jack_se(r[k][q]))
    _close("liab_conv.0.01", liab_conv(0.01))
    _close("liab_conv.0.5", liab_conv(0.5))
    assert liab_conv(0.5) == pytest.approx(np.pi / 2, rel=1e-14)       # 0.25 / phi(0)^2


def test_liability_profile_identities():
    G, Gr = _synthetic()
    nm = list(SUFFIXES) + ["p1", "p2"]
    f = parts(nm, G)
    z, s = nm.index("z"), nm.index("hz2")
    for k in INDICATORS:
        d = f[k]
        assert d["T"] == pytest.approx(d["rg"] ** 2 * d["H"], rel=1e-12)
        assert d["proj"] ** 2 == pytest.approx(d["T"], rel=1e-12)
        assert d["R"] == pytest.approx(d["H"] - d["T"] - d["S"], abs=1e-15)
        i = nm.index(k)
        # S + T + R = H and, when z and hz2 span the genetics of the indicator, R = 0: here R is the variance off (z, hz2)
        Pb = G[i, i] - G[i, [z, s]] @ np.linalg.solve(G[np.ix_([z, s], [z, s])], G[[z, s], i])
        assert d["R"] == pytest.approx(liab_conv(PREVALENCE[k]) * Pb / G[z, z], rel=1e-9)
        assert np.sign(d["rg"]) == np.sign(d["proj"]) == np.sign(d["qlevel"])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")       # S and R are 0/0 for an exactly rank-one matrix
def test_one_genetic_index_gives_zero_off_factor_variance():
    rng = np.random.default_rng(3)
    v = rng.normal(size=13)
    G = np.outer(v, v)
    Gr = np.array([np.outer(v * (1 + 0.02 * rng.normal()), v * (1 + 0.02 * rng.normal())) for _ in range(30)])
    Gr = (Gr + np.transpose(Gr, (0, 2, 1))) / 2
    m = GeneticCovariance(names=phenotype_names("t") + ["a", "b"], comps=["total"], G=G[None], Gr=Gr[None], cov=np.eye(13),
                          se_summit=np.ones((13, 13)), n_snps=np.array([1]))
    per, _ = onefactor(SUFFIXES, G[:11, :11], Gr[:, :11, :11], prev=PREVALENCE)
    scale = np.abs(G).max()
    for n in SUFFIXES[1:]:
        assert abs(per[n]["P"]) < 1e-12 * scale and abs(abs(per[n]["rg_ref"]) - 1) < 1e-12
    rows, _ = cutoffs(m)
    for row in rows:
        assert row["T"] == pytest.approx(row["H"], rel=1e-10)      # S and R are undefined: hz2 has no variance off z
    # (the sequential tests need an invertible reference block, so the full analysis gets a tiny independent part)
    eps = 1e-10 * np.eye(13)
    m.G, m.Gr = (G + eps)[None], (Gr + eps)[None]
    partners = [r for r in analyze(m)["partners"] if r["phenotype"] != "z"]
    assert len(partners) == 20 and max(abs(r["Q"]) for r in partners) < 1e-9 * scale


def test_analyze_tables():
    G, Gr = _synthetic()
    m = GeneticCovariance(names=phenotype_names("t") + ["p_z", "d_x"], comps=["total"], G=G[None], Gr=Gr[None],
                          cov=np.eye(13), se_summit=np.ones((13, 13)), n_snps=np.array([1000]))
    res = analyze(m)
    assert [r["phenotype"] for r in res["per_phenotype"]] == list(SUFFIXES)
    assert len(res["omnibus"]) == 1 and {"ind7_z", "tails4_z", "hermite2_z", "all10_z"} <= set(res["omnibus"][0])
    assert len(res["beyond"]) == 9 + 2 + 8 + 2 and len(res["structure"]) == 16 and len(res["partners"]) == 22
    assert [r["cutoff"] for r in res["cutoffs"]] == list(INDICATORS)
    c = res["cutoffs"][0]
    assert c["shortfall"] == pytest.approx(1 - c["proj"]) and c["h2_z"] == G[0, 0]
    # multi-component matrices: one-factor statistics per component; sequential tests and structure only on the total
    m2 = GeneticCovariance(names=m.names, comps=["bin0", "total"], G=np.stack([G / 2, G]), Gr=np.stack([Gr / 2, Gr]),
                           cov=m.cov, se_summit=m.se_summit, n_snps=m.n_snps)
    res2 = analyze(m2)
    assert len(res2["omnibus"]) == 2 and len(res2["beyond"]) == len(res["beyond"])
    assert res2["omnibus"][0]["ind7_z"] == pytest.approx(res["omnibus"][0]["ind7_z"], rel=1e-12)


def test_pool_weights_traits_by_heritability_of_z():
    G, Gr = _synthetic()
    res = []
    for t, f in (("a", 1.0), ("b", 0.5), ("c", 2.0)):
        m = GeneticCovariance(names=phenotype_names(t), comps=["total"], G=(G[:11, :11] * f)[None],
                              Gr=(Gr[:, :11, :11] * f)[None], cov=np.eye(11), se_summit=np.ones((11, 11)),
                              n_snps=np.array([1]))
        res.append(analyze(m))
    rows = pool(res)
    assert [r["cutoff"] for r in rows] == list(INDICATORS) and rows[0]["n_traits"] == 3
    for r in rows:
        one = [c for c in res[0]["cutoffs"] if c["cutoff"] == r["cutoff"]][0]
        # every trait has the same parts (G scaled), so the pooled value is that of one trait (spread counted or not)
        assert r["H"] == pytest.approx(one["H_bc"], rel=1e-10) and r["T"] == pytest.approx(one["T_bc"], rel=1e-10)
        assert r["H_jse"] == pytest.approx(jack_se(np.array([x[0] for x in res[0]["replicates"][1][r["cutoff"]]])), rel=1e-9)
        assert r["rg_pooled"] == pytest.approx(np.sqrt(r["T"] / r["H"]))
        if r["cutoff"] in TAILS4 and r["T"] < 1:
            assert r["share_h2"] == pytest.approx(np.log(r["H"]) / np.log(r["T"]))
            assert r["shortfall"] == pytest.approx(1 - np.sqrt(r["T"]))
    g1 = pool(res, groups={"a": "x", "b": "x", "c": "y"}, n_boot=200, rng=np.random.default_rng(1))
    g2 = pool(res, groups={"a": "x", "b": "x", "c": "y"}, n_boot=200, rng=np.random.default_rng(1))
    assert g1 == g2 and g1[0]["n_groups"] == 2 and g1[0]["H_lo"] <= g1[0]["H_hi"]
    with pytest.raises(ValueError):
        pool([res[0], res[0]])


def _simulate(scenario, seed=0, N=20000, M=1000, NB=50):
    """Individual-level simulation with independent SNPs and the moment estimator of the genetic covariance matrix of the
    11 phenotypes, C = B'B - M R / N (B: standardized marginal effects; R: phenotypic correlation), with a delete-one-block
    jackknife; sizes give a per-SNP signal N h2 / M of 8."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.05, 0.5, M)
    X = rng.binomial(2, f, size=(N, M)).astype(float)
    X -= X.mean(0)
    X /= X.std(0)
    a = rng.normal(0, np.sqrt(0.4 / M), M)
    G = X @ a
    e = rng.normal(0, np.sqrt(0.6), N)
    strata = None
    if scenario == "monotone":                           # one genetic index on a hidden scale
        y = np.exp((G + e) / 2)
    elif scenario == "amplified":                        # one genetic index amplified by a non-genetic factor
        y = G * np.exp(0.4 * e / np.sqrt(0.6)) + e
    elif scenario == "spread":                           # a second, independent index acting on the spread
        G2 = X @ rng.normal(0, np.sqrt(0.4 / M), M)
        y = G + e * np.exp(0.35 * G2 / G2.std())
    elif scenario in ("within", "pooled"):               # two groups, the second with twice the spread and rg 0.5
        s = (rng.random(N) < 0.5).astype(np.int64)
        Gb = X @ (0.5 * a + np.sqrt(0.75) * rng.normal(0, np.sqrt(0.4 / M), M))
        y = np.where(s == 1, 2.0 * (Gb + e), G + e)
        strata = s if scenario == "within" else None
    ph = rank_phenotypes(y, strata)
    Y = np.column_stack([ph[k] for k in SUFFIXES])
    if scenario in ("within", "pooled"):                 # the group enters the GWAS as a covariate
        Z = np.column_stack([np.ones(N), s])
        Y = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
    Y = (Y - Y.mean(0)) / Y.std(0)
    R = np.corrcoef(Y.T)
    B = X.T @ Y / N
    blk = np.repeat(np.arange(NB), M // NB)
    S = np.array([B[blk == b].T @ B[blk == b] for b in range(NB)])
    tot = S.sum(0)
    mb = M // NB
    C = tot - M * R / N
    Cr = (tot[None] - S - (M - mb) * R[None] / N) * (M / (M - mb))
    return C, Cr


@pytest.mark.parametrize("scenario", ["monotone", "amplified", "within"])
def test_one_genetic_index_is_not_rejected(scenario):
    C, Cr = _simulate(scenario)
    per, om = onefactor(SUFFIXES, C, Cr, prev=PREVALENCE)
    assert per["z"]["h2"] > 0.25
    assert om["ind7"]["z"] < 3 and om["all10"]["z"] < 3 and per["hz2"]["P_z"] < 3


def test_a_second_genetic_index_is_detected():
    C, Cr = _simulate("spread")
    per, om = onefactor(SUFFIXES, C, Cr, prev=PREVALENCE)
    assert om["ind7"]["z"] > 6 and per["hz2"]["P_z"] > 6
    for k in TAILS4:                                     # the spread adds genetic signal at both ends
        assert per[k]["P"] > 0
    pb, ob = beyond(SUFFIXES, C, Cr, ref=("z", "hz2"))   # nothing beyond level and spread
    assert abs(ob["ind7"]["z"]) < 3


def test_ranks_pooled_over_groups_create_a_spurious_dimension():
    C, Cr = _simulate("pooled")
    _, om = onefactor(SUFFIXES, C, Cr, prev=PREVALENCE)
    assert om["ind7"]["z"] > 3


def test_pool_bounds_the_shortfall_where_t_falls_below_zero():
    """Bootstrap draws with T <= 0 (a score with no accuracy) give shortfall 1, without a warning."""
    import copy
    import warnings
    G, Gr = _synthetic()
    res = []
    for t, f in (("a", 1.0), ("b", 0.5), ("c", 2.0)):
        m = GeneticCovariance(names=phenotype_names(t), comps=["total"], G=(G[:11, :11] * f)[None],
                              Gr=(Gr[:, :11, :11] * f)[None], cov=np.eye(11), se_summit=np.ones((11, 11)),
                              n_snps=np.array([1]))
        res.append(copy.deepcopy(analyze(m)))
    for row in res[2]["cutoffs"]:
        if row["cutoff"] in TAILS4:
            row["T_bc"] = -0.5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows = pool(res, groups={"a": "x", "b": "x", "c": "y"}, n_boot=400, rng=np.random.default_rng(3))
    for r in rows:
        if r["cutoff"] in TAILS4 and "shortfall_hi" in r:
            assert r["shortfall_hi"] == 1.0 and r["shortfall_lo"] <= r["shortfall_hi"]
            assert r["shortfall"] == pytest.approx(1 - np.sqrt(max(r["T"], 0.0)))
