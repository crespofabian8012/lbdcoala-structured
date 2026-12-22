#!/usr/bin/env python3
"""
error_model_xml.py: add the lbdcoala GT16 genotype error model to a
structured-LBD BEAST2 XML.

The error model is the one used for the one-population analyses in the
lbdcoala package (CellPhy GT16 error model, Kozlov et al. 2022):

    P(aa | aa) = (1 - eps) + delta*eps/2        P(ab | ab) = (1 - delta)(1 - eps)
    P(ab | aa) = (1 - delta) eps/6              P(aa | ab) = delta/2 + eps/6 - delta*eps/3
    P(bb | aa) = delta eps/6                    P(cc | ab) = delta eps/6
    P(ac | ab) = (1 - delta) eps/6

delta is the allelic-dropout probability and eps the genotype error
probability (eps ~ 2 G for a per-allele error rate G). The structured tree
prior does not change: the error model enters only through the tip partial
likelihoods, so the posterior is

    p(tau, K, z, Delta, T, x, delta, eps | D)
        ∝ L_err(D | tau, delta, eps) p_struct(tau | K, z, Delta, T, x)
          p(K, z, Delta, T, x) p(delta) p(eps).

Changes made to the XML
  1. treeLikelihood -> lbdcoala.beast.evolution.likelihood.TreeLikelihoodWithError
     with a GT16ErrorModel child (parameters error.delta, error.epsilon)
  2. error.delta and error.epsilon added to the state
  3. Beta priors on both (default Beta(1, 2), as in the lbdcoala examples)
  4. scale operators on both
  5. both logged in the trace and screen logs
  6. optional: the ASC weight (constantSiteWeights, state AA) set to the
     OBSERVED number of invariant sites nInvobs; the true nInv is not known
     for data with errors

Used by generate_structured_beast2_xml.py (--error-model) and
fix_structured_xml.py (--add-error).

  python3 error_model_xml.py in.xml [--out out.xml] [--n-inv-obs N]
"""
import argparse
import re
import sys
from pathlib import Path

TLE_SPEC = "lbdcoala.beast.evolution.likelihood.TreeLikelihoodWithError"


def n_inv_obs_from_name(name: str):
    """nInvobs=NNN in a file name (simulator v3 data with errors), else None."""
    m = re.search(r"nInvobs=(\d+)", name)
    return int(m.group(1)) if m else None


def has_errors_in_name(name: str) -> bool:
    """True for simulated data sets with genotype errors."""
    return bool(re.search(r"(nInvobs|nSobs|fADO|mSeqE)=", name))


def _insert_before(xml, pattern, text, label):
    m = re.search(pattern, xml, flags=re.S)
    if not m:
        raise ValueError(f"error_model_xml: {label} not found")
    return xml[:m.start()] + text + xml[m.start():]


def _insert_after(xml, pattern, text, label):
    m = re.search(pattern, xml, flags=re.S)
    if not m:
        raise ValueError(f"error_model_xml: {label} not found")
    return xml[:m.end()] + text + xml[m.end():]


def set_constant_site_weight(xml: str, n_inv: int) -> str:
    """Put n_inv invariant sites in state AA (index 0) of the FilteredAlignment."""
    weights = " ".join([str(n_inv)] + ["0"] * 15)
    new, n = re.subn(r'constantSiteWeights="[^"]*"',
                     f'constantSiteWeights="{weights}"', xml, count=1)
    if n == 0:
        raise ValueError("error_model_xml: constantSiteWeights not found "
                         "(XML without ASC correction)")
    return new


def add_error_model(xml: str, delta_init: float = 0.1, eps_init: float = 0.01,
                    delta_prior=(1.0, 2.0), eps_prior=(1.0, 2.0),
                    n_inv_obs: int | None = None,
                    estimate: bool = True) -> str:
    """Return xml with the GT16 error model added (idempotent)."""
    if TLE_SPEC in xml:
        if n_inv_obs is not None:
            xml = set_constant_site_weight(xml, n_inv_obs)
        return xml

    # 1. likelihood
    m = re.search(r'<distribution id="treeLikelihood"[^>]*>', xml, flags=re.S)
    if not m:
        raise ValueError('error_model_xml: <distribution id="treeLikelihood"> not found')
    head = m.group(0)
    head_new = re.sub(r'spec="beast\.base\.evolution\.likelihood\.TreeLikelihood"',
                      f'spec="{TLE_SPEC}"', head)
    if head_new == head:
        raise ValueError("error_model_xml: treeLikelihood is not a standard TreeLikelihood")
    err_block = f'''
                <!-- GT16 genotype error model (lbdcoala; CellPhy formulas):
                     error.delta = allelic dropout, error.epsilon = genotype error
                     (epsilon ~ 2 G for a per-allele error rate G) -->
                <errorModel id="errorModel"
                            spec="lbdcoala.beast.evolution.errormodel.GT16ErrorModel"
                            delta="@error.delta" epsilon="@error.epsilon">
                    <datatype id="errorDatatype"
                              spec="lbdcoala.beast.evolution.datatype.NucleotideDiploid16"/>
                </errorModel>'''
    xml = xml[:m.start()] + head_new + err_block + xml[m.end():]
    # the old comment telling the user to do this by hand
    xml = re.sub(r'[ \t]*<!-- Standard TreeLikelihood for clean data.*?-->\n', "",
                 xml, count=1, flags=re.S)

    # 2. state
    est = "true" if estimate else "false"
    state_params = f'''
        <!-- GT16 error model parameters -->
        <parameter id="error.delta" name="stateNode"
                   spec="beast.base.inference.parameter.RealParameter"
                   value="{delta_init}" lower="0.0" upper="1.0" estimate="{est}"/>
        <parameter id="error.epsilon" name="stateNode"
                   spec="beast.base.inference.parameter.RealParameter"
                   value="{eps_init}" lower="0.0" upper="1.0" estimate="{est}"/>
'''
    xml = _insert_before(xml, r"[ \t]*</state>", state_params, "</state>")

    # 3. priors (inside the prior CompoundDistribution)
    if estimate:
        priors = f'''

    <!-- Beta priors on the error model parameters -->
    <distribution id="errorDeltaPrior" spec="beast.base.inference.distribution.Prior"
                  x="@error.delta">
        <distr spec="beast.base.inference.distribution.Beta"
               alpha="{delta_prior[0]}" beta="{delta_prior[1]}"/>
    </distribution>
    <distribution id="errorEpsilonPrior" spec="beast.base.inference.distribution.Prior"
                  x="@error.epsilon">
        <distr spec="beast.base.inference.distribution.Beta"
               alpha="{eps_prior[0]}" beta="{eps_prior[1]}"/>
    </distribution>'''
        xml = _insert_after(xml, r'<distribution id="prior"[^>]*>', priors,
                            '<distribution id="prior">')

        # 4. operators
        ops = '''<!-- GT16 error model parameters -->
<operator id="errorDeltaScaler" spec="beast.base.evolution.operator.ScaleOperator"
          parameter="@error.delta" scaleFactor="0.75" weight="3.0"/>
<operator id="errorEpsilonScaler" spec="beast.base.evolution.operator.ScaleOperator"
          parameter="@error.epsilon" scaleFactor="0.75" weight="3.0"/>

'''
        xml = _insert_before(xml, r'[ \t]*(?:<!-- Loggers -->|<logger id="tracelog")',
                             ops, "loggers")
        xml = _insert_after(xml, r'<run id="mcmc".*?<distribution idref="posterior"/>',
                            '\n        <operator idref="errorDeltaScaler"/>'
                            '\n        <operator idref="errorEpsilonScaler"/>',
                            "MCMC run block")

    # 5. loggers
    for lid in ("tracelog", "screenlog"):
        xml = _insert_after(
            xml, rf'<logger id="{lid}".*?<log idref="posterior"/>',
            '\n        <log idref="error.delta"/>\n        <log idref="error.epsilon"/>',
            lid)

    # 6. ASC weight
    if n_inv_obs is not None:
        xml = set_constant_site_weight(xml, n_inv_obs)

    note = (f"<!-- GT16 error model added (error_model_xml.py): delta_init={delta_init}, "
            f"eps_init={eps_init}, Beta{tuple(delta_prior)} / Beta{tuple(eps_prior)} priors"
            + (f", nInvobs={n_inv_obs}" if n_inv_obs is not None else "") + " -->\n")
    xml = xml.replace("<beast ", note + "<beast ", 1)
    return xml


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("xml", nargs="+")
    ap.add_argument("--out", default=None, help="output file (one input only)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-inv-obs", type=int, default=None,
                    help="observed invariant sites (default: nInvobs= in the file name)")
    ap.add_argument("--delta-init", type=float, default=0.1)
    ap.add_argument("--eps-init", type=float, default=0.01)
    ap.add_argument("--delta-prior", default="1 2", help='Beta(a, b), e.g. "1 2"')
    ap.add_argument("--eps-prior", default="1 2", help='Beta(a, b), e.g. "1 2"')
    a = ap.parse_args()
    dp = tuple(float(v) for v in a.delta_prior.split())
    ep = tuple(float(v) for v in a.eps_prior.split())
    for f in a.xml:
        p = Path(f)
        nio = a.n_inv_obs if a.n_inv_obs is not None else n_inv_obs_from_name(p.name)
        xml = add_error_model(p.read_text(), a.delta_init, a.eps_init, dp, ep, nio)
        xml = re.sub(r'(fileName="[^"]*?)(\.(?:log|trees)")', r"\g<1>_err\2", xml)
        if a.out and len(a.xml) == 1:
            out = Path(a.out)
        else:
            outdir = Path(a.out_dir) if a.out_dir else p.parent
            outdir.mkdir(parents=True, exist_ok=True)
            out = outdir / (p.stem + "_err.xml")
        out.write_text(xml)
        print("wrote", out, f"(nInvobs={nio})" if nio is not None else "")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Root genotype fixed to the healthy reference (AA)
# ---------------------------------------------------------------------------
ROOT_REF_BLOCK = '''
                <!-- Root genotype fixed to homozygous reference (AA = state 0): the
                     LBD root is the healthy ancestor. Without this the root genotype
                     has frequency 1/16 each, and with high allelic dropout every
                     variable site can be explained as a heterozygous ROOT seen
                     through dropout, with no mutations (clock -> 0, delta -> 1). -->
                <rootFrequencies id="rootFreqsRef"
                                 spec="beast.base.evolution.substitutionmodel.Frequencies">
                    <parameter id="rootFreqParam" name="frequencies"
                               spec="beast.base.inference.parameter.RealParameter"
                               dimension="16" lower="0.0" upper="1.0" estimate="false"
                               value="1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"/>
                </rootFrequencies>'''


def add_root_reference(xml: str) -> str:
    """Insert <rootFrequencies> (all mass on AA) into the treeLikelihood."""
    if 'id="rootFreqsRef"' in xml:
        return xml
    m = re.search(r'<distribution id="treeLikelihood"[^>]*>', xml, flags=re.S)
    if not m:
        raise ValueError('add_root_reference: <distribution id="treeLikelihood"> not found')
    return xml[:m.end()] + ROOT_REF_BLOCK + xml[m.end():]
