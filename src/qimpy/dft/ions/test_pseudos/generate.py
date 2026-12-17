#!/usr/bin/env python3
"""Generate and compress the self-contained pseudopotentials for testing.

Requires Quantum ESPRESSO ``ld1.x`` (for UPF v2 files) and Vanderbilt USPP
``runatom.x`` (for binary ``.uspp`` files). Only keeps the ``*.xz`` compressed
pseudopotentials, with all intermediate generation done in a temporary directory.

IMPORTANT: these pseudopotentials should only be used for testing code correctness.
They strongly emphasize softness for quick tests over accuracy or transferability.
"""

from __future__ import annotations

import argparse
import lzma
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ld1", default=shutil.which("ld1.x"), help="Path to ld1.x")
    parser.add_argument(
        "--runatom",
        default=shutil.which("runatom.x") or "runatom.x",
        help="Path to Vanderbilt USPP runatom.x",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory for .xz pseudopotentials",
    )
    parser.add_argument("--sig-figs", type=int, default=8)
    parser.add_argument(
        "--elements", nargs="+", default=list(UPF_VARIANTS), choices=list(UPF_VARIANTS)
    )
    parser.add_argument("--skip-upf", action="store_true")
    parser.add_argument("--skip-uspp", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qimpy_gen_pseudos_") as tmp:
        work_dir = Path(tmp)
        for element in args.elements:
            if not args.skip_upf:
                for rel, us in UPF_VARIANTS[element]:
                    generate_upf(
                        element,
                        rel,
                        us,
                        ld1_exe=args.ld1,
                        work_dir=work_dir,
                        out_dir=args.out_dir,
                        sig_figs=args.sig_figs,
                    )
            if (not args.skip_uspp) and (element in USPP_SPECS):
                generate_uspp(
                    element,
                    runatom_exe=args.runatom,
                    work_dir=work_dir,
                    out_dir=args.out_dir,
                )


def generate_upf(
    element: str,
    rel: bool,
    us: bool,
    *,
    ld1_exe: str,
    work_dir: Path,
    out_dir: Path,
    sig_figs: int,
) -> None:
    """Run `ld1.x` for one UPF variant and write `<name>.upf.xz`."""
    rel_tag = "rel-pbe" if rel else "pbe"
    type_tag = "us" if us else "nc"
    upf_name = f"{element}.{rel_tag}-{type_tag}.upf"
    upf_path = work_dir / upf_name
    common = f"dft='PBE',\n   iswitch=3,\n   xmin={XMIN},\n   dx={DX},\n   rmax={RMAX}"
    inp_text = UPF_SPECS[(element, us)].format(
        rel=(2 if rel else 1), filename=upf_name, common=common
    )
    proc = subprocess.run(
        [ld1_exe], input=inp_text, text=True, cwd=work_dir, capture_output=True
    )
    if proc.returncode != 0 or not upf_path.exists():
        raise RuntimeError(
            f"ld1.x failed for {upf_name}:\n{proc.stdout}\n{proc.stderr}"
        )
    compressed = compress_upf_text(upf_path.read_text(), sig_figs=sig_figs)
    _write_xz(out_dir / f"{upf_name}.xz", compressed.encode("utf-8"))


def generate_uspp(
    element: str, *, runatom_exe: str, work_dir: Path, out_dir: Path
) -> None:
    """Run `runatom.x` for one non-relativistic USPP and write `<el>.pbe.uspp.xz`."""
    ae_in, ps_in = USPP_SPECS[element]
    (work_dir / f"{element}_ae.adat").write_text(ae_in)
    (work_dir / f"{element}_ps.adat").write_text(ps_in)
    uspp_file = work_dir / f"{element}.pbe.uspp"

    for args in (
        (
            f"{element}_ae.adat",
            f"{element}_ae.out",
            f"{element}.ae",
            f"{element}_ae.atwf",
            f"{element}_ae.logd",
            "dummy",
        ),
        (
            f"{element}_ps.adat",
            f"{element}_ps.out",
            f"{element}.ae",
            f"{element}_ps.atwf",
            f"{element}_ps.logd",
            f"{element}.pbe.uspp",
        ),
    ):
        proc = subprocess.run(
            [runatom_exe, *args], cwd=work_dir, capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"runatom.x failed for {element}:\n{proc.stdout}\n{proc.stderr}"
            )
    if not uspp_file.exists():
        raise RuntimeError(f"runatom.x did not produce {uspp_file}")
    _write_xz(out_dir / f"{element}.pbe.uspp.xz", uspp_file.read_bytes())


def compress_upf_text(
    xml_text: str, *, sig_figs: int = 8, grid_sig_figs: int = 10
) -> str:
    """Reduce radial-array precision and boilerplate in a UPF v2 XML string."""
    root = ET.fromstring(xml_text.replace("&", "&amp;"))
    assert root.tag == "UPF"

    if (info := root.find("PP_INFO")) is not None:
        for child in list(info):
            info.remove(child)
        info.text = "QimPy test pseudopotential"

    for elem in root.iter():
        if elem.text and elem.text.strip():
            if elem.tag in ("PP_R", "PP_RAB"):
                elem.text = _format_array(elem.text, grid_sig_figs)
            elif elem.tag.startswith(_ARRAY_TAGS):
                elem.text = _format_array(elem.text, sig_figs)
        if elem.tail is not None:
            elem.tail = "\n"

    return re.sub(r"\n+", "\n", ET.tostring(root, encoding="unicode")).strip() + "\n"


def _format_array(text: str, sig_figs: int) -> str:
    """Reformat whitespace-separated floats to compact `sig_figs` precision."""
    fmt = f".{sig_figs}g"
    return " ".join(
        "0" if (val := float(tok)) == 0.0 else format(val, fmt) for tok in text.split()
    )


def _write_xz(dest: Path, raw: bytes) -> None:
    dest.write_bytes(lzma.compress(raw, preset=9))
    print(f"Wrote {dest.name:24s} ({dest.stat().st_size / 1024:5.1f} KB)")


# Coarse radial log-grid for UPFs to keep files compact and transforms fast.
XMIN = -5.0
DX = 0.04
RMAX = 20.0

_ARRAY_TAGS = (
    "PP_NLCC",
    "PP_LOCAL",
    "PP_BETA.",
    "PP_DIJ",
    "PP_Q",
    "PP_QIJL.",
    "PP_QIJ.",
    "PP_CHI.",
    "PP_RHOATOM",
)

# Variant combinations to generate per element as (relativistic, ultrasoft).
UPF_VARIANTS: dict[str, tuple[tuple[bool, bool], ...]] = {
    "H": ((False, False), (True, False), (True, True)),
    "O": ((False, False), (True, False), (True, True)),
    "Si": ((False, False), (False, True), (True, False), (True, True)),
    "Ag": ((False, False), (False, True), (True, False), (True, True)),
}

# Per-(element, ultrasoft) ld1.x input bodies formatted with {rel} and {filename}.
UPF_SPECS: dict[tuple[str, bool], str] = {
    ("H", False): """ &input
   title='H',
   zed=1.0,
   rel={rel},
   config='1s1 2p-1',
   {common}
 /
 &inputp
   pseudotype=2,
   file_pseudopw='{filename}',
   author='QimPy-Test',
   lloc=1,
   tm=.true.
 /
2
1S  1  0  1.00  0.00  1.15  1.15  0.0
2P  2  1 -1.00  0.05  1.15  1.15  0.0
""",
    ("H", True): """ &input
   title='H',
   zed=1.0,
   rel={rel},
   config='1s1 2p-1',
   {common}
 /
 &inputp
   lpaw=.false.,
   pseudotype=3,
   file_pseudopw='{filename}',
   author='QimPy-Test',
   lloc=1,
   which_augfun='PSQ',
   rmatch_augfun_nc=.true.,
   tm=.true.
 /
3
1S  1  0  1.00  0.00  1.15  1.25  0.0
1S  1  0  0.00  0.05  1.15  1.25  0.0
2P  2  1 -1.00  0.05  1.15  1.15  0.0
""",
    ("O", False): """ &input
   title='O',
   zed=8.0,
   rel={rel},
   config='[He] 2s2 2p4 3d-2',
   {common}
 /
 &inputp
   pseudotype=2,
   file_pseudopw='{filename}',
   author='QimPy-Test',
   lloc=2,
   nlcc=.true.,
   new_core_ps=.true.,
   rcore=1.2,
   tm=.true.
 /
3
2S  1  0  2.00  0.00  1.80  1.80  0.0
2P  2  1  4.00  0.00  1.85  1.85  0.0
3D  3  2  0.00  0.10  1.85  1.85  0.0
""",
    ("O", True): """ &input
   title='O',
   zed=8.0,
   rel={rel},
   config='[He] 2s2 2p4',
   {common}
 /
 &inputp
   lpaw=.false.,
   pseudotype=3,
   file_pseudopw='{filename}',
   author='QimPy-Test',
   lloc=-1,
   rcloc=1.45,
   which_augfun='PSQ',
   rmatch_augfun_nc=.true.,
   nlcc=.true.,
   new_core_ps=.true.,
   rcore=1.1,
   tm=.true.
 /
4
2S  1  0  2.00  0.00  1.45  1.65  0.0
2S  1  0  0.00  1.00  1.45  1.65  0.0
2P  2  1  4.00  0.00  1.45  1.70  0.0
2P  2  1  0.00  0.05  1.45  1.70  0.0
""",
    ("Si", False): """ &input
   title='Si',
   zed=14.0,
   rel={rel},
   config='[Ne] 3s2 3p2 3d-2.0',
   {common}
 /
 &inputp
   pseudotype=2,
   file_pseudopw='{filename}',
   author='QimPy-Test',
   lloc=2,
   nlcc=.true.,
   new_core_ps=.true.,
   rcore=1.8,
   tm=.true.
 /
3
3S  1  0  2.00  0.00  2.20  2.20  0.0
3P  2  1  2.00  0.00  2.20  2.20  0.0
3D  3  2  0.00  0.10  2.20  2.20  0.0
""",
    ("Si", True): """ &input
   title='Si',
   zed=14.0,
   rel={rel},
   config='[Ne] 3s2 3p2 3d-1',
   {common}
 /
 &inputp
   lpaw=.false.,
   pseudotype=3,
   file_pseudopw='{filename}',
   author='QimPy-Test',
   lloc=-1,
   rcloc=2.30,
   which_augfun='PSQ',
   rmatch_augfun_nc=.true.,
   nlcc=.true.,
   new_core_ps=.true.,
   rcore=1.8,
   tm=.true.
 /
4
3S  1  0  2.00  0.00  1.60  2.30  0.0
3S  1  0  0.00  0.50  1.60  2.30  0.0
3P  2  1  2.00  0.00  1.60  2.30  0.0
3P  2  1  0.00  0.50  1.60  2.30  0.0
""",
    ("Ag", False): """ &input
   title='Ag',
   zed=47.0,
   rel={rel},
   config='[Kr] 5s1.5 5p0 4d9.5',
   {common}
 /
 &inputp
   pseudotype=2,
   file_pseudopw='{filename}',
   author='QimPy-Test',
   lloc=-1,
   rcloc=2.6,
   nlcc=.true.,
   new_core_ps=.true.,
   rcore=2.0,
   tm=.true.
 /
3
5S  1  0  1.50  0.00  2.55  2.55  0.0
5P  2  1  0.00  0.00  2.65  2.65  0.0
4D  3  2  9.50  0.00  2.65  2.65  0.0
""",
    ("Ag", True): """ &input
   title='Ag',
   zed=47.0,
   rel={rel},
   config='[Kr] 5s1.5 5p0 4d9.5',
   {common}
 /
 &inputp
   lpaw=.false.,
   pseudotype=3,
   file_pseudopw='{filename}',
   author='QimPy-Test',
   lloc=-1,
   rcloc=2.6,
   which_augfun='PSQ',
   rmatch_augfun=2.35,
   nlcc=.true.,
   new_core_ps=.true.,
   rcore=1.9,
   tm=.true.
 /
5
5S  1  0  1.50  0.00  2.00  2.55  0.0
5S  1  0  0.00  1.50  2.00  2.55  0.0
5P  2  1  0.00  0.00  2.00  2.55  0.0
4D  3  2  9.50  0.00  1.80  2.55  0.0
4D  3  2  0.00  0.03  1.80  2.55  0.0
""",
}

# (ae_input, ps_input) for runatom.x non-relativistic USPP generation.
USPP_SPECS: dict[str, tuple[str, str]] = {
    "H": (
        """\
    1    0    0    0    3             ifae,ifpsp,ifprt,ifplw,ilogd (5i5)
   1.80     -2.4       1.6       40   rlogd,emin,emax,nnt (3f10.5,i5)
   1.0d-11   1.0d-09   0.5            thresh,tol.damp (2e10.1,f10.5)
hydrogen                              title (a20)
   1.   0.0        5.                 z,xion,exfact (f5.0,2f10.5)
  25.0        4.5       30.0          rmax,aasf,bbsf (3f10.5)
    1    0                            ncspvs,irel (2i5)
 100  1.       -1.0                  nnlz,wwnl,ee (i4,f7.3,f14.6)
""",
        """\
    0    2    1    1    3             ifae,ifpsp,ifprt,ifplw,ilogd (5i5)
   1.8      -2.4       1.6       40   rlogd,emin,emax,nnt (3f10.5,i5)
   1.0d-11   1.0d-09   0.5            thresh,tol.damp (2e10.1,f10.5)
H                                     title (a20)
    0    1    1                       ncores,nvales,nang (3i5)
 10.0      30.0       50.0        5.0        besrmax, besemin,besemax,besde (4f10.5)
    3    0   0.9                      keyps,ifpcor,rinner (2i5,f10.5)
    2   1.15                          nbeta,rcloc (i5,f10.5)
   1.15      1.15      1.15           rc (3f10.5)
    0    1   0.0        2             lll,keyee,eeread,iptype (2i5,f10.5,i5)
    0    0   0.5        2             lll,keyee,eeread,iptype (2i5,f10.5,i5)
    8   10.0
    1    0   0.0        1
    3    8  10.0                      ifqopt,nqf,qtryc (2i5,f10.5)
""",
    ),
    "O": (
        """\
    1    0    0    0    3             ifae,ifpsp,ifprt,ifplw,ilogd (5i5)
   1.50     -2.4       1.6       80   rlogd,emin,emax,nnt (3f10.5,i5)
   1.0d-11   1.0d-09   0.5        0   thresh,tol,damp,maxit (2e10.1,f10.5,i5)
O                                title (a20)
   8.0    0.0       5.0               z,xion,exfact (f7.2,2f10.5)
  25.0       4.5      30.0            rmax,aasf,bbsf (3f10.5)
    3    0                            ncspvs,irel (2i5)
 100  2.       -40.0                  nnlz,wwnl,ee (i4,f7.3,f14.6)
 200  2.        -2.0                  nnlz,wwnl,ee (i4,f7.3,f14.6)
 210  4.        -1.0                  nnlz,wwnl,ee (i4,f7.3,f14.6)
""",
        """\
    0    2    1    1    3             ifae,ifpsp,ifprt,ifplw,ilogd (5i5)
   1.65     -2.4       1.6       80   rlogd,emin,emax,nnt (3f10.5,i5)
   1.0d-11   1.0d-09   0.5        0   thresh,tol,damp,maxit (2e10.1,f10.5,i5)
O                                title (a20)
    1    2    2                       ncores,nvales,nang (3i5)
  10.0      30.0      45.0       5.0    besrmax,besemin,besemax,besde (4f10.5)
    3    1   1.2      1.2             keyps,ifpcor,rinner (2i5,f10.5)
    4   1.6                           nbeta,rcloc (i5,f10.5)
   1.65      1.65      1.75            rc (3f10.5)
    0    1   0.0        2             lll,keyee,eeread,iptype (2i5,f10.5,i5)
    0    0  -0.2        2             lll,keyee,eeread,iptype (2i5,f10.5,i5)
    1    0  -0.8        2             lll,keyee,eeread,iptype (2i5,f10.5,i5)
    1    0   0.6        2             lll,keyee,eeread,iptype (2i5,f10.5,i5)
    8   6.0                           npf,ptryc (i5,f10.5)
    2    0   0.0        1             lloc,keyee,eloc,iploctype (2i5,f10.5,i5)
    3    8   6.0                      ifqopt,nqf,qtryc (2i5,f10.5)
""",
    ),
}

if __name__ == "__main__":
    main()
