"""MRI–CT alignment QC on synthetic volumes with metal at known contact positions."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd

from neuromorph_qc import synthetic
from neuromorph_qc.electrodes import ct_alignment
from neuromorph_qc.electrodes.coordinates import SubjectFrame, apply


def _setup(tmp_path, recon, shift_mm=0.0):
    fr = SubjectFrame.from_recon(recon, None, do_hash=False)
    # T1 reference: same world space as orig.mgz (centre = c_ras), 1.5 mm voxels, LPS-like orientation
    shape = (110, 110, 110)
    A = np.diag([-1.5, -1.5, 1.5, 1.0])
    A[:3, 3] = fr.c_ras() - A[:3, :3] @ (np.array(shape) / 2)
    nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), A), tmp_path / "t1.nii.gz")
    # raw CT on its own grid (0.8 mm, translated), metal at contacts
    B = np.diag([0.8, 0.8, 0.8, 1.0])
    B[:3, 3] = fr.c_ras() - 0.8 * np.array([100, 100, 100])
    ct = np.full((200, 200, 200), -1000.0, np.float32)
    tkr = np.array([[-50.0, -5, 20], [-47, -5, 22], [-44, -5, 24]])
    scan = apply(fr.matrix("fs_tkr_ras", "scanner_ras"), tkr)
    for p in scan:
        ijk = np.rint(np.linalg.solve(B, np.r_[p, 1])[:3]).astype(int)
        ct[ijk[0] - 1:ijk[0] + 2, ijk[1] - 1:ijk[1] + 2, ijk[2] - 1:ijk[2] + 2] = 3000
    nib.save(nib.Nifti1Image(ct, B), tmp_path / "ct.nii.gz")
    M = B.copy()
    M[0, 3] += shift_mm                                       # wrong registration matrix if shift_mm != 0
    np.savetxt(tmp_path / "ijk2ras.txt", M)
    m = pd.DataFrame({"contact_id": ["A1", "A2", "A3"], "x_native": tkr[:, 0], "y_native": tkr[:, 1],
                      "z_native": tkr[:, 2]})
    return fr, m


def _cfg(cfg, tmp_path):
    cfg["electrodes"]["coregistration"] = {"t1": str(tmp_path / "t1.nii.gz"), "ct_raw": str(tmp_path / "ct.nii.gz"),
                                           "ct_ijk_to_mr_ras": str(tmp_path / "ijk2ras.txt")}
    return cfg


def test_metal_found_with_correct_matrix(cfg, tmp_path, recon):
    fr, m = _setup(tmp_path, recon)
    chk, per = ct_alignment.alignment_checks(_cfg(cfg, tmp_path), "SYNTH01", m, fr)
    c = chk.set_index("check")
    assert c.loc["metal_at_contacts", "passed"] and c.loc["t1_reference_matches_orig_world", "passed"]
    assert "0-based" in c.loc["ct_source", "detail"]
    assert per["metal_at_contact"].all()


def test_wrong_matrix_detected(cfg, tmp_path, recon):
    fr, m = _setup(tmp_path, recon, shift_mm=6.0)
    chk, _ = ct_alignment.alignment_checks(_cfg(cfg, tmp_path), "SYNTH01", m, fr)
    assert not chk.set_index("check").loc["metal_at_contacts", "passed"]


def test_missing_ct_is_not_applicable(cfg, tmp_path, recon):
    fr, m = _setup(tmp_path, recon)
    cfg["electrodes"]["coregistration"] = {"t1": str(tmp_path / "t1.nii.gz")}
    chk, per = ct_alignment.alignment_checks(cfg, "SYNTH01", m, fr)
    assert chk["passed"].isna().all() or chk["passed"].iloc[0] is None
    assert per.empty
