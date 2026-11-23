"""Shared fixtures. All test data are SYNTHETIC (see neuromorph_qc.synthetic); no patient data."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from neuromorph_qc.config import load_config
from neuromorph_qc import synthetic


@pytest.fixture(scope="session")
def synth_subjects_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("subjects")
    synthetic.write_subject(d, "SYNTH01")
    return d


@pytest.fixture()
def cfg(tmp_path, synth_subjects_dir) -> dict:
    c = copy.deepcopy(load_config(local=False))
    c["project"]["output_dir"] = str(tmp_path / "outputs")
    c["project"]["review_state_dir"] = str(tmp_path / "review_state")
    c["freesurfer"]["subjects_dirs"] = [{"path": str(synth_subjects_dir), "layout": "{subject}"}]
    c["freesurfer"]["home"] = None
    c["freesurfer"]["hash_files"] = False
    return c


@pytest.fixture()
def recon(synth_subjects_dir) -> Path:
    return synth_subjects_dir / "SYNTH01"
