"""Overview batch selection: ticked subjects win over the filtered list; no reconstruction means skipped."""

import pandas as pd

from urneuro.discovery import batch_targets

VIEW = pd.DataFrame({"subject": ["S01", "S02", "S03", "S04"],
                     "recon_status": ["Complete", "Missing", "Complete", "Incomplete"]})


def test_nothing_ticked_uses_every_filtered_row_except_missing():
    assert batch_targets(VIEW, []) == (["S01", "S03", "S04"], ["S02"])


def test_ticked_rows_only():
    assert batch_targets(VIEW, ["S03", "S01"]) == (["S01", "S03"], [])


def test_ticked_subject_without_reconstruction_is_skipped():
    assert batch_targets(VIEW, ["S02", "S04"]) == (["S04"], ["S02"])


def test_ticks_outside_the_view_are_ignored():
    assert batch_targets(VIEW[VIEW.subject != "S01"], ["S01"]) == ([], [])
