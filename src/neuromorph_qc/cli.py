"""Command-line entry point: ``neuromorph-qc <command> [subjects...]``.

Commands run locally and write only under the configured output directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from . import discovery, exports
from .config import load_config, output_dir

log = logging.getLogger("neuromorph_qc")


def _subjects(recs, names):
    if not names:
        return recs
    return [r for r in recs if r.subject in set(names)]


def cmd_discover(cfg, args):
    recs = discovery.discover(cfg)
    df = discovery.registry_table(recs)
    p = output_dir(cfg) / "subject_registry.csv"
    exports.write_table(df, p, cfg, parameters={"subjects_dirs": cfg["freesurfer"].get("subjects_dirs")})
    exports.write_json([r.__dict__ for r in recs], output_dir(cfg) / "subject_registry.json")
    cols = ["subject", "recon_status", "recon_fs_version", "n_contacts", "n_shafts", "thickness_status", "qc_status"]
    print(df[cols].to_string(index=False))
    for r in recs:
        for w in r.recon_warnings:
            print(f"WARNING {r.subject}: {w}")
    print(f"\nwrote {p}")


def cmd_thickness(cfg, args):
    recs = _subjects(discovery.discover(cfg, with_electrodes=False), args.subjects)
    for r in recs:
        if r.recon_status in ("Missing",):
            print(f"{r.subject}: skipped ({r.recon_status}: {'; '.join(r.recon_status_reasons)})")
            continue
        res = exports.run_thickness(cfg, r.subject, r.recon_dir)
        print(f"{r.subject}: {res['n_regions']} regional rows; errors: {res['errors'] or 'none'}")
    subs = [r.subject for r in recs]
    for name in ("regional_thickness.csv", "hemispheric_asymmetry.csv", "patient_thickness_summary.csv"):
        df = exports.cohort_table(cfg, subs, name)
        if len(df):
            exports.write_table(df, output_dir(cfg, "cohort") / name, cfg, extra={"subjects": subs})


def cmd_qc(cfg, args):
    from .qc import automated, anatomical, reports
    recs = _subjects(discovery.discover(cfg, with_electrodes=False), args.subjects)
    for r in recs:
        res = automated.run_checks(cfg, r)
        print(f"{r.subject}: {len(res)} checks; failed errors={int(((res['severity']=='error') & ~res['passed']).sum())}, "
              f"warnings={int(((res['severity']=='warning') & ~res['passed']).sum())}")
        if args.screenshots and r.recon_status != "Missing":
            shots = anatomical.standard_screenshots(cfg, r)
            print(f"  {len(shots)} screenshots")
        reports.write_qc_outputs(cfg, r, res)


def cmd_electrodes(cfg, args):
    from .electrodes import pipeline
    recs = _subjects(discovery.discover(cfg), args.subjects)
    for r in recs:
        if not r.n_contacts:
            print(f"{r.subject}: no electrode coordinates configured/available")
            continue
        out = pipeline.run_subject(cfg, r)
        print(f"{r.subject}: {json.dumps(out['summary'])}")


def cmd_figure_qc(cfg, args):
    from .figure_qc import reports as freports
    recs = _subjects(discovery.discover(cfg), args.subjects)
    for r in recs:
        if not r.n_contacts:
            continue
        out = freports.run_figure_qc(cfg, r, reference=args.reference)
        print(f"{r.subject}: {json.dumps(out['summary'], default=str)}")


def cmd_validate_geodesic(cfg, args):
    from .electrodes import geodesic
    res = geodesic.synthetic_validation(cfg)
    print(res.to_string(index=False))
    exports.write_table(res, output_dir(cfg, "validation") / "geodesic_synthetic_validation.csv", cfg,
                        parameters=cfg.get("geodesic"))


def cmd_longitudinal(cfg, args):
    from . import longitudinal
    recs = _subjects(discovery.discover(cfg, with_electrodes=False), args.subjects)
    inv = longitudinal.inventory(cfg, recs)
    exports.write_table(inv, output_dir(cfg, "longitudinal") / "longitudinal_inventory.csv", cfg)
    print(inv.to_string(index=False))


def cmd_clinical(cfg, args):
    from . import clinical
    recs = _subjects(discovery.discover(cfg), args.subjects)
    for r in recs:
        if not r.n_contacts:
            continue
        out = clinical.run_subject(cfg, r)
        info = {k: out.get(k) for k in ("n_annotation_rows", "tissue_agreement_fraction",
                                       "tissue_contacts_needing_review", "targets", "missing_inputs")}
        print(f"{r.subject}: {json.dumps(info, default=str)}")


def cmd_crossvalidate(cfg, args):
    """Compare contact-level results with an independent reference table (e.g. the lab's MATLAB pipeline)."""
    import os
    import numpy as np
    import pandas as pd
    from .config import subject_cfg
    from .electrodes import pipeline
    recs = discovery.discover(cfg)
    for r in _subjects(recs, args.subjects):
        for name, ref in (subject_cfg(cfg, r.subject).get("figure_references") or {}).items():
            if not ref.get("reference_thickness_csv"):
                continue
            res = pipeline.run_subject(cfg, r, os.path.expanduser(ref["electrodes"]), ref.get("electrodes_format"),
                                       tag=f"ref_{name}")
            m = res["mapping"].set_index("contact_id")
            M = pd.read_csv(os.path.expanduser(ref["reference_thickness_csv"])).set_index("label")
            j = m.join(M, how="inner", rsuffix="_ref")
            elig_ref = j["eligible_ref"].astype(bool) if "eligible_ref" in j else M.loc[j.index, "eligible"].astype(bool)
            both = j[j["local_thickness_mm"].notna() & elig_ref]
            out = {
                "subject": r.subject, "reference": name, "n_contacts_joined": len(j),
                "max_coord_diff_mm": float(np.abs(j[["x_native", "y_native", "z_native"]].to_numpy()
                                                 - j[["x_tkr", "y_tkr", "z_tkr"]].to_numpy()).max()),
                "eligibility_agreement": float((j["eligible"].astype(bool) == elig_ref).mean()),
                "anchor_vertex_agreement": float((j["nearest_vertex"] + 1 == j["anchor_vertex"]).mean()),
                "n_thickness_compared": len(both),
                "max_abs_thickness_diff_mm": float((both["local_thickness_mm"] - both["m2_geodesic_disc"]).abs().max()),
                "disc_vertex_count_agreement": float((both["disc_n_valid"] == both["m2_n_vertices"]).mean()),
            }
            df = pd.DataFrame([out])
            print(df.T.to_string(header=False))
            exports.write_table(df, output_dir(cfg, "validation") / f"crossvalidation_{r.subject}_{name}.csv", cfg,
                                inputs=[{"reference": ref["reference_thickness_csv"]}],
                                parameters={k: cfg.get(k) for k in ("geodesic", "mapping")})


def cmd_make_demo(cfg, args):
    from . import demo
    p = demo.build()
    print(f"SYNTHETIC demo data written; config: {p}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="neuromorph-qc")
    ap.add_argument("--config", help="extra YAML merged over config.yaml/config.local.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("discover", "thickness", "qc", "electrodes", "figure-qc", "validate-geodesic", "longitudinal", "make-demo", "crossvalidate", "clinical"):
        p = sub.add_parser(name)
        p.add_argument("subjects", nargs="*")
        if name == "qc":
            p.add_argument("--screenshots", action="store_true")
        if name == "figure-qc":
            p.add_argument("--reference", default=None, help="figure reference name from config (subjects.<S>.figure_references)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    fn = {"discover": cmd_discover, "thickness": cmd_thickness, "qc": cmd_qc, "electrodes": cmd_electrodes,
          "figure-qc": cmd_figure_qc, "validate-geodesic": cmd_validate_geodesic,
          "longitudinal": cmd_longitudinal, "make-demo": cmd_make_demo, "crossvalidate": cmd_crossvalidate, "clinical": cmd_clinical}[args.cmd]
    fn(cfg, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
