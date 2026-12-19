from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    sys.exit(f"Missing dependency: {exc}\nInstall: pip install -e '.[all]'")

from scripts.r1_slim_vessel_outputs import _CLOSE_COLS, _PATH_COL, CLOSE, LAMBDA0, closing_lambda

SCENARIOS = ("CENTRAL_EXTENDED", "COMPATIBILITY_ENGINE")
GRID = 11
SUB = "lambda_speed57"
REFINED = "lambda_refine/fueleu_internalization_vessel_close_refined.parquet"
TRANSITIONS = "lambda/fuel_pathway_transition_intervals.csv"
_KEY = ["vessel_id"]
_TOL = 1e-9
_PATH_SHIFT = 0.0051
_REGRET_PP = 0.1
_VCOLS = ["vessel_id", "rci_proxy", "partial_fuel_pathway", "joint_fuel_pathway",
          "partial_biofuel_share", "joint_biofuel_share", "partial_speed_kn",
          "joint_speed_kn", "speed_search_points"]


def vessel_id(imo: object) -> str:
    return hashlib.sha256(str(imo).encode("utf-8")).hexdigest()[:16]


def fleet_modal_switch(curve: pd.DataFrame) -> str:
    g = curve.drop_duplicates(subset="lambda_fueleu").sort_values("lambda_fueleu")
    vals = g["fleet_modal_fuel_pathway_partial"].astype(str).to_numpy()
    lams = g["lambda_fueleu"].astype(float).to_numpy()
    for i in range(1, len(vals)):
        if vals[i] != vals[i - 1]:
            return f"({lams[i - 1]:.3f}, {lams[i]:.3f}]"
    return "none"


def _same(a: pd.Series, b: pd.Series) -> pd.Series:
    return (np.isclose(a.astype(float), b.astype(float), atol=_TOL)
            | (a.isna() & b.isna()))


def compare_cell(at0_ref: pd.DataFrame, at0_fine: pd.DataFrame, close_ref: pd.DataFrame,
                 close_fine: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    m = at0_ref[_VCOLS].merge(at0_fine[_VCOLS], on=_KEY, suffixes=("_ref", "_fine"),
                              validate="one_to_one")
    iv = ["vessel_id", "lambda_path_open", "lambda_path_close", "lambda_open", "lambda_close",
          "path_match_lambda0", "scope_weight", "ship_type"]
    m = m.merge(close_ref[iv], on=_KEY, validate="one_to_one").merge(
        close_fine[iv[:6]], on=_KEY, suffixes=("_ref", "_fine"), validate="one_to_one")
    m["ets_path_changed"] = m.partial_fuel_pathway_ref != m.partial_fuel_pathway_fine
    m["joint_path_changed"] = m.joint_fuel_pathway_ref != m.joint_fuel_pathway_fine
    m["any_path_changed"] = m.ets_path_changed | m.joint_path_changed
    m["d_regret_pp"] = 100 * (m.rci_proxy_fine - m.rci_proxy_ref)
    m["d_share_ets"] = m.partial_biofuel_share_fine - m.partial_biofuel_share_ref
    m["d_share_joint"] = m.joint_biofuel_share_fine - m.joint_biofuel_share_ref
    m["d_speed_joint"] = m.joint_speed_kn_fine - m.joint_speed_kn_ref
    m["interval_same"] = (_same(m.lambda_path_open_ref, m.lambda_path_open_fine)
                          & _same(m.lambda_path_close_ref, m.lambda_path_close_fine))
    m["d_switch_close"] = m.lambda_path_close_fine - m.lambda_path_close_ref
    switch_ref = ~m.path_match_lambda0_ref.astype(bool)
    switch_fine = ~m.path_match_lambda0_fine.astype(bool)
    same_path = ~m.any_path_changed
    row = {
        "n_vessels": int(len(m)),
        "speed_points_ref": int(m.speed_search_points_ref.iloc[0]),
        "speed_points_fine": int(m.speed_search_points_fine.iloc[0]),
        "mean_regret_ref_pct": 100 * float(m.rci_proxy_ref.mean()),
        "mean_regret_fine_pct": 100 * float(m.rci_proxy_fine.mean()),
        "max_abs_regret_change_pp": float(m.d_regret_pp.abs().max()),
        "n_regret_change_gt_0p1pp": int((m.d_regret_pp.abs() > _REGRET_PP).sum()),
        "max_abs_regret_change_same_path_pp": float(m.loc[same_path, "d_regret_pp"].abs().max())
        if same_path.any() else np.nan,
        "n_ets_path_changed": int(m.ets_path_changed.sum()),
        "n_joint_path_changed": int(m.joint_path_changed.sum()),
        "n_any_path_changed": int(m.any_path_changed.sum()),
        "n_switching_ref": int(switch_ref.sum()),
        "n_switching_fine": int(switch_fine.sum()),
        "max_abs_share_change_ets_same_path": float(m.loc[same_path, "d_share_ets"].abs().max())
        if same_path.any() else np.nan,
        "max_abs_share_change_joint_same_path": float(
            m.loc[same_path, "d_share_joint"].abs().max()) if same_path.any() else np.nan,
        "mean_abs_speed_change_joint_kn": float(m.d_speed_joint.abs().mean()),
        "n_share_changed": int((same_path & ((m.d_share_ets.abs() > 1e-9)
                                             | (m.d_share_joint.abs() > 1e-9))).sum()),
        "n_interval_same": int(m.interval_same.sum()),
        "n_interval_changed": int((~m.interval_same).sum()),
        "n_interval_shift_le_1step": int((m.d_switch_close.abs() <= _PATH_SHIFT).sum()),
        "max_abs_interval_shift": float(m.d_switch_close.abs().max()),
        "switch_close_ref_min": float(m.lambda_path_close_ref.min()),
        "switch_close_ref_max": float(m.lambda_path_close_ref.max()),
        "switch_close_fine_min": float(m.lambda_path_close_fine.min()),
        "switch_close_fine_max": float(m.lambda_path_close_fine.max()),
    }
    changed = m[m.any_path_changed | ~m.interval_same
                | (m.d_regret_pp.abs() > _REGRET_PP)
                | (m.d_share_joint.abs() > 1e-6) | (m.d_share_ets.abs() > 1e-6)]
    return row, changed


def closed_form_share(close: pd.DataFrame, variant: str) -> float:
    from scripts.r1_vessel_closed_form_check import CLOSE as CF_CLOSE, check_variant
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        (root / variant / "lambda").mkdir(parents=True)
        close.to_parquet(root / variant / "lambda" / CF_CLOSE, index=False)
        summ, _ = check_variant(root, variant, 0.01, 0.006, Path(tmp) / "cf")
    s = summ[summ.s_band.eq("all")]
    return float(s["share_inside"].min()) if len(s) else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/r1"))
    ap.add_argument("--variant", default="r1_lng_otto_ms_prio_fb_bd")
    ap.add_argument("--no-closed-form", action="store_true",
                    help="skip the closed-form check (it runs r1_closed_form_thresholds.py)")
    args = ap.parse_args()
    vdir = args.root / args.variant
    a0 = pd.read_parquet(vdir / "lambda" / LAMBDA0)
    a0 = a0[a0.blend_steps.eq(GRID)]
    ref_close = pd.read_parquet(vdir / REFINED)
    ref_close = ref_close[ref_close.blend_steps.eq(GRID)]
    ref_trans = pd.read_csv(vdir / TRANSITIONS)
    ref_trans = ref_trans[ref_trans.blend_steps.eq(GRID)]
    sg_path = args.root / "speed_grid_check" / "speed_grid_vessels.csv"
    sg = pd.read_csv(sg_path) if sg_path.exists() else None

    rows, changed = [], []
    for sc in SCENARIOS:
        d = vdir / SUB / sc
        full = pd.read_parquet(d / "fueleu_internalization_vessel.parquet")
        full = full[full.blend_steps.eq(GRID)]
        pts = sorted(full.speed_search_points.unique())
        if pts != [57]:
            print(f"WARNING: {sc} speed points {pts}, expected [57]")
        curve = pd.read_csv(d / "fueleu_internalization_all_curve.csv")
        fine_close = closing_lambda(full[_CLOSE_COLS + [_PATH_COL]])
        for yr in sorted(full.year.unique()):
            f_yr = full[full.year.eq(yr)]
            at0_fine = f_yr[np.isclose(f_yr.lambda_fueleu, 0.0)]
            at0_ref = a0[a0.scenario_id.eq(sc) & a0.year.eq(yr)]
            cr = ref_close[ref_close.scenario_id.eq(sc) & ref_close.year.eq(yr)]
            cf = fine_close[fine_close.scenario_id.eq(sc) & fine_close.year.eq(yr)]
            row, ch = compare_cell(at0_ref, at0_fine, cr, cf)
            t = ref_trans[ref_trans.scenario_id.eq(sc) & ref_trans.year.eq(yr)
                          & ref_trans.status.eq("bracketed")]
            row = {"scenario_id": sc, "year": int(yr), **row,
                   "modal_switch_ref": (f"({t.lambda_low.iat[0]:.3f}, {t.lambda_high.iat[0]:.3f}]"
                                        if len(t) else "none"),
                   "modal_switch_fine": fleet_modal_switch(
                       curve[curve.year.eq(yr) & curve.blend_steps.eq(GRID)])}
            if sc == "CENTRAL_EXTENDED" and not args.no_closed_form:
                row["cf_share_inside_ref"] = closed_form_share(cr, args.variant)
                row["cf_share_inside_fine"] = closed_form_share(cf, args.variant)
            if sc == "CENTRAL_EXTENDED" and sg is not None:
                s57 = sg[sg.year.eq(yr) & sg.n_points.eq(57)].assign(
                    vessel_id=lambda x: x.vessel_imo.map(vessel_id))
                j = at0_fine[["vessel_id", "rci_proxy"]].merge(s57[["vessel_id", "rci"]],
                                                              on="vessel_id")
                row["n_matched_speed_grid_check"] = int(len(j))
                row["max_abs_diff_vs_speed_grid_check_pp"] = float(
                    100 * (j.rci_proxy - j.rci).abs().max()) if len(j) else np.nan
            rows.append(row)
            changed.append(ch.assign(scenario_id=sc, year=int(yr)))

    out = vdir / SUB
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "speed57_summary.csv", index=False)
    ch = pd.concat(changed, ignore_index=True)
    ch.to_csv(out / "speed57_vessels.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(summary.T.to_string(header=False))
    print(f"{len(ch)} vessel-years with any change -> {out / 'speed57_vessels.csv'}")


if __name__ == "__main__":
    main()
