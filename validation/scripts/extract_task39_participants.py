"""Extract the IEA ES Task 39 stage-1 round-robin participant result files.

Source: Deliverable C3b "Results of stage 1 round robin test case simulations -
Result files PTES-1-C / PTES-1-P" -- one Excel workbook per participation, in the
Task 39 result template (sheets 'General information', 'Heat flows',
'PTES-1-x Temperatures'). This script converts the unpacked workbooks
(see --source) into the compact CSVs in ``data/task39_participants/`` that
``scripts/_round_robin.py`` reads as the round-robin reference:

    meta.csv                 one row per participation (institution, tool, file,
                             time step, calculation time, ground mesh, ...)
    hourly_PTES-1-C.csv.gz   hourly year-5 series, all PTES-1-C participations
    hourly_PTES-1-P.csv.gz   same for PTES-1-P (only if those workbooks are given)
    st_weights.csv           the template's 10-slice mass weights used for the
                             stratification coefficient St (per case)

Hourly columns (hour 0..8760 of the 5th operating year; hour h = mean over
(h-1, h]; heat flows are undefined at hour 0):
    QCH_kW, QDC_kW           charged / discharged power (template col D, E)
    QIE_MWh                  internal energy content, 10 degC reference (col F)
    QLt_kW, QLs_kW, QLb_kW   top / side / bottom losses (cols G-I; negative =
                             heat gained from the ground)
    T_out_C, V_out_m3h       outlet temperature and flow of the active circuit.
                             T_out is raw as reported (some files put 0 / -273 /
                             blank into the first or last hour of a phase --
                             cleaned in _round_robin.load_participants); V_out is
                             made positive (some files flip the sign on
                             discharge) and converted to m3/h where a file
                             reported m3/s
    T_v0.95 .. T_v0.05       water temperature at the 10 relative sensor
                             heights (C2a Table 6)
    St_reported              the template's stratification coefficient (cached
                             formula value; recomputed from T_v* and st_weights
                             in _round_robin)

Usage:
    python scripts/extract_task39_participants.py \
        --source /path/to/unpacked/archives [--out data/task39_participants]
--source is searched recursively for the result workbooks.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

OUT_DEFAULT = Path(__file__).resolve().parent.parent / "data" / "task39_participants"

SENSOR_H = [0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15, 0.05]
FLOW_COLS = ["QCH_kW", "QDC_kW", "QIE_MWh", "QLt_kW", "QLs_kW", "QLb_kW"]
TEMP_COLS = ["T_out_C", "V_out_m3h"] + [f"T_v{h:.2f}" for h in SENSOR_H] + ["St_reported"]

# 'General information' rows to keep (substring match on the parameter label)
META_KEYS = {
    "Time step actually used": "time_step",
    "Time required to create the test case model": "model_setup_time",
    "Calculation time for test case": "calc_time",
    "Time required for post-processing": "postproc_time",
    "type of ground mesh": "ground_mesh",
    "no. of horizontal cells": "mesh_nx",
    "no. of vertical cells": "mesh_nz",
    "total no. of cells": "mesh_cells",
    "CPU type": "cpu",
    "No. of CPU cores used": "cores_used",
}


def parse_name(path: str) -> dict:
    """'..._Result_file _AIT_COMSOL-DePlaTES_AD_PTES-1-C_15May23.xlsx' ->
    institution AIT, tool COMSOL-DePlaTES, initials AD, case C, date 15May23."""
    m = re.search(r"Result_file _(?P<inst>[^_]+)_(?P<tool>[^_]+)_(?P<ini>[^_]+)_PTES-1-(?P<case>[CP])_(?P<date>[^.]+)\.xlsx$",
                  os.path.basename(path))
    if not m:
        raise ValueError(f"unexpected file name: {path}")
    d = m.groupdict()
    d["pid"] = f"{d['inst']}_{d['tool']}"
    d["case"] = f"PTES-1-{d['case']}"
    return d


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v


def _fmt(v):
    if isinstance(v, dt.time):
        return v.strftime("%H:%M:%S")
    if isinstance(v, dt.timedelta):
        return str(v)
    if isinstance(v, dt.datetime):
        return v.isoformat()
    return v


def read_workbook(path: str) -> tuple[dict, pd.DataFrame, pd.Series]:
    info = parse_name(path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)

    # --- general information ------------------------------------------------
    gi = wb["General information"]
    meta = {"case": info["case"], "pid": info["pid"], "institution": info["inst"],
            "tool": info["tool"], "file": os.path.basename(path), "file_date": info["date"]}
    for row in gi.iter_rows(min_row=1, max_row=60, min_col=1, max_col=3, values_only=True):
        label = str(row[0]).strip().replace("\n", " ") if row[0] else ""
        for key, col in META_KEYS.items():
            if key.lower() in label.lower() and col not in meta:
                meta[col] = _fmt(row[2])

    # --- heat flows (hour 1..8760) ------------------------------------------
    hf = wb["Heat flows"]
    rows = []
    for r in hf.iter_rows(min_row=11, max_row=hf.max_row, min_col=3, max_col=9, values_only=True):
        h = _num(r[0])
        if np.isnan(h) or h < 1 or h > 8760:
            continue
        rows.append([int(round(h))] + [_num(x) for x in r[1:7]])
    flows = pd.DataFrame(rows, columns=["hour"] + FLOW_COLS).set_index("hour")
    assert len(flows) == 8760, (path, len(flows))

    # --- temperatures (hour 0..8760) ----------------------------------------
    ts = wb[f"{info['case']} Temperatures"]
    rows = []
    for r in ts.iter_rows(min_row=11, max_row=ts.max_row, min_col=3, max_col=19, values_only=True):
        h = _num(r[0])
        if np.isnan(h) or h < 0 or h > 8760:
            continue
        # C=hour, E=T_out, F=V_out, H..Q = T_v0.95..T_v0.05, S = St
        rows.append([int(round(h)), _num(r[2]), _num(r[3])] + [_num(x) for x in r[5:15]] + [_num(r[16])])
    temps = pd.DataFrame(rows, columns=["hour"] + TEMP_COLS).set_index("hour")
    temps = temps[~temps.index.duplicated(keep="first")]
    assert len(temps) == 8761, (path, len(temps))

    # St mass weights (AQ3:AQ12, kg per 10 % height slice, top first; AQ13 total)
    stw = [_num(r[0]) for r in ts.iter_rows(min_row=3, max_row=12, min_col=43, max_col=43, values_only=True)]
    wb.close()

    # V_out: make positive (some files flip the sign on discharge) and convert
    # from m3/s where reported that way (one file), before rounding.
    v = temps["V_out_m3h"].abs()
    if np.nanmedian(v[v > 0]) < 1.0:
        v = v * 3600.0
    temps["V_out_m3h"] = v

    df = temps.join(flows, how="left")
    df.insert(0, "pid", info["pid"])
    return meta, df.reset_index(), pd.Series(stw, index=SENSOR_H, name=info["case"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.source, "**", "*Result_file*PTES-1-*.xlsx"), recursive=True))
    if not files:
        raise SystemExit(f"no C3b result files under {args.source}")

    metas, hourly, weights = [], {}, {}
    for f in files:
        meta, df, stw = read_workbook(f)
        print(f"{meta['case']} {meta['pid']:40s} QCH={df.QCH_kW.sum()/1e3:7.1f} "
              f"QDC={df.QDC_kW.sum()/1e3:7.1f} QL={(df.QLt_kW+df.QLs_kW+df.QLb_kW).sum()/1e3:7.1f} MWh")
        metas.append(meta)
        hourly.setdefault(meta["case"], []).append(df)
        if meta["case"] not in weights:
            weights[meta["case"]] = stw
        else:
            assert np.allclose(weights[meta["case"]].values, stw.values), f"St weights differ in {f}"

    meta_df = pd.DataFrame(metas).sort_values(["case", "pid"])
    meta_df.to_csv(out / "meta.csv", index=False)
    for case, dfs in hourly.items():
        big = pd.concat(dfs, ignore_index=True).sort_values(["pid", "hour"])
        num = big.columns.difference(["pid", "hour"])
        # 0.01 K / 0.01 kW / 0.01 MWh resolution keeps the files small (the
        # template values are hourly means; annual sums change by < 0.01 %).
        big[num] = big[num].astype(float).round(2)
        big.to_csv(out / f"hourly_{case}.csv.gz", index=False, float_format="%.2f",
                   compression={"method": "gzip", "compresslevel": 9})
    w = pd.DataFrame(weights)
    w.index.name = "rel_height"
    w.to_csv(out / "st_weights.csv")
    print(f"\nwrote {len(meta_df)} participations to {out}")


if __name__ == "__main__":
    main()
