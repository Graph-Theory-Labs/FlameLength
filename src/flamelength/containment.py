"""Experimental: containment's data, the ICS-209-PLUS daily situation reports, cut to what a fit of holding could read.

    python -m flamelength.containment

From fire-engine/ics209/ in the data root (figshare 19858927, all-hazards dataset 1999-2020, large fires only, which you download
and unpack there) writes sitreps.parquet: each
wildfire's reports with its acres, percent contained, crews, aircraft and structures, and which fit fires it holds.
"""

from __future__ import annotations

import pandas as pd

from .common import ENGINE, REGISTER

SRC = ENGINE / "ics209" / "wildfire" / "ics209plus-wildfire" / "ics209-plus-wf_sitreps_1999to2020.csv"
COLS = ["INCIDENT_ID", "INCIDENT_NAME", "IRWIN_ID", "POO_STATE", "POO_LATITUDE", "POO_LONGITUDE", "DISCOVERY_DATE", "REPORT_TO_DATE",
        "START_YEAR", "ACRES", "NEW_ACRES", "PCT_CONTAINED_COMPLETED", "TOTAL_PERSONNEL", "TOTAL_AERIAL", "STR_DESTROYED",
        "STR_THREATENED", "FB_WIND_DRIVEN", "SUPPRESSION_METHOD", "EVENT_FINAL_ACRES"]


def main() -> None:
    s = pd.read_csv(SRC, usecols=COLS, low_memory=False)
    s["IRWIN_ID"] = s.IRWIN_ID.astype("string").str.strip("{}").str.upper()
    for c in ("DISCOVERY_DATE", "REPORT_TO_DATE"):
        s[c] = pd.to_datetime(s[c], errors="coerce")
    s.to_parquet(ENGINE / "ics209" / "sitreps.parquet")
    inc = s.groupby("INCIDENT_ID").agg(state=("POO_STATE", "first"), year=("START_YEAR", "first"), reports=("REPORT_TO_DATE", "size"))
    ca = inc[inc.state.astype(str).str.contains("CA")]
    print(f"{len(s)} reports, {len(inc)} incidents; California {len(ca)}, of them from 2017 on {(ca.year >= 2017).sum()}")
    print("reports per incident, median", inc.reports.median(), "; California", ca.reports.median())
    reg = pd.read_parquet(REGISTER)
    fit = reg[reg.status.isin(["candidate", "study", "exam"])]
    linked = fit[fit.key.isin(set(s.IRWIN_ID.dropna()))]
    print(f"live register fires with reports, by IRWIN id: {len(linked)} of {len(fit)}")
    print("share of reports with a percent contained:", round(s.PCT_CONTAINED_COMPLETED.notna().mean(), 2))


if __name__ == "__main__":
    main()
