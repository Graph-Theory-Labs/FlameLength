"""Experimental: holding's strain, how stretched firefighting was the morning each fit fire started, from NICC's Incident Management Situation Reports.

    python -m flamelength.strain              the fit fires -> fire-engine/day/strain.csv
    python -m flamelength.strain check DIR    every report in a scratch folder, parsed and printed whole

Writes day/strain.csv, one row per fit fire (`inputs.everything()` less `fetch.sealed_fires()`), from the latest report dated strictly before
its ignition day in Pacific time. Out of season the reports are weekly, so the one read can be days old (days_before) and its counts cover
the days since the last (period_days). Nationally: the preparedness level, initial attack (level 1-3 for light, moderate, heavy, and its new
fires), new, contained and uncontained large fires, teams, and the Active Incident Resource Summary's total. For the start's Geographic Area
(NIFC's current GACC boundaries, sources/gacc/): its level and the counts under its section heading, when the report gives it one
(gacc_listed; quiet areas get none); its row of the resource summary (an area the table leaves out counts zero if the rest add up to its
total); and its fires and acres in the fires-by-protection table (gacc_fires_reported, which usually but not always equals the section's
gacc_new_fires). Team columns count what the section or block lists, so a kind of team it doesn't list is zero.

The reports name sealed fires, so they stay under fire-engine/sealed/sources/reports/. Their paths come from sources/manifest.csv and
only the reports these fires need are opened, besides the date on the first page of one filed without a date in its name. The per-incident
tables are never parsed and no text from a report is printed or saved: one whose summary isn't where the parser expects stops the run with
its file name and the parser's own words for what was missing.

This is data for an experiment, a holding that answers to the day it works in. No fit reads it yet, and none of the data comes with this
package.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber
import shapely

from .common import ENGINE, S
from .fetch import sealed_fires
from .inputs import everything, point_at

MANIFEST = ENGINE / "sources" / "manifest.csv"
GACC = ENGINE / "sources" / "gacc" / "national-gacc-boundaries.geojson"
SEALED = ENGINE / "sealed"
OUT = ENGINE / "day" / "strain.csv"
PACIFIC = "America/Los_Angeles"

AREAS = {"Northern California": "ONCC", "Southern California": "OSCC", "Northwest": "NWCC", "Northern Rockies": "NRCC", "Great Basin": "GBCC",
         "Southwest": "SWCC", "Rocky Mountain": "RMCC", "Eastern": "EACC", "Southern": "SACC", "Alaska": "AICC"}
# Lines are matched with their spaces taken out and in lower case: some reports draw their text a letter at a time, spaces anywhere.
NAMES = {k.replace(" ", "").lower(): v for k, v in AREAS.items()}
AREA = "|".join(sorted(NAMES, key=len, reverse=True))  # longest first, so Southern California isn't read as Southern
NUM = r"-?(?:\d[\d,]*(?:\.\d*)?|\.\d+)"  # 6. and .5 too: the tables have both
MONTHS = {m: k for k, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
MON = rf"({'|'.join(MONTHS)})[a-z]*\.?"
DAY = re.compile(rf"(?:mon|tues|wednes|thurs|fri|satur|sun)day,?{MON}(\d{{1,2}})(?:st|nd|rd|th)?,(\d{{4}})")
ORD = r"(?:st|nd|rd|th)?"
SPAN = re.compile(rf"{MON}(\d{{1,2}}){ORD}(?:,(\d{{4}}))?(?:[–—-]|to|through|thru)(?:{MON})?(\d{{1,2}}){ORD}(?:,(\d{{4}}))?")
NUMSPAN = re.compile(r"(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?(?:[–—-]|to|through|thru)(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?")
TEAMS = {"type1_imts": r"type1imts?", "type2_imts": r"type2imts?", "complex_imts": r"(?:compleximts?|cimts?)", "nimos": r"nimos?",
         "area_command": r"areacommand(?:teams?)?"}
COUNTS = {"new_fires": r"newfires", "new_large": r"newlargeincidents", "contained_large": r"largefirescontained",
          "uncontained_large": r"uncontainedlargefires"} | {k: v + "(?:committed)?" for k, v in TEAMS.items()}
RESOURCES = ["incidents", "incident_acres", "crews", "engines", "helicopters", "personnel", "personnel_change"]

for _log in ("pdfminer", "pdfplumber"):
    logging.getLogger(_log).setLevel(logging.CRITICAL + 1)  # their warnings could quote a page; the checks below say what's wrong instead


class Unparsed(Exception):
    """A report whose summary isn't where the parser looks. Its message is the parser's own words, never the report's."""


def check(ok: bool, what: str) -> None:
    if not ok:
        raise Unparsed(what)


def number(s: str) -> float:
    return float(s.replace(",", ""))


def label(name: str) -> re.Pattern:
    """A summary line, `Label: 12`, with the colons, asterisks and missing colons the reports have used."""
    return re.compile(rf"^\**{name}:?\**:?({NUM})$")


LABELS = {k: label(v) for k, v in COUNTS.items()}
IA = re.compile(r"^initialattackactivity:?([a-z]*)\(?(\d[\d,]*)")
IA_LEVELS = {"light": 1, "moderate": 2, "heavy": 3}  # the national block's word for initial attack, kept as a number
HEADING = re.compile(rf"^({AREA})(?:area)?\(pl(\d)\)$")
SUBHEAD = re.compile(r"^fireactivityandteamsassigned")


def pages_of(pdf: bytes, first: bool = False) -> list[dict]:
    """Each page's text lines, spaces out and lower case, with their tops; and its words with their boxes. The space characters are dropped
    first: some reports draw a space over every letter, which would split each number into digits."""
    out = []
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        for page in doc.pages[:1] if first else doc.pages:
            page = page.filter(lambda o: not (o.get("object_type") == "char" and o["text"].isspace()))
            lines = [(re.sub(r"\s+", "", ln["text"]).lower(), ln["top"]) for ln in page.extract_text_lines(return_chars=False)]
            out.append({"lines": lines, "words": page.extract_words()})
    return out


def text(page: dict) -> list[str]:
    return [t for t, _ in page["lines"]]


def row_numbers(words: list[dict], label: dict) -> list[dict]:
    """The numbers level with a row's label and to its right, left to right."""
    return sorted((w for w in words if abs(w["top"] - label["top"]) < 4 and w["x0"] > label["x1"] and re.fullmatch(NUM, w["text"])),
                  key=lambda w: w["x0"])


def span_days(head: str, report: pd.Timestamp) -> int | None:
    """The days a heading's date range covers, both ends counted: `May 12 – May 16`, `Dec. 1 – 5`, `November 8, 2019 to November 14, 2019`
    or `12/1 – 12/5`. None if it has none."""
    if m := SPAN.search(head):
        parts = (MONTHS[m[1]], m[2], m[3]), (MONTHS[m[4] or m[1]], m[5], m[6])
    elif m := NUMSPAN.search(head):
        parts = (int(m[1]), m[2], m[3]), (int(m[4]), m[5], m[6])
    else:
        return None

    def day(mon, d, y, year):
        check(1 <= mon <= 12 and 1 <= int(d) <= 31, "a period whose date isn't a date")
        y = int(y) + (2000 if y and len(y) == 2 else 0) if y else year
        return pd.Timestamp(y, mon, int(d))
    end = day(*parts[1], report.year)
    if end > report:
        end = day(*parts[1], report.year - 1)
    start = day(*parts[0], end.year)
    if start > end:
        start = day(*parts[0], end.year - 1)
    check(end <= report and (end - start).days < 31, "a period that doesn't end by the report")
    return (end - start).days + 1


def report_date(pages: list[dict]) -> pd.Timestamp:
    for ln in text(pages[0])[:12]:
        if m := DAY.search(ln):
            return pd.Timestamp(int(m[3]), MONTHS[m[1]], int(m[2]))
    raise Unparsed("no report date at the top of page 1")


def national(pages: list[dict], report: pd.Timestamp) -> dict:
    """The national preparedness level and the National Fire Activity block on page 1, and the days that block says it covers."""
    first = text(pages[0])
    pl = [m for ln in first[:12] if (m := re.search(r"nationalpreparednesslevel:?(\d)(?!\d)", ln))]
    check(len(pl) == 1, "not one national preparedness level at the top of page 1")
    out = {"pl_national": int(pl[0][1])}
    starts = [k for k, ln in enumerate(first) if ln.startswith("nationalfireactivity")]
    check(len(starts) == 1, "not one National Fire Activity heading on page 1")
    head = first[starts[0]]
    if "(" in head:
        days = span_days(head, report)
        check(days is not None, "a National Fire Activity period the parser can't read")
        out["nat_period_days"] = days
    ends = [k for k, ln in enumerate(first) if k > starts[0] and (HEADING.match(ln) or ln.startswith("activeincidentresourcesummary"))]
    block = first[starts[0] + 1:ends[0] if ends else len(first)]
    ia = [m for ln in block if (m := IA.match(ln))]
    check(len(ia) == 1, "not one initial attack line in the national block")
    check(ia[0][1] in ("", *IA_LEVELS), "an initial attack level the parser doesn't know")
    out["nat_ia_level"] = IA_LEVELS.get(ia[0][1], np.nan)
    out["nat_new_fires"] = int(number(ia[0][2]))
    for k, pat in LABELS.items():
        if k == "new_fires":
            continue
        found = [m for ln in block if (m := pat.match(ln))]
        check(len(found) <= 1, f"two national {k} lines")
        if found:
            out[f"nat_{k}"] = int(number(found[0][1]))
        else:
            check(k in TEAMS, f"no national {k} line")
            out[f"nat_{k}"] = 0  # the block lists the kinds of team in use
    return out


def sections(lines: list[str]) -> dict[str, dict]:
    """Each Geographic Area section's level and counts: its heading, `Northern California Area (PL 3)`, and the summary lines under it.
    Reading stops at the first line that isn't one of those, so the section's narrative and incident table are never read."""
    out = {}
    for k, ln in enumerate(lines):
        if not re.search(r"\(pl\d\)$", ln):
            continue
        m = HEADING.match(ln)
        check(m is not None, "an area heading the parser doesn't know")
        code = NAMES[m[1]]
        check(code not in out, f"two {code} sections")
        row = {"pl": int(m[2])}
        for nxt in lines[k + 1:]:
            if not nxt or SUBHEAD.match(nxt):
                continue
            hit = [(key, pm) for key, pat in LABELS.items() if (pm := pat.match(nxt))]
            if not hit:
                break
            key, pm = hit[0]
            check(key not in row, f"two {key} lines in the {code} section")
            row[key] = int(number(pm[1]))
        for key in ("new_fires", "new_large", "uncontained_large"):
            check(key in row, f"no {key} line in the {code} section")
        for key in TEAMS:
            row.setdefault(key, 0)  # a section lists only the teams it has
        row.pop("contained_large", None)
        out[code] = row
    return out


def resources(pages: list[dict]) -> tuple[dict[str, dict], bool]:
    """The Active Incident Resource Summary: each area's active incidents, their acres, crews, engines, helicopters, personnel and, from 2021,
    the change in personnel. Some years leave out areas with nothing active: those count zero if the listed areas' incidents add up to the
    Total row's, and are unknown otherwise. Also whether every whole-number column adds up (the reports' own sums are sometimes off)."""
    at = [(k, top) for k, p in enumerate(pages) for t, top in p["lines"] if t.rstrip(":") == "activeincidentresourcesummary"]
    check(len(at) == 1, "not one Active Incident Resource Summary")
    k, top = at[0]
    words = [w for w in pages[k]["words"] if w["top"] > top]
    rows = {}
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if w["text"] not in (*AREAS.values(), "Total"):
            continue
        nums = row_numbers(words, w)
        if not nums and w["text"] == "Total":
            continue  # the Total Personnel column's heading
        check(len(nums) in (6, 7), f"a {w['text']} row in the resource summary without six or seven numbers")
        check(w["text"] not in rows, f"two {w['text']} rows in the resource summary")
        rows[w["text"]] = [number(v["text"]) for v in nums]
        if w["text"] == "Total":
            break
    check("Total" in rows, "no Total row in the resource summary on its page")
    check(len({len(v) for v in rows.values()}) == 1, "resource summary rows of different widths")
    total = rows.pop("Total")
    check(len(rows) >= 1, "no area rows in the resource summary")
    sums = np.sum(list(rows.values()), axis=0)
    complete = abs(sums[0] - total[0]) < 0.5
    adds_up = all(abs(sums[c] - total[c]) < 0.5 for c in range(len(total)) if c != 1)
    out = {}
    for code in [*AREAS.values(), "Total"]:
        v = total if code == "Total" else rows.get(code, [0.0] * len(total) if complete else None)
        out[code] = {name: (v[c] if v is not None and c < len(v) else np.nan) for c, name in enumerate(RESOURCES)}
    return out, adds_up


def fires_table(pages: list[dict], report: pd.Timestamp) -> tuple[dict[str, dict], int, bool]:
    """The fires and acres each area reported in the period (`Fires and Acres Yesterday (by Protection)`, or last week, or a range of days),
    the period's days, and whether the areas' fires add up to the TOTAL FIRES row. Each area has a FIRES row and then an ACRES row; only their
    TOTAL column is read, and each area's name has to sit beside its two rows."""
    heads = [(k, t, top) for k, p in enumerate(pages) for t, top in p["lines"]
             if t.startswith("firesandacres") and "byprotection" in t and "year-to-date" not in t]
    check(len(heads) == 1, "not one fires-and-acres-by-protection table for the period")
    k, head, top = heads[0]
    days = span_days(head, report) or (1 if "yesterday" in head else 7 if "lastweek" in head else None)
    check(days is not None, "a fires table period the parser can't read")
    page = pages[k]
    ends = [t for ln, t in page["lines"] if t > top and ln.startswith("totalfires")]
    check(len(ends) >= 1, "no TOTAL FIRES row on the fires table's page")
    bottom = ends[0]
    words = [w for w in page["words"] if top < w["top"] < bottom + 8]
    col = [w for w in words if w["text"] == "TOTAL" and w["top"] < bottom - 3]
    check(len(col) == 1, "not one TOTAL column heading in the fires table")
    col = col[0]

    def total_of(label: dict) -> float:
        nums = row_numbers(words, label)
        check(len(nums) >= 1, "a fires table row without numbers")
        mid = (nums[-1]["x0"] + nums[-1]["x1"]) / 2
        check(col["x0"] - 15 <= mid <= col["x1"] + 15, "a fires table row with nothing under TOTAL")
        return number(nums[-1]["text"])

    labels = sorted((w for w in words if w["text"] in ("FIRES", "ACRES") and w["top"] < bottom - 3), key=lambda w: w["top"])
    check([w["text"] for w in labels] == ["FIRES", "ACRES"] * len(AREAS), "the fires table hasn't a FIRES and an ACRES row for each area")
    names = []
    for ln, t in page["lines"]:
        if top < t < bottom - 3 and (m := re.match(rf"^({AREA})", ln)) and (not names or names[-1][0] != NAMES[m[1]]):
            names.append((NAMES[m[1]], t))
    check(sorted(c for c, _ in names) == sorted(AREAS.values()), "the fires table doesn't name each area once")
    out = {}
    for j, (code, t) in enumerate(names):
        f, a = labels[2 * j], labels[2 * j + 1]
        check(f["top"] - 6 <= t <= a["bottom"] + 2, f"the fires table's {code} name isn't beside its rows")
        out[code] = {"fires": total_of(f), "fires_acres": total_of(a)}
    last = sorted((w for w in words if w["text"].startswith("TOTAL") and abs(w["top"] - bottom) < 3), key=lambda w: w["x0"])
    check(len(last) >= 1, "no TOTAL FIRES label")
    adds_up = abs(sum(v["fires"] for v in out.values()) - total_of(last[0])) < 0.5
    return out, days, adds_up


def parse(pdf: bytes) -> dict:
    """A report's summary numbers, for every area. Any failure leaves as Unparsed with the parser's words only."""
    stage = "reading the pdf"
    try:
        pages = pages_of(pdf)
        stage = "the date"
        day = report_date(pages)
        stage = "the national block"
        nat = national(pages, day)
        stage = "the area sections"
        sec = sections([t for p in pages for t in text(p)])
        stage = "the resource summary"
        res, res_ok = resources(pages)
        stage = "the fires table"
        tab, days, tab_ok = fires_table(pages, day)
    except Unparsed:
        raise
    except Exception as e:  # noqa: BLE001 - its message could quote the report
        raise Unparsed(f"{type(e).__name__} in {stage}") from None
    nat["period_days"] = nat.get("nat_period_days", days)  # the national heading's, when it has one; the fires table's otherwise
    nat |= {f"nat_{k}": v for k, v in res["Total"].items()}
    return {"date": day, "national": nat, "sections": sec, "resources": res, "fires": tab,
            "checks": {"resources_add_up": res_ok, "fires_add_up": tab_ok, "periods_agree": nat.get("nat_period_days", days) == days,
                       "ia_matches_table": abs(nat["nat_new_fires"] - sum(v["fires"] for v in tab.values())) < 0.5}}


def area_row(p: dict, code: str) -> dict:
    """One area's columns from a parsed report."""
    sec = p["sections"].get(code)
    row = {"gacc_listed": sec is not None, "pl_gacc": sec["pl"] if sec else np.nan}
    for k in ["new_fires", "new_large", "uncontained_large", *TEAMS]:
        row[f"gacc_{k}"] = sec[k] if sec else np.nan
    row["gacc_fires_reported"] = p["fires"][code]["fires"]
    row["gacc_acres_reported"] = p["fires"][code]["fires_acres"]
    row |= {f"gacc_{k}": v for k, v in p["resources"][code].items()}
    return row


# --- which report each fire reads --------------------------------------------------------------------------------------------


def name_date(name: str) -> tuple[pd.Timestamp | None, int]:
    """A report's date from its file name (20160815IMSR.pdf, IMSR_CY24_08152024.pdf, IMSR_CY23_08_15_23.pdf and their misspellings), and
    its place among uploads of that name: the site adds _0, _1, ... to later ones, so the highest is the last word on that day."""
    date, rest = None, name
    for pat, ymd in ((r"^(\d{4})(\d\d)(\d\d)IMSR", lambda m: (int(m[1]), int(m[2]), int(m[3]))),
                     (r"^IMSR_CY(\d\d)_(\d\d)_(\d\d?)_\d\d", lambda m: (2000 + int(m[1]), int(m[2]), int(m[3]))),
                     (r"^IMSR_CY(\d\d)_(\d\d)(\d\d)\d*", lambda m: (2000 + int(m[1]), int(m[2]), int(m[3])))):
        if m := re.match(pat, name):
            date, rest = pd.Timestamp(*ymd(m)), name[m.end():]
            break
    later = re.findall(r"_(\d+)", rest)
    return date, int(later[-1]) if later else -1


def read_report(row) -> bytes:
    """A report's bytes, checked against the manifest. A mismatch is read once more from the disk itself, past the page cache, in case
    the first read was the bad one."""
    path = ENGINE / row.path
    check(path.is_file(), f"{path.name} isn't on disk")
    for _ in range(2):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == row.sha256:
            return data
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    raise Unparsed(f"{path.name} doesn't match its checksum")


def reports() -> pd.DataFrame:
    """Every report the manifest lists, with its date: from its name, or for the odd one named without a date, from its first page."""
    m = pd.read_csv(MANIFEST)
    r = m[m.source == "reports"].copy()
    r["name"] = r.path.str.rsplit("/", n=1).str[-1]
    r["date"], r["order"] = zip(*r.name.map(name_date), strict=True)
    for k in r.index[r.date.isna()]:
        try:
            r.loc[k, "date"] = report_date(pages_of(read_report(r.loc[k]), first=True))
        except Unparsed:
            raise
        except Exception as e:  # noqa: BLE001
            raise Unparsed(f"{r.loc[k, 'name']}: {type(e).__name__} reading its date") from None
    r["date"] = pd.to_datetime(r.date)
    return r.sort_values(["date", "order", "name"], kind="stable")  # the last of a day is its latest upload


def gaccs() -> list[tuple[str, object]]:
    """Each Geographic Area's code and outline."""
    g = json.loads(GACC.read_text())
    out = [(f["properties"]["GACCAbbreviation"], shapely.geometry.shape(f["geometry"])) for f in g["features"]]
    for _, geom in out:
        shapely.prepare(geom)
    return out


def main() -> None:
    sealed = sealed_fires()
    fires = [f for f in everything() if f not in sealed]
    if len(fires) != 83:
        print(f"note: {len(fires)} fit fires, not the 83 expected")
    areas = gaccs()
    try:
        reps = reports()
    except Unparsed as e:
        raise SystemExit(str(e)) from None
    parsed: dict[str, dict] = {}
    rows, section_off = [], []
    for f in fires:
        point_at(f)
        local = S.start_utc(f).tz_localize("UTC").tz_convert(PACIFIC)
        lat, lon = S.ALL_FIRES[f]["lat"], S.ALL_FIRES[f]["lon"]
        day = pd.Timestamp(local.date())
        before = reps[reps.date < day]
        if before.empty:
            raise SystemExit(f"{f}: no report before its ignition day")
        pick = before[before.date == before.date.max()].iloc[-1]
        if pick.path not in parsed:
            try:
                parsed[pick.path] = parse(read_report(pick))
            except Unparsed as e:
                raise SystemExit(f"{pick['name']}: {e}") from None
        p = parsed[pick.path]
        if p["date"] != pick.date:
            raise SystemExit(f"{pick['name']}: named {pick.date.date()} but dated {p['date'].date()} inside")
        hits = [c for c, geom in areas if shapely.contains_xy(geom, lon, lat)]
        if len(hits) != 1:
            raise SystemExit(f"{f}: its start is in {len(hits)} Geographic Areas")
        code = hits[0]
        row = {"fire": f, "ignition_local": local.strftime("%Y-%m-%d %H:%M"), "report_date": pick.date.date().isoformat(),
               "days_before": (day - pick.date).days, "period_days": p["national"]["period_days"], "gacc": code,
               "pl_national": p["national"]["pl_national"]}
        row |= area_row(p, code)
        row |= {k: v for k, v in p["national"].items() if k not in row and k != "nat_period_days"}
        rows.append(row)
        section_off.append(row["gacc_listed"] and row["gacc_new_fires"] != row["gacc_fires_reported"])
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"{len(out)} fires from {len(parsed)} reports -> {OUT.relative_to(ENGINE)}")
    print("fires with a value, by column:")
    print(out.notna().sum().to_string())
    for c in ("gacc", "pl_national", "pl_gacc", "days_before", "period_days", "gacc_listed"):
        print(f"{c}:", out[c].value_counts(dropna=False).sort_index().to_dict())
    for c in ("resources_add_up", "fires_add_up", "periods_agree", "ia_matches_table"):
        print(f"reports failing {c}:", sum(not p["checks"][c] for p in parsed.values()), "of", len(parsed))
    print("fires whose area section's new fires differ from its fires reported by protection:", sum(section_off), "of", int(out.gacc_listed.sum()))


def show(folder: Path) -> None:
    """Every report in a scratch folder, parsed and printed whole: never a folder under sealed/."""
    folder = folder.resolve()
    if folder == SEALED.resolve() or SEALED.resolve() in folder.parents:
        raise SystemExit("check reads scratch samples only, never sealed/")
    for path in sorted(folder.glob("*.pdf")):
        try:
            p = parse(path.read_bytes())
        except Unparsed as e:
            print(f"{path.name}: UNPARSED {e}")
            continue
        n = p["national"]
        bad = [c for c, ok in p["checks"].items() if not ok]
        print(f"\n##### {path.name}  {p['date'].date()}  period {n['period_days']} d  {'checks ok' if not bad else 'FAILS ' + ' '.join(bad)}")
        print("  national:", {k: v for k, v in n.items() if k != "period_days"})
        for code in AREAS.values():
            r = area_row(p, code)
            sec = f"PL {r['pl_gacc']} new {r['gacc_new_fires']} large {r['gacc_new_large']} uncont {r['gacc_uncontained_large']} teams " + \
                  "/".join(str(r[f"gacc_{k}"]) for k in TEAMS) if r["gacc_listed"] else "no section"
            res = " ".join(f"{r[f'gacc_{k}']:g}" for k in RESOURCES)
            print(f"  {code}: {sec:<56} | reported {r['gacc_fires_reported']:g} fires {r['gacc_acres_reported']:g} acres | resources {res}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        show(Path(sys.argv[2]))
    else:
        main()
