"""Build the E133 dataset: international telephone calls from Belgium, 1950-1973.

    python tools/build_e133_telef.py   # download (cached), check, write data/e133_telef.csv
    python tools/build_e133_telef.py --allow-new-source   # accept a table whose md5 has changed

Source: the data frame `telef` of the R package robustbase (Maechler, Rousseeuw, Croux, Todorov,
Ruckstuhl, Salibian-Barrera, Verbeke, Koller, Conceicao and di Palma), as exported by the Rdatasets
collection (https://vincentarelbundock.github.io/Rdatasets/doc/robustbase/telef.html). The
package's documentation of the table: "Number of international calls from Belgium, taken from the
Belgian Statistical Survey, published by the Ministry of Economy." with the variables "Calls: Number
of Calls (in tens of millions)" and "Year: Year (1950 - 1973)". Its source field: P. J. Rousseeuw and
A. M. Leroy (1987), Robust Regression and Outlier Detection, Wiley, page 26, table 2.

The gross errors. The package documentation does not describe them. Rousseeuw and Leroy's account
is quoted here from a paper that reanalyses the table, Purkayastha and Basu (2020), "On minimum
Bregman divergence inference", arXiv:2008.06987, appendix B.0.2, read on 2026-11-24: "due to the
use of another recording system (giving the total number of minutes of these calls) from the year
1964 to 1969, the data contain heavy contamination in the y-direction in that range. The years 1963
and 1970 are also partially affected for the same reason." The book itself was not consulted.

Licence, as read on https://cran.r-project.org/web/packages/robustbase/index.html on 2026-11-24
(robustbase 0.99-7): "License: GPL-2 | GPL-3 [expanded from: GPL (>= 2)]".

What the builder does, and nothing else: renames the two columns, writes the year with four digits,
and adds `recording`, which says what the paper above says about each year. No value is changed.

e133_telef.csv, one row per year:
  year        1950 to 1973
  calls       international calls from Belgium, in tens of millions (as the table gives them)
  recording   "calls" for the 16 years said to be unaffected, "minutes" for 1964-1969 (the other
              recording system), "partial" for 1963 and 1970 (partially affected)
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = Path.home() / ".cache" / "pymc-challenges" / "e133"
URL = "https://vincentarelbundock.github.io/Rdatasets/csv/robustbase/telef.csv"
MD5 = "1dfe31ff7085da41fe396a38a35dc92e"   # of the table as downloaded 2026-11-24 (270 bytes)
MINUTES = range(1964, 1970)                # the other recording system
PARTIAL = (1963, 1970)                     # partially affected


def fetch(allow_new_source: bool) -> Path:
    path = CACHE / "telef.csv"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(URL, headers={"User-Agent": "python-data-fetch"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != MD5 and not allow_new_source:
        raise SystemExit(f"{path} has md5 {md5}, expected {MD5}: the source changed. Check it, then "
                         "rerun with --allow-new-source.")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-new-source", action="store_true")
    args = parser.parse_args()

    raw = pd.read_csv(fetch(args.allow_new_source))
    calls = pd.DataFrame({"year": 1900 + raw["Year"], "calls": raw["Calls"]})
    calls["recording"] = "calls"
    calls.loc[calls["year"].isin(MINUTES), "recording"] = "minutes"
    calls.loc[calls["year"].isin(PARTIAL), "recording"] = "partial"

    assert list(calls["year"]) == list(range(1950, 1974)), "expected the years 1950 to 1973 in order"
    assert calls["calls"].notna().all()
    assert (calls["recording"] == "minutes").sum() == 6 and (calls["recording"] == "partial").sum() == 2
    # every year of the other recording system is far above every unaffected year
    assert calls.loc[calls["recording"] == "minutes", "calls"].min() > 3 * calls.loc[calls["recording"] == "calls", "calls"].max()

    out = DATA / "e133_telef.csv"
    calls.to_csv(out, index=False)
    md5 = hashlib.md5(out.read_bytes()).hexdigest()
    print(f"wrote {out.relative_to(ROOT)}: {len(calls)} years, "
          f"{(calls['recording'] != 'calls').sum()} affected, md5 {md5}")


if __name__ == "__main__":
    main()
