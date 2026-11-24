"""Build the E131 dataset: the Hertzsprung-Russell diagram of the star cluster CYG OB1.

    python tools/build_e131_stars_cyg.py   # download (cached), check, write data/e131_stars_cyg.csv
    python tools/build_e131_stars_cyg.py --allow-new-source   # accept a table whose md5 has changed

Source: the data frame `starsCYG` of the R package robustbase (Maechler, Rousseeuw, Croux, Todorov,
Ruckstuhl, Salibian-Barrera, Verbeke, Koller, Conceicao and di Palma), as exported by the Rdatasets
collection (https://vincentarelbundock.github.io/Rdatasets/doc/robustbase/starsCYG.html). The
package's documentation of the table: "Data for the Hertzsprung-Russell Diagram of the Star Cluster
CYG OB1, which contains 47 stars in the direction of Cygnus, from C.Doom. The first variable is the
logarithm of the effective temperature at the surface of the star (Te) and the second one is the
logarithm of its light intencity (L/L_0). In the Hertzsprung-Russell diagram, which is the
scatterplot of these data points, where the log temperature is plotted from left to right, two
groups of points are seen: the majority which tend to follow a steep band and four stars in the
upper corner. In the astronomy the 43 stars are said to lie on the main sequence and the four
remaining stars are called "giants" (the points 11, 20, 30, 34)." Its source field: P. J. Rousseeuw
and A. M. Leroy (1987), Robust Regression and Outlier Detection, Wiley, p. 27, table 3.

Licence, as read on https://cran.r-project.org/web/packages/robustbase/index.html on 2026-11-24
(robustbase 0.99-7): "License: GPL-2 | GPL-3 [expanded from: GPL (>= 2)]".

What the builder does, and nothing else: renames the three columns and adds `giant`, which is 1 for
the four stars the documentation names (11, 20, 30, 34) and 0 for the other 43. No value is changed.

e131_stars_cyg.csv, one row per star:
  star        the star's number in the table, 1 to 47
  log_te      logarithm of the effective surface temperature
  log_light   logarithm of the light intensity relative to the sun's
  giant       1 for the four giants named in the documentation, else 0
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = Path.home() / ".cache" / "pymc-challenges" / "e131"
URL = "https://vincentarelbundock.github.io/Rdatasets/csv/robustbase/starsCYG.csv"
MD5 = "8520bc2477ab6ae765286c2aaf6bafd9"   # of the table as downloaded 2026-11-24 (622 bytes)
GIANTS = (11, 20, 30, 34)                  # named in the package documentation


def fetch(allow_new_source: bool) -> Path:
    path = CACHE / "starsCYG.csv"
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
    stars = raw.rename(columns={"rownames": "star", "log.Te": "log_te", "log.light": "log_light"})
    stars["giant"] = stars["star"].isin(GIANTS).astype(int)

    assert list(stars["star"]) == list(range(1, 48)), "expected stars 1 to 47 in order"
    assert stars[["log_te", "log_light"]].notna().all().all()
    # the four giants are the four coolest stars of the table, far from the rest
    assert stars.loc[stars["giant"] == 1, "log_te"].max() < 3.6 < stars.loc[stars["giant"] == 0, "log_te"].min()

    out = DATA / "e131_stars_cyg.csv"
    stars.to_csv(out, index=False)
    md5 = hashlib.md5(out.read_bytes()).hexdigest()
    print(f"wrote {out.relative_to(ROOT)}: {len(stars)} stars, {int(stars['giant'].sum())} giants, md5 {md5}")


if __name__ == "__main__":
    main()
