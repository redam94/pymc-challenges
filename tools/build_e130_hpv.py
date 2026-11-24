"""Build the E130 dataset: HPV prevalence and cervical cancer incidence in 13 populations.

    python tools/build_e130_hpv.py   # download (cached), check against a second source, write data/e130_hpv.csv
    python tools/build_e130_hpv.py --allow-new-source   # accept source files whose md5 has changed

The table is the one Plummer (2015, "Cuts in Bayesian graphical models", Statistics and Computing
25, 37-43) uses to illustrate the cut function, from the study of Maucort-Boulch, Franceschi and
Plummer (2008, "International correlation between human papillomavirus prevalence and cervical
cancer incidence", Cancer Epidemiology, Biomarkers & Prevention 17, 717-720). It has been copied
into the code of most later papers on cut models.

Source used here: the data frame `HPV` of the R package aistats2020smi (Carmona and Nicholls, the
code of "Semi-Modular Inference", AISTATS 2020), file R/HPV.R, at commit 25242d8 of
https://github.com/chriscarmona/aistats2020smi. The package's documentation of the table: "Data
used for investigation of the international correlation between human papillomavirus (HPV)
prevalence and cervical cancer incidence (Maucort-Boulch et al. 2008). The data came from a series
of surveys in 13 different countries. Incidence data come from cancer registries in the same
populations. We consider the oldest age group (55-64 years) in the survey, which demonstrated the
strongest correlation between HPV and cervical cancer. In population i, the outcome ncases[i] is
the number of cancer cases arising from Npop[i] woman-years of follow-up; nhpv[i] is the number of
women infected with high-risk HPV in a sample of size Npart[i] from the same population."

Licence, as read in that repository on 2026-11-24: DESCRIPTION says "License: MIT + file LICENSE";
LICENSE says "YEAR: 2021 / COPYRIGHT HOLDER: Chris U. Carmona"; LICENSE.md opens "MIT License /
Copyright (c) 2021 aistats2020smi authors / Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software".

Second source, used only as a check: the function `plummer_data` of the R package bettertogether
(Jacob, the code of Jacob, Murray, Holmes and Robert 2017, "Better together? Statistical learning
in models made of modules"), file R/plummer_data.R at commit 5015564 of
https://github.com/pierrejacob/bettertogether, whose DESCRIPTION says "License: GPL v2". The
builder stops unless the four vectors agree number for number. (A third copy, in
inst/reproduceepidemiology/plummer.cut.run.R of the package unbiasedmcmc, "License: GPL (>= 2)",
was compared by eye on the same day and agrees.) The three copies are not independent
measurements: all descend from the example distributed with Plummer's paper.

The populations carry no names in any of these sources, so they are numbered in the order of the
table. What the builder does, and nothing else: reads the four vectors out of the R source,
renames them and adds the number. No value is changed.

e130_hpv.csv, one row per population:
  population     1 to 13, the order of the source table
  hpv_positive   women found positive for high-risk HPV in the prevalence survey (source: nhpv)
  survey_size    women in the survey (source: Npart)
  cancer_cases   cervical cancer cases recorded by the population's cancer registry (source: ncases)
  woman_years    woman-years of follow-up behind those cases (source: Npop)
"""

from __future__ import annotations

import argparse
import hashlib
import re
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = Path.home() / ".cache" / "pymc-challenges" / "e130"
SOURCES = {
    # name: (url pinned to a commit, md5 of the file as downloaded 2026-11-24)
    "HPV.R": ("https://raw.githubusercontent.com/chriscarmona/aistats2020smi/"
              "25242d8b75a16dffa4285b5628bbf210d0a9dfb0/R/HPV.R", "18d405e8f14a784acb53c18a4a050388"),
    "plummer_data.R": ("https://raw.githubusercontent.com/pierrejacob/bettertogether/"
                       "5015564d206b3a172c4f4f8c25e940cc743af5cd/R/plummer_data.R", "82fdf5e82ab44779a24f8530df569c49"),
}
COLUMNS = {"nhpv": "hpv_positive", "Npart": "survey_size", "ncases": "cancer_cases", "Npop": "woman_years"}


def fetch(name: str, allow_new_source: bool) -> str:
    url, expected = SOURCES[name]
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "python-data-fetch"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != expected and not allow_new_source:
        raise SystemExit(f"{path} has md5 {md5}, expected {expected}: the source changed. Check it, then "
                         "rerun with --allow-new-source.")
    return path.read_text()


def vectors(text: str) -> dict[str, list[int]]:
    """The four integer vectors `name = c(...)` or `name <- c(...)` of an R source, comment marks removed."""
    text = re.sub(r"^#'", "", text, flags=re.MULTILINE)
    out = {}
    for name in COLUMNS:
        match = re.search(rf"\b{name}\s*(?:=|<-)\s*c\(([^)]*)\)", text)
        if match is None:
            raise SystemExit(f"vector {name} not found")
        out[name] = [int(v) for v in re.findall(r"\d+", match.group(1))]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-new-source", action="store_true")
    args = parser.parse_args()

    first = vectors(fetch("HPV.R", args.allow_new_source))
    second = vectors(fetch("plummer_data.R", args.allow_new_source))
    assert first == second, "the two sources disagree"

    hpv = pd.DataFrame({new: first[old] for old, new in COLUMNS.items()})
    hpv.insert(0, "population", range(1, len(hpv) + 1))

    assert len(hpv) == 13 and hpv.notna().all().all()
    assert (hpv["hpv_positive"] <= hpv["survey_size"]).all() and (hpv["hpv_positive"] >= 0).all()
    assert (hpv["cancer_cases"] < hpv["woman_years"]).all()
    # totals, as a guard against a parsing slip: 106 positives among 2,429 women, 2,424 cases
    assert (int(hpv["hpv_positive"].sum()), int(hpv["survey_size"].sum()), int(hpv["cancer_cases"].sum())) == (106, 2429, 2424)

    out = DATA / "e130_hpv.csv"
    hpv.to_csv(out, index=False)
    md5 = hashlib.md5(out.read_bytes()).hexdigest()
    print(f"wrote {out.relative_to(ROOT)}: {len(hpv)} populations, {int(hpv['hpv_positive'].sum())} HPV-positive of "
          f"{int(hpv['survey_size'].sum())} surveyed, {int(hpv['cancer_cases'].sum())} cancer cases in "
          f"{int(hpv['woman_years'].sum()):,} woman-years, md5 {md5}")


if __name__ == "__main__":
    main()
