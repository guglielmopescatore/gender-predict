"""
Optional country of the person.

The same first name can belong to different genders in different countries (Andrea, Simone, Nicola, Jan, Kim...).
When the caller declares the country, the predictor looks the first name up in a table of first names by country
(resources/names_by_country.json.gz: counts of persons by gender, from open sources only: Wikidata, registers of
elected officials and candidates of Italy, France and Brazil, Olympic athletes). If the name is clear-cut there
(at least MIN_PERSONS persons, at least PURITY of one gender) the table decides; otherwise the model's answer stands.

Measured in November 2026 (error without country -> with the declared country): Italian municipal administrators
0.60% -> 0.22%, French elected officials 1.02% -> 0.85%, gold standard (40 countries) 2.91% -> 2.68%. It can also be
worse than the model alone: on the Indian candidates of the TCPD archive (December 2026) the error goes from 5.92% to
6.01%, because compound names (Laxmi Narayan) and names written family name first are decided by their first word.
A rule that trusts the table also for names that are not clear-cut gains a little more where the first word is the
given name, but fails where names are written family name first (China, Korea, Vietnam), so it is not used.

Country of a collection (from version 4.1): most collections of names come from one country. Its mix of countries is
estimated from the first names of the whole collection (:func:`collection_country`) and the dominant country is used
for every name only when its estimated share reaches AUTO_MIN_SHARE; in a mixed collection nothing changes. Measured in
December 2026 on data not used to build the model: one-country collections get the result of the declared country
(Dutch candidates 3.50% -> 3.21%, Italian administrators 0.60% -> 0.22%); mixed collections, including a collection of
40 countries in equal parts, are left as they are.
"""

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

import numpy as np

MIN_PERSONS = 5
PURITY = 0.95
AUTO_MIN_SHARE = 0.6     # share of the dominant country above which a collection is treated as one country
AUTO_MIN_NAMES = 50      # first names found in the table below which no country is estimated
_SMOOTH = 0.01           # add-SMOOTH counts in p(first name | country), over a vocabulary of _VOCAB names
_VOCAB = 1e5


@lru_cache(maxsize=1)
def _table():
    with gzip.open(Path(__file__).parent / "resources" / "names_by_country.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh)["countries"]


def countries():
    """ISO 3166-1 alpha-2 codes present in the table."""
    return sorted(_table())


def normalize_country(country) -> str:
    """Upper-case two-letter code, or "" when missing or not a string."""
    if not isinstance(country, str):
        return ""
    return country.strip().upper()


def country_lookup(first_name: str, country: str) -> Optional[Tuple[int, int]]:
    """(persons, women) with this normalised first name in the country, or None when the name is not in the table."""
    hit = _table().get(normalize_country(country), {}).get(first_name)
    return (hit[0], hit[1]) if hit else None


def country_decision(first_name: str, country: str) -> Optional[Tuple[bool, float, int]]:
    """(is_female, probability_female, persons) when the name is clear-cut in the country, else None.
    The probability is the share of women with add-one-half smoothing."""
    hit = country_lookup(first_name, country)
    if not hit or hit[0] < MIN_PERSONS:
        return None
    n, w = hit
    share = w / n
    if PURITY <= share or share <= 1 - PURITY:
        return share >= 0.5, (w + 0.5) / (n + 1), n
    return None


class CollectionCountry(NamedTuple):
    """Result of :func:`collection_country`. ``country`` is the dominant country when it is applied, else ""."""
    country: str
    dominant: str
    share: float
    names_used: int
    mix: Dict[str, float]


@lru_cache(maxsize=1)
def _totals():
    t = _table(); codes = sorted(c for c in t if len(c) == 2)   # ISO codes only: the table also has a few Olympic team codes (GDR, URS...)
    return codes, np.array([sum(v[0] for v in t[c].values()) for c in codes], dtype=float)


def collection_country(first_names: Iterable[str], min_share: float = AUTO_MIN_SHARE, max_iter: int = 200) -> CollectionCountry:
    """Estimate the mix of countries of a collection from its normalised first names, without any label.

    p(name | country) is the share of the persons of the country who bear the name in the table (smoothed); the shares
    of the countries in the collection are found by expectation-maximisation, over the countries with an ISO code. Names
    that are in no country of the table carry no information and are left out. The dominant country is returned in ``country`` only when its share is at
    least ``min_share`` and at least AUTO_MIN_NAMES names were used; ``mix`` holds the five largest shares.
    """
    table = _table(); codes, total = _totals(); counts = {}
    for name in first_names:
        if name:
            counts[name] = counts.get(name, 0) + 1
    rows, weights = [], []
    for name, k in counts.items():
        row = np.array([table[c].get(name, (0, 0))[0] for c in codes], dtype=float)
        if row.any():
            rows.append(row); weights.append(k)
    used = int(sum(weights))
    if used < AUTO_MIN_NAMES:
        return CollectionCountry("", "", 0.0, used, {})
    lik = (np.array(rows) + _SMOOTH) / (total + _SMOOTH * _VOCAB); w = np.array(weights, dtype=float)
    share = np.full(len(codes), 1 / len(codes))
    for _ in range(max_iter):
        post = share * lik; post /= post.sum(axis=1, keepdims=True); new = (w[:, None] * post).sum(axis=0) / w.sum()
        if np.abs(new - share).max() < 1e-7:
            share = new
            break
        share = new
    order = np.argsort(-share); top = codes[order[0]]; s = float(share[order[0]])
    mix = {codes[i]: round(float(share[i]), 4) for i in order[:5]}
    return CollectionCountry(top if s >= min_share else "", top, s, used, mix)

