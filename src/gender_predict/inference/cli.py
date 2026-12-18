"""
Command-line interface: ``gender-predict`` (or ``python scripts/final_predictor.py``).

    gender-predict "Maria Rossi"
    gender-predict --input names.csv --output results.csv --name-column primaryName
    gender-predict --country IT "Andrea Rossi"
    gender-predict --input names.csv --output results.csv --country-column country
    gender-predict --input names.csv --output results.csv --country auto
"""

import argparse
import logging
import sys

from .predictor import GenderPredictor


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gender-predict",
        description="Predict gender (W/M) from full names with the gender-predict production model.",
    )
    p.add_argument("names", nargs="*", help="one or more full names to classify")
    p.add_argument("--single_name", "--name", dest="single_name", help=argparse.SUPPRESS)
    p.add_argument("--input", "-i", help="input CSV file")
    p.add_argument("--output", "-o", help="output CSV file")
    p.add_argument("--name-column", "--name_column", dest="name_column", default="primaryName",
                   help="column holding the full name (default: primaryName)")
    p.add_argument("--country", help="ISO 3166-1 alpha-2 country of all the persons (e.g. IT): first names that are "
                                     "clear-cut in that country are decided by the table of names by country; "
                                     "'auto': the dominant country of the collection is estimated from its first names "
                                     "and used only if it makes up at least 60%% of it")
    p.add_argument("--country-column", "--country_column", dest="country_column",
                   help="column of the input CSV with the country of each person (two-letter code; may be empty)")
    p.add_argument("--model-dir", help="folder with config.json and weights (default: models/production)")
    p.add_argument("--threshold", type=float, help="override the decision threshold")
    p.add_argument("--no-transliterate", action="store_true",
                   help="skip transliteration/normalisation of names before prediction")
    p.add_argument("--device", default="auto", help="cpu, cuda or auto (default)")
    p.add_argument("-q", "--quiet", action="store_true", help="only print results")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(message)s")

    names = list(args.names)
    if args.single_name:
        names.append(args.single_name)
    if not names and not (args.input and args.output):
        build_parser().print_usage()
        print("error: give one or more names, or --input and --output", file=sys.stderr)
        return 2

    predictor = GenderPredictor(
        args.model_dir,
        threshold=args.threshold,
        transliterate=False if args.no_transliterate else None,
        device=args.device,
    )

    if names:
        for r in predictor.predict_many(names, country=args.country):
            extra = "  [country table]" if r.get("source") == "country_table" else ""
            if r.get("was_transliterated"):
                extra += f"  [{r['detected_script']}: {r['transliterated_name']}]"
            print(f"{r['name']}\t{r['predicted_gender']}\tp(W)={r['probability_female']:.3f}"
                  f"\tconfidence={r['confidence']:.3f}{extra}")

    if args.input and args.output:
        out = predictor.predict_csv(args.input, args.output, name_column=args.name_column,
                                    country_column=args.country_column, country=args.country)
        if not args.quiet:
            counts = out["predicted_gender"].value_counts()
            summary = ", ".join(f"{g}: {n:,} ({n / len(out) * 100:.1f}%)" for g, n in counts.items())
            print(f"{len(out):,} names -> {args.output}  [{summary}; mean confidence {out['confidence'].mean():.3f}]")
            if "collection_country" in out.columns:
                cc, share = out["collection_country"].iloc[0], out["collection_country_share"].iloc[0]
                print(f"country of the collection: {cc} (estimated share {share:.2f})" if cc else
                      f"country of the collection: none applied (largest estimated share {share:.2f})")
            st = predictor.transliteration_stats()
            if st["transliterated_count"]:
                print(f"transliterated {st['transliterated_count']} names: { {k: v for k, v in st['by_script'].items() if k != 'LAT'} }")
    return 0


if __name__ == "__main__":
    sys.exit(main())
