"""Command-line interface for individual spectra and a file,z manifest."""

import argparse
import csv
import json
from pathlib import Path

from . import __version__, example_file, measure, measure_many, paper_fits, prepare, self_test


def _write(rows, path):
    if path is None:
        print(json.dumps(rows[0] if len(rows) == 1 else rows, allow_nan=False, indent=2))
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _requests(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"file", "z"}.issubset(reader.fieldnames or []):
            raise ValueError("The manifest must contain file and z columns")
        for line, row in enumerate(reader, 2):
            if not row.get("file") or not row.get("z"):
                raise ValueError(f"Missing file or redshift in row {line}")
            yield (path.parent / row["file"], float(row["z"])), row


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="dl-veldisp", description="Stellar velocity dispersions from SDSS AGN spectra"
    )
    parser.add_argument("--version", action="version", version=__version__)
    cmd = parser.add_subparsers(dest="command", required=True)
    p = cmd.add_parser("prepare", help="Build the stellar template library from E-MILES")
    p.add_argument("--emiles", type=Path, help="Local spectra_emiles_9.0.npz file")
    cmd.add_parser("paper", help="Recalculate calibrated errors, membership and unbinned fits")
    cmd.add_parser("demo", help="Measure the included synthetic spectrum")
    cmd.add_parser("check", help="Verify a reference measurement and its intervals")
    fit = cmd.add_parser("measure", help="Measure a single COADD spectrum")
    fit.add_argument("file", type=Path)
    fit.add_argument("z", type=float, help="Systemic redshift, e.g. 0.08")
    batch = cmd.add_parser("batch", help="Measure spectra in a file,z CSV")
    batch.add_argument("manifest", type=Path)
    for p in (fit, batch):
        p.add_argument("--output", type=Path, help="New CSV file. Omit for JSON on stdout")
        p.add_argument(
            "--reference-error",
            type=float,
            metavar="KM_S",
            help="Only for comparison with a separate reference measurement",
        )
        p.add_argument(
            "--allow-extrapolation",
            action="store_true",
            help="Flag spectra outside the training redshift range",
        )
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            print(prepare(args.emiles))
        elif args.command == "paper":
            _write(paper_fits(), None)
        elif args.command == "demo":
            _write([measure(example_file(), 0.08)], None)
        elif args.command == "check":
            _write([self_test()], None)
        else:
            if args.output and args.output.exists():
                raise FileExistsError(f"Choose a new output file. {args.output} exists.")
            records = list(_requests(args.manifest)) if args.command == "batch" else []
            inputs = (
                [entry[0] for entry in records]
                if args.command == "batch"
                else [(args.file, args.z)]
            )
            if not inputs:
                raise ValueError("The input manifest has no spectra")
            rows = measure_many(
                inputs,
                reference_error=args.reference_error,
                allow_extrapolation=args.allow_extrapolation,
            )
            if args.command == "batch":
                for i, (result, source) in enumerate(zip(rows, records), 1):
                    result["input_row"] = i
                    result["input_file"] = source[1]["file"]
                    if "object" in source[1]:
                        result["object"] = source[1]["object"]
            _write(rows, args.output)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"dl-veldisp: {error}\n")


if __name__ == "__main__":
    main()
