"""Check that configs and splits match the paper protocol (Table 2 / Section 3–4).

  python scripts/verify_paper_protocol.py
  python scripts/verify_paper_protocol.py --check-headline   # after main FQIDS training (10 seeds)

Exits 0 when ready; prints fixes and exits 1 when not.
"""
import argparse
import sys

from fqids.config import load_defaults
from fqids.paper_protocol import verify_all


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-headline", action="store_true",
                    help="Also require main/unsw and main/cicids attack F1 within 1 pt of paper_targets (10 seeds).")
    args = ap.parse_args()
    cfg = load_defaults()
    errs = verify_all(cfg, check_headline=args.check_headline)
    if errs:
        print("Paper protocol NOT ready:\n" + "\n".join(f"  - {e}" for e in errs))
        sys.exit(1)
    if args.check_headline:
        print("Paper protocol OK; headline F1 matches paper_targets within tolerance.")
    else:
        print("Paper protocol OK (configs + splits). Train experiments, then re-run with --check-headline.")
    sys.exit(0)


if __name__ == "__main__":
    main()