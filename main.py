"""Run preparation -> baseline -> training -> review -> improvement -> evaluation."""
import argparse
from pathlib import Path
import shutil

from src.common import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "baseline", "train", "export-errors", "improve", "evaluate", "report", "validate-reviews"])
    parser.add_argument("--track", choices=["both", "vision", "series"], default="both")
    parser.add_argument("--data-dir", default="local/data")
    parser.add_argument("--work-dir", default="local/run")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--figures", default="figures")
    parser.add_argument("--reviews", default="local/reviews.csv")
    parser.add_argument("--csv")
    parser.add_argument("--source")
    parser.add_argument("--cifar-mirror", help="Optional exact archive mirror; official MD5 is still verified")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--series-epochs", type=int, default=80)
    parser.add_argument("--quick", action="store_true", help="smoke training only; use distinct work/reports paths")
    args = parser.parse_args()
    data, work, reports = map(Path, [args.data_dir, args.work_dir, args.reports])
    work.mkdir(parents=True, exist_ok=True); reports.mkdir(parents=True, exist_ok=True)
    if args.quick and (str(work) == str(Path("local/run")) or str(reports) == "reports"):
        parser.error("--quick requires separate --work-dir and --reports")
    if args.command in ("train", "improve") and (work / "final_lock.json").exists():
        parser.error("Test already opened: use a new work/reports directory for new experiments")
    if args.command == "prepare" and args.csv and (data / "prices.csv").exists():
        parser.error("use a new --data-dir to preserve existing price data")
    if args.command == "prepare":
        from src.vision import data as vd
        from src.series import data as sd
        if args.track in ("both", "vision"):
            print(vd.prepare(data, args.cifar_mirror))
            shutil.copyfile(data / "vision_manifest.json", reports / "vision_data.json")
            shutil.copyfile(data / "vision_split.csv", reports / "vision_split.csv")
        if args.track in ("both", "series"):
            print(sd.prepare(data, args.csv, args.source))
            shutil.copyfile(data / "series_manifest.json", reports / "series_data.json")
            shutil.copyfile(data / "series_split.csv", reports / "series_split.csv")
    elif args.command == "baseline":
        from src.series.baselines import run
        print(run(data, work, reports))
    elif args.command == "train":
        from src.series.baselines import guard
        guard(data, work)
        if args.track in ("both", "vision"):
            from src.vision.train import run
            print(run(data, work, reports, args.epochs, quick=args.quick))
        if args.track in ("both", "series"):
            from src.series.train import run
            print(run(data, work, reports, args.series_epochs, quick=args.quick))
    elif args.command == "export-errors":
        from src.review import export
        print("Distinct real errors:", export(data, work, args.reviews))
    elif args.command in ("improve", "validate-reviews"):
        if args.command == "improve" and args.track in ("both", "series"):
            from src.series.train import run
            if not (work / "series_level.json").exists():
                raise ValueError("initial series diagnostic required before improvement")
            print(run(data, work, reports, args.series_epochs, delta=True, quick=args.quick))
        if args.command == "validate-reviews" or args.track in ("both", "vision"):
            from src.review import validated, COLUMNS
            reviewed = validated(args.reviews, work)
            reviewed[COLUMNS].to_csv(reports / "errors.csv", index=False)
            counts = reviewed.tag.value_counts()
            write_json(reports / "tag_counts.json", {"counts": counts.to_dict(), "denominator": len(reviewed)})
            if args.command == "improve":
                from src.series.baselines import guard
                from src.vision.train import run
                guard(data, work)
                print(run(data, work, reports, args.epochs, extra=counts.index[0], only_mode="finetune", quick=args.quick))
    elif args.command == "evaluate":
        from src.evaluate import run
        print(run(data, work, reports))
    elif args.command == "report":
        from src.report import run
        run(data, work, reports, args.figures, args.reviews)


if __name__ == "__main__":
    main()
