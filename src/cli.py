import argparse
import sys
from typing import List


def cmd_train(args: argparse.Namespace) -> int:
    from src.Pipelines.train_pipeline import TrainPipeline

    result = TrainPipeline().run()
    print(f"Training complete. R2 Score: {result.r2_score:.4f}")
    return 0


def cmd_check_assets(args: argparse.Namespace) -> int:
    from src.artifact_check import artifact_check

    if artifact_check():
        print("All artifacts are valid.")
        return 0
    print("Artifacts check failed.", file=sys.stderr)
    return 1


def cmd_healthcheck(args: argparse.Namespace) -> int:
    from src.services.service_healthcheck import run_healthcheck

    result = run_healthcheck()
    total = len(result.checks)
    passed = sum(1 for _, ok, _ in result.checks if ok)

    for i, (name, ok, detail) in enumerate(result.checks, 1):
        status = "PASS" if ok else "FAIL"
        print(f"[{i}/{total}] {name}: {status} ({detail})")

    if result.passed:
        print(f"\nHealth check PASSED ({passed}/{total}).")
        return 0
    print(f"\nHealth check FAILED ({passed}/{total}).", file=sys.stderr)
    return 1


def cmd_predict(args: argparse.Namespace) -> int:
    from src.services.predict_service import run_prediction

    score = run_prediction(
        gender=args.gender,
        race_ethnicity=args.race_ethnicity,
        parental_level_of_education=args.parental_education,
        lunch=args.lunch,
        test_preparation_course=args.test_prep,
        reading_score=args.reading_score,
        writing_score=args.writing_score,
    )
    print(f"Predicted math score: {score:.2f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlcli", description="ML Project CLI")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("train").set_defaults(func=cmd_train)
    subparsers.add_parser("check-assets").set_defaults(func=cmd_check_assets)
    subparsers.add_parser("healthcheck").set_defaults(func=cmd_healthcheck)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--gender", required=True)
    predict_parser.add_argument("--race-ethnicity", required=True)
    predict_parser.add_argument("--parental-education", required=True)
    predict_parser.add_argument("--lunch", required=True)
    predict_parser.add_argument("--test-prep", required=True)
    predict_parser.add_argument("--reading-score", required=True, type=int)
    predict_parser.add_argument("--writing-score", required=True, type=int)
    predict_parser.set_defaults(func=cmd_predict)

    return parser


def main(argv: List[str] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 1

    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
