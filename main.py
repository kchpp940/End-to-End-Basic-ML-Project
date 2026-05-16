import argparse

from src.Pipelines.train_pipeline import TrainingPipeline, TrainingConfig


def main():
    parser = argparse.ArgumentParser(description="Run model training pipeline")
    parser.add_argument("--data-path", type=str, help="Path to source data CSV")
    parser.add_argument("--test-size", type=float, help="Test set ratio (0-1)")
    parser.add_argument("--random-state", type=int, help="Random seed for train/test split")
    parser.add_argument("--min-model-score", type=float, help="Minimum R2 score threshold")
    args = parser.parse_args()

    config = TrainingConfig()
    if args.data_path:
        config.data_file_path = args.data_path
    if args.test_size:
        config.test_size = args.test_size
    if args.random_state:
        config.random_state = args.random_state
    if args.min_model_score:
        config.min_model_score = args.min_model_score

    pipeline = TrainingPipeline(config)
    result = pipeline.run()

    print(f"Training completed!")
    print(f"  R2 Score:    {result.model_score}")
    print(f"  Model:       {result.model_path}")
    print(f"  Preprocessor:{result.preprocessor_path}")
    print(f"  Train data:  {result.train_data_path}")
    print(f"  Test data:   {result.test_data_path}")


if __name__ == "__main__":
    main()
