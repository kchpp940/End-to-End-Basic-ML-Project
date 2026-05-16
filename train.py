from src.Pipelines.train_pipeline import TrainPipeline


def main():
    print("=" * 60)
    print("Starting ML Training Pipeline")
    print("=" * 60)

    pipeline = TrainPipeline()
    r2_score = pipeline.run_pipeline()

    print("=" * 60)
    print(f"Training completed successfully!")
    print(f"Model R2 Score: {r2_score:.4f}")
    print("=" * 60)
    print("Artifacts generated in ./artifacts/")
    print("- model.pkl: Trained model")
    print("- preprocessor.pkl: Data preprocessor")
    print("- train.csv: Training data")
    print("- test.csv: Test data")
    print("- data.csv: Raw data")
    print("- training_metadata.json: Training metadata")
    print("=" * 60)
    print("You can now run: python app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
