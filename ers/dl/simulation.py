"""Train the district demand model on generated Assignment 2 days."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ers.dl.data_preprocessing import DISTRICT_COUNT, INPUT_SIZE, DataPreprocessor
from ers.dl.model import DemandModel
from ers.dl.model_trainer import ModelTrainer
from ers.scenario_loader import read_csv, read_json


def training_scenarios(directory: Path) -> list[Path]:
    # Use training rows from the split file. Without one, use all scenario folders.
    splits = directory / "splits.csv"
    if splits.is_file():
        return [directory / row["scenario"] for row in read_csv(splits) if row["split"] == "training"]
    return sorted(path for path in directory.glob("Scenario*") if path.is_dir())


def main():
    # 1. Read the scenario folder and checkpoint path from the command line.
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios-dir", type=Path, default=root / "data/assignment_2/scenarios",
                        help="Directory containing generated days and any splits.csv.")
    parser.add_argument("--output", type=Path, default=root / "outputs/assignment_2/demand_model.pt",
                        help="Path for the trained checkpoint.")
    args = parser.parse_args()

    # 2. Load the training settings and select the days to use.
    config = read_json(Path(__file__).with_name("config.json"))
    if (config["input_size"], config["output_size"]) != (INPUT_SIZE, DISTRICT_COUNT):
        parser.error(f"The model needs {INPUT_SIZE} inputs and {DISTRICT_COUNT} district outputs.")
    scenarios = training_scenarios(args.scenarios_dir)
    if not scenarios:
        parser.error(f"No training scenarios found in {args.scenarios_dir}.")

    # 3. Set up preprocessing with the shared city map and initialize the model.
    city_graph = read_json(scenarios[0] / "city_graph.json")
    preprocessor = DataPreprocessor(city_graph)
    torch.manual_seed(config["seed"])
    model = DemandModel(hidden_size=config["hidden_size"])
    trainer = ModelTrainer(model, preprocessor)

    # 4. Build the incident histories and the future district counts to predict.
    incident_days = (read_csv(path / "incidents.csv") for path in scenarios)
    X_train, y_train = trainer.prepare_data(incident_days, config["prediction_window"])
    if len(X_train) == 0:
        parser.error("The training days contain no complete prediction windows.")
    print(f"Training on {len(X_train)} examples from {len(scenarios)} days.")

    # 5. Train the model and measure the training error before and after.
    with torch.no_grad():
        initial_loss = trainer.loss_function(model(X_train), y_train).item()

    trainer.train(X_train, y_train, epochs=config["epochs"], learning_rate=config["learning_rate"],
                  batch_size=config["batch_size"], seed=config["seed"])

    with torch.no_grad():
        final_loss = trainer.loss_function(model(X_train), y_train).item()

    print(f"Training MSE went from {initial_loss:.4f} to {final_loss:.4f}.")

    # 6. Save the trained weights, settings, and training results.
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config,
        "training_scenarios": [path.name for path in scenarios],
        "training_examples": len(X_train),
        "initial_training_mse": initial_loss,
        "final_training_mse": final_loss,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Write a complete checkpoint before replacing the output file.
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temporary_checkpoint = Path(directory) / "demand_model.pt"
        torch.save(checkpoint, temporary_checkpoint)
        temporary_checkpoint.replace(args.output)
    print(f"Saved the trained checkpoint to {args.output}.")


if __name__ == "__main__":
    main()

