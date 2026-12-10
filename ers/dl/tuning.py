"""Tune the demand model by comparing all combinations of training settings."""

import argparse
from collections.abc import Sequence
from itertools import product
from math import isfinite, prod
from pathlib import Path

import torch

from ers.dl.data_preprocessing import DISTRICT_COUNT, DataPreprocessor
from ers.dl.model import DemandModel
from ers.dl.model_trainer import ModelTrainer
from ers.dl.reporting import write_model_report
from ers.scenario_loader import read_csv, read_json


DEFAULT_GRID = {
    "input_size": (10, 20, 40, 60),
    "hidden_size": (16, 32, 64),
    "learning_rate": (0.001, 0.003),
    "epochs": (30, 60),
    "batch_size": (32, 64),
}


def tuning_scenario_paths(scenarios_dir: Path) -> tuple[list[Path], list[Path]]:
    """Select separate training and validation days from one split file."""
    rows = read_csv(scenarios_dir / "splits.csv")
    training = [scenarios_dir / row["scenario"] for row in rows if row["split"] == "training"]
    validation = [scenarios_dir / row["scenario"] for row in rows if row["split"] == "validation"]
    if not training or not validation:
        raise ValueError("Grid search requires both training and validation days.")
    # Check whether both splits point to the same folder, even through different paths.
    if {path.resolve() for path in training}.intersection(path.resolve() for path in validation):
        raise ValueError("Training and validation scenario folders overlap.")
    return training, validation


def grid_search(
    datasets: dict,
    config: dict,
    parameter_grid: dict[str, Sequence[int | float]],
) -> tuple[ModelTrainer, dict]:
    """Fit each candidate and return the trainer with the lowest validation MSE."""
    if not parameter_grid or parameter_grid.keys() - DEFAULT_GRID.keys():
        raise ValueError("Choose a grid for hidden size, learning rate, epochs, or batch size.")
    for name, values in parameter_grid.items():
        if not values or any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError(f"Grid values for {name} must be finite and positive.")
        if name != "learning_rate" and any(not isinstance(value, int) for value in values):
            raise ValueError(f"Grid values for {name} must be integers.")

    parameters = tuple(parameter_grid)
    trial_count = prod(len(values) for values in parameter_grid.values())
    trials = []
    best = None
    best_mse = float("inf")
    # Try every combination by taking one value per setting.
    combinations = product(*parameter_grid.values())
    for number, values in enumerate(combinations, 1):
        # Start with the base settings and apply this trial's choices.
        trial_config = {**config, **dict(zip(parameters, values))}
        
        # Use the examples prepared for this model's input size.
        preprocessor, training_data, validation_data = (
            datasets[trial_config["input_size"]]
        )
        X_train, y_train = training_data
        X_val, y_val = validation_data
        if len(X_train) == 0 or len(X_val) == 0:
            raise ValueError("Both splits need complete prediction windows.")

        
        settings = {name: trial_config[name] for name in DEFAULT_GRID}
        description = ", ".join(f"{name}={value}" for name, value in settings.items())
        print(f"Trial {number}/{trial_count}  {description}", flush=True)

        # Start each trial with a fresh model and the same random seed.
        torch.manual_seed(trial_config["seed"])
        model = DemandModel(hidden_size=trial_config["hidden_size"], input_size=trial_config["input_size"])
        trainer = ModelTrainer(model, preprocessor)

        # Record the training MSE before and after fitting.
        with torch.no_grad():
            initial_loss = trainer.loss_function(model(X_train), y_train).item()
        trainer.train(X_train, y_train, epochs=trial_config["epochs"],
                      learning_rate=trial_config["learning_rate"], batch_size=trial_config["batch_size"],
                      seed=trial_config["seed"], verbose=False)
        with torch.no_grad():
            final_loss = trainer.loss_function(model(X_train), y_train).item()

        # Measure how well the fitted model predicts on the validation days.
        mse, mae = trainer.validate(X_val, y_val)
        print(f"Validation MSE {mse:.4f}  Validation MAE {mae:.4f}", flush=True)
        trials.append({"trial": number, "settings": settings,
                       "validation_mse": mse, "validation_mae": mae})
        # Keep the model with the lowest validation MSE so far.
        if isfinite(mse) and mse < best_mse:
            best_mse = mse
            best = trainer, {
                "config": trial_config,
                "training_examples": len(X_train),
                "initial_training_mse": initial_loss,
                "final_training_mse": final_loss,
                "validation_mse": mse,
                "validation_mae": mae,
                "selected_trial": number,
            }

    if best is None:
        raise ValueError("Grid search did not produce a finite validation MSE.")
    trainer, metadata = best
    metadata["tuning_trials"] = trials
    return trainer, metadata


def main():
    # 1. Read the command-line options.
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios-dir", type=Path, default=root / "Scenarios",
                        help="Generated scenarios with a training and validation split file.")
    parser.add_argument("--output", type=Path, default=root / "outputs/assignment_2/tuned_demand_model.pt",
                        help="Checkpoint path for the winning model.")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=DEFAULT_GRID["hidden_size"],
                        help="Candidate widths for the hidden layers.")
    parser.add_argument("--learning-rates", type=float, nargs="+", default=DEFAULT_GRID["learning_rate"],
                        help="Candidate Adam learning rates.")
    parser.add_argument("--epochs", type=int, nargs="+", default=DEFAULT_GRID["epochs"],
                        help="Candidate numbers of passes through the training data.")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=DEFAULT_GRID["batch_size"],
                        help="Candidate example counts per optimizer update.")
    parser.add_argument(
        "--input-sizes",
        type=int,
        nargs="+",
        default=DEFAULT_GRID["input_size"],
        help="Candidate input sizes."
    )
    
    args = parser.parse_args()

    try:
        # 2. Load the settings, city map, and incidents for both splits.
        config = read_json(Path(__file__).with_name("config.json"))
        if config["input_size"] <= 0 or config["input_size"] % 2 != 0:
            raise ValueError("Input size must be a positive even integer.")

        if config["output_size"] != DISTRICT_COUNT:
            raise ValueError(f"The model needs {DISTRICT_COUNT} district outputs.")
        training_days, validation_days = tuning_scenario_paths(args.scenarios_dir)
        city_graph = read_json(training_days[0] / "city_graph.json")
        window = config["prediction_window"]

        training_incident_days = [
            read_csv(path / "incidents.csv")
            for path in training_days
        ]

        validation_incident_days = [
            read_csv(path / "incidents.csv")
            for path in validation_days
        ]

        grid = {
            "input_size": args.input_sizes,
            "hidden_size": args.hidden_sizes,
            "learning_rate": args.learning_rates,
            "epochs": args.epochs,
            "batch_size": args.batch_sizes,
        }

        # 3. Prepare training and validation examples for each input size.
        datasets = {}

        for input_size in grid["input_size"]:
            # Divide by two because each incident adds a district and a timestamp.
            preprocessor = DataPreprocessor(
                city_graph,
                history_size=input_size // 2
            )

            training_data = preprocessor.build_dataset(
                training_incident_days, window
            )

            validation_data = preprocessor.build_dataset(
                validation_incident_days, window
            )

            datasets[input_size] = (
                preprocessor,
                training_data,
                validation_data
            )
        # 4. Run grid search on the prepared datasets.
        trainer, metadata = grid_search(datasets, config, grid)

        # 5. Save the winning checkpoint and all trial scores.
        metadata["training_scenarios"] = [path.name for path in training_days]
        metadata["validation_scenarios"] = [path.name for path in validation_days]
        validation = {
            "days": len(validation_days), "examples": len(datasets[metadata["config"]["input_size"]][2][0]),
            "mse": metadata["validation_mse"], "mae": metadata["validation_mae"],
        }
        trainer.save_model(args.output, metadata)
        report_path = write_model_report(args.output, metadata, validation=validation)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    print(f"Selected trial {metadata['selected_trial']} with validation MSE {validation['mse']:.4f}.")
    print(f"Saved the tuned checkpoint to {args.output}.")
    print(f"Saved the report to {report_path}.")


if __name__ == "__main__":
    main()
