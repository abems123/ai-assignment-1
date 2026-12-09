# Assignment 2 — Emergency Response System

Run the commands below from the project root with your Python virtual environment active. [Assignment brief](docs/Assignment2.pdf)

## Run the baseline

Run the first bundled Assignment 2 scenario.

```bash
python run.py 1
```

The simulator releases incidents at their timestamps and dispatches responders who are free, on duty, and qualified for the call. It validates the plan and writes `plan.json` and `statistics.txt` to `outputs/assignment_2/scenario1/`.

## Train the demand model

The model uses the district and timestamp of the last ten released incidents to predict incident counts for each of the six districts over the next 30 minutes.

1. **Install PyTorch.**

   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Generate 96 training days and 24 validation days.**

   ```bash
   python data/assignment_2/incident_generator.py --seed 42 --training 96 --validation 24 --output Scenarios
   ```

   The generator creates 120 scenario folders under `Scenarios/`. It writes each day's split to `Scenarios/splits.csv`. Choose a fresh output directory for another generation run.

3. **Train the model.**

   ```bash
   python -m ers.dl.simulation --scenarios-dir Scenarios --output outputs/assignment_2/demand_model.pt
   ```

   The trainer uses the days marked `training` in `splits.csv`. The configuration sets the prediction window, learning rate, batch size, epoch count, and random seed. [Training settings](ers/dl/config.json)

   The run prints training mean squared error (MSE). The checkpoint at `outputs/assignment_2/demand_model.pt` records the trained weights, settings, training days, and loss summary.

If your generated days are already in `data/assignment_2/scenarios`, run `python -m ers.dl.simulation` to train from that folder.
