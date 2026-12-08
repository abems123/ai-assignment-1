"""Run with: python3 run.py 1 (or 2 or 3)."""

from ers.cli import main
from ers.scenario_loader import *
SCENARIOS = Path(__file__).resolve().parents[0] / "data" / "assignment_2" / "scenarios" / "Scenario1"

if __name__ == "__main__":
    # main()
    s = load_scenario(SCENARIOS)
    print(s.shifts)
    