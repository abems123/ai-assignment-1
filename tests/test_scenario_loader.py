"""Verify scenario data loading from CSV and JSON files."""

from pathlib import Path
import tempfile
import unittest

from ers.scenario_loader import load_scenario


class ScenarioLoaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        files = {
            "city_graph.json": '{"nodes": [{"id": "N1"}, {"id": "N2"}], "roads": []}',
            "road_probabilities.json": '{"weather_prior": {"Rain": 1.0}}',
            "traffic_probabilities.json": '{"initial": {"Low": 1.0}}',
            "responders.csv": (
                "responder_id,type,start_location,capabilities,availability,time_until_available\n"
                "R1,Ambulance,N1, First aid; CPR; First aid;;,Available,0\n"
                "R2,Ambulance,N2,,Available,0\n"
            ),
            "incidents.csv": (
                "incident_id,location,priority,deadline,required_capability,timestamp,time_required\n"
                "I1,N2,High,600,CPR; First aid; CPR; ,60,30\n"
                "I2,N1,Low,900,First aid,120,20\n"
            ),
            "road_reports.csv": "from,to,weather,source,reported_status\nN1,N2,Rain,Citizen,Blocked\n",
            "observed_traffic.csv": "observation_nr,from,to,traffic_observation\n1,N1,N2,Low\n",
        }
        for filename, contents in files.items():
            (self.directory / filename).write_text(contents, encoding="utf-8")

    def test_load_scenario_reads_files_and_parses_skills(self):
        (self.directory / "shifts.csv").write_text(
            "responder_id,shift_start,shift_end\nR1,0,1800\nR1,3600,5400\n",
            encoding="utf-8",
        )

        scenario = load_scenario(self.directory)

        self.assertEqual(scenario.responders, [
            {"responder_id": "R1", "type": "Ambulance", "start_location": "N1",
             "capabilities": {"First aid", "CPR"}, "availability": "Available",
             "time_until_available": "0"},
            {"responder_id": "R2", "type": "Ambulance", "start_location": "N2",
             "capabilities": set(), "availability": "Available", "time_until_available": "0"},
        ])
        self.assertEqual(scenario.incidents, [
            {"incident_id": "I1", "location": "N2", "priority": "High", "deadline": "600",
             "required_capability": {"CPR", "First aid"}, "timestamp": "60", "time_required": "30"},
            {"incident_id": "I2", "location": "N1", "priority": "Low", "deadline": "900",
             "required_capability": {"First aid"}, "timestamp": "120", "time_required": "20"},
        ])
        self.assertEqual(scenario.shifts, [
            {"responder_id": "R1", "shift_start": "0", "shift_end": "1800"},
            {"responder_id": "R1", "shift_start": "3600", "shift_end": "5400"},
        ])
        self.assertEqual(scenario.city_graph, {"nodes": [{"id": "N1"}, {"id": "N2"}], "roads": []})
        self.assertEqual(scenario.road_probabilities, {"weather_prior": {"Rain": 1.0}})
        self.assertEqual(scenario.traffic_probabilities, {"initial": {"Low": 1.0}})
        self.assertEqual(scenario.road_reports, [
            {"from": "N1", "to": "N2", "weather": "Rain", "source": "Citizen",
             "reported_status": "Blocked"},
        ])
        self.assertEqual(scenario.traffic_observations, [
            {"observation_nr": "1", "from": "N1", "to": "N2", "traffic_observation": "Low"},
        ])

    def test_load_scenario_without_shift_roster(self):
        scenario = load_scenario(self.directory)
        self.assertEqual(scenario.shifts, [])
        self.assertIsNone(scenario.shift_roster)

    def test_load_scenario_with_empty_shift_roster(self):
        (self.directory / "shifts.csv").write_text(
            "responder_id,shift_start,shift_end\n", encoding="utf-8",
        )
        self.assertEqual(load_scenario(self.directory).shift_roster, [])


if __name__ == "__main__":
    unittest.main()
