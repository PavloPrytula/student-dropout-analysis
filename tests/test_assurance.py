"""Model Assurance freeze: candidate files and the pre-registered test plan."""

import hashlib
import json
import unittest
from pathlib import Path

FROZEN = json.loads(Path("assets/assurance/frozen_models.json").read_text())
PLAN = json.loads(Path("assets/assurance/test_plan.json").read_text())


class FrozenCandidates(unittest.TestCase):
    def test_model_files_match_frozen_hashes(self):
        for name, entry in FROZEN["models"].items():
            digest = hashlib.sha256(Path(entry["file"]).read_bytes()).hexdigest()
            self.assertEqual(digest, entry["sha256"], name)

    def test_champion_is_the_serving_model(self):
        manifest = json.loads(Path("assets/model_manifest.json").read_text())
        self.assertEqual(FROZEN["models"]["P4"]["sha256"], manifest["sha256"])

    def test_data_and_split_unchanged(self):
        for key, path in [
            ("data_sha256", "data/data.csv"),
            ("split_sha256", "assets/results/split.json"),
        ]:
            self.assertEqual(
                hashlib.sha256(Path(path).read_bytes()).hexdigest(), FROZEN[key]
            )

    def test_plan_covers_all_candidates_and_eight_tests(self):
        roles = {
            PLAN["champion"],
            PLAN["naive"],
            *PLAN["challengers"],
            *PLAN["sensitivity_only"],
        }
        self.assertEqual(roles, set(FROZEN["models"]))
        self.assertEqual(sorted(PLAN["tests"]), [f"T0{i}" for i in range(1, 9)])


if __name__ == "__main__":
    unittest.main()
