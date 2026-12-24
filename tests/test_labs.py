from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


class LabSmokeTests(unittest.TestCase):
    def run_lab(self, relative: str) -> str:
        proc = subprocess.run(
            [sys.executable, str(ROOT / relative), "--quick"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        return proc.stdout

    def test_latent_dynamics(self) -> None:
        output = self.run_lab("labs/01_latent_dynamics/run.py")
        self.assertIn("Test transition accuracy", output)

    def test_imagination_planning(self) -> None:
        output = self.run_lab("labs/02_imagination_planning/run.py")
        self.assertIn("Success:", output)

    def test_jepa_latent_prediction(self) -> None:
        output = self.run_lab("labs/03_jepa_latent_prediction/run.py")
        self.assertIn("Latent future accuracy", output)

    def test_look_at_demo(self) -> None:
        output = self.run_lab("labs/04_look_at_demo/run.py")
        self.assertIn("夹爪", output)

    def test_flow_matching(self) -> None:
        output = self.run_lab("labs/06_flow_matching/run.py")
        self.assertIn("走  1 小步  左绕 0  右绕 0  撞上 100", output)
        self.assertIn("走 10 小步", output)
        self.assertTrue(output.rstrip().endswith("撞上 0"))

    def test_push_t_files(self) -> None:
        folder = ROOT / "labs/07_push_t"
        tasks = json.loads((folder / "tasks.json").read_text())
        self.assertEqual(len(tasks), 50)
        self.assertTrue(all(len(t["start"]) == len(t["goal"]) == 5 for t in tasks))

    @unittest.skipUnless(
        all(importlib.util.find_spec(m) for m in ("numpy", "pymunk", "pygame", "cv2", "shapely", "PIL")),
        "实验 07 的依赖没装，跳过",
    )
    def test_push_t_replay(self) -> None:
        proc = subprocess.run(
            [sys.executable, "run.py", "human"], cwd=ROOT / "labs/07_push_t", text=True, capture_output=True, check=True
        )
        self.assertIn("盖住目标 97%", proc.stdout)
        self.assertIn("T 的位置差 0.00", proc.stdout)


if __name__ == "__main__":
    unittest.main()

