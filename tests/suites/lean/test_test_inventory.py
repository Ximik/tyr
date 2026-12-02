#!/usr/bin/env python3
"""Regression checks for orphaned Lean tests and standalone test executables."""

from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from test_inventory import validate
import test_inventory


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.executables = {"suite": "Tests.Run"}
        self.modules = {
            "Tests.Run": {"built": True, "imports": ["Init", "Tests.TestA"], "tests": 0},
            "Tests.TestA": {"built": True, "imports": ["Init"], "tests": 1},
        }
        self.manifest = {"required": {"suite": []}, "optional": {}}

    def errors(self):
        return validate(self.executables, self.modules, self.manifest)

    def test_new_test_module_requires_routing(self):
        self.assertEqual(self.errors(), [])
        self.modules["Tests.TestB"] = {"built": True, "imports": ["Init"], "tests": 1}
        self.assertIn("Unrouted @[test] module: Tests.TestB", self.errors())

    def test_module_without_olean_is_reported(self):
        self.modules["Tests.Orphan"] = {"built": False}
        self.assertIn("Module built by no target: Tests.Orphan", self.errors())

    def test_standalone_executable_requires_assignment(self):
        self.executables["standalone"] = "Tests.Standalone"
        self.modules["Tests.Standalone"] = {"built": True, "imports": ["Init"], "tests": 0}
        self.assertTrue(any("standalone" in error for error in self.errors()))
        self.manifest["optional"]["standalone"] = "Requires CUDA"
        self.assertEqual(self.errors(), [])

    def test_failed_suite_preserves_exit_status_log_and_report(self):
        with tempfile.TemporaryDirectory(prefix="tyr-test-inventory-") as temp:
            root = Path(temp)
            (root / "tests/suites/lean").mkdir(parents=True)
            (root / test_inventory.MANIFEST).write_text(json.dumps(self.manifest))
            binary = root / ".lake/build/bin/suite"
            binary.parent.mkdir(parents=True)
            binary.write_text("#!/bin/sh\necho retained-diagnostic\nexit 7\n")
            binary.chmod(0o755)
            report = root / "reports/suites.json"
            with patch.object(test_inventory, "REPO", root), \
                    patch.object(test_inventory, "executables", lambda: self.executables), \
                    patch.object(test_inventory, "modules", lambda: self.modules), \
                    patch("sys.argv", ["test_inventory.py", "--run", "--report", str(report)]):
                self.assertEqual(test_inventory.main(), 7)
            entry = json.loads(report.read_text())["suites"]["suite"]
            self.assertEqual(entry["status"], "failed")
            self.assertEqual(entry["exit_code"], 7)
            self.assertIn("retained-diagnostic", (report.parent / "suite.log").read_text())


if __name__ == "__main__":
    unittest.main()
