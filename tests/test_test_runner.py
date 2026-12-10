import unittest
from tools import run_tests


class TestRunnerTests(unittest.TestCase):
    def test_layers_partition_fast_contract_and_owned(self):
        self.assertEqual(run_tests.CONTRACT_MODULES, {"tests.test_no_jit_hooks"})
        self.assertEqual(run_tests.OWNED_MODULES, {"tests.test_bridge_v3_owned"})
        fast_ids = set(run_tests.test_ids(run_tests.build_suite("fast")))
        contract_ids = set(run_tests.test_ids(run_tests.build_suite("contract")))
        owned_ids = set(run_tests.test_ids(run_tests.build_suite("owned")))
        full_ids = set(run_tests.test_ids(run_tests.build_suite("full")))
        self.assertEqual(fast_ids & contract_ids, set())
        self.assertEqual(fast_ids & owned_ids, set())
        self.assertEqual(fast_ids | contract_ids | owned_ids, full_ids)

    def test_targeted_layer_normalizes_module_names(self):
        ids = run_tests.test_ids(run_tests.build_suite("targeted", ["test_certain_loss.py"]))
        self.assertTrue(all(item.startswith("tests.test_certain_loss.") for item in ids))


if __name__ == "__main__":
    unittest.main()
