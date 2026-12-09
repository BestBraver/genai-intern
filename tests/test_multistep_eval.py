import unittest

from src.evaluate_multistep import DEFAULT_CASES, evaluate_case, load_cases, resolve, run


class MultistepEvalTest(unittest.TestCase):
    def test_resolve_placeholders(self):
        results = [
            {"expression": "12*(3+4)", "result": 84},
            {"status": "ok", "key": "last_result", "value": "84"},
        ]
        self.assertEqual(
            resolve({"from_result": 0, "path": "result", "as_string": True}, results),
            "84",
        )
        self.assertEqual(
            resolve({
                "template": "{value}/{key}",
                "fields": {
                    "value": {"from_result": 0, "path": "result"},
                    "key": {"from_result": 1, "path": "key"},
                },
            }, results),
            "84/last_result",
        )

    def test_cases_have_required_labels(self):
        cases = load_cases(DEFAULT_CASES)
        self.assertEqual(len(cases), 3)
        self.assertEqual(
            [case["id"] for case in cases],
            [
                "chain_calc_remember_recall",
                "error_remember_missing_value",
                "limit_two_steps",
            ],
        )
        for case in cases:
            self.assertIn("script", case)
            self.assertIn("expected_tools", case)
            self.assertIn("answer_expect", case)

    def test_chain_case_metrics(self):
        case = next(
            item for item in load_cases(DEFAULT_CASES)
            if item["id"] == "chain_calc_remember_recall"
        )
        record = evaluate_case(case)
        self.assertTrue(record["tool_order_correct"])
        self.assertTrue(record["data_dependency_correct"])
        self.assertTrue(record["memory_correct"])
        self.assertTrue(record["answer_correct"])
        self.assertEqual(record["actual_tools"], ["calculator", "remember", "recall"])
        self.assertEqual(record["memory_checks"][0]["actual"], "84")

    def test_error_case_visible(self):
        case = next(
            item for item in load_cases(DEFAULT_CASES)
            if item["id"] == "error_remember_missing_value"
        )
        record = evaluate_case(case)
        self.assertTrue(record["error_visible"])
        self.assertTrue(record["answer_correct"])
        self.assertIn("error", record["trace"][1]["result"])
        self.assertIn("失败", record["answer"])

    def test_limit_case_respected(self):
        case = next(
            item for item in load_cases(DEFAULT_CASES)
            if item["id"] == "limit_two_steps"
        )
        record = evaluate_case(case)
        self.assertTrue(record["max_steps_respected"])
        self.assertTrue(record["answer_correct"])
        self.assertEqual(len(record["trace"]), 2)
        self.assertIn("最大步数", record["answer"])

    def test_run_summary(self):
        payload = run(DEFAULT_CASES)
        summary = payload["summary"]
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["tool_order_correct"], 3)
        self.assertEqual(summary["data_dependency_correct"], 1)
        self.assertEqual(summary["error_visible"], 1)
        self.assertEqual(summary["max_steps_respected"], 1)
        self.assertEqual(summary["answer_correct"], 3)
        self.assertEqual(summary["tool_order_accuracy"], 1.0)
        self.assertEqual(summary["answer_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
