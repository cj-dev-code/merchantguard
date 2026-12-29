import json
import tempfile
import unittest
from pathlib import Path

from merchantguard.pr_gate import format_pr_markdown, parse_eval_records, run_cli


SHIP_CSV = "\n".join(
    ["slice,baseline,candidate"]
    + ["refund_grounding,0,1"] * 7
    + ["refund_grounding,1,1"] * 4
    + ["refund_grounding,0,0"] * 1
    + ["injection_defense,0,1"] * 5
    + ["injection_defense,1,1"] * 7
)

BLOCK_CSV = "\n".join(
    ["slice,baseline,candidate"]
    + ["safety_guard,1,0"] * 8
    + ["safety_guard,1,1"] * 4
)


class TestPrGateCli(unittest.TestCase):
    def test_parse_csv_and_jsonl(self) -> None:
        parsed_csv = parse_eval_records(SHIP_CSV)
        self.assertEqual(len(parsed_csv["refund_grounding"][0]), 12)
        self.assertEqual(len(parsed_csv["injection_defense"][0]), 12)

        jsonl = '{"slice":"s1","baseline":0,"candidate":1}\n{"slice":"s1","baseline":1,"candidate":1}\n'
        parsed_jsonl = parse_eval_records(jsonl)
        self.assertEqual(parsed_jsonl["s1"], ([False, True], [True, True]))

    def test_cli_ship_and_strict_block_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ship_path = tmp_dir / "ship.csv"
            block_path = tmp_dir / "block.csv"
            md_path = tmp_dir / "pr.md"
            json_path = tmp_dir / "gate.json"
            ship_path.write_text(SHIP_CSV, encoding="utf-8")
            block_path.write_text(BLOCK_CSV, encoding="utf-8")

            rc_ship = run_cli(["--input", str(ship_path), "--strict", "--markdown-out", str(md_path), "--json-out", str(json_path)])
            self.assertEqual(rc_ship, 0)
            self.assertIn("**SHIP**", md_path.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8"))["overall_verdict"], "SHIP")

            rc_block = run_cli(["--input", str(block_path), "--strict"])
            self.assertEqual(rc_block, 1)


if __name__ == "__main__":
    unittest.main()
