import csv
import json
import tempfile
import unittest
from pathlib import Path

from score_time import summarize_judge_scores


class TestTimeBins(unittest.TestCase):
    def test_dynamic_bins_share_header_and_weight_overlaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "Examiner_A"
            split.mkdir()
            for name, events in {
                "long": [[[119, 121], 2, 4], [[121, 124], 4, 2]],
                "short": [[[0, 15], 1, 3]],
            }.items():
                (split / f"{name}_processed.json").write_text(
                    json.dumps({"Turn-taking event and score": events}),
                    encoding="utf-8",
                )

            output = root / "binned.csv"
            summarize_judge_scores(
                base_dir=tmp,
                fixed_bins=None,
                output_csv_overall=root / "overall.csv",
                output_csv_binned=output,
            )
            with output.open(newline="", encoding="utf-8") as f:
                long, short = csv.DictReader(f)
            self.assertEqual(long["TT[105-120]"], "2.0")
            self.assertEqual(long["TT[120-135]"], "3.5")
            self.assertEqual(long["IF[120-135]"], "2.5")
            self.assertEqual(short["TT[0-15]"], "1.0")
            self.assertEqual(short["TT[120-135]"], "")
            self.assertNotIn("TT[135-150]", long)
