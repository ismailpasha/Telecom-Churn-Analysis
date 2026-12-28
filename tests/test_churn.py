import sys
import unittest
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prep import load_data
from src.train import run_experiment


class TestChurnProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data()
        cls.r = run_experiment(cls.df)

    def test_churn_mapped_to_binary(self):
        self.assertEqual(set(self.df["churn"].unique()), {0, 1})
        self.assertAlmostEqual(self.df["churn"].mean(), 0.265, places=2)

    def test_total_charges_numeric(self):
        self.assertFalse(self.df["TotalCharges"].isna().any())

    def test_all_models_beat_random(self):
        self.assertTrue((self.r["results"]["test_roc_auc"] > 0.75).all())

    def test_lift_top_decile(self):
        self.assertGreater(self.r["lift"].iloc[0]["lift"], 2.0)

    def test_threshold_in_range(self):
        self.assertGreater(self.r["best_threshold"], 0.05)
        self.assertLess(self.r["best_threshold"], 0.95)


if __name__ == "__main__":
    unittest.main()
