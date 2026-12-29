import json
import tempfile
import unittest
from pathlib import Path

from src.pipeline import get_models, load_data, run_pipeline, split_data


class TestData(unittest.TestCase):
    def setUp(self):
        self.X, self.y = load_data()

    def test_dataset_dimensions(self):
        self.assertEqual(self.X.shape, (569, 30))
        self.assertEqual(len(self.y), 569)

    def test_features_and_target_are_separate(self):
        self.assertNotIn("diagnosis", self.X.columns)
        self.assertEqual(int(self.y.sum()), 212)  # malignant = positive class

    def test_stratified_split(self):
        X_train, X_test, y_train, y_test = split_data(self.X, self.y)
        self.assertEqual((len(X_train), len(X_test)), (455, 114))
        self.assertAlmostEqual(y_train.mean(), y_test.mean(), delta=0.01)
        self.assertFalse(set(X_train.index) & set(X_test.index))

    def test_five_models(self):
        self.assertEqual(list(get_models()), [
            "Logistic Regression", "Decision Tree", "Random Forest",
            "Support Vector Machine", "Gradient Boosting"])


class TestPipelineRun(unittest.TestCase):
    """Runs the full project once inside a temporary folder."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.results, cls.best = run_pipeline(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_best_model_has_highest_cv_f1(self):
        winner = self.results.loc[self.results.cv_f1.idxmax(), "model"]
        self.assertEqual(self.best, winner)

    def test_all_outputs_are_created(self):
        inventory = self.root / "OUTPUTS/reports/output_inventory.json"
        files = json.loads(inventory.read_text(encoding="utf-8"))
        self.assertEqual(sum(f.endswith(".png") for f in files), 5)
        for name in files:
            self.assertGreater((self.root / name).stat().st_size, 0, name)


if __name__ == "__main__":
    unittest.main()
