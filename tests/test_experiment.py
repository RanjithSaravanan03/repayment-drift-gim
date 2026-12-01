import unittest

import experiment


class ExperimentTests(unittest.TestCase):
    def test_candidate_budget_and_data_partitions(self):
        candidates = experiment.candidates()
        self.assertEqual(len(candidates), 270)
        for model in experiment.MODELS:
            self.assertEqual(sum(row["key"] == model for row in candidates), 30)
        train = experiment.load_partition("train")
        val = experiment.load_partition("validation")
        self.assertEqual((len(train), len(val)), (18004, 6000))
        self.assertFalse(set(train.predictor_group) & set(val.predictor_group))
        self.assertEqual(train.groupby("predictor_group").cv_fold.nunique().max(), 1)
        self.assertEqual([x.shape[1] for x in experiment.views(train).values()], [5, 20, 38])
