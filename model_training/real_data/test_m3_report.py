"""python -m unittest model_training.real_data.test_m3_report"""
import itertools
import unittest

from model_training.real_data.m3_report import AP, LE, TEXT, outcome, paragraph, status

CASES = {  # low, high for each status
    AP: dict(met=(-0.05, 0.01), undecided=(-0.10, -0.02), outside=(-0.15, -0.08)),
    LE: dict(met=(-0.3, 0.9), undecided=(0.8, 1.9), outside=(1.6, 2.4)),
}


def result(ap, le):
    checks = {}
    for metric, state, margin in ((AP, ap, -0.075), (LE, le, 1.5)):
        low, high = CASES[metric][state]
        checks[metric] = dict(low=low, high=high, mean=(low + high) / 2, margin=margin,
                              passes=low > margin if metric == AP else high < margin)
    beside = {m: dict(mean=-0.17, low=-0.2, high=-0.14) for m in ("map_precision", "map_recall", "map_f1", "active_regions")}
    return dict(checks=checks, report_beside=beside, foci=230)


class ReportTest(unittest.TestCase):
    def test_every_combination(self):
        text = TEXT.read_text(encoding="utf-8")
        for ap, le in itertools.product(CASES[AP], CASES[LE]):
            r = result(ap, le)
            title, states, words = paragraph("ViTESI 6L", r, text)
            with self.subTest(ap=ap, le=le):
                self.assertEqual(states, {AP: ap, LE: le})
                expected = {2: "Both margins met", 1: "One margin met"}.get((ap, le).count("met")) or (
                    "Neither margin met" if "outside" in (ap, le) else "Inconclusive")
                self.assertEqual(title, expected)
                self.assertIn("recall is 17.0 points lower", words)
                self.assertNotRegex(words, r"[{}]")
                self.assertEqual("is close to the released DeepSIF" in words, title == "Both margins met")
                if title == "One margin met":
                    self.assertIn(f"margin is {le if ap == 'met' else ap}.", words)

    def test_exact_margin_is_not_met(self):
        self.assertEqual(status(dict(low=-0.075, high=0, margin=-0.075, passes=False)), "undecided")
        self.assertEqual(status(dict(low=1.5, high=2, margin=1.5, passes=False)), "outside")
        self.assertEqual(outcome(["undecided", "undecided"]), "Inconclusive")


if __name__ == "__main__":
    unittest.main()
