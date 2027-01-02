"""The learning rate rule of the training plan, on made-up losses. Run: python -m unittest model_training.real_data.test_training_steps"""
import unittest

from model_training.real_data.run_training_steps import choose_rate

START = -.140
CASES = [  # (NMM, control) after epoch 3 at .0001, the same at .0003, the rate the rule picks
    ((-.160, -.140), (-.170, -.140), "3e-4"),   # clearly lower
    ((-.160, -.140), (-.1615, -.140), "1e-4"),  # nearly equal
    ((-.170, -.140), (-.160, -.140), "1e-4"),
    ((-.160, -.140), (-.170, -.137), "1e-4"),   # .0003 damages the control
    ((-.160, -.137), (-.170, -.137), "3e-4"),   # both damage it
    ((-.139, -.140), (-.170, -.140), "3e-4"),   # .0001 is not better than the start
    ((-.139, -.140), (-.170, -.137), None),     # and .0003 damages the control
    ((-.160, -.140), (None, -.140), "1e-4"),    # a gradient was not finite
    ((-.160, None), (-.170, -.140), "3e-4"),
    ((-.139, -.140), (-.140, -.140), None),
]


class Rate(unittest.TestCase):
    def test_rule(self):
        for low, high, expected in CASES:
            with self.subTest(low=low, high=high):
                loss = {r: dict(zip(("nmm", "sereega"), v)) for r, v in (("1e-4", low), ("3e-4", high))}
                self.assertEqual(choose_rate(START, loss)[0], expected)


if __name__ == "__main__":
    unittest.main()
