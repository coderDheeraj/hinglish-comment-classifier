import unittest

from src.analytics import common_terms


class AnalyticsTests(unittest.TestCase):
    def test_common_terms_ignores_filler_and_counts_phrases(self):
        words, phrases = common_terms(
            ["Bhai mast recipe hai", "mast recipe hai"]
        )

        self.assertIn(("mast", 2), words)
        self.assertIn(("mast recipe", 2), phrases)
        self.assertNotIn(("hai", 2), words)


if __name__ == "__main__":
    unittest.main()
