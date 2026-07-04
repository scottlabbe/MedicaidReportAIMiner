import unittest

from services.research_v6.tools.topic_resolution import resolve_topic


class ResearchV6TopicResolutionTests(unittest.TestCase):
    def test_quoted_phrase_wins(self):
        resolved = resolve_topic('Find reports about "provider network adequacy" failures')
        self.assertEqual(resolved.primary_phrase, "provider network adequacy")

    def test_known_domain_phrase_is_detected(self):
        resolved = resolve_topic("List findings about managed care oversight and payment controls")
        self.assertEqual(resolved.primary_phrase, "managed care")
        self.assertEqual(resolved.fallback_phrase, "oversight")

    def test_broad_query_falls_back_to_medicaid(self):
        resolved = resolve_topic("Show me this")
        self.assertEqual(resolved.primary_phrase, "medicaid")
        self.assertEqual(resolved.fallback_phrase, "medicaid")


if __name__ == "__main__":
    unittest.main()
