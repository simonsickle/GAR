from unittest import TestCase

from gar.links import LinkedIndex
from gar.retrieval import Document, Index


class LinkedRetrievalTests(TestCase):
    def setUp(self):
        docs = [
            Document("a", "Zephyr Observatory", "Zephyr Observatory is run by Raine Porter."),
            Document("b", "Zephyr records", "Zephyr sighting logs"),
            Document("c", "Raine Porter", "Raine Porter served as director until 1941."),
            Document("d", "Port", "Port data for a nearby observatory."),
            Document("e", "1941", "An unrelated year."),
        ]
        self.index = LinkedIndex(docs)
        self.addCleanup(self.index.db.close)

    def test_follows_known_title_without_answer_labels(self):
        question = "Who runs Zephyr Observatory?"
        base = Index.search(self.index, question)
        self.assertNotIn("c", base)
        linked = self.index.search(question)
        self.assertIn("c", linked)
        self.assertEqual(linked[:2], base[:2])
        self.assertEqual(len(linked), len(set(linked)))

    def test_avoids_substring_and_numeric_matches(self):
        self.assertEqual([key for key, *_ in self.index.references("a")], ["c"])
        self.assertEqual(list(self.index.references("c")), [])
        self.assertEqual(self.index.search("qvwx"), [])
