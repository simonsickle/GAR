import unittest
from copy import deepcopy

from scripts.musique import balanced, pool


def row(key, hops):
    article = {"title": "Repeated", "is_supporting": False, "paragraph_text": "Other text."}
    return {
        "id": f"{hops}-{key}",
        "answerable": True,
        "answer": "Orchard",
        "answer_aliases": ["Orchards", "Orchard"],
        "question": f"Case {key} path {hops}?",
        "question_decomposition": ["internal hint"] * hops,
        "paragraphs": [article]
        + [
            {**article, "is_supporting": True, "paragraph_text": f"Passage {i}."}
            for i in range(hops)
        ],
    }


class MuSiQueTests(unittest.TestCase):
    def test_no_hints_and_shared_documents(self):
        docs, cases = pool([row(1, 2), row(2, 3)])
        self.assertEqual(len(docs), 4)
        self.assertTrue(all(set(doc) == {"id", "title", "text"} for doc in docs.values()))
        self.assertTrue(set(cases[0]["gold"]) < set(cases[1]["gold"]))
        self.assertEqual(cases[0]["answers"], ["Orchard", "Orchards"])
        self.assertNotIn("internal hint", str(docs))
        self.assertNotIn("internal hint", str(cases))

    def test_balanced_unique_and_order_independent(self):
        data = [row(i, h) for i in range(5) for h in (2, 3, 4)]
        duplicate = deepcopy(data[0])
        duplicate.update(id="zy", question="  case  0 PATH  2?")
        data.append(duplicate)
        _, cases = pool(data)
        a, b = balanced(cases, pilots=2, per_group=3)
        self.assertEqual((a, b), balanced(reversed(cases), pilots=2, per_group=3))
        self.assertEqual(len({" ".join(r["question"].lower().split()) for r in a + b}), 15)
        self.assertEqual(
            sorted(r["group"] for r in b), [f"{h} hops" for h in (2, 3, 4) for _ in range(3)]
        )
        with self.assertRaises(ValueError):
            balanced(cases, pilots=2, per_group=4)

    def test_missing_labels_are_rejected(self):
        bad = row(1, 3)
        bad["paragraphs"].pop()
        with self.assertRaises(ValueError):
            pool([bad])
