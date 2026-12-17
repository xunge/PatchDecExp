import itertools
import unittest
from common import pair, encode, decode, localize, read
from evaluate import score
from analyze import applies
from train import collate, unit
import random
from transformers import AutoTokenizer
from common import BASE


class TestPatch(unittest.TestCase):
    def test_roundtrip(self):
        for x, y in [("a\nb\nc", "a\nc"), ("a", "a\nb"), ("a\n\nb", "b\n\na"),
                     ("x\nx", "x\ny"), ("++x", "--x"), ("foo", "foo")]:
            self.assertEqual(decode(encode(x, y)), (x, y))
            self.assertEqual(decode(encode(y, x)), (y, x))
        for invalid in ("a", "", "+ok\n\n bad"):
            with self.assertRaises(ValueError):
                decode(invalid)

    def test_aliases(self):
        a, b = 'call func8\n# "global2"', 'mov global6, func8'
        x, y, src = localize(a, b, "func7(global6, func8)")
        self.assertEqual([x, y], localize(a, b))
        self.assertEqual(src, "func2(global0, func1)")
        self.assertIn('"global2"', x)

    def test_bad_output(self):
        m = score([dict(valid=False, gold=" x", text="")])
        self.assertEqual((m["exact_edits"], m["valid"]), (0, 0))

    def test_applicability(self):
        g = encode("a\nb\nc", "a\nd\nc")
        self.assertTrue(applies(dict(valid=True, text=g, gold=g)))
        self.assertFalse(applies(dict(valid=True, text=g.replace(" a", " x"), gold=g)))
        self.assertFalse(applies(dict(valid=False, text=g, gold=g)))

    def test_direction(self):
        g = next(read("data/train.jsonl"))
        f, x, r, control = unit(g, random.Random(11))
        self.assertEqual(x[2:], r[2:][::-1])
        a, b = decode(control[1])
        self.assertEqual(a, b)
        self.assertNotEqual(*decode(f[1]))

    def test_groups(self):
        ids, projects = set(), set()
        for split in ("train", "validation", "test"):
            rows = list(read("data/" + split + ".jsonl"))
            self.assertTrue(rows)
            self.assertFalse(ids.intersection(r["id"] for r in rows))
            self.assertFalse(projects.intersection(r["project"] for r in rows))
            ids.update(r["id"] for r in rows)
            projects.update(r["project"] for r in rows)
            for g in rows:
                self.assertEqual(len(g["views"]), 4)
                for i, j in itertools.product(g["views"], repeat=2):
                    _, target, a, b = pair(g, i, j, "forward")
                    self.assertEqual(decode(target), tuple(localize(a["asm"], b["asm"], *g["src"])[2:]))
                for k in ("before", "after"):
                    a, b = decode(pair(g, "O0", "O3", k)[1])
                    self.assertEqual(a, b)

    def test_labels(self):
        t = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
        g = next(read("data/train.jsonl"))
        examples = unit(g, random.Random(42))
        ids, gold, weight, ends, loc = collate(examples, t, 4096)
        for i, (_, target, *_) in enumerate(examples):
            self.assertTrue((gold[i, :ends[i]+1] == -100).all())
            self.assertTrue((loc[i, ends[i]+1:] == -1).all())
            self.assertEqual(t.decode(gold[i][gold[i] != -100].tolist()[:-1],
                                      clean_up_tokenization_spaces=False), target)
        self.assertEqual(weight[-1].max().item(), 1.)
        self.assertTrue((loc[-1] <= 0).all())


if __name__ == "__main__":
    unittest.main()
