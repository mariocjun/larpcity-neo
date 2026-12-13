"""Regression checks for the optional offline ranker. Run from the tools directory."""
import unittest

from rank_pipelines import rank, rank_waits, snapshot


class WaitHistoryTest(unittest.TestCase):
    known, first, second, third = (f"{n:032x}" for n in range(4))

    @staticmethod
    def wait(pixel=2):
        return ('2026-12-13T17:07:40Z  INFO gpu: pipeline: a draw or dispatch waited for its pipeline in play '
                'ms=250 made_by_this_thread=true compute=false lasting=false '
                f'shaders="[vertex 0000000000000001, pixel {pixel:016x}]" nth=1')

    def setUp(self):
        self.pool = {self.known: ("0", "0", "mesh=1", "pixel=2"),
                     self.first: ("1", "1", "vertex=1", "pixel=2"),
                     self.second: ("0", "2", "vertex=1", "pixel=2"),
                     self.third: ("0", "3", "vertex=1", "pixel=3")}

    def test_r2_small_history_and_group_order(self):
        lines = [self.wait(3), self.wait(), self.wait(3)]
        self.assertEqual(rank_waits(self.pool, [self.known], lines, 3),
                         ([self.third, self.first, self.second], "shader groups"))
        self.assertEqual(rank_waits(self.pool, [self.known], lines, 2)[0], [self.third])
        self.assertEqual(rank_waits(self.pool, [self.first], lines, 3)[0], [self.third, self.second])

    def test_prefer_exact_local_keys_even_when_interleaved(self):
        record = "INFO gpu: pipeline wait identity pso="
        lines = [self.wait(), record + self.known, record + "f" * 32,
                 record + self.second + " frame=37", record + self.second,
                 self.wait(3), record + f'"{self.first}" frame=15']
        self.assertEqual(rank_waits(self.pool, [self.known], lines, 64), ([self.second, self.first], "exact"))
        self.assertEqual(rank_waits(self.pool, [self.known], lines, 1)[0], [self.second])
        self.assertEqual(rank_waits(self.pool, [self.known], [self.wait(), record + "broken"], 64)[0], [])

    def test_mesh_and_group_size_boundary(self):
        mesh = self.wait().replace("vertex", "mesh")
        self.assertEqual(rank_waits(self.pool, [self.first], [mesh], 1)[0], [self.known])
        for i in range(6):
            self.pool[f"{100 + i:032x}"] = ("1", str(4 + i), "vertex=1", "pixel=2")
        self.assertEqual(len(rank_waits(self.pool, [self.known], [self.wait()], 8)[0]), 8)

    def test_inline_identity_requires_matching_local_pair(self):
        line = (self.wait().replace("gpu:", "larp_gpu::pipeline::make:").replace('"', "")
                + f" frame=17 pso={self.second} quad=false created_in_play=127")
        color = line.replace("pso=", "\x1b[3mpso\x1b[0m=")
        self.assertEqual(rank_waits(self.pool, [self.known], [self.wait(3), color, line], 64),
                         ([self.second], "exact"))
        self.assertEqual(rank_waits(self.pool, [self.second], [line], 64), ([], "exact"))
        for old, new in (("quad=false", "quad=true"), ("compute=false", "compute=true"),
                         (self.second, self.third), (self.second, "f" * 32),
                         ("vertex", "mesh"), ("frame=17", "frame=?")):
            with self.subTest(new=new):
                self.assertEqual(rank_waits(self.pool, [self.known],
                                            [self.wait(), line.replace(old, new)], 64), ([], "exact"))

    def test_exclusions(self):
        for i in range(7):
            self.pool[f"{100 + i:032x}"] = ("1", str(4 + i), "vertex=1", "pixel=2")
        lines = [self.wait(), self.wait(3).replace("compute=false", "compute=true"),
                 self.wait(3).replace("vertex", "mesh"), self.wait(3)[:-2]]
        self.assertEqual(rank_waits(self.pool, [self.known], lines, 64)[0], [])
        for history, limit in (([], 64), (["d" * 32], 64), ([self.known], 0), ([self.known], 65)):
            with self.assertRaises(ValueError):
                rank_waits(self.pool, history, lines, limit)


class RankingTest(unittest.TestCase):
    def test_prefix(self):
        ages = snapshot({"old": 0, "future": 1}, ["old", "unknown", "future"], 2)
        self.assertEqual(list(ages), [1, 0])

    def test_short_history(self):
        with self.assertRaises(ValueError):
            list(rank({"a": ("1", "0", "mesh=0")}, [[], []], 4))

    def test_unseen_and_supported(self):
        pool = {f"{n:032x}": (str(n % 2), str(n % 5), f"mesh={n // 4}", f"pixel={n % 9}")
                for n in range(512)}
        ids = list(pool)
        d, q = ids[:250], ids[1:161:2]
        drawn = d.copy()
        masks = q.copy()
        first = list(rank(pool, [d, q], 8))
        self.assertEqual(first, list(rank(pool, [d, q], 8)))
        self.assertEqual(d, drawn)
        self.assertEqual(q, masks)
        for plan, history in zip(first, (d, q)):
            self.assertEqual(len(set(plan)), 8)
            self.assertTrue(set(plan).isdisjoint(history))
            self.assertTrue(set(plan).issubset(pool))
        self.assertTrue(all(pool[k][0] == "1" for k in first[1]))


if __name__ == "__main__":
    unittest.main()
