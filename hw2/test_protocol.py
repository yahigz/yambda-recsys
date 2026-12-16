import unittest
from models.data import split, parse
from models.evaluation import metrics, evaluate


class ProtocolTest(unittest.TestCase):
    def test_split(self):
        for size in (0, 1, 2, 3, 10, 112):
            data = {str(i): i % 2 for i in range(size)}
            parts = split("1", data, 42)
            self.assertEqual(parts, split("1", dict(reversed(list(data.items()))), 42))
            h, s, v = parts
            self.assertEqual(h | s | v, data)
            self.assertEqual(sum(map(len, parts)), size)
        self.assertEqual(list(map(len, split('u', {str(i): 1 for i in range(10)}, 42))), [6, 2, 2])

    def test_exact_id(self):
        self.assertEqual(parse("{'-9223372036854775807': 1}"), {"-9223372036854775807": 1})

    def test_metrics(self):
        self.assertEqual(metrics([], {'a'}), (0, 0))
        self.assertEqual(metrics(['b', 'a'], {'a', 'b'}), (1, 1))
        self.assertIsNone(metrics(['a'], set()))
        self.assertAlmostEqual(metrics(['c', 'a'], {'a', 'b'})[1], .3868528072)
        with self.assertRaises(ValueError):
            metrics(['a', 'a'], {'a'})

    def test_common_denominator(self):
        histories = {'u': {'a': 0}, 'v': {}, 'w': {}}
        future = {'u': {'a': 1, 'b': 1, 'c': 1, 'd': 1}, 'v': {'b': 1}, 'w': {'b': 0}}
        scores, counts = evaluate({'model': {'u': ['b'], 'v': [], 'w': []}},
                                  histories, future, set('abc'))
        self.assertEqual(counts, dict(users=3, no_targets=1, outside=1, known=1, targets=3))
        self.assertEqual(scores['model']['Recall@10'], .25)

    def test_group_metric(self):
        import numpy as np
        from models.evaluation import group_report
        observed = (np.array([0, 1, 2, 3]), np.array([0, 1, 0, 1]), np.array([0, 0, 1, 2]), 4)
        rel = np.array([.8, .2, .5, .3])
        scores, counts = group_report(observed, np.ones(4, bool), np.arange(4), rel, -rel)
        self.assertEqual(counts, dict(total=4, empty=1, zeros=1, positive_only=1, mixed=1))
        self.assertAlmostEqual(scores['Релевантность']['С нулями и единицами'], .63092975357)
        self.assertEqual(scores['Аттрактивность']['Все с единицей'], 1)

    def test_pool(self):
        import numpy as np
        from models.ranking import recommend
        h = {'a': {0:1, 1:1, 2:0}, 'b': {2:0}}
        pairs = np.array([[2,3,4], [3,5,6]])
        scores = np.array([1., .8, .6, .2, .7, .9])
        recs = recommend(h, np.array([0,1]), pairs, np.ones(6, bool), 20, 2,
                         {'score': scores}, np.arange(20))
        self.assertEqual(list(recs['Пул']['a']), [3,5])
        self.assertEqual(list(recs['score']['a'][:2]), [3,5])
        self.assertEqual(len(recs['Пул']['b']), 0)
        self.assertEqual(len(recs['score']['b']), 10)
        self.assertNotIn(2, recs['score']['b'])

    def test_observed_only(self):
        import numpy as np
        from models.ranking import observed
        args = observed({'u':{0:1,1:0}}, {'u':{3:0,4:1}}, np.array([0,1]),
                        np.array([[2,3,4],[3,4,5]]), 6)
        self.assertEqual([list(x) for x in args[:3]], [[1,2], [0,1], [0,0]])
        self.assertEqual(args[-1], 1)

    def test_graph(self):
        import numpy as np
        from models.graph import interactions, lightgcn, graph_neighbors
        h = {'a': {0:1, 1:1, 2:0}, 'b': {2:1, 1:1, 0:0}}
        pos, neg = [interactions(h, list(h), 4, label) for label in (1, 0)]
        vectors, losses = lightgcn(pos, neg, 42, dim=8, epochs=20)
        self.assertLess(losses[-1], losses[0])
        self.assertFalse(vectors[3].any())
        anchors = np.arange(3)
        nearest = graph_neighbors(vectors, anchors, 2)
        self.assertFalse((nearest == anchors[:, None]).any())
        self.assertFalse((nearest == 3).any())

    def test_fusion(self):
        import numpy as np
        from models.retrieval import fuse
        text = np.array([[5,8,2], [1,2,-1]])
        graph = np.array([[8,6,3], [3,1,5]])
        actual = fuse(text, graph, 3)
        self.assertEqual(list(actual[:,0]), [8,1])
        self.assertTrue(all(len(set(row)) == 3 and -1 not in row for row in actual))

    def test_padding_is_not_a_rating(self):
        import numpy as np
        from models.ranking import observed, recommend
        history = {'u':{0:1}}
        neighbors = np.array([[1, -1]])
        obs = observed(history, {'u':{1:0, 3:1}}, np.array([0]), neighbors, 4)
        self.assertEqual(list(obs[0]), [0])
        recs = recommend(history, np.array([0]), neighbors, np.ones(2,bool), 4, 2)
        self.assertEqual(list(recs['Пул']['u']), [1])

    def test_support_uses_only_retained_anchors(self):
        import numpy as np
        from models.ranking import recommend
        history = {'u':{0:1, 1:1}}
        pairs = np.array([[2,3], [3,4]])
        kwargs = dict(scores={'max':np.array([.9,.65,.6,.1])},
                      blends={'support':('max', 1., 0.), 'likes':('max', 0., 1.)},
                      likes=np.array([0,0,0,0,20]))
        keep = np.ones(4,bool)
        recs = recommend(history, np.array([0,1]), pairs, keep, 5, 3, **kwargs)
        self.assertEqual([recs[k]['u'][0] for k in ('max','support','likes')], [2,3,4])
        keep[2] = False
        recs = recommend(history, np.array([0,1]), pairs, keep, 5, 3, **kwargs)
        self.assertEqual(recs['support']['u'][0], 2)

    def test_paired_bootstrap(self):
        import numpy as np
        from models.evaluation import paired_delta
        histories = {'u':{}, 'v':{}, 'no_target':{}}
        truth = {'u':{1:1}, 'v':{2:1}, 'no_target':{1:0}}
        pred = {'a':{'u':[1], 'v':[2]}, 'b':{'u':[2], 'v':[1]}}
        delta = paired_delta(pred, histories, truth, {1,2},
                             [('a','b'), ('b','a'), ('a','a')], 42, repeats=51)
        np.testing.assert_array_equal(delta, np.array([[1]*6, [-1]*6, [0]*6]))
