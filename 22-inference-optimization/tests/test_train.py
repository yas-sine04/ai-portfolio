import numpy as np

from infer_opt.train import batches


def test_length_bucketed_batches_cover_every_review_once_with_little_padding():
    rng = np.random.default_rng(0)
    texts = ["x" * int(n) for n in rng.integers(10, 2000, 1000)]
    labels = np.arange(1000) % 2
    seen, waste_bucketed = [], 0
    for x, y in batches(texts, labels, 16, np.random.default_rng(1), pool=10):
        lens = [len(t) for t in x]
        waste_bucketed += sum(max(lens) - n for n in lens)
        seen += x
        assert len(x) == len(y) <= 16
    assert sorted(seen) == sorted(texts)
    order = np.random.default_rng(1).permutation(1000)
    waste_random = sum(max(len(texts[j]) for j in order[i:i + 16]) * len(order[i:i + 16])
                       - sum(len(texts[j]) for j in order[i:i + 16]) for i in range(0, 1000, 16))
    assert waste_bucketed < 0.2 * waste_random
