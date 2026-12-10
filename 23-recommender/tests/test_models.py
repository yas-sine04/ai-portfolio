import numpy as np

from recsys import data, metrics, models


def _evaluate(model, inter, tg):
    recs = metrics.top_k(model.fit(inter), inter, tg.users, k=5)
    return metrics.per_user(recs, tg, 5), recs


def test_targets_exclude_unknown_and_seen(market):
    fit, target = data.stage("valid")
    inter = data.Interactions.build(fit)
    tg = data.targets(inter, target)
    s = tg.stats
    assert s["lignes_evaluees"] + s["utilisateur_nouveau"] + s["article_nouveau_utilisateur_connu"] + s["deja_vu"] \
        == s["lignes_cibles"]
    for u, items in zip(tg.users, tg.items, strict=True):
        assert not np.any(inter.X[u, items].toarray())                      # jamais une cible déjà vue


def test_recommendations_skip_seen_items_and_collaborative_beats_popularity(market):
    fit, target = data.stage("valid")
    inter = data.Interactions.build(fit)
    tg = data.targets(inter, target)
    pop, recs = _evaluate(models.Popularity(), inter, tg)
    for u, r in zip(tg.users, recs, strict=True):
        assert not np.any(inter.X[u, r].toarray())
    knn, _ = _evaluate(models.ItemKNN(k=20, block=16), inter, tg)
    ease, _ = _evaluate(models.EASE(lam=10.0, max_items=1000), inter, tg)
    assert knn["recall"].mean() > pop["recall"].mean() + 0.1
    assert ease["recall"].mean() > pop["recall"].mean() + 0.1


def test_ndcg_is_one_when_targets_are_ranked_first():
    tg = data.Targets(np.array([0, 1]), [np.array([3, 4]), np.array([7])], {})
    out = metrics.per_user(np.array([[3, 4, 1], [2, 7, 1]]), tg, 3)
    assert out["ndcg"][0] == 1.0 and out["recall"][0] == 1.0
    assert out["recall"][1] == 1.0 and 0 < out["ndcg"][1] < 1


def test_content_model_can_recommend_items_nobody_has_bought(market):
    from recsys import content
    fit, target = data.stage("valid")
    extra = data.new_items("valid")
    inter = data.Interactions.build(fit, extra_items=extra)
    n = len(inter.items)
    # vecteurs synthétiques : un axe par communauté de joueurs (les jeux I0-I29 et I30-I59)
    E = np.array([[1.0, 0.0] if int(i[1:]) < 30 else [0.0, 1.0] for i in inter.items], dtype=np.float32)
    model = content.Content().fit(inter, E=E)
    assert model.score(np.arange(3)).shape == (3, n)
    ease = models.EASE(lam=10.0).fit(inter)
    hybrid = content.Hybrid(ease, model, alpha=0.5)
    s = hybrid.score(np.arange(5))
    assert np.isfinite(s).all()
    if extra:                                                   # un jeu jamais acheté reçoit un score de contenu
        j = inter.items.get_loc(extra[0])
        assert np.all(s[:, j] > 0)


def test_trend_blends_the_personal_model_with_recent_popularity(market):
    from recsys import content
    fit, target = data.stage("valid")
    inter = data.Interactions.build(fit)
    base, pop = models.EASE(10.0, 1000).fit(inter), models.Popularity(30).fit(inter)
    users = np.arange(5)
    prior = content.trend_prior(pop.scores)
    assert prior.max() <= 1.0 + 1e-6 and prior.min() >= 0.0
    assert np.allclose(content.Trend(base, pop, 0.0).score(users), base.score(users))
    only_trend = content.Trend(base, pop, 1.0).score(users)[0]
    assert np.all(np.diff(only_trend[np.argsort(pop.scores, kind="stable")]) >= 0)   # même ordre que la popularité
