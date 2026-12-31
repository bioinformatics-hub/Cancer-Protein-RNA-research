from prna_shared.run import *
from prna_shared.learn import transform, normalize, targets
from prna_shared.cluster import bundle_ids
from prna_shared.inference import contrasts
from prna_shared.acquire import apollo
import pytest


@pytest.fixture
def sample(tmp_path):
    d = tmp_path / "data"
    prepare(d, "demo")
    return d, arrays(d), read(ROOT / "configs/demo.json")


def test_ranking_ties():
    a = np.array([[3.0, 0, 3, 7, np.nan]])
    perm = [3, 2, 4, 0, 1]
    for n in ["rank", "q10", "q20", "q50"]:
        r = transform(a, ["log"], n)
        np.testing.assert_allclose(
            r[:, perm], transform(a[:, perm], ["log"], n), equal_nan=True
        )
        assert r[0, 1] < r[0, 2] == r[0, 0] < r[0, 3] and np.isnan(r[0, 4])


def test_legacy():
    a = np.array([[0.2, 0, 0.2, 9.0]])
    assert transform(a, ["log"], "legacy_rank").tolist()[0][-1] == 1
    assert transform(a, ["log"], "legacy_bin")[0, 0] == 1


def test_split_no_donor_overlap(sample):
    _, (m, *_), cfg = sample
    m.loc[m.cohort == "LUNG_2", "patient_id"] = m.loc[
        m.cohort == "LUNG_1", "patient_id"
    ].values
    for s in outer(m, cfg):
        a, b = m.loc[s["train"]], m.loc[s["test"]]
        assert set(a.patient_id).isdisjoint(b.patient_id)
        if s["experiment"] == "tissue":
            assert not set(a.tissue) & set(b.tissue)
        if s["experiment"] == "loco":
            assert not set(a.cohort) & set(b.cohort)
        if s["experiment"] == "platform":
            assert set(b.platform).isdisjoint(["TMT"])
        assert not (a.role == "confirm").any()


def test_denom():
    a = np.arange(20).reshape(10, 2).astype(float)
    b = a.copy()
    b[:, 0] = 0
    out = summarize(a, b, 5)
    assert out["eligible"].all() and out["constant"][0] and np.isnan(out["r"][0])


def test_inner_assignment():
    assert list(
        choose(
            {"linear": np.array([0.6, np.nan, 0.2]), "en": np.array([0.8, 0.52, 0.33])},
            ["linear", "en"],
            0.5,
        )
    ) == ["linear", "en", "abstain"]


def test_no_leakage(sample):
    d, (m, x, y, g, p), cfg = sample
    s = next(outer(m, cfg))
    t = dict(
        model="en", aggregation="balanced", device="cpu", start=0, end=4, norm="rank"
    )
    before = cross(d, arrays(d), s, t, cfg)
    yy = y.copy()
    yy[s["test"]] = yy[s["test"][::-1]]
    after = cross(d, (m, x, yy, g, p), s, t, cfg)
    for u, v in zip(before, after):
        np.testing.assert_allclose(u, v, equal_nan=True)
    xx = x.copy()
    xx[s["test"]] *= 100
    a = normalize(x, m, s["train"], s["test"], "z", 0.5)
    b = normalize(xx, m, s["train"], s["test"], "z", 0.5)
    np.testing.assert_array_equal(a[0], b[0])


def test_presence(sample):
    d, (m, x, y, g, p), _ = sample
    for k in ["genes", "proteins"]:
        a = d / "audit"
        o = pd.read_csv(a / (k + "_overlap.csv"), index_col=0)
        t = pd.read_csv(a / (k + "_presence.csv.gz"), index_col=0)
        assert o.equals(t.T @ t)


def test_guards(sample, tmp_path):
    d, (m, *_), cfg = sample
    m.loc[0, "patient_id"] = ""
    m.to_csv(d / "samples.csv", index=False)
    with pytest.raises(ValueError):
        plan(d, tmp_path / "results", cfg)


def test_round_trip(sample, tmp_path):
    d, _, cfg = sample
    out = tmp_path / "run"
    cfg.update(
        experiments=["ccle"],
        models=["linear", "en"],
        order=["linear", "en"],
        norms=["rank"],
        limit=4,
        block=3,
    )
    plan(d, out, cfg)
    assert len(bundle_ids(out, "cpu", "full", 1, 29)) == 1
    with pytest.raises(ValueError):
        bundle_ids(out, "cpu", "full", 1, 30)
    work(d, out, [0])
    with pytest.raises(ValueError):
        score(d, out)
    work(d, out)
    z = score(d, out)
    assert len(z) == 3
    result(out, 1).write_bytes(b"bad")
    with pytest.raises(ValueError):
        score(d, out)
    work(d, out)
    pd.testing.assert_frame_equal(z, score(d, out))


def test_targets(sample):
    _, (m, x, y, g, p), cfg = sample
    z, w = targets(y, m, 8)
    assert (w[np.isnan(y)] == 0).all()
    for _, ids in m.groupby("cohort").groups.items():
        np.testing.assert_allclose(w[ids].sum(0), 1)


def test_patient_purge(sample):
    _, (m, *_), cfg = sample
    a = m[m.cohort == "LUNG_1"].index
    m.loc[a, "patient_id"] = "X"
    cfg.update(experiments=["xu"])
    with pytest.raises(ValueError):
        list(outer(m, cfg))


def test_confirm_lock(sample, tmp_path):
    d, _, cfg = sample
    with pytest.raises(ValueError):
        plan(d, tmp_path / "no", cfg | dict(experiments=["confirm"]))


def test_metadata(sample, tmp_path):
    from prna_shared.metadata import metadata

    d, (m, *_), cfg = sample
    m.sample(frac=1, random_state=0).to_csv(tmp_path / "map.csv", index=False)
    dest = tmp_path / "checked"
    metadata(d, tmp_path / "map.csv", dest)
    pd.testing.assert_frame_equal(m, arrays(dest)[0])
    f = m.copy()
    f.loc[f.role == "clinical", "reviewed"] = "no"
    f.to_csv(tmp_path / "map.csv", index=False)
    with pytest.raises(ValueError):
        metadata(d, tmp_path / "map.csv", tmp_path / "bad")


def test_fewshot_labels_contribute(sample):
    d, (m, x, y, *_), cfg = sample
    cfg = read(ROOT / "configs/08_fewshot.json")
    s = next(s for s in outer(m, cfg) if s["arm"] == "adapted" and s["size"] == 10)
    z, w = targets(y[s["train"]], m.loc[s["train"]], cfg["min_train"])
    assert w[-10:].sum() > 0
    assert not set(m.loc[s["train"], "patient_id"]) & set(
        m.loc[s["test"], "patient_id"]
    )
