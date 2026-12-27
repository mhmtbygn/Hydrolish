import numpy as np
from scipy.signal import welch
from hydrolish import code, svm


def test_welch_matches_scipy():
    x = np.random.default_rng(0).normal(size=(3, 4000))
    _, p = welch(x, fs=8000, window="hann", nperseg=512, noverlap=256, detrend="constant")
    assert np.allclose(code.welch_psd(x), p[:, 1:])


def test_dimensions_and_gain():
    x = np.random.default_rng(1).normal(size=(2, 2, 8000))
    p = code.recording_psd(x)
    f, meta = code.features(p)
    assert f.shape[-1] == len(meta) == 2360
    g, _ = code.features(p, use_slopes=True)
    assert g.shape[-1] == 2832
    q = p.copy(); q[:, :, 0] *= 10 ** 1.2
    assert np.array_equal(code.features(q)[0], f)


def test_symbol_rule():
    assert code.symbols(np.array([-0.6, -0.5, 0.0, 0.49, 0.5]), 0.5).tolist() == [0, 1, 1, 1, 2]


def test_vote_tie_goes_to_lowest_code():
    lab, share, _ = svm.vote(np.array([[3, 3, 1, 1]]))
    assert lab[0] == 1 and share[0] == 0.5


def test_no_recording_on_both_sides():
    from types import SimpleNamespace
    from hydrolish import protocols
    cond = np.tile(np.repeat(["0.18_N", "0.47_N", "ND_N", "ND_NN", "Transient_N", "Transient_NN"], 5), 2)
    a = SimpleNamespace(condition=cond, flow=np.array([c.split("_")[0] for c in cond]), layout=np.repeat(["BR", "LO"], 30))
    for name, split in protocols.OUTER.items():
        tested = []
        for _, tr, te in split(a):
            assert not set(tr) & set(te)
            groups = protocols.inner_groups(a, name)
            for g in np.unique(groups[tr]):
                fit, val = tr[groups[tr] != g], tr[groups[tr] == g]
                assert not set(fit) & set(val) and not set(val) & set(te) and not set(groups[fit]) & set(groups[val])
            tested += te.tolist()
        assert sorted(tested) == list(range(60))


def test_ridge_path_matches_library():
    from sklearn.linear_model import RidgeClassifier
    from hydrolish import rocket
    rng = np.random.default_rng(2)
    F, Q = rng.normal(size=(60, 200)), rng.normal(size=(40, 200))
    y = np.repeat(np.arange(5), 12)
    for alpha, lab in rocket.ridge_path(F, y, Q, alphas=(1.0, 100.0)).items():
        assert np.array_equal(lab, RidgeClassifier(alpha=alpha).fit(F, y).predict(Q))
    assert rocket.pick_alpha({0.1: 5, 1.0: 7, 10.0: 7, 100.0: 6}) == 10.0
