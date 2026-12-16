from pathlib import Path

import numpy as np
import pytest
import torch

from gnn_aoi.config import Scenario
from gnn_aoi.env import SchedulingEnv
from gnn_aoi.estimator import KalmanSink
from gnn_aoi.evaluate import run_episode
from gnn_aoi.gnn.features import featurize
from gnn_aoi.gnn.model import Actor
from gnn_aoi.graphs import estimate_correlation
from gnn_aoi.metrics import aoci_proxy
from gnn_aoi.policies.baselines import BASELINES, KalmanGreedyPolicy
from gnn_aoi.selection import greedy_variance_reduction
from gnn_aoi.simulator import CorrelatedField, LinearGaussianModel, fit_model


def test_layout_seed_controls_positions_and_noise_seed_does_not():
    sc = Scenario()
    a = CorrelatedField(sc, layout_seed=1, noise_seed=5)
    b = CorrelatedField(sc, layout_seed=1, noise_seed=6)
    c = CorrelatedField(sc, layout_seed=2, noise_seed=5)
    assert np.allclose(a.positions, b.positions)
    assert not np.allclose(a.positions, c.positions)
    assert not np.allclose(a.step(), b.step())


def test_field_is_stationary_with_target_covariance():
    f = CorrelatedField(Scenario(M=8, ar_rho=0.5), layout_seed=3)
    x = f.pilot(20_000)
    assert np.allclose(x.var(0), 1.0, atol=0.06)
    est = estimate_correlation(x)
    assert np.abs(est - f.ground_truth_correlation()).max() < 0.06


def test_env_graph_describes_its_own_sensors():
    """Regression test for the legacy bug: the correlation graph must be
    estimated on the same layout the scheduler runs on."""
    env = SchedulingEnv(Scenario(), layout_seed=10_000)
    iu = np.triu_indices(env.M, 1)
    r = np.corrcoef(env.corr_hat[iu], env.field.ground_truth_correlation()[iu])[0, 1]
    assert r > 0.95


def test_kalman_variance_is_calibrated():
    """With the true model, empirical MSE should match the filter's own
    posterior variance."""
    sc = Scenario(M=10, C=3)
    env = SchedulingEnv(sc, layout_seed=4)
    sink = KalmanSink(env.field.true_model(), sc.obs_noise_var)
    errs, pvars = [], []
    rng = np.random.default_rng(0)
    for _ in range(4000):
        x = env.field.step()
        sink.predict()
        idx = rng.choice(sc.M, sc.C, replace=False)
        sink.update(idx, env.field.observe(idx))
        errs.append(((x - sink.m) ** 2).mean())
        pvars.append(sink.variance.mean())
    assert np.mean(errs) == pytest.approx(np.mean(pvars), rel=0.08)


def test_batch_update_equals_one_reading_at_a_time():
    """Polling several sensors in one slot is a single joint Kalman update.
    With independent sensor noise it must give exactly the same mean and
    covariance as folding the readings in one by one."""
    sc = Scenario(M=10, C=4)
    env = SchedulingEnv(sc, layout_seed=3)
    model = env.field.true_model()
    batch = KalmanSink(model, sc.obs_noise_var)
    seq = KalmanSink(model, sc.obs_noise_var)
    rng = np.random.default_rng(0)
    for _ in range(20):
        env.field.step()
        batch.predict()
        seq.predict()
        idx = rng.choice(sc.M, sc.C, replace=False)
        y = env.field.observe(idx)
        batch.update(idx, y)
        for i, yi in zip(idx, y):
            seq.update([i], np.array([yi]))
        np.testing.assert_allclose(batch.m, seq.m, atol=1e-9)
        np.testing.assert_allclose(batch.P, seq.P, atol=1e-9)


def test_polling_reduces_uncertainty():
    S = np.eye(3) * 0.5 + 0.5
    sink = KalmanSink(LinearGaussianModel(np.full(3, 0.9), 0.19 * S, S), 1e-3)
    sink.predict()
    before = sink.variance.copy()
    sink.update([0], np.array([0.3]))
    assert sink.variance[0] < 0.01 < before[0]
    assert np.all(sink.variance[1:] < before[1:])  # correlated neighbours learn too


def test_greedy_respects_capacity_conflicts_and_forced():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(12, 12))
    P = A @ A.T / 12 + np.eye(12) * 0.1
    conflict = np.zeros((12, 12), dtype=bool)
    conflict[0, 1] = conflict[1, 0] = True
    picks = greedy_variance_reduction(P, 4, 1e-3, conflict, start=[0])
    assert picks[0] == 0 and len(picks) == 4 and 1 not in picks and len(set(picks)) == 4


def test_greedy_picks_match_brute_force_kalman_updates():
    """The greedy uses a closed-form gain and a rank-one update of P. Check
    both against the plain Kalman formula: at every step its pick must be the
    sensor whose scalar measurement drops trace(P) the most."""
    rng = np.random.default_rng(1)
    n, C, r = 10, 4, 0.05
    A = rng.normal(size=(n, n))
    P0 = A @ A.T / n + np.eye(n) * 0.1
    picks = greedy_variance_reduction(P0, C, r, np.zeros((n, n), dtype=bool))

    def observe(P, j):
        H = np.zeros((1, n))
        H[0, j] = 1.0
        K = P @ H.T / (H @ P @ H.T + r)
        return (np.eye(n) - K @ H) @ P

    P = P0.copy()
    for step, j in enumerate(picks):
        remaining = [k for k in range(n) if k not in picks[:step]]
        best = min(remaining, key=lambda k: np.trace(observe(P, k)))
        assert j == best
        P = observe(P, j)


@pytest.mark.parametrize("name", list(BASELINES))
def test_every_baseline_keeps_freshness_and_interference(name):
    sc = Scenario(M=16, C=4, freshness=8, interference_radius=0.15)
    env = SchedulingEnv(sc, layout_seed=7)
    traces, summary = run_episode(env, BASELINES[name](), T=120, burn=0)
    assert summary["max_age"] <= 8  # env.step also asserts conflicts/forced/capacity


@pytest.mark.parametrize("M,C,F", [(20, 4, 12), (40, 4, 10), (50, 10, 5)])
def test_freshness_bound_holds_when_many_sensors_come_due_together(M, C, F):
    """All sensors start at the same age, so bursts of deadlines collide; the
    lookahead guard must still keep every age <= F for any scheduler, down to
    the tightest feasible bound M = C * F."""
    from gnn_aoi.experiments import _save_untrained
    from gnn_aoi.policies.gnn_policy import GNNPolicy
    import tempfile
    sc = Scenario(M=M, C=C, freshness=F)
    with tempfile.TemporaryDirectory() as tmp:
        rand = Path(tmp) / "random.pt"
        _save_untrained(1, init_path=None, random_path=rand)
        pols = [BASELINES[n]() for n in BASELINES] + [GNNPolicy(str(rand))]
        for pol in pols:
            for seed in (3, 5):
                _, s = run_episode(SchedulingEnv(sc, layout_seed=seed), pol, T=150, burn=0)
                assert s["max_age"] <= F, (pol.name, seed)


def test_aoci_proxy_matches_legacy_definition():
    rng = np.random.default_rng(1)
    age = rng.integers(1, 10, size=8).astype(float)
    adj = (rng.random((8, 8)) > 0.6).astype(float)
    adj = np.triu(adj, 1); adj = adj + adj.T
    legacy = age.copy()
    for i in range(8):
        nb = [age[j] for j in range(8) if adj[i, j] > 0]
        if nb:
            legacy[i] = min(age[i], min(nb))
    assert np.allclose(aoci_proxy(age, adj), legacy)


def test_untrained_actor_reproduces_kalman_greedy():
    """Residual design: f_theta = G = 0 at init => greedy decode == Kalman-greedy."""
    torch.manual_seed(0)
    actor = Actor()
    sc = Scenario(freshness=12)
    env = SchedulingEnv(sc, layout_seed=11)
    obs = env.reset()
    teacher = KalmanGreedyPolicy()
    for _ in range(40):
        picks, _, _ = actor.decode(featurize([env], [obs]), greedy=True)
        mine = sorted(obs.forced + [int(a) for a in picks[0] if a >= 0])
        assert mine == sorted(teacher.select(obs))
        obs, _, _ = env.step(mine)


def test_no_ppo_checkpoints_for_the_ablation(tmp_path):
    """The saved 'GNN without PPO' checkpoints: initial weights act exactly like
    Kalman-greedy through the deployed policy; random weights really differ."""
    from gnn_aoi.experiments import _save_untrained
    from gnn_aoi.policies.gnn_policy import GNNPolicy
    init, rand = tmp_path / "init.pt", tmp_path / "random.pt"
    _save_untrained(0, init_path=init, random_path=rand)
    sc = Scenario(M=20, C=4, freshness=12)
    _, kg = run_episode(SchedulingEnv(sc, layout_seed=5), KalmanGreedyPolicy(), T=80, burn=0)
    _, gi = run_episode(SchedulingEnv(sc, layout_seed=5), GNNPolicy(str(init)), T=80, burn=0)
    assert gi["mse"] == kg["mse"] and gi["mean_age"] == kg["mean_age"]
    a, b = (torch.load(p, weights_only=False)["state_dict"] for p in (init, rand))
    assert torch.all(a["q.weight"] == 0) and not torch.all(b["q.weight"] == 0)
    _, gr = run_episode(SchedulingEnv(sc, layout_seed=5), GNNPolicy(str(rand)), T=80, burn=0)
    assert gr["mse"] != kg["mse"]  # random weights change the decisions


def test_decode_logprob_is_consistent():
    torch.manual_seed(0)
    actor = Actor()
    envs = [SchedulingEnv(Scenario(M=12, C=3, interference_radius=0.2), layout_seed=s) for s in range(4)]
    batch = featurize(envs, [e.reset() for e in envs])
    picks, logp, _ = actor.decode(batch, generator=torch.Generator().manual_seed(1))
    _, logp2, _ = actor.decode(batch, actions=picks)
    assert torch.allclose(logp, logp2, atol=1e-5)


def test_fit_model_recovers_per_sensor_dynamics():
    sc = Scenario(M=10, ar_rho=0.85, rho_spread=0.1)
    f = CorrelatedField(sc, layout_seed=5)
    m = fit_model(f.pilot(20_000))
    assert np.abs(m.rho - f.rho).max() < 0.02
    assert np.abs(m.Q - f.true_model().Q).max() < 0.03


def test_heterogeneous_field_is_stationary_unit_variance():
    f = CorrelatedField(Scenario(M=8, ar_rho=0.8, rho_spread=0.15), layout_seed=2)
    assert np.allclose(np.diag(f.true_model().P0), 1.0)
    assert np.all(np.linalg.eigvalsh(f.true_model().P0) > 0)


real = pytest.mark.skipif(
    not all((Path("data/processed") / f"{n}.npz").exists() for n in ("intel_lab", "pems_bay")),
    reason="processed real datasets missing (python -m gnn_aoi download)")


@real
@pytest.mark.parametrize("name", ["intel_lab", "pems_bay"])
def test_real_replay_has_no_test_leakage_and_exact_readings(name):
    from gnn_aoi.datasets import load
    ds = load(name)
    starts = ds.test_windows(5, 100)
    assert min(starts) >= ds.train_end
    f = ds.field(starts[0])
    assert len(f.pilot()) == ds.train_end  # sink fits on training period only
    x = f.step()
    assert np.allclose(f.to_units(x), ds.values[starts[0]], atol=1e-3)  # float32 storage
    assert np.allclose(f.observe([0, 1]), x[:2])
    assert f.true_model() is None


def test_reset_replays_identical_readings():
    env = SchedulingEnv(Scenario(M=8, C=2), layout_seed=3)
    a = [env.x.copy()] + [env.step([0, 1])[2]["mse"] for _ in range(5)]
    env.reset()
    b = [env.x.copy()] + [env.step([0, 1])[2]["mse"] for _ in range(5)]
    assert np.allclose(a[0], b[0]) and np.allclose(a[1:], b[1:])


@real
def test_replay_never_crosses_a_recording_gap():
    from gnn_aoi.datasets import load
    from gnn_aoi.live import LiveSession
    ds = load("intel_lab")
    assert ds.outages(), "Intel Lab is known to have outages"
    for s in ds.test_windows(20, 200, burn=0):
        assert ds.segment_end[s] >= s + 199
    # a live session started just before an outage stops cleanly at it
    gap_start = int(np.where(np.diff(ds.timestamps.astype("datetime64[m]")).astype(int) != 5)[0][0])
    sess = LiveSession("intel_lab", policies=("max_age",), start=gap_start - 3)
    n = 0
    with pytest.raises(IndexError, match="gap"):
        for _ in range(10):
            sess.step()
            n += 1
    assert n == 4  # slots gap_start-3 .. gap_start, then stop


def test_outages_and_position_normalisation_helpers():
    from gnn_aoi.datasets import _normalize, outages_from
    ts = np.array(["2004-03-01T00:00", "2004-03-01T00:05", "2004-03-01T00:10",
                   "2004-03-01T01:00", "2004-03-01T01:05"], dtype="datetime64[m]")
    assert outages_from(ts, 5) == [("2004-03-01 00:10", "2004-03-01 01:00")]
    assert outages_from(ts[:3], 5) == []
    # positions fit the unit square, keep their aspect ratio, and the short axis is centred
    xy = np.array([[10.0, 5.0], [50.0, 5.0], [10.0, 25.0], [50.0, 25.0]])
    out = _normalize(xy)
    assert np.allclose(out[:, 0], [0, 1, 0, 1])
    assert np.allclose(out[:, 1], [0.25, 0.25, 0.75, 0.75])


def test_graph_builders_threshold_and_distance_rules():
    from gnn_aoi.graphs import correlation_adjacency, interference_adjacency
    corr = np.array([[1.0, 0.5, -0.8], [0.5, 1.0, 0.2], [-0.8, 0.2, 1.0]])
    A = correlation_adjacency(corr, 0.3)
    # strength counts, sign does not; weak pairs and self-loops are dropped
    assert np.allclose(A, [[0, 0.5, 0.8], [0.5, 0, 0], [0.8, 0, 0]])
    pos = np.array([[0.0, 0.0], [0.1, 0.0], [0.5, 0.0]])
    conflict = interference_adjacency(pos, 0.1)
    assert conflict.tolist() == [[False, True, False], [True, False, False], [False, False, False]]
    assert not interference_adjacency(pos, 0.0).any()


def test_feasible_top_and_confidence_interval_helpers():
    from gnn_aoi.metrics import mean_ci
    from gnn_aoi.selection import feasible_top
    none = np.zeros((4, 4), dtype=bool)
    # equal scores fall back to index order, which is what makes Max-AoI a round robin
    assert feasible_top([1, 1, 1, 1], 2, none) == [0, 1]
    # a sensor that interferes with a better pick is skipped; committed picks come first
    conflict = none.copy(); conflict[0, 1] = conflict[1, 0] = True
    assert feasible_top([4, 3, 2, 1], 2, conflict) == [0, 2]
    assert feasible_top([4, 3, 2, 1], 2, none, start=[3]) == [3, 0]
    # mean and 95% half-width; a single value has no spread
    m, h = mean_ci([1.0, 3.0])
    assert m == 2.0 and np.isclose(h, 1.96 * np.sqrt(2) / np.sqrt(2))
    assert mean_ci([5.0]) == (5.0, 0.0)


def test_layouts_stay_in_unit_square_and_rbf_kernel_decays():
    from gnn_aoi.simulator import make_layout, rbf_covariance
    rng = np.random.default_rng(0)
    for layout in ("uniform", "clustered"):
        pos = make_layout(Scenario(M=40, layout=layout), rng)
        assert pos.shape == (40, 2) and pos.min() >= 0 and pos.max() <= 1
    with pytest.raises(ValueError, match="unknown layout"):
        make_layout(Scenario(layout="ring"), rng)
    # unit variance, symmetric, and correlation falls with distance
    K = rbf_covariance(np.array([[0.0, 0.0], [0.1, 0.0], [0.5, 0.0]]), length_scale=0.2, jitter=0.0)
    assert np.allclose(np.diag(K), 1) and np.allclose(K, K.T)
    assert np.isclose(K[0, 1], np.exp(-0.125)) and K[0, 1] > K[0, 2] > 0


def test_kalman_predict_keeps_stationary_covariance_and_reset_restores_prior():
    S = np.array([[1.0, 0.6], [0.6, 1.0]])
    rho = np.array([0.9, 0.5])
    Q = S - rho[:, None] * S * rho[None, :]          # makes S the stationary covariance
    model = LinearGaussianModel(rho, Q, S)
    assert np.allclose(np.diag(model.innovation_corr), 1)
    sink = KalmanSink(model, 1e-3)
    sink.predict()
    assert np.allclose(sink.P, S)                     # no reading, no change from the prior
    sink.update([])                                   # an empty poll is a no-op
    assert np.allclose(sink.P, S)
    sink.update([0], np.array([1.0]))
    assert sink.variance[0] < 1e-2 and sink.variance[1] < 1   # neighbour learns too
    sink.reset()
    assert np.allclose(sink.P, S) and not sink.m.any()


def test_estimate_correlation_handles_a_stuck_sensor():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(200)
    x = np.column_stack([a, 2 * a + 1, np.full(200, 3.0)])
    corr = estimate_correlation(x)
    assert np.isfinite(corr).all() and np.allclose(np.diag(corr), 1)
    assert np.isclose(corr[0, 1], 1) and np.allclose(corr[2, :2], 0)
    assert np.allclose(corr, corr.T)


def test_step_rejects_invalid_schedules_and_tracks_age():
    env = SchedulingEnv(Scenario(), layout_seed=0, noise_seed=0)
    env.reset()
    with pytest.raises(AssertionError, match="capacity"):
        env.step(range(env.C + 1))
    obs, reward, info = env.step([3, 3, 7])
    assert obs.age[3] == obs.age[7] == 1 and np.all(np.delete(obs.age, [3, 7]) == 2)
    assert obs.last_polled.sum() == 2 and obs.last_polled[[3, 7]].all()
    assert reward == -info["pvar"] and info["max_age"] == 2


def test_greedy_picks_most_uncertain_independent_sensors_and_stops_when_blocked():
    P = np.diag([0.2, 1.0, 0.5, 0.9, 0.1])
    none = np.zeros((5, 5), dtype=bool)
    # with no correlation the gain is just the variance, so the most uncertain go first
    assert greedy_variance_reduction(P, 3, 1e-3, none) == [1, 3, 2]
    # when every pair interferes only one sensor fits, even with spare capacity
    clique = ~np.eye(5, dtype=bool)
    assert greedy_variance_reduction(P, 3, 1e-3, clique) == [1]


def test_fit_model_clips_rho_into_the_stationary_range():
    rng = np.random.default_rng(0)
    T = 5000
    walk = np.cumsum(rng.standard_normal(T))           # unit root: estimate ~1, clipped to rho_max
    flip = np.where(np.arange(T) % 2, 1.0, -1.0) + 0.1 * rng.standard_normal(T)  # rho ~ -1, clipped to 0
    m = fit_model(np.column_stack([walk, flip]), rho_max=0.99)
    assert m.rho[0] == 0.99 and m.rho[1] == 0.0
    assert np.all(np.linalg.eigvalsh(m.Q) > 0) and np.all(np.linalg.eigvalsh(m.P0) > 0)


def test_node_features_shape_range_and_posterior_graph():
    from gnn_aoi.gnn.features import N_FEATURES, node_features
    env = SchedulingEnv(Scenario(M=10, C=2, freshness=8), layout_seed=0, noise_seed=0)
    obs = env.reset()
    X, A_corr, A_post, forced = node_features(obs, env.M, env.C, env.sc.freshness)
    assert X.shape == (env.M, N_FEATURES) and X.dtype == np.float32 and np.isfinite(X).all()
    assert np.allclose(X[:, 8], env.C / env.M) and np.all(X[:, 12] == 1)  # capacity and guard flags
    assert np.allclose(A_corr, env.adj) and np.allclose(A_post, A_post.T)
    assert np.all(np.diag(A_post) == 0) and A_post.min() >= 0 and A_post.max() <= 1
    assert forced.sum() == len(obs.forced)
