"""Check quarter-point primitives against the same refined Simpson grid."""

import numpy as np

from stiffgwpy_fast import exact_background, fast_sgwb
from stiffgwpy_fast.exact_background import (
    fast_phi_s2_quarters,
    fast_phi_s2_split,
)
from stiffgwpy_fast.stiff_SGWB import LCDM_SG


def test_horizon_identity_repairs_accumulated_background_error():
    """A sharp background transition must retain the continuous primitive."""
    model = LCDM_SG(Omega_bh2=14., Omega_ch2=1.4, H0=82., DN_eff=0.,
                    A_s=1.5e-12, r=.002, n_t=.8, cr=1., T_re=1e-6,
                    DN_re=43., kappa10=.4)
    fast_sgwb.gen_fast(model, .005)
    fast_sgwb._correct_kink_background(model)
    n = model.Nv
    node = fast_phi_s2_split(model, n, 0., sigma_nodes=model.sigma, relative_scale=True)[0].copy()
    repaired = exact_background.horizon_phi_s2_split(
        model, n, 0., sigma_nodes=model.sigma, relative_scale=True
    )[0].copy()
    identity, _, _ = exact_background._h2_identity_primitives(
        model, n, 0., (n[:-1] + n[1:]) / 2, relative_scale=True
    )
    assert identity is not None
    assert np.max(np.abs(node - identity[0])) > 1e-4
    np.testing.assert_allclose(repaired, identity[0], atol=1e-10, rtol=0.)


def test_horizon_scan_skips_only_linear_reheating_prefix(monkeypatch):
    model = LCDM_SG(cr=0., DN_re=120., T_re=20., kappa10=.01, r=.01, n_t=.5)
    fast_sgwb.gen_fast(model, .005)
    fast_sgwb._correct_kink_background(model)
    scan = exact_background._horizon_disagrees
    starts = []

    def compare(n, f_hor, phi, closure, start=1):
        starts.append(start)
        result = scan(n, f_hor, phi, closure, start)
        assert result == scan(n, f_hor, phi, closure, 1)
        return result

    monkeypatch.setattr(exact_background, '_horizon_disagrees', compare)
    exact_background.horizon_phi_s2_split(model, model.Nv, 0., sigma_nodes=model.sigma)
    assert starts and starts[0] > 1


def test_smooth_sigma_hermite_integrates_quadratic_and_skips_kink():
    nodes = np.arange(9, dtype=np.float64) * 0.01
    sigma = 1.0 + 0.3 * nodes + 0.4 * nodes**2
    n = nodes.size
    work = [np.empty(n - 1), np.empty(n - 1), np.empty(n - 1),
            np.empty(n), np.empty(n - 1), np.empty(n), np.empty(n - 1),
            np.empty(n), np.empty(n)]
    exact_background._fast_phi_s2_fill(
        nodes, sigma, sigma, -1, 0.0, 0.0, 0.0, 0.0, *work, True
    )
    phi, mid = work[5], work[6]

    def primitive(x):
        return x + 0.15 * x**2 + (0.4 / 3.0) * x**3

    for i in range(1, n - 2):
        for endpoint, actual in ((nodes[i + 1], phi[i + 1]),
                                 ((nodes[i] + nodes[i + 1]) / 2, mid[i])):
            expected = 1.5 * (primitive(endpoint) - primitive(nodes[i])) - (endpoint - nodes[i])
            np.testing.assert_allclose(actual - phi[i], expected, atol=2e-15, rtol=0)
    assert not exact_background._sigma_hermite_stencil(nodes, sigma, sigma, 3, 4)[0]


def test_quarter_primitives_match_refined_local_integrals():
    model = LCDM_SG(
        Omega_bh2=0.0223828, Omega_ch2=0.1201075, H0=67.32117,
        DN_eff=0.0, A_s=2.100549e-9, r=0.01, n_t=0.0, cr=1.0,
        T_re=2000.0, DN_re=10.0, kappa10=0.01,
    )
    n_re = model.derived_param["N_inf"] - model.derived_param["N_re"]
    nodes = n_re + 0.1 + np.arange(5, dtype=np.float64) * 0.005
    dn_eff = 0.0
    phi, _, _, _, kink_index, kink_fraction, _ = fast_phi_s2_split(
        model, nodes, dn_eff
    )
    quarter_phi = fast_phi_s2_quarters(
        model, nodes, dn_eff, phi_grid=phi,
        kink_index=kink_index, kink_fraction=kink_fraction,
    )
    fine = np.sort(np.concatenate((
        nodes, nodes[:-1] + 0.25 * np.diff(nodes),
        nodes[:-1] + 0.5 * np.diff(nodes),
        nodes[:-1] + 0.75 * np.diff(nodes),
    )))
    phi_fine = fast_phi_s2_split(model, fine, dn_eff)[0]
    for k in range(len(nodes) - 1):
        if k == kink_index and 0.0 < kink_fraction < 1.0:
            continue
        base_i = int(np.searchsorted(fine, nodes[k]))
        q1_i = int(np.searchsorted(fine, nodes[k] + 0.25 * (nodes[k+1]-nodes[k])))
        q3_i = int(np.searchsorted(fine, nodes[k] + 0.75 * (nodes[k+1]-nodes[k])))
        np.testing.assert_allclose(
            quarter_phi[0, k] - phi[k], phi_fine[q1_i] - phi_fine[base_i],
            rtol=0.0, atol=2e-12,
        )
        np.testing.assert_allclose(
            quarter_phi[1, k] - phi[k], phi_fine[q3_i] - phi_fine[base_i],
            rtol=0.0, atol=2e-12,
        )


def test_selected_quarter_panels_match_full_values_and_skip_unused_sigma(
    monkeypatch,
):
    model = LCDM_SG(
        Omega_bh2=0.0223828, Omega_ch2=0.1201075, H0=67.32117,
        DN_eff=0.0, A_s=2.100549e-9, r=0.01, n_t=0.0, cr=1.0,
        T_re=2000.0, DN_re=10.0, kappa10=0.01,
    )
    n_re = model.derived_param["N_inf"] - model.derived_param["N_re"]
    nodes = n_re + 0.1 + np.arange(7, dtype=np.float64) * 0.005
    phi, _, _, _, kink_index, kink_fraction, _ = fast_phi_s2_split(
        model, nodes, 0.0
    )
    sigma_nodes = exact_background.sigma_vec(nodes, model, 0.0)
    mask = np.array([True, False, True, False, True, False], dtype=bool)
    original_sigma_vec = exact_background.sigma_vec
    probe_counts = []

    def counted_sigma_vec(values, *args, **kwargs):
        probe_counts.append(np.asarray(values).size)
        return original_sigma_vec(values, *args, **kwargs)

    monkeypatch.setattr(exact_background, "sigma_vec", counted_sigma_vec)
    full = fast_phi_s2_quarters(
        model, nodes, 0.0, phi_grid=phi, kink_index=kink_index,
        kink_fraction=kink_fraction, sigma_nodes=sigma_nodes,
    )
    full_probe_count = sum(probe_counts)
    probe_counts.clear()

    workspace = model._fast_phi_s2_workspace
    workspace["Phi_mid"][mask] = 0.5 * (phi[:-1] + phi[1:])[mask] - 1.0e-4
    model._fast_quarter_sampling_masked = True
    selected = fast_phi_s2_quarters(
        model, nodes, 0.0, phi_grid=phi, kink_index=kink_index,
        kink_fraction=kink_fraction, sigma_nodes=sigma_nodes,
    )
    del model._fast_quarter_sampling_masked

    expected_probe_count = 6 * int(mask.sum())
    assert sum(probe_counts) == expected_probe_count
    assert expected_probe_count < full_probe_count
    np.testing.assert_array_equal(selected[:, mask], full[:, mask])
    np.testing.assert_array_equal(selected[:, ~mask], 0.0)
