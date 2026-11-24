"""Known real/complex irreducibles, strictly for post-training diagnostics."""

import numpy as np

from group import build_group


def build_reference(table, label_to_canonical):
    p = 59
    canonical, canonical_inverse = build_group(p)
    labels = np.asarray(label_to_canonical)
    reverse = np.argsort(labels)
    assert np.array_equal(table, reverse[canonical[labels[:, None], labels[None, :]]])
    a, b = labels % p, labels // p
    n = len(labels)
    chars = np.ones((n, 31))
    chars[:, 1] = 1-2*b
    angles = 2*np.pi*a[:, None]*np.arange(1, 30)[None, :]/p
    chars[:, 2:] = np.where(b[:, None] == 0, 2*np.cos(angles), 0.)
    names = ['trivial', 'sign']+[f'rho_{k}' for k in range(1, 30)]
    dimensions = np.array([1, 1]+[2]*29)
    assert int(np.sum(dimensions**2)) == n
    identity = int(reverse[0])
    inverse = reverse[canonical_inverse[labels]]
    assert np.array_equal(chars[identity], dimensions)
    assert np.allclose(chars.T@chars/n, np.eye(31), atol=1e-13)
    assert np.allclose(chars[inverse], chars, atol=1e-13)
    class_ids = np.where(b == 1, 30, np.minimum(a, (-a) % p))
    assert np.array_equal(np.bincount(class_ids), [1]+[2]*29+[59])
    # Explicit matrices confirm homomorphism and traces, independent of the formula.
    for k in range(1, 30):
        theta = 2*np.pi*k*a/p
        c, s = np.cos(theta), np.sin(theta)
        matrices = np.empty((n, 2, 2))
        matrices[:, 0, 0] = c
        matrices[:, 1, 0] = s
        matrices[:, 0, 1] = -s*(1-2*b)
        matrices[:, 1, 1] = c*(1-2*b)
        assert np.allclose(np.trace(matrices, axis1=1, axis2=2), chars[:, k+1], atol=1e-12)
        assert np.allclose(matrices[:, None]@matrices[None, :], matrices[table], atol=2e-12)
    return {'characters': chars, 'names': names, 'dimensions': dimensions,
            'inverse': inverse, 'identity': identity, 'class_ids': class_ids}


def metrics(aligned, characters):
    coefficients = aligned@characters/aligned.shape[1]
    projected = coefficients@characters.T
    residual = aligned-projected
    mean = coefficients.mean(axis=0)
    variances = np.mean((coefficients-mean)**2, axis=0)
    template = mean@characters.T
    energy = float(np.mean(aligned**2))
    class_mse = float(np.mean(residual**2))
    variation_mse = float(variances.sum())
    total_mse = float(np.mean((aligned-template)**2))
    assert np.isclose(total_mse, class_mse+variation_mse, atol=1e-10, rtol=1e-11)
    assert np.max(np.abs(residual@characters/aligned.shape[1])) < 1e-10
    return coefficients, {
        'pair_count': len(aligned), 'logit_mean_square': energy,
        'class_projection_mse': class_mse, 'coefficient_variation_mse': variation_mse,
        'shared_character_mse': total_mse,
        'class_projection_relative_rmse': float(np.sqrt(class_mse/energy)),
        'coefficient_variation_relative_rmse': float(np.sqrt(variation_mse/energy)),
        'coefficient_vector_relative_variation': float(np.sqrt(variation_mse/np.sum(mean**2))) if np.sum(mean**2) > 1e-25 else None,
        'shared_character_relative_rmse': float(np.sqrt(total_mse/energy)),
        'shared_explained_energy': float(1-total_mse/energy),
        'class_fraction_of_total_error': class_mse/total_mse if total_mse else None,
        'coefficient_means': mean.tolist(), 'coefficient_variances': variances.tolist(),
    }


def self_checks():
    table, _ = build_group()
    ref = build_reference(table, np.arange(len(table)))
    chars = ref['characters']
    rng = np.random.default_rng(20261115)
    mean = np.zeros(31); mean[[1, 5, 13]] = [1., 2., .7]
    aligned = np.tile(mean@chars.T, (47, 1))
    recovered, result = metrics(aligned, chars)
    assert np.allclose(recovered, mean, atol=1e-13)
    assert result['shared_character_mse'] < 1e-25
    variations = rng.normal(size=(47, 31)); variations -= variations.mean(axis=0)
    recovered, result = metrics(aligned+variations@chars.T, chars)
    assert result['class_projection_mse'] < 1e-25
    assert np.isclose(result['coefficient_variation_mse'], np.mean(np.sum(variations**2, axis=1)))
    perturbation = rng.normal(size=aligned.shape)
    perturbation -= (perturbation@chars/len(table))@chars.T
    recovered, result = metrics(aligned+perturbation, chars)
    assert result['coefficient_variation_mse'] < 1e-25
    assert np.isclose(result['class_projection_mse'], np.mean(perturbation**2))
    _, normalized = metrics(aligned/np.sqrt(np.mean(aligned**2, axis=1, keepdims=True)), chars)
    assert normalized['shared_character_mse'] < 1e-25
    print('All group, character, explicit representation, synthetic coefficient and error-decomposition checks passed.')


if __name__ == '__main__': self_checks()
