"""Numerical check of the joint endpoint problem (sum and product of the root
magnitudes both fixed).

Claim to be tested (equal variable theorem of Cirtoaje, product-constrained case,
applied to f(x) = log(t + x)):
  * the minimum of P(t) = prod_i (t + alpha_i) is attained when n - 1 root
    magnitudes are equal and smaller than the remaining one;
  * the maximum is attained when one root magnitude is smaller than the other
    n - 1, which are equal;
  * neither configuration depends on the evaluation point t.

The script enumerates every two-value candidate (k copies of r, n - k copies of
q, for k = 1, ..., n - 1, both branches of the candidate equation) and checks
which candidate realizes the minimum and the maximum. It then samples random
feasible root vectors and checks that none falls outside the candidate range.

Usage:  python -I verify_joint_endpoint_extrema.py
Requires numpy and scipy.
"""
import numpy as np
from scipy.optimize import brentq

random_generator = np.random.default_rng(2026)


def two_value_candidates(degree, root_sum, root_product):
    """Return (multiplicity, r, q) for all two-value configurations with
    multiplicity * r + (degree - multiplicity) * q = root_sum and
    r**multiplicity * q**(degree - multiplicity) = root_product."""
    candidates = []
    for multiplicity in range(1, degree):
        def candidate_equation(r):
            q = (root_sum - multiplicity * r) / (degree - multiplicity)
            return (multiplicity * np.log(r) + (degree - multiplicity) * np.log(q)
                    - np.log(root_product))
        balanced_value = root_sum / degree
        upper_limit = root_sum / multiplicity * (1 - 1e-14)
        for lower, upper in [(1e-14, balanced_value), (balanced_value, upper_limit)]:
            r = brentq(candidate_equation, lower, upper)
            q = (root_sum - multiplicity * r) / (degree - multiplicity)
            candidates.append((multiplicity, r, q))
    return candidates


def log_evaluation(t, multiplicity, r, q, degree):
    return multiplicity * np.log(t + r) + (degree - multiplicity) * np.log(t + q)


def is_minimum_configuration(multiplicity, r, q, degree):
    """n - 1 equal smaller values and one larger value."""
    return ((multiplicity == degree - 1 and r < q) or (multiplicity == 1 and q < r))


def is_maximum_configuration(multiplicity, r, q, degree):
    """one smaller value and n - 1 equal larger values."""
    return ((multiplicity == 1 and r < q) or (multiplicity == degree - 1 and q < r))


violations = 0
trials = 4000
for _ in range(trials):
    degree = int(random_generator.integers(3, 9))
    root_product = random_generator.uniform(0.05, 5.0)
    geometric_mean = root_product ** (1.0 / degree)
    root_sum = degree * geometric_mean * random_generator.uniform(1.001, 4.0)
    t = random_generator.uniform(0.01, 10.0)
    values = [(log_evaluation(t, k, r, q, degree), k, r, q)
              for k, r, q in two_value_candidates(degree, root_sum, root_product)]
    _, k_min, r_min, q_min = min(values)
    _, k_max, r_max, q_max = max(values)
    if not (is_minimum_configuration(k_min, r_min, q_min, degree)
            and is_maximum_configuration(k_max, r_max, q_max, degree)):
        violations += 1
print(f"candidate-ordering violations: {violations} of {trials}")

# Random feasible vectors: interpolate a random shape toward the balanced
# vector until the product constraint holds, then compare with the candidates.
range_violations = 0
for _ in range(300):
    degree, root_product, root_sum = 5, 1.0, 6.0
    t = random_generator.uniform(0.1, 5.0)
    candidate_values = [log_evaluation(t, k, r, q, degree)
                        for k, r, q in two_value_candidates(degree, root_sum, root_product)]
    lowest, highest = min(candidate_values), max(candidate_values)
    balanced = np.full(degree, root_sum / degree)
    for _ in range(2000):
        shape = random_generator.dirichlet(np.ones(degree)) * root_sum

        def product_gap(weight):
            return np.sum(np.log(weight * shape + (1 - weight) * balanced)) - np.log(root_product)

        if product_gap(1.0) > 0:
            continue
        weight = brentq(product_gap, 0.0, 1.0)
        feasible = weight * shape + (1 - weight) * balanced
        value = np.sum(np.log(t + feasible))
        if value < lowest - 1e-9 or value > highest + 1e-9:
            range_violations += 1
print(f"random feasible points outside the candidate range: {range_violations}")
