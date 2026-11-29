"""Symbolic verification for Notes on Vector Calculus: Helmholtz Theorem.

Checks cover the algebraic and differential identities. The global decay
hypotheses and distributional arguments are established in the manuscript.
"""

import sympy as sp

checks = []


def check(name, expression):
    terms = list(expression) if isinstance(expression, sp.MatrixBase) else [expression]
    assert all(sp.simplify(term) == 0 for term in terms), name
    checks.append(name)
    print("PASS:", name)


def cross_matrix(u):
    return sp.Matrix([
        [0, -u[2], u[1]],
        [u[2], 0, -u[0]],
        [-u[1], u[0], 0],
    ])


def curl(f, x):
    return sp.Matrix([
        sp.diff(f[2], x[1]) - sp.diff(f[1], x[2]),
        sp.diff(f[0], x[2]) - sp.diff(f[2], x[0]),
        sp.diff(f[1], x[0]) - sp.diff(f[0], x[1]),
    ])


def div(f, x):
    return sum(sp.diff(f[i], x[i]) for i in range(3))


# 1. Frechet derivative and matrix decomposition
x = sp.Matrix(sp.symbols("x1:4", real=True))
h = sp.Matrix(sp.symbols("h1:4", real=True))
u = sp.Matrix(sp.symbols("u1:4", real=True))
w = sp.Matrix(sp.symbols("w1:4", real=True))
q = sp.Matrix(sp.symbols("q1:4", real=True))
f = sp.Matrix([sp.Function(f"f{i}")(*x) for i in range(3)])
J = f.jacobian(x)

check("Jacobian columns are coordinate derivatives", J[:, 1] - f.diff(x[1]))
check(
    "Jacobian action is the sum of coordinate derivatives",
    J * h - sum((h[i] * f.diff(x[i]) for i in range(3)), sp.zeros(3, 1)),
)
check("Displacement gradient is I plus Jacobian", (x + f).jacobian(x) - sp.eye(3) - J)

M = sp.Matrix(3, 3, sp.symbols("m0:9", real=True))
Ms = (M + M.T) / 2
Ma = (M - M.T) / 2
check("Symmetric and antisymmetric parts sum to original matrix", Ms + Ma - M)
check("Symmetric part has the stated transpose", Ms.T - Ms)
check("Antisymmetric part has the stated transpose", Ma.T + Ma)
check("Uniqueness by adding transposed split", ((Ms + Ma) + (Ms + Ma).T) / 2 - Ms)
check("Uniqueness by subtracting transposed split", ((Ms + Ma) - (Ms + Ma).T) / 2 - Ma)


# 2. Antisymmetric matrices and local vorticity
a12, a13, a23 = sp.symbols("a12 a13 a23", real=True)
A = sp.Matrix([
    [0, a12, a13],
    [-a12, 0, a23],
    [-a13, -a23, 0],
])
omega = sp.Matrix([-a23, a13, -a12])
check("Axial convention recovers A", cross_matrix(omega) - A)
check("Ah equals omega cross h", A * h - omega.cross(h))
check("Both products with transpose equal minus A squared", A * A.T + A**2)
check("Transpose product A transpose A agrees", A.T * A - A * A.T)
check("AA transpose is symmetric", (A * A.T).T - A * A.T)
check("A transpose A is symmetric", (A.T * A).T - A.T * A)

expected = sp.Matrix([
    [a12**2 + a13**2, a13 * a23, -a12 * a23],
    [a13 * a23, a12**2 + a23**2, a12 * a13],
    [-a12 * a23, a12 * a13, a13**2 + a23**2],
])
check("Retained component product", A * A.T - expected)
check(
    "Invariant product formula",
    A * A.T - (omega.dot(omega) * sp.eye(3) - omega * omega.T),
)

S = (J + J.T) / 2
Af = (J - J.T) / 2
spin = sp.Matrix([-Af[1, 2], Af[0, 2], -Af[0, 1]])
check("Trace of S is divergence", sp.trace(S) - div(f, x))
check("Axial vector is half the curl", spin - curl(f, x) / 2)
check(
    "First vorticity component has the required sign",
    -Af[1, 2] - (sp.diff(f[2], x[1]) - sp.diff(f[1], x[2])) / 2,
)
check("Quadratic form of an antisymmetric matrix vanishes", (h.T * A * h)[0])
check("Infinitesimal length change vanishes", 2 * h.dot(A * h))
check("Antisymmetric trace vanishes", sp.trace(A))


# 3. Local Helmholtz potentials
symmetric_potential = (h.T * Ms * h)[0] / 2
scalar_gradient = sp.Matrix([sp.diff(symmetric_potential, hi) for hi in h])
check("Symmetric quadratic potential gives Sh", scalar_gradient - Ms * h)
check("Local symmetric field is irrotational", curl(Ms * h, h))

Psi = -h.dot(h) * omega / 2
check("Local vector potential gives rotation", curl(Psi, h) - omega.cross(h))
check("Local rotation is solenoidal", div(omega.cross(h), h))

phi_local = -u.dot(h) - symmetric_potential
local_gradient = sp.Matrix([sp.diff(phi_local, hi) for hi in h])
check("Local scalar sign includes translation", -local_gradient - (u + Ms * h))
v_linear = u + Ms * h + omega.cross(h)
check(
    "Local potentials reconstruct the complete affine field with the stated signs",
    -local_gradient + curl(Psi, h) - v_linear,
)


# 4. Cross products, Lie brackets, and the curl-curl identity
check("Cross product operator action", cross_matrix(u) * w - u.cross(w))
check("Cross product operator transpose", cross_matrix(u).T + cross_matrix(u))
check(
    "Jacobi bracket acting on an arbitrary vector",
    u.cross(w.cross(q)) - w.cross(u.cross(q)) - u.cross(w).cross(q),
)
check(
    "Lie algebra commutator identity",
    cross_matrix(u) * cross_matrix(w)
    - cross_matrix(w) * cross_matrix(u)
    - cross_matrix(u.cross(w)),
)

laplacian_f = sp.Matrix([
    sum(sp.diff(fi, xi, 2) for xi in x) for fi in f
])
check(
    "Curl-curl identity in the Helmholtz verification",
    curl(curl(f, x), x)
    - sp.Matrix([sp.diff(div(f, x), xi) for xi in x])
    + laplacian_f,
)


# 5. Rigid motion and Frenet frames
c = sp.Matrix(sp.symbols("c1:4", real=True))
cdot = sp.Matrix(sp.symbols("cdot1:4", real=True))
v = cdot + omega.cross(x - c)
check("Rigid-body velocity gradient is the generator", v.jacobian(x) - A)
check("Rigid-body symmetric gradient vanishes", (v.jacobian(x) + v.jacobian(x).T) / 2)
check("Half rigid-body curl is the Darboux vector", curl(v, x) / 2 - omega)

kappa, tau = sp.symbols("kappa tau", real=True)
F = sp.Matrix([tau, 0, kappa])
T = sp.Matrix([1, 0, 0])
N = sp.Matrix([0, 1, 0])
B = sp.Matrix([0, 0, 1])
check("Frenet Darboux formula on T", F.cross(T) - kappa * N)
check("Frenet Darboux formula on N", F.cross(N) - (-kappa * T + tau * B))
check("Frenet Darboux formula on B", F.cross(B) + tau * N)


# 6. Dimension identity and Newtonian kernel
n = sp.Symbol("n")
check("Dimension equation factors as stated", sp.expand(n * (n - 1) - 2 * n) - n * (n - 3))
r = sp.sqrt(sum(xi**2 for xi in x))
check("Newtonian kernel is harmonic away from its singularity", sum(sp.diff(1 / r, xi, 2) for xi in x))

print(f"{len(checks)} symbolic checks passed.")
