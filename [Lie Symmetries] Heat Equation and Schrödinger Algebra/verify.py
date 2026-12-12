#!/usr/bin/env python3
"""Reproducible mathematical checks for the SSRN heat-equation lecture note.

    python verify.py                 # SymPy checks and LaTeX source-label audit
    python verify.py --render        # Checks, plus four plots in assets/
    python verify.py --quiet         # Print group totals rather than each residual

Requires Python >=3.10 and SymPy. Plot generation additionally requires NumPy
and Matplotlib. All figures are generated from the same formulas checked here.
The script tests explicit algebraic identities and selected numerical integrals;
it is NOT a proof of analytic regularity, stochastic theorems, or convergence.
The exact PDF typesetting and its fonts are separately checked at build time.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re

import sympy as sp


class Checks:
    def __init__(self, quiet: bool = False):
        self.quiet = quiet
        self.counts: dict[str, int] = defaultdict(int)

    def zero(self, group: str, name: str, expression):
        if isinstance(expression, bool):
            result = sp.Integer(1) if expression else sp.Integer(0)
        else:
            result = sp.simplify(sp.expand(expression))
        if result != 0:
            raise AssertionError(f"{group} | {name}: residual = {result}")
        self.counts[group] += 1
        if not self.quiet:
            print(f"[{group}] {name}: 0")

    def close(self, group: str, name: str, value: float, expected: float, tol=1e-8):
        error = abs(value - expected)
        if error > tol:
            raise AssertionError(f"{group} | {name}: {value} != {expected} (error={error})")
        self.counts[group] += 1
        if not self.quiet:
            print(f"[{group}] {name}: True (absolute error {error:.2g})")

    def summary(self):
        print("\nVERIFICATION SUMMARY")
        for group, count in self.counts.items():
            print(f"  {group}: {count} passed")
        print(f"  TOTAL: {sum(self.counts.values())} checks passed")


def mathematical_checks(c: Checks):
    t, x, eps, delta, z, w, nu, sigma = sp.symbols(
        't x epsilon delta z w nu sigma', real=True)
    tp = sp.Symbol('t_positive', positive=True)
    theta = sp.Symbol('theta', positive=True)
    q = sp.Symbol('u')
    u = sp.Function('u')(t, x)

    def L(expr):
        return sp.diff(expr, t) - sp.diff(expr, x, 2)

    def boost(expr):
        return x * expr + 2 * t * sp.diff(expr, x)

    def dilate(expr):
        return 2 * t * sp.diff(expr, t) + x * sp.diff(expr, x)

    # 1. Point-symmetry algebra, bracket convention [V,W]=VW-WV.
    coords = (t, x, q)
    fields = {
        'P': (0, 1, 0),
        'H': (1, 0, 0),
        'M': (0, 0, q),
        'D': (2 * t, x, 0),
        'B': (0, 2 * t, -x * q),
        'K': (4 * t**2, 4 * t * x, -(x**2 + 2 * t) * q),
    }

    def commutator(v, v2):
        return tuple(sp.expand(sum(v[j] * sp.diff(v2[i], coords[j])
                                   - v2[j] * sp.diff(v[i], coords[j])
                                   for j in range(3))) for i in range(3))

    def linear(**coeffs):
        return tuple(sum(coeff * fields[name][i] for name, coeff in coeffs.items())
                     for i in range(3))

    table = {
        ('P', 'H'): {}, ('P', 'D'): {'P': 1}, ('P', 'B'): {'M': -1},
        ('P', 'K'): {'B': 2}, ('P', 'M'): {},
        ('H', 'D'): {'H': 2}, ('H', 'B'): {'P': 2},
        ('H', 'K'): {'D': 4, 'M': -2}, ('H', 'M'): {},
        ('D', 'B'): {'B': 1}, ('D', 'K'): {'K': 2}, ('D', 'M'): {},
        ('B', 'K'): {}, ('B', 'M'): {}, ('K', 'M'): {},
    }
    for (a, b), expected in table.items():
        got, wanted = commutator(fields[a], fields[b]), linear(**expected)
        for j in range(3):
            c.zero('Lie algebra', f'[{a},{b}] component {j}', got[j] - wanted[j])

    # Lie point-flow checks and the boost prolongation.
    be = sp.exp(-eps * x - eps**2 * t)
    bd = sp.exp(-delta * (x + 2 * eps * t) - delta**2 * t)
    c.zero('Finite group', 'Galilean composition multiplier', be * bd
           - sp.exp(-(eps + delta) * x - (eps + delta)**2 * t))
    c.zero('Finite group', 'Galilean composition position',
           x + 2 * eps * t + 2 * delta * t - (x + 2 * (eps + delta) * t))
    c.zero('Finite group', 'Galilean identity', be.subs(eps, 0) - 1)
    rho_flow = 1 - 4 * eps * t
    T = t / rho_flow
    X = x / rho_flow
    Q = sp.sqrt(rho_flow) * sp.exp(-eps * x**2 / rho_flow) * q
    c.zero('Finite group', 'projective temporal orbit', sp.diff(T, eps) - 4 * T**2)
    c.zero('Finite group', 'projective spatial orbit', sp.diff(X, eps) - 4 * T * X)
    c.zero('Finite group', 'projective amplitude orbit',
           sp.diff(Q, eps) + (X**2 + 2 * T) * Q)
    for coordinate, initial in ((T, t), (X, x), (Q, q)):
        c.zero('Finite group', f'projective initial {initial}', coordinate.subs(eps, 0) - initial)

    ut, ux, uxx = sp.diff(u, t), sp.diff(u, x), sp.diff(u, x, 2)
    eta_t = -x * ut - 2 * ux
    eta_x = -u - x * ux
    eta_xx = sp.diff(eta_x, x)
    c.zero('Prolongation', 'boost first time coefficient', eta_t + x * ut + 2 * ux)
    c.zero('Prolongation', 'boost first space coefficient', eta_x + u + x * ux)
    c.zero('Prolongation', 'boost second space coefficient', eta_xx + 2 * ux + x * uxx)
    c.zero('Prolongation', 'infinitesimal heat residual',
           eta_t - eta_xx + x * (ut - uxx))
    c.zero('Prolongation', 'bracket divisibility via Leibniz',
           (sp.Symbol('dV_lW') * sp.Symbol('F') + sp.Symbol('lW') * sp.Symbol('lV') * sp.Symbol('F')
            - sp.Symbol('dW_lV') * sp.Symbol('F') - sp.Symbol('lV') * sp.Symbol('lW') * sp.Symbol('F'))
           - (sp.Symbol('dV_lW') - sp.Symbol('dW_lV')) * sp.Symbol('F'))

    # The representative on solution functions reverses point-field brackets.
    tau, xi, a, htau, hxi, b = [sp.Function(s)(t, x)
                                for s in ('tau', 'xi', 'a', 'h_tau', 'h_xi', 'b')]
    def AV(expr):
        return a * expr - tau * sp.diff(expr, t) - xi * sp.diff(expr, x)
    def AW(expr):
        return b * expr - htau * sp.diff(expr, t) - hxi * sp.diff(expr, x)

    expanded = (a*b*u - b*tau*ut - b*xi*ux
        - htau*(sp.diff(a,t)*u+a*ut-sp.diff(tau,t)*ut
                  -tau*sp.diff(u,t,2)-sp.diff(xi,t)*ux-xi*sp.diff(u,t,x))
        - hxi*(sp.diff(a,x)*u+a*ux-sp.diff(tau,x)*ut
                 -tau*sp.diff(u,t,x)-sp.diff(xi,x)*ux-xi*uxx))
    opposite = expanded.xreplace({tau:htau, xi:hxi, a:b, htau:tau, hxi:xi, b:a})
    tau_br = tau*sp.diff(htau,t)+xi*sp.diff(htau,x)-htau*sp.diff(tau,t)-hxi*sp.diff(tau,x)
    xi_br = tau*sp.diff(hxi,t)+xi*sp.diff(hxi,x)-htau*sp.diff(xi,t)-hxi*sp.diff(xi,x)
    a_br = tau*sp.diff(b,t)+xi*sp.diff(b,x)-htau*sp.diff(a,t)-hxi*sp.diff(a,x)
    expected = a_br*u - tau_br*ut - xi_br*ux
    diff = sp.expand(AW(AV(u)) - AV(AW(u)))
    c.zero('Operator correspondence', 'expanded A_W(A_V u)', AW(AV(u)) - expanded)
    c.zero('Operator correspondence', 'expanded reverse composition', AV(AW(u)) - opposite)
    c.zero('Operator correspondence', 'anti-homomorphism', diff - expected)
    c.zero('Operator correspondence', 'difference of expanded compositions', expanded-opposite-expected)
    for deriv in (sp.diff(u,t,2), sp.diff(u,t,x), uxx):
        c.zero('Operator correspondence', f'cancellation of {deriv}', diff.coeff(deriv))
    c.zero('Operator correspondence', 'scalar multiplication factors', a*b-b*a)
    c.zero('Operator correspondence', '[partial_x,Bop]=1',
           sp.diff(boost(u), x) - boost(ux) - u)
    c.zero('Operator correspondence', '[L,partial_x]=0', L(ux) - sp.diff(L(u), x))
    c.zero('Operator correspondence', '[L,Bop]=0', L(boost(u)) - boost(L(u)))
    c.zero('Operator correspondence', '[D,Bop]=Bop',
           dilate(boost(u))-boost(dilate(u))-boost(u))
    c.zero('Operator correspondence', '[D,partial_x]=-partial_x',
           dilate(ux)-sp.diff(dilate(u),x)+ux)

    # 2. Heat polynomials, Gaussian, Hermite ladders and Appell transformation.
    wvar = sp.Symbol('w')
    generator = sp.exp(x*wvar + t*wvar**2)
    c.zero('Heat polynomials', 'exponential generating heat solution', L(generator))
    c.zero('Heat polynomials', 'generating boost operator',
           boost(generator) - sp.diff(generator, wvar))
    c.zero('Heat polynomials', 'generating translation operator',
           sp.diff(generator, x) - wvar*generator)

    def v_poly(n: int, time=t, space=x):
        return sp.expand(sp.factorial(n) * sum(
            space**(n-2*k)*time**k / (sp.factorial(k)*sp.factorial(n-2*k))
            for k in range(n//2+1)))

    for n in range(9):
        vn = v_poly(n)
        c.zero('Heat polynomials', f'generating coefficient n={n}',
               sp.diff(generator,wvar,n).subs(wvar,0)-vn)
        c.zero('Heat polynomials', f'heat solution n={n}', L(vn))
        c.zero('Heat polynomials', f'raising n={n}', boost(vn)-v_poly(n+1))
        c.zero('Heat polynomials', f'lowering n={n}',
               sp.diff(vn,x) - (n*v_poly(n-1) if n else 0))
        c.zero('Heat polynomials', f'negative-time Hermite n={n}',
               v_poly(n,-theta) - (2*theta)**sp.Rational(n,2)
               *sp.hermite_prob(n,x/sp.sqrt(2*theta)))

    f = sp.Function('f')(z)
    def plus(expr): return z*expr - sp.diff(expr,z)
    def minus(expr): return sp.diff(expr,z)
    def Lhermite(expr,index=nu): return sp.diff(expr,z,2)-z*sp.diff(expr,z)+index*expr
    c.zero('Hermite algebra', 'canonical commutator', minus(plus(f))-plus(minus(f))-f)
    c.zero('Hermite algebra', 'number operator', plus(minus(f)) - (z*sp.diff(f,z)-sp.diff(f,z,2)))
    c.zero('Hermite algebra', 'opposite number ordering', minus(plus(f))-plus(minus(f))-f)
    c.zero('Hermite algebra', 'L_nu=nu-N', Lhermite(f)-nu*f+plus(minus(f)))
    c.zero('Hermite algebra', 'raising intertwining', Lhermite(plus(f),nu+1)-plus(Lhermite(f)))
    c.zero('Hermite algebra', 'lowering intertwining', Lhermite(minus(f),nu-1)-minus(Lhermite(f)))
    for n in range(9):
        Hn = sp.hermite_prob(n,z)
        c.zero('Hermite algebra', f'Hermite differential equation n={n}', Lhermite(Hn,n))
        c.zero('Hermite algebra', f'raise He_n n={n}', plus(Hn)-sp.hermite_prob(n+1,z))
        c.zero('Hermite algebra', f'lower He_n n={n}',
               minus(Hn)-(n*sp.hermite_prob(n-1,z) if n else 0))

    # Reduction by dilations, one in each time direction.
    F = sp.Function('F')
    zminus = x/sp.sqrt(2*theta)
    uminus = theta**(nu/2)*F(zminus)
    fm, fmp = F(zminus), sp.diff(F(z),z).subs(z,zminus)
    fmpp = sp.diff(F(z),z,2).subs(z,zminus)
    c.zero('Scaling reduction','backward-time reduced residual',
           -sp.diff(uminus,theta)-sp.diff(uminus,x,2)
           + theta**(nu/2-1)*(fmpp-zminus*fmp+nu*fm)/2)
    xp = sp.Symbol('x_positive',real=True)
    sigma0 = sp.Symbol('sigma',real=True)
    zp = xp/sp.sqrt(2*tp)
    g = sp.Function('g')
    up = tp**(sigma0/2)*g(zp)
    gp = sp.diff(g(z),z).subs(z,zp)
    gpp = sp.diff(g(z),z,2).subs(z,zp)
    c.zero('Scaling reduction','forward-time reduced residual',
           sp.diff(up,tp)-sp.diff(up,xp,2)
           + tp**(sigma0/2-1)*(gpp+zp*gp-sigma0*g(zp))/2)
    h = sp.Function('h')(z)
    gh = sp.exp(-z**2/2)*h
    c.zero('Scaling reduction','Gaussian-conjugated Hermite equation',
           sp.exp(z**2/2)*(sp.diff(gh,z,2)+z*sp.diff(gh,z)-sigma0*gh)
           - Lhermite(h,-sigma0-1))
    c.zero('Scaling reduction','forward profile raising operator',
           sp.diff(gh,z)+sp.exp(-z**2/2)*plus(h))
    c.zero('Scaling reduction','forward profile lowering operator',
           z*gh+sp.diff(gh,z)-sp.exp(-z**2/2)*minus(h))

    # Gaussian heat kernel in t>0, with the same normalisation as the note.
    G = sp.exp(-xp**2/(4*tp))/sp.sqrt(4*sp.pi*tp)
    c.zero('Gaussian kernel','heat equation', sp.diff(G,tp)-sp.diff(G,xp,2))
    c.zero('Gaussian kernel','boost-invariant solution',
           xp*G+2*tp*sp.diff(G,xp))
    c.zero('Gaussian kernel','scaling weight -1',
           2*tp*sp.diff(G,tp)+xp*sp.diff(G,xp)+G)
    c.zero('Gaussian kernel','unit mass',sp.integrate(G,(xp,-sp.oo,sp.oo))-1)
    gb = sp.exp(-eps*xp+eps**2*tp)*G.subs(xp,xp-2*eps*tp)
    c.zero('Gaussian kernel','finite Galilean invariance',gb-G)
    c.zero('Gaussian kernel','probability density tilt',
           sp.exp(-eps*xp-eps**2*tp)*G - G.subs(xp,xp+2*eps*tp))
    for n in range(6):
        hermite_kernel = (-1)**n*(2*tp)**(-sp.Rational(n,2))
        hermite_kernel *= sp.hermite_prob(n,xp/sp.sqrt(2*tp))*G
        c.zero('Gaussian kernel',f'Hermite kernel derivative n={n}',
               sp.diff(G,xp,n)-hermite_kernel)
        appell = G*v_poly(n,-1/tp,xp/tp)
        c.zero('Appell map',f'App[v_{n}]=(-2)^n d_x^nG',
               appell-(-2)**n*sp.diff(G,xp,n))

    # Verify projective action and its intertwiner for arbitrary U.
    lam = sp.symbols('lambda',real=True)
    rho = 1 + 4*lam*tp
    T = tp/rho
    X = xp/rho
    mu = sp.exp(-lam*xp*xp/rho)/sp.sqrt(rho)
    c.zero('Projective intertwiner','temporal derivative',sp.diff(T,tp)-rho**-2)
    c.zero('Projective intertwiner','spatial derivative',sp.diff(X,xp)-rho**-1)
    c.zero('Projective intertwiner','multiplier solves heat equation',sp.diff(mu,tp)-sp.diff(mu,xp,2))
    c.zero('Projective intertwiner','first derivative cancellation',
           mu*sp.diff(X,tp)-2*sp.diff(mu,xp)*sp.diff(X,xp))
    U = sp.Function('U')
    q1,q2=sp.symbols('q1 q2')
    inner=U(T,X)
    partial_t=sp.diff(U(q1,q2),q1).subs({q1:T,q2:X}, simultaneous=True)
    partial_x=sp.diff(U(q1,q2),q2).subs({q1:T,q2:X}, simultaneous=True)
    partial_xx=sp.diff(U(q1,q2),q2,2).subs({q1:T,q2:X}, simultaneous=True)
    v=mu*inner
    expected=mu*rho**-2*(partial_t-partial_xx)
    c.zero('Projective intertwiner','arbitrary-solution intertwining identity',
           sp.diff(v,tp)-sp.diff(v,xp,2)-expected)

    # Nonterminating Hermite example, oscillator conjugation.
    fstar=sp.sqrt(sp.pi/2)*sp.exp(z**2/2)*sp.erfc(z/sp.sqrt(2))
    c.zero('Hermite algebra','exceptional nonpolynomial solution',Lhermite(fstar,-1))
    c.zero('Hermite algebra','exceptional raising image',plus(fstar)-1)
    c.zero('Hermite algebra','exceptional kernel a_plus',plus(sp.exp(z**2/2)))
    c.zero('Hermite algebra','exceptional kernel a_minus',minus(sp.Integer(1)))
    Y=sp.Function('Y')(z)
    res=sp.exp(-z**2/4)*Lhermite(sp.exp(z**2/4)*Y)
    c.zero('Hermite algebra','harmonic-oscillator conjugation',
           res-(sp.diff(Y,z,2)+(nu+sp.Rational(1,2)-z**2/4)*Y))

    # 3. Exponential martingale algebra, Bachelier-Levy first passage and Wick rotation.
    Z=sp.exp(-eps*xp-eps**2*tp)
    c.zero('Stochastic identities','exponential martingale Itô drift',
           sp.diff(Z,tp)+sp.diff(Z,xp,2))
    c.zero('Stochastic identities','exponential martingale integrand',
           sp.diff(Z,xp)+eps*Z)
    c.zero('Stochastic identities','Gaussian increment MGF',
           sp.exp(eps**2*(tp+theta))-sp.exp(eps**2*tp)*sp.exp(eps**2*theta))
    barrier=sp.Symbol('barrier',positive=True)
    f0=barrier/(2*sp.sqrt(sp.pi)*tp**sp.Rational(3,2))*sp.exp(-barrier**2/(4*tp))
    fl=barrier/(2*sp.sqrt(sp.pi)*tp**sp.Rational(3,2))*sp.exp(-(barrier+2*eps*tp)**2/(4*tp))
    c.zero('Stochastic identities','reflection principle density',
           sp.diff(sp.erfc(barrier/(2*sp.sqrt(tp))),tp)-f0)
    c.zero('Stochastic identities','linear-boundary exponential tilt',
           fl-sp.exp(-eps*barrier-eps**2*tp)*f0)
    c.zero('Stochastic identities','boundary exponent square completion',
           barrier**2/(4*tp)+eps*barrier+eps**2*tp
           -(barrier+2*eps*tp)**2/(4*tp))

    # A numerical check supplements, but does not replace, the measure proof.
    import mpmath as mp
    mp.mp.dps=30
    for ee in (-0.4, 0.0, 0.4):
        aa=1.0
        ff=lambda tt: aa/(2*mp.sqrt(mp.pi)*tt**mp.mpf('1.5'))*mp.exp(-(aa+2*ee*tt)**2/(4*tt))
        integral=float(mp.quad(ff,[0,0.05,0.2,1,5,mp.inf]))
        target=float(mp.exp(-aa*(ee+abs(ee))))
        c.close('Stochastic identities',f'first-passage total mass epsilon={ee}',integral,target,1e-9)

    s=sp.Symbol('s',positive=True)
    ks=sp.exp(sp.I*x**2/(4*s))/sp.sqrt(4*sp.pi*sp.I*s)
    c.zero('Schrödinger continuation','free propagator equation',
           sp.I*sp.diff(ks,s)+sp.diff(ks,x,2))
    c.zero('Schrödinger continuation','free-particle Galilean phase',
           sp.diff(sp.exp(sp.I*(eps*x-eps**2*s)),s)
           -(-sp.I*eps**2)*sp.exp(sp.I*(eps*x-eps**2*s)))

    # Hadamard divisibility formula for an explicit polynomial test.
    rr,yy,hh=sp.symbols('r y h', real=True)
    ff=rr**3*yy+rr*yy**2
    c.zero('Prolongation','Hadamard integral factorisation',
           rr*sp.integrate(sp.diff(ff,rr).subs(rr,hh*rr),(hh,0,1))-ff)


def audit_source(c: Checks, here: Path):
    """Audit the exact LaTeX source already stored next to this script."""
    tex=here/'heat_equation_schrodinger.tex'
    if not tex.exists():
        print('Source-label audit SKIPPED (place manuscript .tex beside verify.py)')
        return
    source=tex.read_text(encoding='utf-8')
    labels=list(re.finditer(r'\\label\{(eq:[^}]+)\}',source))
    names=[m.group(1) for m in labels]
    c.zero('Source audit','280 numbered equation labels', len(names)-280)
    c.zero('Source audit','unique labels',len(names)-len(set(names)))
    c.zero('Source audit','section-based equation numbering rule',
           r'\numberwithin{equation}{section}' not in source)
    c.zero('Source audit','no lettered subequations',r'\begin{subequations}' in source)
    c.zero('Source audit','no explicit tags',r'\tag{' in source)
    pos={m.group(1):m.start() for m in labels}
    refs=list(re.finditer(r'\\(?:eqref|ref|autoref|cref|Cref)\{(eq:[^}]+)\}',source))
    seen_after={name:False for name in names}
    missing=[];forward=[]
    for ref in refs:
        name=ref.group(1)
        if name not in pos: missing.append(name)
        elif ref.start()<pos[name]: forward.append(name)
        else: seen_after[name]=True
    c.zero('Source audit','undefined equation references',len(missing))
    c.zero('Source audit','forward equation references',len(forward))
    c.zero('Source audit','unreferenced equation labels',sum(not x for x in seen_after.values()))


def create_assets(here: Path):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out=here/'assets'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':11,'figure.dpi':140,'savefig.dpi':200,
                         'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,filename):
        fig.savefig(out/filename,bbox_inches='tight',facecolor='white')
        plt.close(fig)
        print('ASSET',out/filename)
    def kernel(tt, xx):
        return np.exp(-np.asarray(xx)**2/(4*tt))/np.sqrt(4*np.pi*tt)

    # The two sides of the finite Galilean kernel identity coincide.
    time,ee=0.7,0.75
    xx=np.linspace(-4.5,4.5,501)
    lhs=np.exp(-ee*xx+ee**2*time)*kernel(time,xx-2*ee*time)
    rhs=kernel(time,xx)
    fig,ax=plt.subplots(1,2,figsize=(10,3.7),gridspec_kw={'width_ratios':[2,1]})
    ax[0].plot(xx,rhs,lw=2,label='Heat kernel $G(t,x)$')
    ax[0].plot(xx,lhs,'--',lw=1.8,label='Transformed kernel')
    ax[0].set(xlabel='$x$',ylabel='Density',title='Finite Galilean invariance')
    ax[0].legend(frameon=False,loc='upper left',fontsize=9)
    ax[1].plot(xx,lhs-rhs,lw=1.4)
    ax[1].set(xlabel='$x$',ylabel='LHS $-$ RHS',title=f'Max. error $={np.max(np.abs(lhs-rhs)):.1e}$')
    fig.suptitle(r'$e^{-\varepsilon x+\varepsilon^2t}G(t,x-2\varepsilon t)=G(t,x)$   '
                 +f'($t={time}$, $\\varepsilon={ee}$)',fontsize=12)
    fig.tight_layout()
    save(fig,'galilean_kernel_identity.png')

    # Reconstruct the polynomial figure from exact probabilists' Hermite formulas.
    zz=np.linspace(-2.3,2.3,500)
    fig,ax=plt.subplots(1,2,figsize=(10,4.1))
    for n in range(3):
        coeff=np.asarray([float(v) for v in sp.Poly(sp.hermite_prob(n,sp.Symbol('z')),sp.Symbol('z')).all_coeffs()])
        ax[0].plot(zz,np.polyval(coeff,zz),label=f'$\\mathrm{{He}}_{n}$')
    for n in (3,4):
        coeff=np.asarray([float(v) for v in sp.Poly(sp.hermite_prob(n,sp.Symbol('z')),sp.Symbol('z')).all_coeffs()])
        ax[1].plot(zz,np.polyval(coeff,zz),label=f'$\\mathrm{{He}}_{n}$')
    for a in ax:
        a.axhline(0,lw=.6,color='grey');a.set(xlabel='$z$',ylabel='Polynomial value')
        a.legend(frameon=False,fontsize=10)
    fig.suptitle(r'$v_n(-1/2,z)=\mathrm{He}_n(z)$   (first five polynomials)',fontsize=12)
    fig.tight_layout()
    save(fig,'hermite_heat_polynomials.png')

    # Appell duality plotted as two independently evaluated expressions.
    time=0.8
    xx=np.linspace(-4.0,4.0,451)
    G=kernel(time,xx)
    fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    for ax,n in zip(axs,(2,3)):
        pp=sum(float(sp.factorial(n)/(sp.factorial(k)*sp.factorial(n-2*k)))
               *(-1/time)**k*(xx/time)**(n-2*k) for k in range(n//2+1))
        lhs=G*pp
        H=np.asarray(sp.lambdify(sp.Symbol('z'),sp.hermite_prob(n,sp.Symbol('z')),'numpy')(xx/np.sqrt(2*time)))
        rhs=(-2)**n*(-1)**n*(2*time)**(-n/2)*H*G
        ax.plot(xx,lhs,lw=2,label=f'Appell $[v_{n}]$')
        ax.plot(xx,rhs,'--',lw=1.4,label=f'$(-2)^{n}\\,\\partial_x^{n}G$')
        ax.set(xlabel='$x$',ylabel='Value',title=f'$n={n}$; max error {np.max(abs(lhs-rhs)):.1e}')
        ax.legend(frameon=False,fontsize=9)
    fig.suptitle(r'$\mathrm{App}[v_n]=(-2)^n\partial_x^nG(t,x)$   ($t=0.8$)')
    fig.tight_layout()
    save(fig,'appell_kernel_derivatives.png')

    # First-passage density for linear boundaries. The defective total mass
    # for positive slope is a physically important distinction.
    aa=1.0
    times=np.linspace(0.02,5.0,550)
    fig,ax=plt.subplots(figsize=(8.8,4.2))
    for ee in (-0.4,0.,0.4):
        dens=aa/(2*np.sqrt(np.pi)*times**1.5)*np.exp(-(aa+2*ee*times)**2/(4*times))
        mass=np.exp(-aa*(ee+abs(ee)))
        ax.plot(times,dens,lw=1.8,label=f'$\\varepsilon={ee:+.1f}$; mass={mass:.3f}')
    ax.set(xlabel='First-passage time $t$',ylabel='Probability density',
           title='Bachelier--Lévy first-passage law, $a=1$')
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig,'bachelier_levy_first_passage.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render',action='store_true',help='also regenerate the verification PNGs in assets/')
    parser.add_argument('--quiet',action='store_true',help='print only group summaries')
    parser.add_argument('--no-audit',action='store_true',help='skip the LaTeX equation-label audit')
    args=parser.parse_args()
    c=Checks(quiet=args.quiet)
    mathematical_checks(c)
    if not args.no_audit:
        audit_source(c,Path(__file__).resolve().parent)
    c.summary()
    if args.render:
        create_assets(Path(__file__).resolve().parent)

if __name__=='__main__':
    main()
