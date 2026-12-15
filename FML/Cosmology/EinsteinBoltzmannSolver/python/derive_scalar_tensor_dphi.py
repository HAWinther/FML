#!/usr/bin/env python3
"""Derive the Newtonian-gauge linear equations of the scalar-tensor theory
    S = int sqrt(-g) [ F(phi) R/2 + K(phi, X) ] + S_m,   X = -(1/2)(d phi)^2,  kappa = 1, mostly-plus signature,
in terms of the field perturbation delta phi itself (not v = -delta phi/phi', which is singular where phi' = 0), for
PerturbedFieldEquation_ScalarTensor.h (horndeski_lagrangian with G3 = 0 and hl_dphi_perturbations = 1).
Run: python3 python/derive_scalar_tensor_dphi.py   (needs sympy; about a minute)

Metric ds^2 = a^2 [-(1 + 2 Psi) dtau^2 + (1 - 2 PhiP) dx^2] (conformal time, H = a'/a; FML's Phi = -PhiP).
Field equations:  F G_mn - (nabla_m nabla_n F - g_mn box F) = T_mn(matter) + T_mn(phi),  T(phi) = K_X phi_m phi_n + K g_mn,
scalar equation:  K_phi + F_phi R/2 + nabla_m (K_X nabla^m phi) = 0,
with the perturbation of R taken from the trace of the field equations (-F R + 3 box F - T(phi) = T(matter)), which
removes PhiP''. Variables: PhiP, dphi = delta phi and w = dphi' - phi' Psi (which removes Psi' from the scalar equation).
Matter (all species but the scalar): DR = a^2 delta rho, DP = a^2 delta p, Sig = (3/2) a^2 (rho + p) sigma.
Output: Psi (traceless ij), PhiP' (00) and w' (scalar), as C++ expressions in the background symbols
    a, H, Hd = H', P1 = phi', P2 = phi'' (conformal), F0..F3 = d^n F/dphi^n, K_i_j = d^i_phi d^j_X K (on the background).
"""
import sympy as sp

tau, x, y, z, k, eps = sp.symbols("tau x y z k epsilon")
a = sp.Function("a")(tau)
p0 = sp.Function("p0")(tau)
Psi, PhiP, dp = (sp.Function(n)(tau) for n in ("Psi", "PhiP", "dphi"))
e = sp.exp(sp.I * k * x)
X4 = [tau, x, y, z]
g = sp.diag(-a**2 * (1 + 2 * eps * Psi * e), *(3 * [a**2 * (1 - 2 * eps * PhiP * e)]))
ginv = sp.diag(*[1 / g[i, i] for i in range(4)])
phi = p0 + eps * dp * e
DR, DP, Sig = sp.symbols("DR DP Sig")


def s1(expr):
    expr = sp.expand(expr)
    return sp.expand(expr.subs(eps, 0) + eps * sp.diff(expr, eps).subs(eps, 0))


_fns = {}


def kfun(i, j):
    if ("K", i, j) not in _fns:
        _fns[("K", i, j)] = sp.Function(f"K_{i}_{j}")(tau)
    return _fns[("K", i, j)]


def ffun(i):
    if ("F", i) not in _fns:
        _fns[("F", i)] = sp.Function(f"F_{i}")(tau)
    return _fns[("F", i)]


X0 = p0.diff(tau)**2 / (2 * a**2)
dX0 = sp.diff(X0, tau)


def chain(expr):
    d = sp.diff(expr, tau)
    rep = {}
    for key, f in list(_fns.items()):
        if key[0] == "K":
            _, i, j = key
            rep[sp.Derivative(f, tau)] = kfun(i + 1, j) * p0.diff(tau) + kfun(i, j + 1) * dX0
        else:
            _, i = key
            rep[sp.Derivative(f, tau)] = ffun(i + 1) * p0.diff(tau)
    return d.subs(rep)


def deriv(expr, i):
    if i == 0:
        return s1(chain(expr))
    return s1(sp.diff(expr, X4[i]))


Gam = [[[s1(sum(ginv[l, m] * (sp.diff(g[m, i], X4[j]) + sp.diff(g[m, j], X4[i]) - sp.diff(g[i, j], X4[m]))
                for m in range(4)) / 2) for j in range(4)] for i in range(4)] for l in range(4)]
ph = [sp.diff(phi, X4[i]) for i in range(4)]
nn = [[s1(sp.diff(phi, X4[i], X4[j]) - sum(Gam[l][i][j] * ph[l] for l in range(4))) for j in range(4)] for i in range(4)]
box = s1(sum(ginv[i, i] * nn[i][i] for i in range(4)))
X = s1(-sum(ginv[i, i] * ph[i]**2 for i in range(4)) / 2)
dX = s1(X - X0)
dphi_full = eps * dp * e


def K(i, j):
    """d^i_phi d^j_X K at the perturbed point, first order"""
    return kfun(i, j) + kfun(i + 1, j) * dphi_full + kfun(i, j + 1) * dX


def F(i):
    return ffun(i) + ffun(i + 1) * dphi_full


Kv, KX, Kp = K(0, 0), K(0, 1), K(1, 0)
Fv, Fp = F(0), F(1)
T = [[s1(KX * ph[i] * ph[j] + Kv * g[i, j]) for j in range(4)] for i in range(4)]


def ricci(i, j):
    r = 0
    for l in range(4):
        r += sp.diff(Gam[l][i][j], X4[l]) - sp.diff(Gam[l][i][l], X4[j])
        for m in range(4):
            r += Gam[l][l][m] * Gam[m][i][j] - Gam[l][j][m] * Gam[m][i][l]
    return s1(r)


Ric = [[ricci(i, j) for j in range(4)] for i in range(4)]
Rs = s1(sum(ginv[i, i] * Ric[i][i] for i in range(4)))
Gmn = [[s1(Ric[i][j] - g[i, j] * Rs / 2) for j in range(4)] for i in range(4)]
nnF = [[s1(deriv(deriv(Fv, j), i) - sum(Gam[l][i][j] * deriv(Fv, l) for l in range(4))) for j in range(4)]
       for i in range(4)]
boxF = s1(sum(ginv[i, i] * nnF[i][i] for i in range(4)))
E = [[s1(ginv[i, i] * (Fv * Gmn[i][j] - (nnF[i][j] - g[i, j] * boxF) - T[i][j])) for j in range(4)] for i in range(4)]


def lin(expr):
    return sp.expand(sp.diff(expr, eps).subs(eps, 0) / e)


print("tensors done")
# delta R from the trace: -F dR - dF R_bg + 3 d(box F) - dT(phi) = dT(matter) = (-DR + 3 DP)/a^2
Tphi = s1(sum(ginv[i, i] * T[i][i] for i in range(4)))
R_bg = Rs.subs(eps, 0)
dR = (lin(3 * boxF - Tphi) - (-DR + 3 * DP) / a**2 - R_bg * ffun(1) * dp) / ffun(0)
Rsub = R_bg + eps * e * dR
dKX = [deriv(KX, i) for i in range(4)]
S = s1(Kp + Fp * Rsub / 2 + KX * box + sum(ginv[i, i] * dKX[i] * ph[i] for i in range(4)))

eq00 = sp.expand(a**2 * lin(E[0][0]) + DR)               # E^0_0 = -delta rho
eqtl = sp.expand(a**2 * (lin(E[1][1]) - lin(E[2][2])) + Sig)  # = -(3/2)(rho+p) sigma
eqS = sp.expand(a**2 * lin(S))
eq0x = sp.expand(a**2 * lin(E[0][1]))                    # = (rho+p) v (test only)
print("equations linearized")

# symbols for the background and the perturbation variables
A, H, Hd, P1, P2, P3 = sp.symbols("a H Hd P1 P2 P3")
Psis, Psid, PhiPs, PhiPd, PhiPdd, dps, dpd, dpdd, W, Wd = sp.symbols("Psi Psid PhiP PhiPd PhiPdd dphi dphid dphidd W Wd")
reps = [(sp.Derivative(dp, (tau, 2)), dpdd), (sp.Derivative(dp, tau), dpd), (dp, dps),
        (sp.Derivative(PhiP, (tau, 2)), PhiPdd), (sp.Derivative(PhiP, tau), PhiPd), (PhiP, PhiPs),
        (sp.Derivative(Psi, tau), Psid), (Psi, Psis),
        (sp.Derivative(p0, (tau, 3)), P3), (sp.Derivative(p0, (tau, 2)), P2), (sp.Derivative(p0, tau), P1),
        (sp.Derivative(a, (tau, 3)), A * (sp.Symbol("Hdd") + 3 * H * sp.Symbol("Hd") + H**3)),
        (sp.Derivative(a, (tau, 2)), A * (Hd + H**2)), (sp.Derivative(a, tau), A * H), (a, A)]
fsym = {}
for key, f in _fns.items():
    nm = f"K_{key[1]}_{key[2]}" if key[0] == "K" else f"F{key[1]}"
    fsym[f] = sp.Symbol(nm)


def symb(expr):
    for old, new in reps:
        expr = expr.subs(old, new)
    expr = expr.subs(fsym)
    return sp.expand(expr)


E00, Etl, ES, E0x = (symb(q) for q in (eq00, eqtl, eqS, eq0x))
print("free symbols of the scalar equation:", sorted(map(str, ES.free_symbols)))
assert not ES.has(PhiPdd), "PhiP'' left in the scalar equation"
# w = dphi' - phi' Psi
ES = sp.expand(ES.subs({dpdd: Wd + P2 * Psis + P1 * Psid}).subs({dpd: W + P1 * Psis}))
cPsid = sp.simplify(ES.coeff(Psid))
print("coefficient of Psi' after w:", cPsid)
assert cPsid == 0
E00 = sp.expand(E00.subs({dpd: W + P1 * Psis}))
Etl = sp.expand(Etl.subs({dpd: W + P1 * Psis}))
assert not E00.has(Psid) and not E00.has(PhiPdd)
sol_Psi = sp.solve(Etl, Psis)[0]
sol_PhiPd = sp.solve(E00, PhiPd)[0]
ES = sp.expand(ES.subs(PhiPd, sol_PhiPd))
cW = sp.factor(ES.coeff(Wd))
print("coefficient of w':", cW)
sol_Wd = sp.solve(ES, Wd)[0]


def collect(expr, vars_):
    expr = sp.expand(sp.together(expr))
    num, den = sp.fraction(sp.together(expr))
    num = sp.expand(num)
    return sp.collect(num, vars_, evaluate=False), sp.factor(den)


print("\nPsi =", sp.simplify(sol_Psi))
print("\nPhiP' =", sp.simplify(sol_PhiPd))
vars_ = [W, dps, Psis, PhiPs, DR, DP, Sig]
cW_num, cW_den = collect(sol_Wd, vars_)
print("\nw' = [sum c_v v] / den, den =", cW_den)
out = {}
for v, c in cW_num.items():
    c = sp.simplify(c)
    out[str(v)] = c
    print(f"  c[{v}] =", c)
import pickle
with open("/tmp/scalar_tensor_dphi.pkl", "wb") as f:
    pickle.dump({"Psi": sol_Psi, "PhiPd": sol_PhiPd, "Wd_num": cW_num, "Wd_den": cW_den, "E0x": E0x,
                 "cW": cW}, f)
print("\nC++:")
print("Psi   =", sp.ccode(sp.simplify(sol_Psi)))
print("PhiPd =", sp.ccode(sp.simplify(sol_PhiPd)))
print("den   =", sp.ccode(cW_den))
for v, c in out.items():
    print(f"c_{v} =", sp.ccode(c))
