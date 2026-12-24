"""Acoustic modes of the NOELLE v2 chamber (axisymmetric FV Helmholtz with a
non-uniform temperature field), Rayleigh/Crocco n-tau driving weights,
Helmholtz-resonator and nozzle damping weights, and chugging (Summerfield
single-lag) growth table. Writes tables.json for the Acoustics tab."""
import json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.special import lambertw, j0, j1, jv
from CoolProp.CoolProp import PropsSI

# ---- geometry (chamber.part, assembly frame, mm) ----
rt, re, rc = 22.0, 41.0, 54.0
div, conv = np.radians(15), np.radians(30)
rd, ru, rcc = 0.4 * rt, 1.5 * rt, 20.0
p_div_x = rt + rd - rd * np.cos(div)
z_t = rd * np.sin(div) + (re - p_div_x) / np.tan(div)
p_ut = (rt + ru - ru * np.cos(conv), z_t + ru * np.sin(conv))
z_v = p_ut[1] + (rc - p_ut[0]) / np.tan(conv)
dk = rcc * np.tan(conv / 2)
p_ct = (rc - dk * np.sin(conv), z_v - dk * np.cos(conv))
p_cy_z = z_v + dk
z_f = 336.34  # injector hot face (from the build)

def R(z):
    if z >= p_cy_z: return rc
    if z >= p_ct[1]:  # shoulder arc, centre (rc-rcc, p_cy_z)
        return (rc - rcc) + np.sqrt(max(rcc**2 - (z - p_cy_z)**2, 0))
    if z >= p_ut[1]:
        return p_ut[0] + (z - p_ut[1]) * np.tan(conv)
    if z >= z_t:      # upstream throat arc, centre (rt+ru, z_t)
        return rt + ru - np.sqrt(max(ru**2 - (z - z_t)**2, 0))
    return rt

# ---- gas (Cantera v2 run: global O/F 3.52, frozen gamma) ----
gam, Mw = 1.235, 24.28
Rs = 8314.462 / Mw
pbar = 15e5
T_core = 2881.0 * 0.93**2      # c*-efficiency-corrected core temperature
T_face = 800.0                 # injector-face recirculation / evaporating spray
delta = 25.0                   # mm, heat-release e-folding length (droplet life ~90 mm)
def T_field(r, z):
    d = z_f - z
    Tax = T_face + (T_core - T_face) * (1 - np.exp(-d / delta))
    film = 1 - 0.4 * np.exp(-(R(z) - r) / 3.0)   # 15 % fuel film cools the wall layer
    return Tax * film
def qdot(r, z):  # heat release density shape (W/m3, unnormalised)
    d = z_f - z
    return np.exp(-d / delta) / delta

# ---- grid ----
h = 0.75
z0, z1 = z_t, z_f
nz = int(round((z1 - z0) / h)); nr = int(round(rc / h))
zc = z0 + (np.arange(nz) + 0.5) * h
rcn = (np.arange(nr) + 0.5) * h
act = np.zeros((nr, nz), bool)
for j, z in enumerate(zc):
    act[:, j] = rcn < R(z)
idx = -np.ones((nr, nz), int); idx[act] = np.arange(act.sum())
N = act.sum()
T = np.array([[T_field(r, z) for z in zc] for r in rcn])
Q = np.array([[qdot(r, z) for z in zc] for r in rcn])
print('cells', N)

def assemble(m):
    rows, cols, vals = [], [], []
    diag = np.zeros(N); Mv = np.zeros(N)
    for i in range(nr):
        for j in range(nz):
            k = idx[i, j]
            if k < 0: continue
            r = rcn[i]; V = r * h * h
            Mv[k] = V
            diag[k] += T[i, j] * m**2 / r**2 * V
            for di, dj, area in ((1, 0, (r + h / 2) * h), (-1, 0, (r - h / 2) * h), (0, 1, r * h), (0, -1, r * h)):
                ii, jj = i + di, j + dj
                if 0 <= ii < nr and 0 <= jj < nz and idx[ii, jj] >= 0:
                    Tf = 0.5 * (T[i, j] + T[ii, jj])
                    c = Tf * area / h
                    diag[k] += c
                    rows.append(k); cols.append(idx[ii, jj]); vals.append(-c)
    K = sp.csr_matrix((vals, (rows, cols)), shape=(N, N)) + sp.diags(diag)
    return K, sp.diags(Mv), Mv

def modes(m, k=8):
    K, M, Mv = assemble(m)
    lam, vec = sla.eigsh(K, k=k, M=M, sigma=-1e-3, which='LM')
    o = np.argsort(lam)
    f = np.sqrt(np.maximum(lam[o], 0) * gam * Rs / 1e-6) / (2 * np.pi)  # T grad in mm^-2 -> m
    return f, vec[:, o], Mv

def field(v):
    P = np.full((nr, nz), np.nan); P[act] = v; return P

out = {}
f0, v0, Mv = modes(0, 10)
f1, v1, _ = modes(1, 4)
f2, v2, _ = modes(2, 4)
print('m=0', np.round(f0)); print('m=1', np.round(f1)); print('m=2', np.round(f2))
# pick 1L: first non-trivial m=0; 1R: m=0 mode most like J0(3.832 r/R) in the cylinder
P0 = [field(v0[:, i]) for i in range(len(f0))]
jcyl = np.where(zc > p_cy_z + 20)[0]
def score_1R(P):
    pr = np.nanmean(P[:, jcyl], axis=1); ref = j0(3.8317 * rcn / rc)
    pr = pr - 0; return abs(np.dot(pr, ref * rcn)) / (np.linalg.norm(pr * np.sqrt(rcn)) * np.linalg.norm(ref * np.sqrt(rcn)) + 1e-30)
i1L = 1
i1R = max(range(1, len(f0)), key=lambda i: score_1R(P0[i]))
sel = {'1L': (0, f0[i1L], v0[:, i1L]), '1T': (1, f1[0], v1[:, 0]), '2T': (2, f2[0], v2[:, 0]), '1R': (0, f0[i1R], v0[:, i1R])}

# weights
mdot, cp_g = 1.601, 2100.0
Qtot = mdot * cp_g * (T_core - 300.0)
Qn = Q[act] * Mv  # ∝ heat release per cell (with r weight)
q_density = Q[act] / np.sum(Qn * 2 * np.pi * 1e-9) * Qtot  # W/m3
res_r, res_z = 46.0, z_f   # resonator neck mouths on r 46 mm (faceplate.res_r)
ir = int(res_r / h); jr = nz - 1
# convergent-entrance plane for nozzle admittance
jn = int((p_ct[1] - z0) / h)
A_ratio = (rc / rt)**2
from scipy.optimize import brentq
Mc = brentq(lambda M: (1/M)*((2/(gam+1))*(1+(gam-1)/2*M**2))**((gam+1)/(2*(gam-1))) - A_ratio, 1e-4, 0.99)
beta_n = (gam - 1) / 2 * Mc
names = ['1L', '1T', '2T', '1R']
freq, H, Kres, Snoz = [], [], [], []
tables = {}
grid_r = [0, rc]; grid_z = [float(z0), float(z1)]
for nm in names:
    m, f, v = sel[nm]
    P = field(v); P = P / np.nanmax(np.abs(P))
    if nm == '1R' and P[0, -10] < 0: P = -P
    vv = P[act]
    g = 0.5 if m > 0 else 1.0           # azimuthal average of cos^2(m theta)
    I = np.sum(vv**2 * Mv) * 1e-9 * 2 * np.pi * g        # ∫|p|^2 dV  (m^3)
    Hm = (gam - 1) * np.sum(q_density * vv**2 * Mv * 1e-9 * 2 * np.pi * g) / (2 * pbar * I)   # 1/s per (n cos wt)
    Pres2 = np.nanmean(P[ir - 1:ir + 2, jr]**2) * g
    Kr = Pres2 / I                                       # 1/m^3 (per resonator)
    # nozzle damping: sigma = c * beta * ∫_A |p|^2 dS / (2 I)
    ring = rcn < R(zc[jn])
    Sn = np.nansum(P[ring, jn]**2 * rcn[ring]) * h * 1e-6 * 2 * np.pi * g
    c_n = np.sqrt(gam * Rs * T_core)
    sig_n = c_n * beta_n * Sn / (2 * I) + 40.0           # + wall/viscous losses (estimate)
    freq.append(float(f)); H.append(float(Hm)); Kres.append(float(Kr)); Snoz.append(float(sig_n))
    print(f'{nm}: f = {f:7.0f} Hz  H = {Hm:7.0f} 1/s  Kres = {Kr:9.3e} 1/m3  nozzle+wall damping = {sig_n:6.0f} 1/s')
    # table on a regular (r, z) grid: mode shape; null outside gas
    vals = [[(None if np.isnan(P[i, j]) else round(float(P[i, j]), 3)) for j in range(nz)] for i in range(nr)]
    tables['P' + nm] = {'axes': [[float(rcn[0]), float(rcn[-1])], [float(zc[0]), float(zc[-1])]], 'values': vals,
                        'units': ['length (mm)', 'length (mm)', None]}
Tv = [[(None if not act[i, j] else round(float(T[i, j]))) for j in range(nz)] for i in range(nr)]
tables['Tgas'] = {'axes': [[float(rcn[0]), float(rcn[-1])], [float(zc[0]), float(zc[-1])]], 'values': Tv,
                  'units': ['length (mm)', 'length (mm)', 'temperature (K)']}
ax4 = [1, 2, 3, 4]
tables['Fmode'] = {'axes': [ax4], 'values': [round(x) for x in freq], 'units': [None, 'frequency (Hz)']}
tables['Hmode'] = {'axes': [ax4], 'values': [round(x, 1) for x in H], 'units': [None, None]}
tables['Kres'] = {'axes': [ax4], 'values': [round(x, 3) for x in Kres], 'units': [None, None]}
tables['Snoz'] = {'axes': [ax4], 'values': [round(x, 1) for x in Snoz], 'units': [None, None]}

# ---- chugging: Summerfield single time-lag, theta_g s + 1 + P e^{-s tau} = 0 ----
Vg = 0.0
for j, z in enumerate(zc): Vg += np.pi * (R(z) * 1e-3)**2 * h * 1e-3
rho_mean = np.sum(pbar / (Rs * T[act]) * Mv) / np.sum(Mv)
theta_g = rho_mean * Vg / mdot
# injector mass-flow sensitivities: fuel SPI, N2O Dyer (numerical)
def dyer(P1, T1, P2, Cd=0.66):
    Pv = PropsSI('P', 'T', T1, 'Q', 0, 'NitrousOxide')
    rho1 = PropsSI('D', 'T', T1, 'P', P1, 'NitrousOxide'); h1 = PropsSI('H', 'T', T1, 'P', P1, 'NitrousOxide'); s1 = PropsSI('S', 'T', T1, 'P', P1, 'NitrousOxide')
    Gs = np.sqrt(2 * rho1 * (P1 - P2)); h2 = PropsSI('H', 'P', P2, 'S', s1, 'NitrousOxide'); r2 = PropsSI('D', 'P', P2, 'S', s1, 'NitrousOxide')
    Gh = r2 * np.sqrt(2 * (h1 - h2)); k = np.sqrt((P1 - P2) / (Pv - P2))
    return Cd * (k / (1 + k) * Gs + 1 / (1 + k) * Gh)
G0 = dyer(58e5, 293.15, pbar); Gp = dyer(58e5, 293.15, pbar * 1.01)
kap_ox = -(Gp - G0) / G0 / 0.01          # = -(dm/m)/(dPc/Pc) for N2O
dPf = 45e5
kap_f = pbar / (2 * dPf)
w_ox, w_f = 1.247 / 1.601, 0.354 / 1.601
Peff = w_ox * kap_ox + w_f * kap_f
spi_equiv = pbar / (2 * (58e5 - pbar))
print(f'theta_g = {theta_g*1e3:.2f} ms; kappa_ox (Dyer) = {kap_ox:.3f} (SPI would be {spi_equiv:.3f}); kappa_f = {kap_f:.3f}; P_eff = {Peff:.3f}')
taus = np.linspace(0.2e-3, 6e-3, 30); Ps = np.linspace(0.05, 2.5, 50)
Gtab, Ftab = [], []
for tau in taus:
    row, rowf = [], []
    for P in Ps:
        arg = -(P * tau / theta_g) * np.exp(tau / theta_g)
        s = lambertw(arg, 0) / tau - 1 / theta_g
        row.append(round(float(s.real), 1)); rowf.append(round(float(abs(s.imag) / (2 * np.pi)), 1))
    Gtab.append(row); Ftab.append(rowf)
tables['Gchug'] = {'axes': [[taus[0] * 1e3, taus[-1] * 1e3], [float(Ps[0]), float(Ps[-1])]], 'values': Gtab, 'units': ['time (ms)', None, None]}
tables['Fchug'] = {'axes': [[taus[0] * 1e3, taus[-1] * 1e3], [float(Ps[0]), float(Ps[-1])]], 'values': Ftab, 'units': ['time (ms)', None, 'frequency (Hz)']}
json.dump(tables, open('tables.json', 'w'), separators=(',', ':'))
summary = dict(freq=dict(zip(names, freq)), H=dict(zip(names, H)), Kres=dict(zip(names, Kres)), Snoz=dict(zip(names, Snoz)),
               theta_g_ms=theta_g * 1e3, kap_ox=kap_ox, kap_f=kap_f, Peff=Peff, Mc=Mc, T_core=T_core, Qtot=Qtot,
               z_t=z_t, z_f=z_f, p_cy_z=p_cy_z)
json.dump(summary, open('summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
