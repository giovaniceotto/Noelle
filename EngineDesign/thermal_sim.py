"""
NOELLE v2 - conjugate heat-transfer simulation of the regeneratively cooled
chamber and nozzle (CuCrZr liner, 40 round channels, counter-flow ethanol).

Chain of models, from the combustion to the coolant:

 1. Spray vaporisation (d^2 law, Rosin-Rammler spray, SMD 24 um, q = 2.5),
    calibrated on the thesis' vaporisation-controlled reactor (40 um drop
    evaporates in 91.5 mm) -> fraction of core fuel evaporated along the chamber.
 2. Core gas: all N2O + evaporated core fuel, local HP chemical equilibrium
    (Cantera, GRI-3.0 species) -> local core temperature and composition.
    Nozzle: isentropic expansion, recovery temperature from the core T0.
 3. Wall layer (film cooling, 15 % of fuel injected on the wall):
    - liquid film until evaporated by convective heat from the core (wall wetted
      at the film boiling point, 441 K at 15 bar);
    - then a gaseous layer that entrains core products over a mixing length L_e;
      its adiabatic temperature is the HP equilibrium of film vapour + entrained
      products (energy-consistent chemistry). L_e is the main unknown, so four
      cases are solved: no film credit, L_e = 25, 50, 100 mm.
 4. Hot side heat transfer: Bartz with local core transport properties and the
    sigma correction at the actual hot-wall temperature.
 5. Wall: 2D finite-volume conduction in a polar rib sector (one half channel
    pitch, round channel centred 1.75 mm from the gas surface, 3 mm jacket).
    Channels step down toward the throat as modelled in chamber.part:
    1.2 mm in the exit cone, 1.0 mm from mid-divergent to mid-convergent,
    1.3 mm from there to the outlet (hot wall 1.15 / 1.25 / 1.1 mm),
    transient (implicit Euler, 0.02 s), CuCrZr k = 320 W/m/K.
 6. Coolant: 0.354 kg/s ethanol (CoolProp), 75 bar, 298 K at the nozzle exit,
    counter-flow, Gnielinski + Darcy, marched every time step.

Writes temperature_tables.json for the 3D Builds tab and prints a summary.
"""
import json
import numpy as np
import cantera as ct
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from CoolProp.CoolProp import PropsSI
from math import gamma as Gamma

# ---------------------------------------------------------------- geometry (as modelled in chamber.part)
mm = 1e-3
rt, re, rc, l_cyl = 22 * mm, 41 * mm, 54 * mm, 200 * mm
wall, chan_c, jacket = 1.0 * mm, 1.75 * mm, 3.0 * mm
skin = wall + 1.5 * mm + jacket          # 5.5 mm total
n_ch = 40
div, conv = np.radians(15), np.radians(30)
rd, ru, rcc = 0.4 * rt, 1.5 * rt, 20 * mm
p_div0 = rt + rd - rd * np.cos(div)
z_t = rd * np.sin(div) + (re - p_div0) / np.tan(div)
p_dt = (p_div0, z_t - rd * np.sin(div))
p_ut = (rt + ru - ru * np.cos(conv), z_t + ru * np.sin(conv))
z_v = p_ut[1] + (rc - p_ut[0]) / np.tan(conv)
dk = rcc * np.tan(conv / 2)
p_ct = (rc - dk * np.sin(conv), z_v - dk * np.cos(conv))
p_cy = (rc, z_v + dk)
z_f = z_v + l_cyl
# channel steps (mid-points of the straight runs, as in chamber.part)
z_dm = (14 * mm + p_dt[1] + chan_c * np.sin(div)) / 2
z_cm = ((p_ut[1] - chan_c * np.sin(conv)) + (p_ct[1] - chan_c * np.sin(conv))) / 2


def ch_d_at(z):
    """Local round-channel diameter."""
    if z < z_dm:
        return 1.2 * mm
    if z <= z_cm:
        return 1.0 * mm
    return 1.3 * mm


def Rg(z):
    """Hot-gas radius at height z (z = 0 at nozzle exit, z_f at injector face)."""
    if z <= p_dt[1]:
        return re - z * np.tan(div)
    if z <= z_t:
        return rt + rd - np.sqrt(max(rd**2 - (z - z_t)**2, 0))
    if z <= p_ut[1]:
        return rt + ru - np.sqrt(max(ru**2 - (z - z_t)**2, 0))
    if z <= p_ct[1]:
        return p_ut[0] + (z - p_ut[1]) * np.tan(conv)
    if z <= p_cy[1]:
        zc = p_cy[1]
        return rc - rcc + np.sqrt(max(rcc**2 - (z - zc)**2, 0))
    return rc


# ---------------------------------------------------------------- operating point (v2)
Pc, At = 15e5, np.pi * rt**2
mdot, mdot_ox = 1.601, 1.247
mdot_f = mdot - mdot_ox
film_frac = 0.15
m_film, m_core_f = mdot_f * film_frac, mdot_f * (1 - film_frac)
w_eth, T_fuel_inj = 0.92, 370.0
eta_cstar = 0.93
G_t = mdot / At                      # throat mass flux = Pc / c*_real


def element_moles(m_ox, m_fu):
    M_eth, M_w, M_n2o = 46.068, 18.015, 44.013
    mt = m_ox + m_fu
    n_eth = 1000 * m_fu / mt * w_eth / M_eth
    n_w = 1000 * m_fu / mt * (1 - w_eth) / M_w
    n_ox = 1000 * m_ox / mt / M_n2o
    return {'C': 2 * n_eth + 1e-12, 'H': 6 * n_eth + 2 * n_w + 1e-12, 'O': n_eth + n_w + n_ox, 'N': 2 * n_ox + 1e-12}


H_FU = None


def h_fuel_liquid():
    hf_eth, hf_w = -277.0e6 / 46.068, -285.83e6 / 18.015
    p = 65e5
    dh_e = PropsSI('H', 'T', T_fuel_inj, 'P', p, 'Ethanol') - PropsSI('H', 'T', 298.15, 'P', p, 'Ethanol')
    dh_w = PropsSI('H', 'T', T_fuel_inj, 'P', p, 'Water') - PropsSI('H', 'T', 298.15, 'P', p, 'Water')
    return w_eth * (hf_eth + dh_e) + (1 - w_eth) * (hf_w + dh_w)


def h_ox_liquid():
    h_l = PropsSI('H', 'T', 293.15, 'P', 58e5, 'NitrousOxide')
    h_ig = PropsSI('H', 'T', 298.15, 'P', 1e3, 'NitrousOxide')
    return 82.05e6 / 44.013 + (h_l - h_ig)


H_FU, H_OX = h_fuel_liquid(), h_ox_liquid()
GAS = ct.Solution('gri30.yaml')


def equilibrium(elements, h, P=Pc):
    g = GAS
    g.TPX = 2500, P, elements
    g.equilibrate('TP')
    g.HP = h, P
    g.equilibrate('HP')
    return g


# ---------------------------------------------------------------- 1. spray evaporation
SMD, q_rr = 24.0, 2.5
X_rr = SMD * Gamma(1 - 1 / q_rr)                   # Rosin-Rammler size parameter
K_life = 91.5 / 40.0**2                            # mm per um^2 (thesis CRN calibration)
d_cls = np.linspace(1, 120, 240)
cdf = 1 - np.exp(-(d_cls / X_rr)**q_rr)
w_cls = np.diff(np.concatenate([[0], cdf]))
w_cls /= w_cls.sum()


def evaporated(x_mm):
    xl = K_life * d_cls**2
    rem = np.where(x_mm < xl, (1 - np.minimum(x_mm / xl, 1))**1.5, 0.0)
    return 1 - np.sum(w_cls * rem)


# ---------------------------------------------------------------- 2. core gas along the engine
nz = 90
z_st = np.concatenate([np.linspace(0, 14 * mm, 4)[:-1], np.linspace(14 * mm, z_f - 8 * mm, nz)])
z_st = np.unique(np.concatenate([z_st, [z_t]]))
R_st = np.array([Rg(z) for z in z_st])
x_inj = (z_f - z_st) * 1e3                         # mm from injector face


def gas_props(g):
    g.transport_model = 'mixture-averaged'
    return g.T, g.cp_mass, g.viscosity, g.cp / g.cv, g.mean_molecular_weight


core = []
for x in x_inj:
    F = max(evaporated(x), 1e-3)
    mf = F * m_core_f
    h = (mdot_ox * H_OX + mf * H_FU) / (mdot_ox + mf)
    g = equilibrium(element_moles(mdot_ox, mf), h)
    core.append(gas_props(g) + (F, g.X.copy()))
T0_end = core[np.argmin(np.abs(z_st - z_v))][0]     # combustion complete before the convergent
print(f'Core: evaporated 50 % at x = {x_inj[np.argmin(np.abs([c[5]-0.5 for c in core]))]:.0f} mm, '
      f'99 % at x = {x_inj[np.argmin(np.abs([c[5]-0.99 for c in core]))]:.0f} mm, T0 at convergent {T0_end:.0f} K')


def mach(z):
    ar = (Rg(z) / rt)**2
    gam = 1.2
    from scipy.optimize import brentq
    f = lambda M: (1 / M) * ((2 / (gam + 1)) * (1 + (gam - 1) / 2 * M**2))**((gam + 1) / (2 * (gam - 1))) - ar
    if ar < 1.0001:
        return 1.0
    return brentq(f, 1.0001, 6) if z < z_t else brentq(f, 1e-4, 0.9999)


M_st = np.array([mach(z) for z in z_st])
# effective stagnation temperature seen by the wall: c* efficiency applied as eta^2
T0_core = np.array([c[0] for c in core]) * eta_cstar**2
for i, z in enumerate(z_st):
    if z < z_v:   # nozzle: frozen at completed combustion
        T0_core[i] = T0_end * eta_cstar**2
cp_c = np.array([c[1] for c in core])
mu_c = np.array([c[2] for c in core])
gam_c = np.array([c[3] for c in core])
Pr_c = 4 * gam_c / (9 * gam_c - 5)

# ---------------------------------------------------------------- 3. wall layer (film)
T_sat_f = PropsSI('T', 'P', Pc, 'Q', 0, 'Ethanol')
h_vap = (PropsSI('H', 'P', Pc, 'Q', 1, 'Ethanol') - PropsSI('H', 'T', T_fuel_inj, 'P', Pc, 'Ethanol'))
H_core_prod = (mdot_ox * H_OX + m_core_f * H_FU) / (mdot_ox + m_core_f)
# film leaves the liquid layer as saturated vapour (its heat of vaporisation came from the core gas)
H_FU_vap = H_FU + h_vap


def bartz(i, Twg):
    gam, M = gam_c[i], M_st[i]
    T0 = T0_core[i]
    sig = 1 / ((0.5 * Twg / T0 * (1 + (gam - 1) / 2 * M**2) + 0.5)**0.68 * (1 + (gam - 1) / 2 * M**2)**0.12)
    Dt = 2 * rt
    return (0.026 / Dt**0.2) * (mu_c[i]**0.2 * cp_c[i] / Pr_c[i]**0.6) * G_t**0.8 * (Dt / ru)**0.1 \
        * (At / (np.pi * R_st[i]**2))**0.9 * sig


def layer_temperatures(L_e):
    """Adiabatic wall (recovery) temperature along the wall for mixing length L_e (None = no film)."""
    order = np.argsort(x_inj)                       # from injector downwards
    Taw = np.zeros(len(z_st))
    wet = np.zeros(len(z_st), bool)
    m_liq = m_film
    x_dry = None
    cache = {}
    for k, i in enumerate(order):
        gam, M = gam_c[i], M_st[i]
        rec = (1 + Pr_c[i]**(1 / 3) * (gam - 1) / 2 * M**2) / (1 + (gam - 1) / 2 * M**2)
        if L_e is None:
            Taw[i] = T0_core[i] * rec
            continue
        dx = (x_inj[order[k]] - x_inj[order[k - 1]]) * mm if k else 0.0
        if m_liq > 0:
            hg = bartz(i, T_sat_f)
            q = hg * (T0_core[i] * rec - T_sat_f)
            m_liq -= 2 * np.pi * R_st[i] * q * dx / h_vap / 0.7   # 0.7: part of the heat goes to the wall
            Taw[i], wet[i] = T_sat_f, True
            if m_liq <= 0:
                x_dry = x_inj[i]
            continue
        xp = (x_inj[i] - x_dry) * mm
        m_e = m_film * max(xp / L_e, 0.05)
        key = round(m_e / m_film, 2)
        if key not in cache:
            ox_e = m_e * mdot_ox / (mdot_ox + m_core_f)
            fu = m_film + m_e * m_core_f / (mdot_ox + m_core_f)
            h = (m_film * H_FU_vap + m_e * H_core_prod) / (m_film + m_e)
            try:
                cache[key] = equilibrium(element_moles(max(ox_e, 1e-9), fu), h).T * eta_cstar**2
            except ct.CanteraError:
                cache[key] = T_sat_f
        Taw[i] = max(min(cache[key], T0_core[i]), T_sat_f) * rec
    return Taw, wet, x_dry


# ---------------------------------------------------------------- 5. wall conduction grid (polar rib sector)
k_w, rho_w, c_w = 320.0, 8890.0, 385.0
dr = 0.125 * mm
nr = int(round(skin / dr))
nth = 14
dth = (np.pi / n_ch) / nth                        # half pitch


def build_sector(R, ch_d):
    """Pre-assemble the conduction operator of one station (polar rib sector)."""
    r = R + (np.arange(nr) + 0.5) * dr
    th = (np.arange(nth) + 0.5) * dth
    rr, tt = np.meshgrid(r, th, indexing='ij')
    xs = rr * np.cos(tt) - (R + chan_c)        # channel centre at depth chan_c on the sector edge
    ys = rr * np.sin(tt)
    fluid = (xs**2 + ys**2) <= (ch_d / 2)**2
    N = nr * nth
    idx = lambda i, j: i * nth + j
    rows, cols, vals = [], [], []
    diagK = np.zeros(N)
    gh = np.zeros(N)                     # hot-face area per node (x hg)
    cf_p, cf_face, cf_G = [], [], []     # coolant couplings
    cap = np.zeros(N)
    for i in range(nr):
        for j in range(nth):
            p = idx(i, j)
            if fluid[i, j]:
                continue
            cap[p] = rho_w * c_w * r[i] * dth * dr
            for (ii, jj, G) in ((i - 1, j, k_w * (r[i] - dr / 2) * dth / dr), (i + 1, j, k_w * (r[i] + dr / 2) * dth / dr),
                                (i, j - 1, k_w * dr / (r[i] * dth)), (i, j + 1, k_w * dr / (r[i] * dth))):
                if ii < 0:
                    gh[p] = (r[i] - dr / 2) * dth
                    continue
                if ii >= nr or jj < 0 or jj >= nth:
                    continue
                if fluid[ii, jj]:
                    cf_p.append(p); cf_face.append(dth * r[i] if ii != i else dr); cf_G.append(G)
                    continue
                diagK[p] += G
                rows.append(p); cols.append(idx(ii, jj)); vals.append(-G)
    K = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    solid = ~fluid.ravel()
    ring = np.zeros(N, bool); ring[cf_p] = True
    return dict(K=K, diagK=diagK, gh=gh, cap=cap, cf_p=np.array(cf_p), cf_face=np.array(cf_face),
                cf_G=np.array(cf_G), solid=solid, fluid=fluid, ring=ring, r0=r[0])


def solve_sector(S, T_old, hg, Taw, hc, Tc, dt):
    N = nr * nth
    Gc = 1 / (1 / (hc * S['cf_face']) + 0.5 / S['cf_G'])
    diag = S['diagK'] + hg * S['gh']
    np.add.at(diag, S['cf_p'], Gc)
    b = hg * S['gh'] * Taw
    np.add.at(b, S['cf_p'], Gc * Tc)
    if dt:
        diag = diag + S['cap'] / dt
        b = b + S['cap'] / dt * T_old
    fl = ~S['solid']
    diag[fl] = 1.0; b[fl] = Tc
    A = (S['K'] + sp.diags(diag)).tocsc()
    if fl.any():   # decouple fluid nodes (K has no entries for them)
        pass
    T = spla.spsolve(A, b)
    Tg = T.reshape(nr, nth)
    q_in = np.sum(hg * S['gh'][:nth] * (Taw - Tg[0, :]))     # W/m per half-pitch
    return T, q_in


def coolant_h(Tc, Pcool, A_c, Dh):
    rho = PropsSI('D', 'T', Tc, 'P', Pcool, 'Ethanol')
    mu = PropsSI('V', 'T', Tc, 'P', Pcool, 'Ethanol')
    k = PropsSI('L', 'T', Tc, 'P', Pcool, 'Ethanol')
    cp = PropsSI('C', 'T', Tc, 'P', Pcool, 'Ethanol')
    v = mdot_f / (rho * A_c)
    Re = rho * v * Dh / mu
    Pr = cp * mu / k
    f = (0.79 * np.log(Re) - 1.64)**-2
    Nu = (f / 8) * (Re - 1000) * Pr / (1 + 12.7 * np.sqrt(f / 8) * (Pr**(2 / 3) - 1))
    return Nu * k / Dh, cp, f, rho, v


times_out = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]


def run_case(L_e, label, dt=0.05, t_end=5.0, t_ramp=0.3):
    Taw, wet, x_dry = layer_temperatures(L_e)
    d_st = np.array([ch_d_at(z) for z in z_st])
    secs = [build_sector(R, d) for R, d in zip(R_st, d_st)]
    T = [np.full(nr * nth, 293.15) for _ in z_st]
    Twg = np.full(len(z_st), 293.15)
    order_c = np.argsort(z_st)          # coolant runs from the exit (z = 0) upward
    dz = np.gradient(z_st)
    snaps, hist = {}, []
    vmax = 0.0
    t = 0.0
    nsteps = int(round(t_end / dt))
    for n in range(nsteps + 1):
        ramp = min(t / t_ramp, 1.0) if t > 0 else 0.0
        Tc, Pcool = 298.15, 75e5
        Tcs, Twc_s, Pcs, qs = np.zeros(len(z_st)), np.zeros(len(z_st)), np.zeros(len(z_st)), np.zeros(len(z_st))
        for i in order_c:
            R = R_st[i]
            d_i = d_st[i]
            hc, cp, f, rho, v = coolant_h(Tc, Pcool, n_ch * np.pi / 4 * d_i**2, d_i)
            hg = bartz(i, Twg[i]) * ramp**0.8
            Taw_i = 293.15 + (Taw[i] - 293.15) * (1 if ramp > 0 else 0)
            Tn, q_in = solve_sector(secs[i], T[i], hg, Taw_i, hc, Tc, dt if n > 0 else None)
            if n == 0:
                Tn = np.full(nr * nth, 293.15); q_in = 0.0
            T[i] = Tn
            Tg = Tn.reshape(nr, nth)
            Twg[i] = Tg[0, :].max()
            Twc_s[i] = Tn[secs[i]['ring']].max()   # hottest solid cell touching the channel
            # heat into the coolant over this station: whole circumference
            Q = q_in * 2 * n_ch * dz[i] if n > 0 else 0.0
            qs[i] = q_in / ((R) * np.pi / n_ch) if n > 0 else 0.0
            Tcs[i], Pcs[i] = Tc, Pcool
            Tc += Q / (mdot_f * cp)
            Pcool -= f * dz[i] / d_i * 0.5 * rho * v**2
            vmax = max(vmax, v)
        # store
        prof = np.array([Tn_.reshape(nr, nth).mean(axis=1) for Tn_ in T])      # (nz, nr) circumferential mean
        for to in times_out:
            if abs(t - to) < dt / 2:
                snaps[to] = dict(Twg=Twg.copy(), Twc=Twc_s.copy(), Tcool=Tcs.copy(), prof=prof.copy(), q=qs.copy(), P=Pcs.copy())
        i_t = np.argmin(np.abs(z_st - z_t))
        hist.append((t, Twg.max(), Twg[i_t], Tcs[np.argmax(z_st)], Twc_s.max()))
        t += dt
    s = snaps[5.0]
    print(f'[{label}] liquid film dries at x = {x_dry if x_dry is not None else float("nan"):.0f} mm | '
          f'steady: max hot wall {s["Twg"].max():.0f} K at z = {z_st[np.argmax(s["Twg"])]*1e3:.0f} mm, '
          f'max coolant-side wall {s["Twc"].max():.0f} K, coolant out {s["Tcool"].max():.0f} K, '
          f'dP {(75e5 - s["P"][np.argmax(z_st)])/1e5:.1f} bar, v_max {vmax:.1f} m/s, heat load {np.sum(s["q"]*2*np.pi*R_st*np.gradient(z_st))/1e3:.0f} kW')
    h = np.array(hist)
    t95 = h[np.argmax(h[:, 1] >= 293.15 + 0.95 * (h[-1, 1] - 293.15)), 0]
    print(f'           hot wall reaches 95 % of steady rise at t = {t95:.2f} s')
    return dict(Taw=Taw, snaps=snaps, hist=h, x_dry=x_dry, wet=wet)


if __name__ == '__main__':
    cases = [(None, 'No film credit'), (25 * mm, 'Film, L_e 25 mm'), (50 * mm, 'Film, L_e 50 mm'), (100 * mm, 'Film, L_e 100 mm')]
    print(f'channel steps: 1.2 mm below z = {z_dm*1e3:.1f} mm, 1.0 mm to z = {z_cm*1e3:.1f} mm, 1.3 mm above (throat z = {z_t*1e3:.1f} mm)')
    results = [run_case(L, lab) for L, lab in cases]
    # ------------------------------------------------ tables for the tab (°C)
    C = lambda K: np.round(np.asarray(K) - 273.15, 1)
    zt = [round(z * 1e3, 2) for z in z_st]
    dgrid = [round((i + 0.5) * dr * 1e3, 3) for i in range(nr)]
    tables = {
        'Rgas': {'axes': [zt], 'values': [round(r * 1e3, 3) for r in R_st], 'units': ['length (mm)', 'length (mm)']},
        'Tcore': {'axes': [zt], 'values': C(T0_core / eta_cstar**2).tolist(), 'units': ['length (mm)', 'temperature (°C)']},
        'Fevap': {'axes': [zt], 'values': np.round([c[5] for c in core], 3).tolist(), 'units': ['length (mm)', None]},
    }
    tables['Taw'] = {'axes': [[0, 3], zt], 'values': [C(r['Taw']).tolist() for r in results],
                     'units': [None, 'length (mm)', 'temperature (°C)']}
    for key in ('Twg', 'Twc', 'Tcool'):
        tables[key] = {'axes': [[0, 3], times_out, zt],
                       'values': [[C(r['snaps'][t][key]).tolist() for t in times_out] for r in results],
                       'units': [None, 'time (s)', 'length (mm)', 'temperature (°C)']}
    tables['Twall'] = {'axes': [[0, 3], times_out, zt, dgrid],
                       'values': [[C(r['snaps'][t]['prof']).tolist() for t in times_out] for r in results],
                       'units': [None, 'time (s)', 'length (mm)', 'length (mm)', 'temperature (°C)']}
    th = np.linspace(0, 5, 51)
    tables['PeakT'] = {'axes': [[0, 3], [0, 5]], 'values': [C(np.interp(th, r['hist'][:, 0], r['hist'][:, 1])).tolist() for r in results],
                       'units': [None, 'time (s)', 'temperature (°C)']}
    tables['CoolOut'] = {'axes': [[0, 3], [0, 5]], 'values': [C(np.interp(th, r['hist'][:, 0], r['hist'][:, 3])).tolist() for r in results],
                         'units': [None, 'time (s)', 'temperature (°C)']}
    tables['TwcMax'] = {'axes': [[0, 3], [0, 5]], 'values': [C(np.interp(th, r['hist'][:, 0], r['hist'][:, 4])).tolist() for r in results],
                        'units': [None, 'time (s)', 'temperature (°C)']}
    tables['Qload'] = {'axes': [[0, 3]], 'values': [round(float(np.sum(r['snaps'][5.0]['q'] * 2 * np.pi * R_st * np.gradient(z_st))) / 1e3, 1) for r in results],
                       'units': [None, 'power (kW)']}
    tables['Xdry'] = {'axes': [[0, 3]], 'values': [round(r['x_dry'], 1) if r['x_dry'] else 0 for r in results],
                      'units': [None, 'length (mm)']}
    json.dump(tables, open('temperature_tables.json', 'w'))
    print('wrote temperature_tables.json; z_t =', round(z_t * 1e3, 1), 'mm; z_f =', round(z_f * 1e3, 1), 'mm')
