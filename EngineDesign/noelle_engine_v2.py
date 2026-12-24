"""
NOELLE v2 - Nitrous-Oxide / EthanoL Liquid Engine, flight-oriented re-design.

Re-derives the engine of Ceotto & Tavares (2020) from first principles and
applies the corrections found during review (see README.md in this folder):

  1. Thermochemistry: shifting-equilibrium performance with Cantera (GRI-3.0
     product set), reactants at injection state (ethanol 92 %wt + water 8 %wt,
     heated by the cooling jacket; saturated liquid N2O at tank temperature).
  2. Film cooling reduced from 33 % to 15 % of the fuel, so the core is no longer
     burning almost stoichiometrically (core O/F 5.26 -> 4.13).
  3. N2O injector re-sized with the Dyer et al. (2007) NHNE model; the 10 x 1.5 mm
     orifices of the original design pass only ~0.6 kg/s, not 1.10 kg/s.
  4. Ethanol injection split into 7 pressure-swirl elements (instead of one
     central element) for mixing across the 106 mm chamber.
  5. Regenerative cooling sized with Bartz + Gnielinski, wall temperatures and
     coolant pressure drop checked.
  6. Helmholtz cavities re-tuned for the (cooler) gas that actually fills them.
  7. Structural sizing of liner, jacket, flange bolts.

Run:  python3 noelle_engine_v2.py      (needs numpy, scipy, cantera, CoolProp)
"""
import numpy as np
import cantera as ct
from CoolProp.CoolProp import PropsSI
from scipy.optimize import brentq

g0 = 9.80665
R_u = 8314.462

# ----------------------------------------------------------------------------
# 0. Requirements (unchanged from the thesis)
# ----------------------------------------------------------------------------
F_nom = 3000.0          # N, sea-level thrust
t_burn = 5.0            # s
Pc = 15e5               # Pa
Pa = 1.01325e5          # Pa
T_tank_ox = 298.15      # K
w_eth = 0.92            # ethanol mass fraction in fuel (rest water)
T_fuel_inj = 370.0      # K after cooling jacket (re-checked in section 5)
OF_global = 3.52        # thesis value (phi = 1.5 on 92/8 fuel)
film_frac = 0.15        # fraction of fuel used as wall film (thesis: 0.33)
eta_cstar = 0.93        # c* efficiency expected for a small swirl/jet injector
eps_cr = 6.0            # contraction ratio (kept)
half_angle_div = 15.0   # deg, conical divergent (easy to machine / print)
lam_div = 0.5 * (1 + np.cos(np.radians(half_angle_div)))


# ----------------------------------------------------------------------------
# 1. Thermochemistry
# ----------------------------------------------------------------------------
def reactant_enthalpy(OF, T_fuel=T_fuel_inj):
    """Specific enthalpy [J/kg] of the propellant mix at injection,
    referenced to elements at 298.15 K (same reference as Cantera)."""
    M_eth, M_w, M_n2o = 46.068, 18.015, 44.013
    # formation enthalpies, liquid, J/kg
    hf_eth = -277.0e6 / M_eth
    hf_w = -285.83e6 / M_w
    hf_n2o_gas = 82.05e6 / M_n2o
    # sensible heat of fuel from 298 K to T_fuel at 65 bar (CoolProp)
    p_f = 65e5
    dh_eth = PropsSI('H', 'T', T_fuel, 'P', p_f, 'Ethanol') - PropsSI('H', 'T', 298.15, 'P', p_f, 'Ethanol')
    dh_w = PropsSI('H', 'T', T_fuel, 'P', p_f, 'Water') - PropsSI('H', 'T', 298.15, 'P', p_f, 'Water')
    h_fuel = w_eth * (hf_eth + dh_eth) + (1 - w_eth) * (hf_w + dh_w)
    # saturated liquid N2O at tank temperature: subtract real enthalpy of
    # vaporisation relative to the (near) ideal gas at 298 K
    h_l = PropsSI('H', 'T', T_tank_ox, 'Q', 0, 'NitrousOxide')
    h_ig = PropsSI('H', 'T', T_tank_ox, 'P', 1e3, 'NitrousOxide')  # ~ideal gas
    h_ox = hf_n2o_gas + (h_l - h_ig)
    return (OF * h_ox + h_fuel) / (1 + OF)


def element_moles(OF):
    """Atom moles per kg of mixture."""
    M_eth, M_w, M_n2o = 46.068, 18.015, 44.013
    mf = 1 / (1 + OF)
    mo = OF / (1 + OF)
    n_eth = 1000 * mf * w_eth / M_eth
    n_w = 1000 * mf * (1 - w_eth) / M_w
    n_ox = 1000 * mo / M_n2o
    return {'C': 2 * n_eth, 'H': 6 * n_eth + 2 * n_w, 'O': n_eth + n_w + n_ox, 'N': 2 * n_ox}


def chamber_state(OF, P=Pc):
    gas = ct.Solution('gri30.yaml')
    el = element_moles(OF)
    gas.TPX = 3000, P, el
    gas.equilibrate('TP')
    gas.HP = reactant_enthalpy(OF), P
    gas.equilibrate('HP')
    return gas


def expand(gas0, P):
    """Isentropic shifting-equilibrium expansion to P; returns (gas, u)."""
    h0, s0 = gas0.h, gas0.s
    g = ct.Solution('gri30.yaml')
    g.TPX = gas0.T, gas0.P, gas0.X
    g.SP = s0, P
    g.equilibrate('SP')
    u = np.sqrt(max(2 * (h0 - g.h), 0.0))
    return g, u


def performance(OF, eps=None, pe=None):
    gc = chamber_state(OF)
    # throat: maximise mass flux
    G = lambda p: -(lambda gu: gu[0].density * gu[1])(expand(gc, p))
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(G, bounds=(0.4 * Pc, 0.7 * Pc), method='bounded')
    pt = res.x
    gt, ut = expand(gc, pt)
    Gt = gt.density * ut
    cstar = Pc / Gt
    if pe is None:
        # find pe giving the area ratio eps
        f = lambda p: Gt / (lambda gu: gu[0].density * gu[1])(expand(gc, p)) - eps
        pe = brentq(f, 0.05e5, 0.99 * pt)
    ge, ue = expand(gc, pe)
    eps = Gt / (ge.density * ue)
    cf_vac = (ue + pe * eps / Gt * 1) / cstar  # (ue + pe/(rho_e u_e)) / c*
    cf_vac = (ue / cstar) + pe * eps / Pc
    cf_sl = cf_vac - Pa * eps / Pc
    return dict(Tc=gc.T, M=gc.mean_molecular_weight, gamma=gc.cp / gc.cv, cstar=cstar,
                pt=pt, pe=pe, eps=eps, ue=ue, cf_sl=cf_sl, cf_vac=cf_vac,
                isp_sl=cstar * cf_sl / g0, isp_vac=cstar * cf_vac / g0, gas=gc, Te=ge.T)


print('=' * 78)
print('1. THERMOCHEMISTRY (shifting equilibrium, Cantera GRI-3.0 products)')
print('=' * 78)
# Optimum expansion for sea level, used to fix the nozzle
p_sl = performance(OF_global, pe=Pa)
print(f'Global O/F {OF_global}:  Tc = {p_sl["Tc"]:.0f} K, M = {p_sl["M"]:.2f}, gamma = {p_sl["gamma"]:.3f}, '
      f'c* = {p_sl["cstar"]:.0f} m/s, eps_opt(SL) = {p_sl["eps"]:.2f}')
OF_core = OF_global / (1 - film_frac)
OF_core_thesis = OF_global / (1 - 0.333)
for lab, of in [('core (15 % film, v2)', OF_core), ('core (33 % film, thesis)', OF_core_thesis), ('stoichiometric', 5.28)]:
    gc = chamber_state(of)
    print(f'  {lab:28s} O/F = {of:4.2f}  ->  Tc = {gc.T:6.0f} K')

# Nozzle: choose eps slightly above SL optimum -> better average along the
# trajectory of a sounding rocket (ambient pressure falls during the burn);
# check separation at sea level with Summerfield criterion pe > 0.35-0.4 pa.
eps_design = 3.5
perf = performance(OF_global, eps=eps_design)
print(f'Nozzle eps = {eps_design}: pe = {perf["pe"]/1e5:.3f} bar (Summerfield limit ~{0.4*Pa/1e5:.2f} bar -> attached), '
      f'Cf_SL = {perf["cf_sl"]:.3f}, Cf_vac = {perf["cf_vac"]:.3f}')
print(f'  ideal Isp_SL = {perf["isp_sl"]:.1f} s, Isp_vac = {perf["isp_vac"]:.1f} s')

# Real performance: c* efficiency (mixing, film) and divergence loss
cstar_real = eta_cstar * perf['cstar']
cf_sl_real = lam_div * (perf['cf_sl'] + Pa * eps_design / Pc) - Pa * eps_design / Pc
At = F_nom / (cf_sl_real * Pc)
mdot = Pc * At / cstar_real
Dt = np.sqrt(4 * At / np.pi)
De = Dt * np.sqrt(eps_design)
Dc = Dt * np.sqrt(eps_cr)
mdot_ox = mdot * OF_global / (1 + OF_global)
mdot_f = mdot - mdot_ox
mdot_f_core = mdot_f * (1 - film_frac)
mdot_f_film = mdot_f * film_frac
isp_real = F_nom / (mdot * g0)
print(f'Real: c* = {cstar_real:.0f} m/s, Cf_SL = {cf_sl_real:.3f}, Isp_SL = {isp_real:.1f} s')
print(f'  At = {At*1e6:.0f} mm^2,  Dt = {Dt*1e3:.1f} mm,  De = {De*1e3:.1f} mm,  Dc = {Dc*1e3:.1f} mm')
print(f'  mdot = {mdot:.3f} kg/s  (ox {mdot_ox:.3f}, fuel {mdot_f:.3f} = core {mdot_f_core:.3f} + film {mdot_f_film:.3f})')
print(f'  Propellant for {t_burn:.0f} s: N2O {mdot_ox*t_burn:.2f} kg, fuel {mdot_f*t_burn:.2f} kg; '
      f'total impulse {F_nom*t_burn/1e3:.1f} kN.s')

# Chamber length from L*
Lstar = 1.25  # m, typical for N2O/ethanol at this scale
Vc_req = Lstar * At
Rc, Rt = Dc / 2, Dt / 2
conv_half = np.radians(30)
L_conv = (Rc - Rt) / np.tan(conv_half)
V_conv = np.pi / 3 * L_conv * (Rc**2 + Rc * Rt + Rt**2)
L_cyl = (Vc_req - V_conv) / (np.pi * Rc**2)
print(f'L* = {Lstar} m -> cylinder length {L_cyl*1e3:.0f} mm + convergent {L_conv*1e3:.0f} mm (30 deg half-angle)')
L_cyl = 0.200  # keep thesis' 200 mm (droplet life 91.5 mm @ SMD 40 um; v2 SMD smaller)
Lstar_real = (np.pi * Rc**2 * L_cyl + V_conv) / At
print(f'  chosen cylinder 200 mm -> L* = {Lstar_real:.2f} m, residence ~ {(np.pi*Rc**2*L_cyl+V_conv)*perf["gas"].density/mdot*1e3:.2f} ms')

# ----------------------------------------------------------------------------
# 2. N2O injector  (Dyer et al. 2007 NHNE model)
# ----------------------------------------------------------------------------
print('=' * 78)
print('2. N2O INJECTOR (Dyer NHNE)')
print('=' * 78)


def dyer_flux(P1, T1, P2, Cd):
    """Mass flux [kg/s/m^2] through a plain orifice, upstream state (P1,T1)."""
    Pv = PropsSI('P', 'T', T1, 'Q', 0, 'NitrousOxide')
    if P1 <= Pv * 1.0005:
        rho1 = PropsSI('D', 'T', T1, 'Q', 0, 'NitrousOxide')
        h1 = PropsSI('H', 'T', T1, 'Q', 0, 'NitrousOxide')
        s1 = PropsSI('S', 'T', T1, 'Q', 0, 'NitrousOxide')
        P1 = Pv
    else:
        rho1 = PropsSI('D', 'T', T1, 'P', P1, 'NitrousOxide')
        h1 = PropsSI('H', 'T', T1, 'P', P1, 'NitrousOxide')
        s1 = PropsSI('S', 'T', T1, 'P', P1, 'NitrousOxide')
    G_spi = np.sqrt(2 * rho1 * (P1 - P2))
    h2 = PropsSI('H', 'P', P2, 'S', s1, 'NitrousOxide')
    rho2 = PropsSI('D', 'P', P2, 'S', s1, 'NitrousOxide')
    G_hem = rho2 * np.sqrt(2 * (h1 - h2))
    k = np.sqrt((P1 - P2) / max(Pv - P2, 1.0))
    G = Cd * (k / (1 + k) * G_spi + 1 / (1 + k) * G_hem)
    return G, Cd * G_spi, Cd * G_hem, k


Cd_ox = 0.66
# a) the thesis design: 10 x 1.5 mm, P1 = tank pressure (no feed losses)
Pv25 = PropsSI('P', 'T', T_tank_ox, 'Q', 0, 'NitrousOxide')
G, Gs, Gh, k = dyer_flux(Pv25, T_tank_ox, Pc, Cd_ox)
A_th = 10 * np.pi / 4 * 1.5e-3**2
print(f'Thesis 10 x 1.5 mm, P1 = Psat(25 C) = {Pv25/1e5:.1f} bar: Dyer {G*A_th:.3f} kg/s '
      f'(SPI {Gs*A_th:.3f}, HEM {Gh*A_th:.3f})  vs required 1.099 kg/s  -> UNDER-SIZED')
# b) v2: N2O tank is SUPERCHARGED with N2 to 60 bar while the liquid is held at
#    <= 20 C (Pv = 50.5 bar). The liquid reaching the injector is then subcooled
#    (~58 bar after 2 bar feed loss), so it cannot flash in the feed line and the
#    flow no longer drifts with the tank temperature during the burn.
T_inj_design = 293.15
P1_design = 58e5
G_d, _, _, _ = dyer_flux(P1_design, T_inj_design, Pc, Cd_ox)
A_ox = mdot_ox / G_d
d_ox = 1.2e-3
n_ox_req = A_ox / (np.pi / 4 * d_ox**2)
print(f'v2 design point: N2O at injector {T_inj_design-273.15:.0f} C, {P1_design/1e5:.1f} bar (subcooled), '
      f'G = {G_d:.0f} kg/s/m2 -> A_ox = {A_ox*1e6:.1f} mm^2')
n_ox = 42
d_ox = np.sqrt(4 * A_ox / (n_ox * np.pi))
print(f'  -> {n_ox} orifices of {d_ox*1e3:.2f} mm (6 per swirl element), L/D = 6 (long, for Cd ~ 0.66 per Dyer)')
dP_ox = P1_design - Pc
print(f'  injector dP = {dP_ox/1e5:.1f} bar = {dP_ox/Pc*100:.0f} % of Pc (>20 % -> feed-coupled stability margin)')
# Off-nominal: start of burn (25 C) mass flow with the chosen holes
d_ox_use = round(d_ox * 2e4) / 2e4  # nearest 0.05 mm drill
A_use = n_ox * np.pi / 4 * d_ox_use**2
for T, P1 in ((298.15, PropsSI('P', 'T', 298.15, 'Q', 0, 'NitrousOxide')), (293.15, 58e5), (288.15, 58e5), (293.15, 55e5)):
    print(f'  T_ox = {T-273.15:4.0f} C, P1 = {P1/1e5:5.1f} bar -> mdot_ox = {dyer_flux(P1, T, Pc, Cd_ox)[0]*A_use:.3f} kg/s')
print('  (first line = un-supercharged 25 C tank, for comparison)')

# ----------------------------------------------------------------------------
# 3. Ethanol pressure-swirl elements (Giffen-Muraszew / Xue inviscid theory,
#    calibrated with the thesis VOF result: cone half-angle x 0.75)
# ----------------------------------------------------------------------------
print('=' * 78)
print('3. ETHANOL PRESSURE-SWIRL ELEMENTS')
print('=' * 78)
rho_f = PropsSI('D', 'T', T_fuel_inj, 'P', 62e5, 'Ethanol') * w_eth + 0 * 0  # approx
rho_f = 1 / (w_eth / PropsSI('D', 'T', T_fuel_inj, 'P', 62e5, 'Ethanol') + (1 - w_eth) / PropsSI('D', 'T', T_fuel_inj, 'P', 62e5, 'Water'))
mu_f = PropsSI('V', 'T', T_fuel_inj, 'P', 62e5, 'Ethanol')
sigma_f = 0.0155  # N/m, ethanol at ~370 K
n_el = 7
m_el = mdot_f_core / n_el


def swirl(Ainv):
    """Inviscid: filling coefficient phi from geometric constant A."""
    f = lambda phi: (1 - phi) * np.sqrt(2) / (phi * np.sqrt(phi)) - Ainv
    phi = brentq(f, 0.01, 0.999)
    Cd = phi * np.sqrt(phi / (2 - phi))
    # cone half angle (Giffen-Muraszew)
    sin_a = 2 * np.sqrt(2) * (1 - phi) / ((1 + np.sqrt(1 - phi)) * np.sqrt(2 - phi))
    alpha = np.degrees(np.arcsin(min(sin_a, 1)))
    return phi, Cd, alpha


dP_f = 45e5           # Pa across element (thesis: 47 bar)
n_p = 3               # tangential ports
ratio_s = 2.5         # swirl chamber D / orifice D
d_p = 0.9e-3          # tangential port diameter
# solve orifice diameter for the required flow
def flow_err(d_o):
    rs = ratio_s * d_o / 2
    R_arm = rs - d_p / 2
    Ainv = R_arm * (d_o / 2) / (n_p * (d_p / 2)**2)
    phi, Cd, alpha = swirl(Ainv)
    return Cd * np.pi / 4 * d_o**2 * np.sqrt(2 * rho_f * dP_f) - m_el


d_o = brentq(flow_err, 1.0e-3, 2.4e-3)
rs = ratio_s * d_o / 2
Ainv = (rs - d_p / 2) * (d_o / 2) / (n_p * (d_p / 2)**2)
phi, Cd_f, alpha = swirl(Ainv)
t_film = (d_o / 2) * (1 - np.sqrt(1 - phi))
# Lefebvre SMD correlation for pressure-swirl atomisers
rho_g = perf['gas'].density
SMD = 4.52 * (sigma_f * mu_f**2 / (rho_g * dP_f**2))**0.25 * (t_film * np.cos(np.radians(alpha)))**0.25 \
    + 0.39 * (sigma_f * rho_f / (rho_g * dP_f))**0.25 * (t_film * np.cos(np.radians(alpha)))**0.75
print(f'Fuel density at {T_fuel_inj:.0f} K: {rho_f:.0f} kg/m3; {n_el} elements x {m_el*1e3:.1f} g/s, dP = {dP_f/1e5:.0f} bar')
print(f'  orifice d_o = {d_o*1e3:.2f} mm, swirl chamber D_s = {2*rs*1e3:.2f} mm, {n_p} tangential ports d_p = {d_p*1e3:.2f} mm')
print(f'  A = {Ainv:.2f}, phi = {phi:.3f}, Cd = {Cd_f:.3f}, film t = {t_film*1e6:.0f} um')
print(f'  cone half-angle inviscid {alpha:.1f} deg -> VOF-calibrated ~{0.75*alpha:.0f} deg; SMD (Lefebvre) ~{SMD*1e6:.0f} um')
print('  Elements: 1 on axis + 6 on a 27 mm pitch-radius ring; each ringed by 6 N2O jets angled 20 deg inward')
print('  so the jets hit the fuel sheet ~6 mm from the face (unlike jet-on-sheet impingement).')
# film-cooling: 24 x 0.5 mm holes (easy to drill) fed through ONE replaceable
# calibrated jet that takes almost all of the pressure drop -> film flow set by
# a part that can be swapped after the first hot-fire.
n_film, d_film, Cd_film = 24, 0.5e-3, 0.75
A_film = n_film * np.pi / 4 * d_film**2
dP_holes = (mdot_f_film / (Cd_film * A_film))**2 / (2 * rho_f)
d_jet = np.sqrt(4 * mdot_f_film / (Cd_film * np.sqrt(2 * rho_f * (dP_f - dP_holes))) / np.pi)
print(f'Film cooling {mdot_f_film*1e3:.0f} g/s: {n_film} holes x {d_film*1e3:.1f} mm on r = 50 mm (dP {dP_holes/1e5:.1f} bar), '
      f'fed by a replaceable jet d = {d_jet*1e3:.2f} mm')

# ----------------------------------------------------------------------------
# 4. Combustion instability: 1T mode and Helmholtz cavities
# ----------------------------------------------------------------------------
print('=' * 78)
print('4. ACOUSTICS')
print('=' * 78)
gc = perf['gas']
a_core = gc.sound_speed  # equilibrium sound speed
a_frozen = np.sqrt(gc.cp / gc.cv * R_u / gc.mean_molecular_weight * gc.T)
f1T = 1.8412 * a_frozen / (np.pi * Dc)
f1L = a_frozen / (2 * (L_cyl + L_conv / 2))
print(f'Frozen sound speed {a_frozen:.0f} m/s -> 1T = {f1T:.0f} Hz (thesis 6009 Hz), 1L ~ {f1L:.0f} Hz')
# Gas inside cavities sitting at the injector-face corner is a mix of film-cooling
# vapour and products: NASA SP-194 recommends tuning at a reduced temperature.
T_cav = 0.65 * gc.T  # ~1900 K; bracket 0.5-0.8 Tc with the cavity spread
gam_cav, M_cav = 1.22, 23.0
a_cav = np.sqrt(gam_cav * R_u / M_cav * T_cav)
print(f'Cavity gas assumed {T_cav:.0f} K (0.65 Tc) -> a = {a_cav:.0f} m/s')
w_n, h_n, l_n = 2.0e-3, 2.0e-3, 4.0e-3
A_n = w_n * h_n
a_eq = np.sqrt(A_n / np.pi)
l_eff = l_n + 2 * 8 * a_eq / (3 * np.pi)
r_cav = 4.0e-3
print(' pair  f_target   cavity length (r = 4 mm, neck 2x2x4 mm)')
for i, fac in enumerate([1.0, 1.05, 0.95, 1.10, 0.90]):
    ft = f1T * fac
    V = A_n / (l_eff * (2 * np.pi * ft / a_cav)**2)
    print(f'  {i+1}    {ft:6.0f} Hz   {V/(np.pi*r_cav**2)*1e3:5.1f} mm')
print('  (thesis tuned with 2938 K core gas -> cavities ~25 % too short if the cavity gas is cooler)')

# ----------------------------------------------------------------------------
# 5. Regenerative cooling (Bartz hot side, Gnielinski coolant side)
# ----------------------------------------------------------------------------
print('=' * 78)
print('5. REGENERATIVE COOLING')
print('=' * 78)
# contour (x from injector face, m)
r_thr_up = 1.5 * Rt   # upstream throat radius of curvature
r_thr_dn = 0.4 * Rt
L_div = (De / 2 - Rt) / np.tan(np.radians(half_angle_div))
xs = np.linspace(0, L_cyl + L_conv + L_div, 400)
def radius(x):
    if x <= L_cyl:
        return Rc
    if x <= L_cyl + L_conv:
        return Rc - (x - L_cyl) * np.tan(conv_half)
    return Rt + (x - L_cyl - L_conv) * np.tan(np.radians(half_angle_div))
rs_ = np.array([max(radius(x), Rt) for x in xs])
# hot gas properties at chamber (Cantera mixture-averaged transport)
gc.transport_model = 'mixture-averaged'
mu_g, cp_g = gc.viscosity, gc.cp_mass
gam = gc.cp / gc.cv
Pr = 4 * gam / (9 * gam - 5)
Tc0 = gc.T * 0.93**2  # account for c* efficiency on the effective temperature
def mach_from_area(ar, sup):
    f = lambda M: (1 / M) * ((2 / (gam + 1)) * (1 + (gam - 1) / 2 * M**2))**((gam + 1) / (2 * (gam - 1))) - ar
    return brentq(f, 1.0001, 6) if sup else brentq(f, 1e-4, 0.9999)
def regen(mat, k_w, t_wall, n_ch, w_ch, h_ch, h_thr=None, film=1.0, Pin=75e5, verbose=True):
    """March counter-flow from nozzle exit to injector face."""
    mdot_c = mdot_f  # all fuel through the jacket
    Tcool, Pcool = 298.15, Pin
    dx = xs[1] - xs[0]
    out = []
    for x in xs[::-1]:
        r = max(radius(x), Rt)
        M = mach_from_area((r / Rt)**2, x > L_cyl + L_conv)
        # channel depth tapers from h_ch (chamber) to h_thr (throat) -> higher coolant velocity where q peaks
        h_loc = h_ch if h_thr is None else h_thr + (h_ch - h_thr) * min(1.0, (r - Rt) / (0.5 * (Rc - Rt)))
        Taw = Tc0 * (1 + Pr**(1 / 3) * (gam - 1) / 2 * M**2) / (1 + (gam - 1) / 2 * M**2)
        pitch = 2 * np.pi * (r + t_wall + h_loc / 2) / n_ch
        rib = pitch - w_ch
        A_c = n_ch * w_ch * h_loc
        Dh = 4 * w_ch * h_loc / (2 * (w_ch + h_loc))
        rho_c = PropsSI('D', 'T', Tcool, 'P', Pcool, 'Ethanol')
        mu_c = PropsSI('V', 'T', Tcool, 'P', Pcool, 'Ethanol')
        k_c = PropsSI('L', 'T', Tcool, 'P', Pcool, 'Ethanol')
        cp_c = PropsSI('C', 'T', Tcool, 'P', Pcool, 'Ethanol')
        v_c = mdot_c / (rho_c * A_c)
        Re = rho_c * v_c * Dh / mu_c
        Prc = cp_c * mu_c / k_c
        fD = (0.79 * np.log(Re) - 1.64)**-2
        Nu = (fD / 8) * (Re - 1000) * Prc / (1 + 12.7 * np.sqrt(fD / 8) * (Prc**(2 / 3) - 1))
        hc0 = Nu * k_c / Dh
        # fin (rib) efficiency: heat enters over one pitch, leaves via channel floor + 2 rib flanks
        m_f = np.sqrt(2 * hc0 / (k_w * max(rib, 0.5e-3)))
        eta_f = np.tanh(m_f * h_loc) / (m_f * h_loc)
        hc = hc0 * (w_ch + 2 * eta_f * h_loc) / pitch
        Twg = 700.0
        for _ in range(60):
            sig = 1 / ((0.5 * Twg / Tc0 * (1 + (gam - 1) / 2 * M**2) + 0.5)**0.68 * (1 + (gam - 1) / 2 * M**2)**0.12)
            hg = (0.026 / Dt**0.2) * (mu_g**0.2 * cp_g / Pr**0.6) * (Pc / cstar_real)**0.8 \
                * (Dt / (1.5 * Rt))**0.1 * (At / (np.pi * r**2))**0.9 * sig * film
            q = (Taw - Tcool) / (1 / hg + t_wall / k_w + 1 / hc)
            Twg_new = Taw - q / hg
            if abs(Twg_new - Twg) < 0.2:
                break
            Twg = 0.5 * (Twg + Twg_new)
        Twc = Tcool + q / hc
        Tcool += q * 2 * np.pi * r * dx / (mdot_c * cp_c)
        Pcool -= fD * dx / Dh * 0.5 * rho_c * v_c**2
        out.append((x, r, M, hg, q, Twg, Twc, Tcool, Pcool, v_c))
    out = np.array(out)
    i = np.argmax(out[:, 4])
    if verbose:
        print(f'{mat}: wall {t_wall*1e3:.1f} mm, {n_ch} channels {w_ch*1e3:.1f} mm wide, {h_ch*1e3:.1f} mm deep tapering to {(h_thr or h_ch)*1e3:.1f} mm at throat, hg x {film}')
        print(f'  peak q {out[i,4]/1e6:.1f} MW/m2 at throat; max hot wall {out[:,5].max():.0f} K, '
              f'max coolant-side wall {out[:,6].max():.0f} K')
        print(f'  coolant {out[0,7]-0:.0f} -> {out[-1,7]:.0f} K, jacket dP {(Pin-out[-1,8])/1e5:.1f} bar, '
              f'v = {out[:,9].min():.1f}-{out[:,9].max():.1f} m/s, heat load {np.sum(out[:,4]*2*np.pi*out[:,1]*dx)/1e3:.0f} kW')
        Twc_max = out[:, 6].max()
        if Twc_max < 514.0:
            Psat = PropsSI('P', 'T', Twc_max, 'Q', 0, 'Ethanol')
            print(f'  ethanol Psat at hottest coolant-side wall {Psat/1e5:.1f} bar vs local coolant {out[:,8].min()/1e5:.0f} bar')
        else:
            print(f'  hottest coolant-side wall {Twc_max:.0f} K is ABOVE ethanol T_crit (514 K): supercritical/pseudo-boiling '
                  f'and coking risk at the wall; keep it below ~600 K (coking onset)')
        Tf = out[-1, 7]
        if Tf > 430:
            print(f'  WARNING fuel at injector {Tf:.0f} K: Psat {PropsSI("P","T",min(Tf,513.0),"Q",0,"Ethanol")/1e5:.0f} bar > Pc '
                  f'-> fuel flashes in the swirl elements (sized for 370 K). Redline jacket outlet ~430 K.')
    return out

print('Bartz without film-cooling credit (conservative):')
res_cu = regen('CuCrZr (C18150) liner', 320.0, 1.0e-3, 40, 1.2e-3, 1.5e-3, h_thr=0.7e-3)
res_in = regen('Inconel 718 LPBF', 18.0, 0.7e-3, 40, 1.2e-3, 1.5e-3, h_thr=0.7e-3)
print('With 15 % fuel film (hg reduced ~35 %, typical film effectiveness at this injection rate - ESTIMATE):')
res_cu_f = regen('CuCrZr (C18150) liner', 320.0, 1.0e-3, 40, 1.2e-3, 1.5e-3, h_thr=0.7e-3, film=0.65)
res = res_cu
imax = np.argmax(res[:, 4])
t_wall, h_ch, n_ch = 1.0e-3, 0.7e-3, 40
print('-> CuCrZr liner selected (IN718 hot wall exceeds ~1050 K at the throat without film credit).')
np.savetxt('regen_profile.csv', res, delimiter=',',
           header='x_m,r_m,Mach,hg_W_m2K,q_W_m2,Twg_K,Twc_K,Tcool_K,Pcool_Pa,vcool_m_s', comments='')

# ----------------------------------------------------------------------------
# 6. Structure
# ----------------------------------------------------------------------------
print('=' * 78)
print('6. STRUCTURE (proof = 1.5 x MEOP; ultimate FoS 2.0 on yield at temperature)')
print('=' * 78)
MEOP_jacket = 75e5
r_j = Rc + t_wall + h_ch
sy_316 = 170e6  # 316L yield at ~450 K
t_j = MEOP_jacket * 2.0 * r_j / sy_316
print(f'Jacket (316L, brazed closeout): t_min = {t_j*1e3:.2f} mm for {MEOP_jacket/1e5:.0f} bar -> use 5 mm')
# hot wall between ribs: plate in bending, dP = coolant - gas
dP_wall = 72e5 - 0.5 * Pc
sig_b = 0.5 * dP_wall * (2 * np.pi * (Rt + t_wall) / n_ch - 1e-3)**2 / t_wall**2
print(f'Hot wall between ribs at throat: bending {sig_b/1e6:.0f} MPa + thermal; CuCrZr yield at {res[:,5].max():.0f} K ~ 250 MPa')
E, alpha_t, nu = 115e9, 17e-6, 0.33
dT_wall = res[imax, 5] - res[imax, 6]
sig_th = E * alpha_t * dT_wall / (2 * (1 - nu))
print(f'  through-wall gradient stress (dT = {dT_wall:.0f} K): {sig_th/1e6:.0f} MPa')
# dominant term: hot liner restrained by the cool jacket (bulk mean-temperature difference)
T_jacket = 0.5 * (res[imax, 7] + 298.15)
dT_bulk = 0.5 * (res[imax, 5] + res[imax, 6]) - T_jacket
sig_restr = E * alpha_t * dT_bulk / (1 - nu)
print(f'  liner-vs-jacket restraint (dT ~ {dT_bulk:.0f} K): {sig_restr/1e6:.0f} MPa >> yield at temperature '
      f'-> hot wall yields every firing; low-cycle fatigue governs life (see Wall stress tab)')
# flange bolts: injector to chamber (v2.1: 16 x M8 A4-80 into helical inserts, 160 mm BC)
# separating load = chamber pressure to the hot-gas seal + fuel pressure on the transfer annulus
D_seal = Dc + 12e-3
r_ann_in, r_ann_out = 0.060, 0.072
F_sep_meop = 15e5 * np.pi / 4 * D_seal**2 + 85e5 * np.pi * (r_ann_out**2 - r_ann_in**2)
n_b, As_M8 = 16, 36.6e-6
F_clamp = n_b * 22.0 / (0.2 * 0.008)   # T = K F d, 22 N.m, K = 0.2
print(f'Injector flange: separating force at MEOP {F_sep_meop/1e3:.1f} kN (chamber + fuel annulus), '
      f'{n_b} x M8 A4-80 clamp ~{F_clamp/1e3:.0f} kN -> margin {F_clamp/F_sep_meop:.1f}')
print('done.')
