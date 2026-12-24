"""Ignition / flame-holding analysis for NOELLE v2 (ethanol 92/8 + N2O, Pc 15 bar).
Mechanism: San Diego 2016 + nitrogen chemistry (repo file sandiego2016_plus_N_CK.cti,
converted to YAML). Outputs ign_results.json and ign_tables.json."""
import json, warnings
import numpy as np
import cantera as ct
from CoolProp.CoolProp import PropsSI
warnings.filterwarnings('ignore')
ct.suppress_thermo_warnings()
MECH = 'sandiego2016_plus_N_CK.yaml'
W_ETH = 0.92
OF_ST = 5.28  # stoichiometric O/F for the 92/8 fuel

def mix(phi):
    """Mole fractions of gaseous fuel (ethanol + water) and N2O for equivalence ratio phi."""
    of = OF_ST / phi
    n_eth = W_ETH / 46.068
    n_w = (1 - W_ETH) / 18.015
    n_ox = of / 44.013
    return {'C2H5OH': n_eth, 'H2O': n_w, 'N2O': n_ox}

def ign_delay(T0, P, X, tmax=0.5):
    g = ct.Solution(MECH)
    g.TPX = T0, P, X
    r = ct.IdealGasConstPressureReactor(g, energy='on')
    net = ct.ReactorNet([r])
    t, T_prev, dTmax, t_ign = 0.0, T0, 0.0, None
    while t < tmax:
        t = net.step()
        T = r.T
        if T > T0 + 400 and t_ign is None:
            t_ign = t
            break
    return t_ign

res = {}
# 1. Autoignition delay of the gaseous premixed mixture
Ts = [800, 900, 1000, 1100, 1200, 1400, 1600, 1800]
for P_bar in (1.0, 15.0):
    for phi in (0.75, 1.0, 1.5):
        key = f'tau_ign_P{P_bar:g}_phi{phi:g}'
        res[key] = [ign_delay(T, P_bar * 1e5, mix(phi), tmax=(2.0 if T < 1000 else 0.2)) for T in Ts]
        print(key, ['%.3g' % v if v else None for v in res[key]])
res['Ts'] = Ts

# 2. Pure N2O thermal decomposition delay (manifold / dribble hazard)
Tn = [800, 900, 1000, 1100, 1200, 1400]
for P_bar in (15.0, 58.0):
    key = f'tau_dec_P{P_bar:g}'
    res[key] = [ign_delay(T, P_bar * 1e5, {'N2O': 1.0}, tmax=5.0) for T in Tn]
    print(key, ['%.3g' % v if v else None for v in res[key]])
res['Tn'] = Tn

# 3. Perfectly-stirred reactor (recirculation zone) blow-out residence time.
#    Feed: gaseous propellants at 300 K, with a heat sink equal to the enthalpy
#    needed to vaporise the liquids (N2O latent heat + ethanol/water latent heat),
#    so the PSR sees the real, colder, liquid-fed inflow.
h_lat_n2o = PropsSI('H', 'T', 293.15, 'Q', 1, 'NitrousOxide') - PropsSI('H', 'T', 293.15, 'Q', 0, 'NitrousOxide')
h_lat_eth = PropsSI('H', 'T', 351.0, 'Q', 1, 'Ethanol') - PropsSI('H', 'T', 351.0, 'Q', 0, 'Ethanol')
h_lat_w = 2.26e6

def psr_T(tau, P, phi, dh_loss):
    """Steady PSR temperature (or None if blown out) for residence time tau."""
    gin = ct.Solution(MECH)
    gin.TPX = 300.0, P, mix(phi)
    gb = ct.Solution(MECH)
    gb.TPX = 300.0, P, mix(phi)
    gb.equilibrate('HP')
    inlet = ct.Reservoir(gin)
    exhaust = ct.Reservoir(gin)
    env = ct.Reservoir(gin)
    r = ct.IdealGasReactor(gb, energy='on', volume=1e-6)
    mdot = r.mass / tau
    mfc = ct.MassFlowController(inlet, r, mdot=mdot)
    ct.PressureController(r, exhaust, primary=mfc, K=1e-5)
    w = ct.Wall(r, env, A=1.0)
    w.heat_flux = mdot * dh_loss  # W (A = 1 m2): enthalpy sink for vaporisation
    net = ct.ReactorNet([r])
    try:
        net.advance(40 * tau)
    except Exception:
        return None
    return r.T if r.T > 1200 else None

def blowout(P, phi, dh_loss):
    lo, hi = 1e-7, 1e-2   # s
    if psr_T(hi, P, phi, dh_loss) is None:
        return None
    for _ in range(26):
        mid = np.sqrt(lo * hi)
        if psr_T(mid, P, phi, dh_loss) is None:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.08:
            break
    return hi

phis = [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5]
for P_bar in (3.0, 15.0):
    for label, use_loss in (('gas', False), ('liquid', True)):
        out = []
        for phi in phis:
            of = OF_ST / phi
            dh = (of * h_lat_n2o + W_ETH * h_lat_eth + (1 - W_ETH) * h_lat_w) / (1 + of) if use_loss else 0.0
            out.append(blowout(P_bar * 1e5, phi, dh))
        res[f'tau_bo_P{P_bar:g}_{label}'] = out
        print(f'blowout P={P_bar} {label}', ['%.3g' % v if v else None for v in out])
res['phis'] = phis
res['h_lat'] = dict(n2o=h_lat_n2o, eth=h_lat_eth)

# 4. Droplet evaporation (d^2 law, Spalding transfer number, film properties)
rho_l = 740.0
cp_l = 3000.0
L_v = h_lat_eth
T_boil15 = PropsSI('T', 'P', 15e5, 'Q', 0, 'Ethanol')
T_boil1 = PropsSI('T', 'P', 1e5, 'Q', 0, 'Ethanol')
def evap_K(T_gas, P, T_s):
    g = ct.Solution(MECH)
    T_f = T_s + (T_gas - T_s) / 3   # 1/3 rule film temperature
    g.TPX = T_f, P, {'N2': 0.5, 'CO2': 0.15, 'H2O': 0.25, 'CO': 0.1}
    g.transport_model = 'mixture-averaged'
    k_g, cp_g = g.thermal_conductivity, g.cp_mass
    B = cp_g * (T_gas - T_s) / L_v
    return 8 * k_g / (rho_l * cp_g) * np.log(1 + B)
diam = [10e-6, 24e-6, 50e-6, 75e-6, 100e-6]
for lab, Tg, P, Ts_ in (('hot15', 2800.0, 15e5, T_boil15 - 10), ('cold1', 600.0, 1e5, T_boil1 - 10),
                        ('torch3', 2000.0, 3e5, PropsSI('T', 'P', 3e5, 'Q', 0, 'Ethanol') - 10)):
    K = evap_K(Tg, P, Ts_)
    res[f'evap_{lab}'] = [d**2 / K for d in diam]
    res[f'K_{lab}'] = K
    print('evap', lab, 'K=%.3g mm2/s' % (K * 1e6), ['%.3g ms' % (d**2 / K * 1e3) for d in diam])
res['diam'] = diam

# 5. Flow / residence times in the chamber
gc = ct.Solution(MECH)
gc.TPX = 300, 15e5, mix(1.5)
gc.equilibrate('HP')
mdot = 1.601
Dc, Dt, L_cyl = 0.108, 0.044, 0.200
A_c = np.pi / 4 * Dc**2
rho_c = 15e5 * 24.3 / (8314.46 * 2880)
u_c = mdot / (rho_c * A_c)
V_ch = 1.37 * np.pi / 4 * Dt**2  # L* x At
tau_ch = V_ch * rho_c / mdot
# recirculation zone between elements: ~element pitch deep, return velocity ~0.3 u
L_rz = 0.026
tau_rz = L_rz / (0.3 * u_c)
res.update(dict(u_chamber=u_c, tau_chamber=tau_ch, tau_rz=tau_rz, V_chamber=V_ch, rho_c=rho_c))
print(f'chamber gas u = {u_c:.0f} m/s, residence {tau_ch*1e3:.2f} ms, recirculation-zone tau ~ {tau_rz*1e3:.2f} ms')

# 6. Start-up: hard-start limit from accumulated propellant
#    Constant-volume burn of accumulated mass in the chamber volume (nozzle relief ignored -> upper bound)
gv = ct.Solution(MECH)
gv.TPX = 300, 1e5, mix(1.5)
gv.equilibrate('UV')
R_sp = 8314.46 / gv.mean_molecular_weight
T_uv = gv.T
P_proof = 23e5
m_acc_lim = (P_proof - 1e5) * V_ch / (R_sp * 2900.0)
m_acc_lim_nom = (1.2 * 15e5 - 15e5) * V_ch / (R_sp * 2900.0)
res.update(dict(m_acc_proof=m_acc_lim, T_uv=T_uv))
print(f'hard start: accumulated mass that alone reaches proof (23 bar) {m_acc_lim*1e3:.1f} g '
      f'= {m_acc_lim/mdot*1e3:.1f} ms of full flow')
# jacket priming time
V_jacket = 40 * 1.2e-3 * 1.2e-3 * 0.37 + 15e-6  # channels + annuli/galleries (estimate)
t_prime = V_jacket * 740 / (0.354)
res.update(dict(V_jacket=V_jacket, t_prime=t_prime))
print(f'fuel jacket + galleries ~{V_jacket*1e6:.0f} mL -> priming time at full flow ~{t_prime*1e3:.0f} ms')

# 7. Self-sustaining check: Damkohler numbers at nominal conditions
tau_bo_nom = res['tau_bo_P15_liquid'][phis.index(1.5)]
res['Da_rz'] = tau_rz / tau_bo_nom
print(f'Da (recirculation zone) = tau_rz / tau_blowout = {res["Da_rz"]:.0f}')
json.dump(res, open('ign_results.json', 'w'), indent=1)
