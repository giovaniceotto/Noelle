import json, numpy as np
from CoolProp.CoolProp import PropsSI
d = json.load(open('temperature_tables.json'))
zT = np.array(d['Twg']['axes'][2])          # mm, 0 = exit
zs = np.linspace(0, 340, 171)
I = lambda v: np.interp(zs, zT, np.asarray(v))
K = lambda c: np.asarray(c) + 273.15
case = {0: 0, 1: 2}                           # film slider 0 = no credit, 1 = best estimate (L_e 50 mm)
prof = {}
for f, c in case.items():
    prof[f] = [I(K(d[k]['values'][c][-1])) for k in ('Twg', 'Twc', 'Tcool')]
R = I(d['Rgas']['values'])                    # mm
rt = R.min(); gam = 1.235; Pc = 15.0
# gas static pressure from area ratio
from scipy.optimize import brentq
zt = zs[np.argmin(R)]
def M_of(ar, sup):
    f = lambda M: (1/M)*((2/(gam+1))*(1+(gam-1)/2*M**2))**((gam+1)/(2*(gam-1))) - ar
    return brentq(f, 1.0001, 6) if sup else brentq(f, 1e-4, 0.9999)
M = np.array([1.0 if abs(r-rt) < 1e-6 else M_of((r/rt)**2, z < zt) for r, z in zip(R, zs)])
pg = Pc*(1+(gam-1)/2*M**2)**(-gam/(gam-1))
# channel diameter (as chamber.part): 1.2 below z_dm, 1.0 to z_cm, 1.3 above
z_dm, z_cm = 42.0, 109.0
chd = np.where(zs < z_dm, 1.2, np.where(zs <= z_cm, 1.0, 1.3))
# coolant pressure drop, counter-flow from exit, all fuel 0.354 kg/s, 40 channels, no-film coolant T
mdot, n = 0.354, 40
P = 75e5; drop = np.zeros_like(zs)
Tc0 = prof[0][2]
for i in range(len(zs)):
    if i > 0:
        dzm = (zs[i]-zs[i-1])*1e-3
        dch = chd[i]*1e-3
        T = min(Tc0[i], 500.0)
        rho = PropsSI('D', 'T', T, 'P', P, 'Ethanol'); mu = PropsSI('V', 'T', T, 'P', P, 'Ethanol')
        v = mdot/(rho*n*np.pi/4*dch**2); Re = rho*v*dch/mu
        f = (0.79*np.log(Re)-1.64)**-2
        P -= f*dzm/dch*0.5*rho*v**2
    drop[i] = (P-75e5)/1e5
print('jacket dP', -drop[-1].round(2), 'bar')
rd = lambda v, nn=4: [float(f'{x:.{nn}g}') for x in v]
ax = [[0, 340]]
T = {'PG': {'axes': ax, 'values': rd(pg), 'units': ['length (mm)', 'pressure (bar)']},
     'DROP': {'axes': ax, 'values': rd(drop), 'units': ['length (mm)', 'pressure (bar)']},
     'RW': {'axes': ax, 'values': rd(R), 'units': ['length (mm)', 'length (mm)']},
     'CHD': {'axes': ax, 'values': rd(chd), 'units': ['length (mm)', 'length (mm)']}}
for f in (0, 1):
    for nm, v in zip(('TWG', 'TWC', 'TC'), prof[f]):
        T[f'{nm}{f}'] = {'axes': ax, 'values': rd(v), 'units': ['length (mm)', None]}
T['SY'] = {'axes': [[293, 473, 573, 673, 773, 873, 973, 1073]], 'values': [300, 270, 255, 235, 205, 160, 110, 60], 'units': [None, 'stress (MPa)']}
T['EM'] = {'axes': [[293, 573, 773, 973]], 'values': [128, 118, 110, 100], 'units': [None, 'stress (GPa)']}
Su, E, D = 300., 115e3, 0.92
def N_of(de):
    f = lambda N: 3.5*Su/E*N**-0.12 + D**0.6*N**-0.6 - de
    lo, hi = 1.0, 1e9
    for _ in range(200):
        mid = np.sqrt(lo*hi); (lo, hi) = (mid, hi) if f(mid) > 0 else (lo, mid)
    return lo
des = np.linspace(0.0005, 0.03, 60)
life = [min(N_of(2*x), N_of(x)/20) for x in des]
T['LIFE'] = {'axes': [[float(des[0]), float(des[-1])]], 'values': rd(np.log10(life)), 'units': [None, None]}
json.dump(T, open('wall_tables.json', 'w'))
# summary (same formulas as the tab), run at 75 bar
cm, tj_ = 1.75, 3.0 + 0.75
for f in (0, 1):
    twg, twc, tc = prof[f]
    tw = cm - chd/2; tj = tj_ - chd/2
    al, nu = 17e-6, 0.33
    tl = (twg+twc)/2
    Em = np.interp(tl, [293, 573, 773, 973], [128, 118, 110, 100])*1e3
    sth = Em*al*((tl-tc)*tj/(tw+tj) + (twg-twc)/2)/(1-nu)
    eps = 2*al*((tl-tc)*tj/(tw+tj) + (twg-twc)/2)
    sy = np.interp(twg, T['SY']['axes'][0], T['SY']['values'])
    pc = 75+drop
    sp = 2*(pg*0.1*R + pc*0.1*chd)/(tw+tj) + 0.5*abs(pc-pg)*0.1*(chd/tw)**2
    lifeN = 10**np.interp(eps, des, np.log10(life))
    for lab, z in (('throat', 72), ('exit', 3), ('chamber', 250)):
        i = np.argmin(abs(zs-z))
        print(f'film{f} {lab}: Twg {twg[i]-273.15:.0f} C, sth {sth[i]:.0f} MPa, Sy {sy[i]:.0f}, pressure SF {sy[i]/sp[i]:.1f}, life {lifeN[i]:.0f}')
    print(f'film{f} min life {lifeN.min():.0f} at z {zs[np.argmin(lifeN)]:.0f}; min pressure SF {(sy/sp).min():.1f}')
spp = 2*((128+drop)*0.1*chd)/((cm-chd/2)+(tj_-chd/2)) + 0.5*(128+drop)*0.1*(chd/(cm-chd/2))**2
print('proof 128 bar cold: max stress', spp.max().round(1), 'SF', (300/spp).min().round(1))
# bolts and lugs
A_fuel = np.pi*(0.0722**2-0.0622**2); A_gas = np.pi*0.0622**2
for lab, pf, pgc in (('run 75/15', 75e5, 15e5), ('MEOP 85/15', 85e5, 15e5), ('MEOP + 2x Pc spike', 85e5, 30e5), ('chamber proof 0/23', 0, 23e5)):
    F = pf*A_fuel + pgc*A_gas
    print(f'{lab}: separating {F/1e3:.1f} kN, margin {220e3/F:.1f}, bolt {13.75+0.2*F/1e3/16:.2f} kN (yield 22.0)')
F_lug = 3.6e3*2/2
sb = F_lug*12/(26*14**2/6); print('lug bending', round(sb, 1), 'MPa; bearing', round(F_lug/(10.5*14), 1), 'MPa; SF vs 280 MPa', round(280/sb, 1))
