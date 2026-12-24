"""Builds chart data for the video from the v2 analysis functions and saved tables.
Usage: python3 chart_data.py OUT.json   (run from EngineDesign/video/src)"""
import json, os, sys, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ED = os.path.normpath(os.path.join(HERE, '..', '..'))
src = open(os.path.join(ED, 'noelle_engine_v2.py')).read()
# take the imports, constants and function defs of sections 0-2 only (no prints/sweeps)
head = src.split("print('=' * 78)")[0]
dyer = re.search(r"def dyer_flux.*?return G, Cd \* G_spi, Cd \* G_hem, k\n", src, re.S).group(0)
ns = {}
exec(head + '\n' + dyer, ns)
out = {}
# Isp vs O/F (ideal, eps 3.5, SL)
ofs = np.linspace(2.0, 6.0, 17)
isp, tc = [], []
for of in ofs:
    p = ns['performance'](float(of), eps=3.5)
    isp.append(round(p['isp_sl'], 1)); tc.append(round(p['Tc']))
out['isp_of'] = dict(of=[round(float(x), 2) for x in ofs], isp=isp, tc=tc)
# N2O orifice flux models vs downstream pressure, 1.05 mm x 42, P1 58 bar 20 C
A = 42 * np.pi / 4 * 1.05e-3**2
P2 = np.linspace(5e5, 45e5, 21)
rows = [ns['dyer_flux'](58e5, 293.15, float(p), 0.66) for p in P2]
out['n2o'] = dict(p2=[round(p / 1e5, 1) for p in P2], dyer=[r[0] * A for r in rows],
                  spi=[r[1] * A for r in rows], hem=[r[2] * A for r in rows])
# thesis injector at Psat(25C)
Pv = ns['PropsSI']('P', 'T', 298.15, 'Q', 0, 'NitrousOxide')
g = ns['dyer_flux'](Pv, 298.15, 15e5, 0.66)
out['n2o']['thesis_flow'] = g[0] * 10 * np.pi / 4 * 1.5e-3**2
json.dump(out, open(sys.argv[1], 'w'))
print('ok', isp, out['n2o']['thesis_flow'])
