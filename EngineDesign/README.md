# NOELLE v2 — flight-oriented N2O / ethanol engine

This folder reworks the engine from *Ceotto & Tavares (2020), "Injector and combustion chamber
design for a nitrous oxide and ethanol rocket engine"* into a design that a university team could
build and fly in a sounding rocket. `noelle_engine_v2.py` holds the full calculation and
`run_output.txt` its latest output. `regen_profile.csv` is the cooling-jacket march along the wall.

The 3D model, section views, build plan and Try-it scene are in the 3D Builds artifact
"NOELLE N2O–ethanol rocket engine".

> Nothing here has been hot-fired. These numbers come from first-order models. The thesis results
> came from the same kind of models. Get a qualified propulsion engineer to review the design, and
> proof-test every pressure part, before any hot-fire.

## Requirements (kept from the thesis)

| | |
|---|---|
| Thrust (sea level) | 3000 N |
| Burn time | 5 s (total impulse 15 kN·s) |
| Chamber pressure | 15 bar |
| Propellants | saturated/sub-cooled liquid N2O; ethanol 92 %wt + water 8 %wt |
| Global O/F | 3.52 (φ = 1.5) |

## Issues found in the thesis design, and what v2 changes

| # | Thesis | Problem | v2 |
|---|---|---|---|
| 1 | Isp 216.7 s, ṁ 1.411 kg/s | This is ideal performance with no c\* or divergence losses. A 3 kN engine with film cooling reaches roughly η_c\* ≈ 0.93, so the engine would make about 2.7 kN and run short of propellant. | Shifting-equilibrium Cantera calculation, η_c\* = 0.93, λ = 0.983 → **Isp_SL ≈ 191 s, ṁ = 1.60 kg/s**, N2O 6.2 kg, fuel 1.8 kg |
| 2 | 10 × Ø1.5 mm N2O orifices for 1.099 kg/s | Re-running the Dyer NHNE model (CoolProp, P1 = Psat(25 °C) = 56.5 bar, Cd 0.66) gives **0.56 kg/s**, about half the requirement. Even pure SPI, which is the upper bound, gives only 0.92 kg/s. | 42 × Ø1.05 mm (A = 36 mm²) |
| 3 | Self-pressurised N2O tank | Feed losses put saturated N2O below its vapour pressure, so it flashes in the line. Tank cooling during blow-down also makes ṁ_ox drift by about ±6 %. | **N2 supercharge to 60 bar** with N2O held at ≤ 20 °C (Pv 50.5 bar). The liquid reaches the injector sub-cooled at about 58 bar. |
| 4 | 33 % of the fuel used as film | The core then burns at O/F 5.26, which is stoichiometric and gives the hottest possible core. The large film also costs a lot of c\*. | 15 % film (core O/F 4.14) through 24 × Ø0.5 mm holes, metered by **one replaceable Ø1.06 mm jet** |
| 5 | One central pressure-swirl element in a Ø106 mm chamber | Mixing is poor. One 30° cone takes about 90 mm just to reach the wall. | **7 pressure-swirl elements** (1 central + 6 on R27), each ringed by 6 N2O jets angled 20° inward (jet-on-sheet impingement). Element: d_o 1.36 mm, swirl chamber 3.41 mm, 3 × Ø0.9 mm tangential ports, Cd 0.36, cone ≈ 28° (VOF-calibrated), SMD ≈ 24 µm |
| 6 | Helmholtz cavities tuned with core-gas speed of sound (2938 K) | The gas in the injector-corner cavities is much cooler (NASA SP-194). The real resonance therefore sits about 20–25 % lower, outside the ±10 % spread. | Re-tuned for gas at 0.65 Tc. Cavity lengths 6.5 / 7.1 / 7.8 / 8.7 / 9.7 mm (neck 2 × 2 × 4 mm, r = 4 mm) |
| 7 | Regenerative cooling not sized; no igniter, Pc tap or mount | — | 40 axial channels, 1.2 mm wide, 1.5 mm deep in the chamber tapering to 0.7 mm at the throat. CuCrZr liner, 1.0 mm hot wall. Angled igniter port, Pc tap and 12 × M6 flange added. |

The thesis's 1T frequency (6009 Hz) checks out: v2 gets 5990 Hz with the frozen sound speed. Its
throat sizing equations and the acoustic-cavity formula are also consistent.

## Key v2 numbers

* Throat Ø44 mm, exit Ø82 mm (ε 3.5; p_e 0.74 bar, so the flow stays attached at sea level and the
  nozzle gains as the rocket climbs). Chamber Ø108 mm × 200 mm, L\* 1.37 m.
* Contour: 30° convergent, throat radii 1.5 Rt upstream and 0.4 Rt downstream, 15° conical divergent.
  The cone is easy to machine or print.
* Cooling (Bartz with no film credit, so conservative): peak q ≈ 8.7 MW/m² at the throat, CuCrZr
  hot wall ≤ 800 K, coolant 299 → 503 K, jacket Δp ≈ 1.5 bar. An estimated 35 % film credit gives
  ≤ 690 K and coolant out ≈ 454 K. An Inconel 718 liner would reach about 1020 K at the throat, which
  is marginal, so CuCrZr is selected.
* Pressure budget: fuel tank about 80 bar → jacket inlet 75 bar → injector 60 bar → Δp 45 bar →
  chamber 15 bar. N2O injector Δp 43 bar (≫ 20 % Pc, against chugging and flashback).
* Flange (v2.1): 16 × M8 A4-80 in helical inserts, 22 N·m → about 220 kN clamp against about 59 kN at MEOP (chamber pressure plus the fuel transfer annulus).


## v2.1 — safety-review fixes and simulations

**Design changes**, all in the 3D model and its Build it tab:

* **Swirl inserts:** each seals on a bonded FKM washer under a collar. The back plug is pressed in and seal-welded.
* **N2O dome:** two O-rings between the N2O plenum and the film-fuel groove, with a vent to atmosphere between them. Held by 12 × M8 A4-80 screws at 22 N·m with PFPE on the threads.
* **Faceplate:** now LPBF 316L, so the galleries and resonators are closed inside the plate and the rim plugs are gone.
* **Ports:** spot-faced fuel-inlet and igniter pads, and a jacket-outlet thermocouple port (abort redline 430 K).
* **Thrust mount:** 4 thrust lugs on the chamber flange (M10 on a 204 mm circle). No thrust goes through the N2O fitting.
* **N2O jets:** 42 × Ø1.05 mm, angled 20° inward with L/D 6 and fed from counterbores, as the calculation assumed.
* **Resonators:** 12 Helmholtz resonators in the hot face at r = 46 mm (neck Ø8 × 3 mm, 15 mm cavities). They are tuned to 0.9–1.1 × the real 1T mode (5.03 kHz) and give about 6.6 % open area. Estimated 1T damping goes from about 75 /s to about 1450 /s.
* **Igniter:** enters 15 mm below the face, aimed 45° up into the outer recirculation zone.
* **Cooling channels:** stepped round channels, Ø1.2 mm in the exit cone, Ø1.0 mm around the throat and Ø1.3 mm in the chamber.
* **Build it:** each part is proofed on its own. The finished injector is proofed on its own screws, then the assembled engine is cold-flowed with water at full feed pressure. The start and shutdown sequence is programmed with interlocks: igniter flame proven before the main valves open, Pc above 7.5 bar by T+0.3 s, jacket-outlet temperature redline, and an N2 purge.

**Simulations.** The scripts are in this folder, and each has a tab in the artifact:

| Tab | Script | Main result (estimates) |
|---|---|---|
| Temperature distribution | `thermal_sim.py` | Spray evaporation, then Cantera equilibrium along the chamber, the fuel film, Bartz heat transfer, 2-D transient conduction through a rib sector, and the ethanol coolant. Peak hot wall 279 °C with best-estimate film credit, 401 °C with none. The coolant-side wall is above the ~330 °C coking onset only with no film credit. |
| Ignition | `ignition_analysis.py` | The flame holds itself once lit: recirculation time 0.75 ms against a blow-out time of 3.2 µs (236× margin). The cold mixture does not self-ignite below about 1000 K, so the torch is needed only at start. Hard-start limit about 4.6 g of unburnt propellant. |
| Wall stress | `wall_stress.py` | Pressure safety factor 5.3 or more. The hot wall yields from liner/jacket thermal restraint on every firing, so low-cycle fatigue sets the life at roughly 300–780 firings (nozzle exit worst). |
| Acoustics | `acoustics_modes.py` | Modes 1L 2.14, 1T 5.03, 2T 7.77, 1R 9.60 kHz. 1T is damped for combustion-response index n up to about 1.5. Chugging margin 5.8×. |

**Corrections to v2 numbers above:** the fuel leaving the jacket can reach 450–503 K when there is little film credit. At that temperature ethanol's vapour pressure exceeds Pc, so the fuel would flash in the swirl elements. The thermocouple redline and a hot-fuel flow test of the inserts are now required, and the script flags this. The old thermal-stress line (62 MPa) left out the liner-vs-jacket restraint, which is the dominant term.

## Open risks (verify on the test stand)

1. **Fuel outlet temperature.** The jacket heats the fuel to about 450–500 K, not the 370 K the
   thesis assumed. That is close to ethanol's critical temperature (514 K), and at 60 bar the fuel
   would be near-critical, which lowers its density and changes swirl behaviour. Options are more
   water in the fuel, more film, or a hotter fuel used in the element calculation. Instrument the
   jacket outlet.
2. **Coolant-side wall temperature** of about 670–780 K risks coking. For a 5 s burn this is
   tolerable, but inspect the channels after each run.
3. **N2O decomposition and flashback.** Keep the N2O manifold small and the parts oxygen-clean.
   Fit check valves, and purge with N2 at shutdown. Use FKM or PTFE seals, never hydrocarbon grease.
4. The film-cooling credit and η_c\* are estimates. Calibrate them with the first hot-fires: swap
   the film jet, and measure Pc, ṁ and thrust.

## Manufacturing (summary — the full steps are in the artifact's Build it tab)

* **Chamber and nozzle:** recommended route is a monolithic LPBF CuCrZr part (liner, channels, jacket,
  flange and manifolds in one), then aged, with the faces and ports finish-machined. Conventional
  route: turn a CuCrZr liner, mill the channels on a 4th axis, and vacuum-braze it into a two-piece
  316L jacket.
* **Injector:** CNC 316L body and faceplate. Swirl inserts are turned on a Swiss lathe, with the
  tangential ports EDM-drilled, and screw in. Water-flow test each insert for Cd and cone angle.
* Oxygen-clean every part, then hydro-proof at 1.5 × MEOP (jacket 112 bar, chamber 23 bar) and
  leak-check before the first cold flow.
