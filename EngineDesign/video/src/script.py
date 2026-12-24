"""Narration script for the NOELLE v2 explainer video.
Each segment: id, title (on-screen chapter), text (spoken)."""

SEGMENTS = [
    ("s01", "NOELLE v2", """
This is NOELLE, the Nitrous Oxide and EthanoL Liquid Engine. It's a three kilonewton, regeneratively cooled
rocket engine designed for a university sounding rocket. In the next fifteen minutes, we'll walk through
the whole design. We'll start from the 2020 thesis that started the project, look at the mistakes we found in it,
and then cover the redesigned injector, chamber and nozzle. We'll also look at the simulations behind them, from heat
transfer and wall stress to combustion acoustics and ignition, and finally at how the engine would actually be made
and tested. One thing to keep in mind from the start: nothing you'll see here has been hot-fired yet.
Every number is an engineering estimate.
"""),
    ("s02", "Mission and requirements", """
The requirements come straight from the original thesis by Ceotto and Tavares. The engine has to make
three thousand newtons of thrust at sea level for five seconds. That's a total impulse of fifteen kilonewton seconds,
which puts it in the O-class of amateur and university rocketry. Chamber pressure is fifteen bar, low enough that
both propellants can be fed straight from pressurized tanks without any pumps. The oxidizer is liquid nitrous oxide.
The fuel is ethanol, with eight percent water by mass added. Engines at this scale are usually built by students,
on student budgets, so every decision that follows also had to answer a second question. Can a university team actually
manufacture, test and fly this?
"""),
    ("s03", "Why nitrous oxide and ethanol", """
Why this propellant pair? Nitrous oxide is storable at room temperature. At twenty five degrees Celsius, its own vapour
pressure is about fifty six bar, so it can push itself out of the tank. It isn't toxic, and it's easy to buy. Ethanol is cheap,
it's safe to handle, and it makes a very good coolant: it has a high heat capacity and a low freezing point, and adding water
improves it further. The price is performance. The specific impulse is modest compared with liquid oxygen and kerosene.
The chart shows the ideal sea-level specific impulse against the oxidizer-to-fuel ratio. The design runs fuel-rich, at an
oxidizer-to-fuel ratio of three point five two, or an equivalence ratio of one point five. That gives up a little performance
in exchange for a cooler, less oxidizing gas next to the copper walls.
"""),
    ("s04", "Thermochemistry, corrected", """
The thesis predicted a specific impulse of two hundred and seventeen seconds. We recomputed the combustion with Cantera,
using shifting chemical equilibrium and the real starting state of both propellants: ethanol warmed by the cooling jacket,
and saturated liquid nitrous oxide. The flame temperature comes out at about two thousand eight hundred and eighty kelvin,
and the ideal characteristic velocity at fifteen hundred and thirty seven meters per second. That's close to the thesis.
The real problem was efficiency. The thesis treated the engine as ideal, with no mixing losses and no nozzle divergence loss.
A small engine with film cooling realistically reaches about ninety three percent of its ideal characteristic velocity.
Once that's included, the sea-level specific impulse drops to about one hundred and ninety one seconds. To keep three
kilonewtons of thrust, the mass flow has to rise from one point four one to one point six kilograms per second. That means
more propellant, larger tanks, and a slightly larger throat.
"""),
    ("s05", "What we found in the thesis", """
Reviewing the thesis turned up six substantial issues. First, the performance was ideal, as we just saw. Second, the
nitrous oxide injector was undersized. Ten orifices of one and a half millimeters, run through the same Dyer
flash-boiling model the thesis cites, pass only about zero point five six kilograms per second. That's roughly half of what
the engine needs. Third, the self-pressurised nitrous tank would let the liquid flash in the feed line and drift as the tank
cools. Fourth, a third of the fuel was used as wall film, which left the core burning almost exactly at stoichiometric,
the hottest possible condition. Fifth, a single central swirl injector cannot mix propellants across a hundred
millimeter chamber. And sixth, the acoustic cavities were tuned using the speed of sound of the hot core gas, while the gas
that actually fills them is far cooler. To be fair, much of the thesis holds up. The throat sizing and the first
tangential mode frequency, for example, both check out.
"""),
    ("s06", "Chamber and nozzle", """
Here is the redesigned thrust chamber. The throat is forty four millimeters across. The chamber is a hundred and eight millimeters
in diameter, a contraction ratio of six, and two hundred millimeters long. That gives a characteristic length of about one point
four meters, which is enough time for the spray to evaporate and burn. The converging section is a thirty degree cone, and the
nozzle is a fifteen degree conical bell with an area ratio of three and a half. At sea level, the exit pressure is about zero point
seven four bar. That keeps the flow comfortably attached, and the nozzle gains performance as the rocket climbs. A cone was
chosen over a contoured bell deliberately. It costs only about one and a half percent of thrust, and it's far easier to print,
machine and inspect. Inside the copper wall, forty cooling channels run the full length of the engine.
"""),
    ("s07", "The ethanol swirl elements", """
The fuel is atomized by pressure-swirl elements. Ethanol enters a small swirl chamber through three tangential ports,
nine tenths of a millimeter wide. It spins up, leaves an air core in the middle, and exits the one point three six
millimeter orifice as a thin conical sheet. That sheet breaks up into a fine spray. We sized the elements with Giffen and
Muraszew's inviscid theory, as the thesis did, and corrected the cone angle with the thesis's own volume-of-fluid simulation.
Each element passes about forty three grams per second with a discharge coefficient of zero point three six and a spray
cone half-angle of about twenty eight degrees. The predicted Sauter mean droplet diameter is around twenty four microns,
small enough to evaporate within the first few centimeters of the chamber. Every insert screws into the faceplate, is sealed
by a bonded washer, and is water-flow tested on its own before assembly.
"""),
    ("s08", "Nitrous oxide and flash boiling", """
Nitrous oxide is harder to inject than the fuel. Stored near its saturation point, the liquid starts boiling as soon as the
pressure drops inside the orifice. A simple incompressible model then overpredicts the flow, and a fully boiling equilibrium
model underpredicts it. The Dyer model blends the two, weighted by how quickly bubbles can grow compared with how long the
liquid spends in the hole. The chart compares the three models. To make the flow predictable, NOELLE version two supercharges
the nitrous tank with nitrogen to sixty bar while the liquid is held at twenty degrees. The nitrous therefore arrives at the injector
subcooled, at about fifty eight bar. Sizing with Dyer then calls for forty two orifices of one point zero five millimeters.
That's three times the flow area of the original design. The injector pressure drop is forty three bar,
almost three times the chamber pressure, which provides a large margin against low-frequency feed-system instabilities.
"""),
    ("s09", "Injector layout", """
Instead of one central element, the new injector uses seven. There's one on the axis and six on a twenty six millimeter
ring. Each fuel element is surrounded by six nitrous jets, angled twenty degrees inward, so the jets punch into the fuel sheet
about a centimeter from the face. That impingement mixes the propellants locally at every element, rather than relying
on the whole chamber to do it. Around the outside, twelve small holes lay down a fuel film along the wall. Together they
carry fifteen percent of the fuel, down from thirty three, metered by one replaceable calibrated jet. That jet can be swapped
after the first hot fire to adjust the film. The faceplate itself is now laser powder bed fused in stainless steel, so all the
fuel galleries and resonator cavities are enclosed inside it, with no plugs left to leak.
"""),
    ("s10", "Regenerative cooling and heat transfer", """
Every gram of fuel passes through the chamber wall before it's burned. It enters at the nozzle exit and flows upward through
forty round channels to the injector. The channels narrow to one millimeter around the throat, where the heat flux peaks,
so the coolant speeds up to around fifteen meters per second. To check the wall temperatures, we chained several models
together. A spray evaporation model feeds Cantera equilibrium chemistry along the chamber, which gives the local gas
temperature and composition. A Bartz correlation turns that into a heat transfer coefficient, including the cooler gas of the
evaporated film. A transient two-dimensional conduction model then solves the copper wall and its ribs, and the coolant
is tracked with real ethanol properties. Watch the wall heat up over the first five seconds. It reaches steady state in under
two seconds. With our best estimate of film cooling, the hottest point, just upstream of the throat, stays at about two hundred
and eighty degrees Celsius. That's far below the five hundred degree softening point of the copper chromium zirconium alloy. Without any
film credit, it rises to about four hundred degrees, and the coolant side of the wall gets hot enough for ethanol to start coking.
So the first hot fires must measure how well the film really works.
"""),
    ("s11", "Wall stress and fatigue", """
Pressure is not what limits this wall. Even with seventy five bar of coolant outside and fifteen bar of gas inside, the
pressure safety factor is above five everywhere. The real load is thermal. The hot inner wall tries to expand, but the much cooler
jacket holds it back. The resulting compressive stress is two to three times the alloy's yield strength at temperature, so the
inner wall yields a little on every firing and gives some of it back on cooldown. That's normal for regeneratively cooled engines,
and it's exactly why their lives are counted in firings. Our estimate is roughly three hundred to eight hundred firings, with the
nozzle exit as the critical spot, because the coldest coolant enters there. That's plenty for a test campaign, but the firings
should be logged and the throat inspected after every run. The flange joint is held by sixteen M8 bolts. They clamp about two
hundred and twenty kilonewtons against roughly sixty at maximum operating pressure, so they should have close to a four to one margin.
"""),
    ("s12", "Combustion acoustics", """
Combustion instability is one of the most destructive failure modes a liquid engine has. If the heat release falls into step with a
pressure wave in the chamber, the wave grows until it scours the walls and destroys the injector. We solved the acoustic modes of the
real chamber contour with the real temperature field. The first longitudinal mode is at about two point one kilohertz,
and the dangerous first tangential mode, the one spinning around the chamber, is at five point zero kilohertz. The original design had
tuned its resonators for six kilohertz, and they had only half a percent of open area. Their damping came to about seventy five per second,
far too little. The new faceplate carries twelve Helmholtz resonators, tuned from four and a half to five and a half kilohertz, with
thirteen times the open area. A Crocco n-tau combustion response model, combined with the Rayleigh criterion, now predicts that the
tangential mode is damped at around fourteen hundred per second for a combustion response index up to about one point five. Feed-system
chugging is stable with a margin of almost six. These are models, so the first hot fires need a high-speed pressure transducer to confirm them.
"""),
    ("s13", "Ignition and start-up", """
Does the engine need an igniter burning the whole time? No. We modelled the hot gas that recirculates between the spray cones near the
injector face as a perfectly stirred reactor, using the San Diego mechanism extended with nitrogen chemistry. That gas stays there for about
three quarters of a millisecond, while the flame would only blow out if that time dropped below about three microseconds. That's a margin of more
than two hundred times, so once lit, the engine sustains itself. Getting lit is another matter. Cold propellants won't ignite
by themselves below about a thousand kelvin, and just four and a half grams of unburnt propellant, about three milliseconds of full flow,
could spike the chamber to its proof pressure if it lit all at once. So the start sequence goes like this. A torch igniter is lit and proven
first. Fuel opens at time zero. Nitrous follows sixty milliseconds later. Chamber pressure must pass seven and a half bar within three tenths
of a second, or both valves close and nitrogen purges the engine. On shutdown, the fuel closes first, the nitrous a tenth of a second later,
and then everything is purged.
"""),
    ("s14", "Safety review fixes", """
Two independent safety reviews of the model changed a lot of details. Fuel and nitrous were originally separated only by screw threads
at each insert and a single O-ring under the dome. Each insert now seals on a bonded washer and has a seal-welded back plug. The dome
has two O-rings with a vent to atmosphere between them, so a leak past either seal shows up at the vent instead of mixing propellants.
Four thrust lugs on the chamber flange now carry the thrust, so it never passes through the nitrous fitting. The dome screws went to
M8, and the flange went to sixteen M8 bolts in helical inserts. Ports got flat spot faces to seal on, and the igniter was moved
right up to the injector face. The reviews also caught a modelling bug. The igniter and pressure tap bosses had filled in part
of the cooling channels, which would have left hot spots on the wall.
"""),
    ("s15", "How to build it", """
Here is how a university team could build it. The chamber and nozzle are a single part, printed by laser powder bed fusion in copper chromium
zirconium, a service many print bureaus now offer. After printing, the powder is cleared and borescoped. The part is then aged, and every channel
is flow tested before the flange faces and ports are finish-machined. The faceplate is printed in 316L stainless and finish-machined. The dome and
the swirl inserts are turned in stainless. Ten inserts are made, every one is water-flow tested, and the seven that match best are kept. All
nitrous-wetted parts are oxygen-cleaned and assembled only with fluorinated grease. Then come the pressure tests, always with water, from
behind a barrier. Each part is proofed on its own at one and a half times its maximum operating pressure. Next, the finished injector is proofed
on its own screws, and the assembled engine at its chamber proof pressure. Last, the whole engine is cold-flowed with water at full feed
pressure, before any propellant ever touches it.
"""),
    ("s16", "On the test stand", """
On the stand, the engine hangs from its four thrust lugs on a load cell, nozzle down. Fuel enters at the two ports near the nozzle exit,
cools the wall, and crosses the flange straight into the injector. Nitrous comes in through the large fitting on top of the dome. During
the five second burn, the engine should produce about three kilonewtons from one point six kilograms of propellant per second. That's
roughly six kilograms of nitrous and one point eight of fuel in total. Instrumentation includes chamber pressure, the
thermocouple at the jacket outlet with an abort limit of four hundred and thirty kelvin, manifold pressures, and a high-speed
transducer to watch for acoustic modes. In the interactive model, you can try this test fire yourself and change the chamber pressure.
"""),
    ("s17", "Open risks", """
So what's left to prove? First, the fuel can leave the jacket hot enough to flash inside the swirl elements, which would shift the mixture
toward oxidizer. That's why the inserts must be flow tested with hot fuel, and why the jacket outlet temperature has an abort limit. Second,
film cooling effectiveness and combustion efficiency are estimates, and they must be calibrated on the first firings. Third, the
combustion response that drives acoustic instability is unknown until it's measured. And fourth, at thirteen kilograms, the engine is heavy for a
flight vehicle. Its first job is to be a reliable, heavily instrumented test article.
"""),
    ("s18", "Closing", """
That's NOELLE version two. It's built on the original thesis, corrects its key numbers, and backs the result with simulations
of heat transfer, stress, acoustics and ignition, along with a step by step plan to manufacture it. All the analysis scripts are in the
project repository, and the full three-dimensional model, with its interactive tabs, is in the 3D Builds design. Please remember that this
engine has never been hot-fired. Rocket engines are genuinely dangerous. Before anything is built or fired, a qualified propulsion engineer
must review the design, and every test should follow proper range safety procedures. Thanks for watching.
"""),
]
