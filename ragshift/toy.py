"""A tiny built-in corpus so everything runs offline, in tests and in `ragshift init --toy`."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ragshift.data import Dataset

DOCS = {
    "c1": "Caffeine and alertness. Caffeine blocks adenosine receptors in the brain. Adenosine "
    "builds up during waking hours and makes people feel sleepy. By blocking it, caffeine makes "
    "people feel more alert for several hours.",
    "c2": "Coffee brewing methods. Espresso forces hot water through finely ground coffee under "
    "high pressure. A French press steeps coarse grounds in hot water for about four minutes. "
    "Pour-over brewing uses a paper filter and a slow, steady pour.",
    "c3": "Coffee plant cultivation. Arabica coffee grows best at high altitudes in tropical "
    "regions. The plants need steady rainfall and mild temperatures. Robusta coffee tolerates heat "
    "better and contains more caffeine.",
    "c4": "Decaffeinated coffee. Decaf coffee is made by removing most caffeine from green coffee "
    "beans. The Swiss water process uses water and activated charcoal filters instead of chemical "
    "solvents. Decaf still contains a small amount of caffeine.",
    "v1": "How volcanoes erupt. Magma rises because it is less dense than the surrounding rock. "
    "Dissolved gases expand as pressure drops near the surface. When the pressure becomes too "
    "great, the volcano erupts.",
    "v2": "Types of volcanoes. Shield volcanoes have gentle slopes built from runny basalt lava. "
    "Stratovolcanoes are steep cones made of alternating layers of lava and ash. Cinder cones are "
    "small and form from ejected fragments.",
    "v3": "Volcanic hazards. Pyroclastic flows are fast avalanches of hot gas and rock that can "
    "travel hundreds of kilometres per hour. Lahars are mudflows of volcanic debris and water. Ash "
    "clouds can disrupt air travel for days.",
    "v4": "Monitoring volcanoes. Scientists track small earthquakes, ground swelling and gas "
    "emissions to forecast eruptions. Satellites measure surface deformation with radar. Sudden "
    "changes in sulfur dioxide output can signal rising magma.",
    "p1": "Python lists and tuples. Lists are mutable sequences that can grow and shrink. Tuples "
    "are immutable and can be used as dictionary keys. Both support indexing and slicing.",
    "p2": "Python virtual environments. A virtual environment isolates the packages of one "
    "project from another. The venv module creates an environment in a folder. Activating it "
    "changes which interpreter and packages are used.",
    "p3": "Python exceptions. Errors are raised as exceptions and handled with try and except "
    "blocks. A finally block runs whether or not an exception occurred. Custom exceptions "
    "subclass the Exception class.",
    "p4": "Python generators. A generator function uses the yield keyword to produce values "
    "lazily. Generators save memory because they do not build the whole sequence at once. They "
    "are useful for reading large files line by line.",
    "k1": "The decision review system in cricket. Players can ask the third umpire to review an "
    "on-field decision. The third umpire uses ball tracking and edge detection to check the call. "
    "Each team has a limited number of unsuccessful reviews per innings.",
    "k2": "Cricket formats. Test matches last up to five days with two innings per side. One day "
    "internationals give each team fifty overs. Twenty20 matches are limited to twenty overs per "
    "side.",
    "k3": "Swing bowling. A new cricket ball swings when air flows differently over its two sides. "
    "Bowlers keep one side shiny to help the ball move in the air. Humid conditions often help "
    "swing.",
    "k4": "The leg before wicket rule. A batter is out leg before wicket if the ball would have "
    "hit the stumps but struck the pad first. The ball must pitch in line or outside off stump. "
    "Umpires judge the predicted path of the ball.",
    "s1": "How solar panels work. Photovoltaic cells convert sunlight into electricity using "
    "semiconductor materials such as silicon. Photons knock electrons loose, creating a direct "
    "current. An inverter converts it to alternating current for the home.",
    "s2": "Solar panel efficiency. Most home solar panels convert between eighteen and twenty "
    "three percent of sunlight into electricity. Heat reduces efficiency, so panels work better on "
    "cool sunny days. Dust and shading also cut output.",
    "s3": "Home battery storage. Batteries store surplus solar energy for use at night. Lithium "
    "iron phosphate batteries last many charge cycles. Storage lets households use more of their "
    "own solar power.",
    "s4": "Solar panel recycling. Old panels contain glass, aluminium and silicon that can be "
    "recovered. Recycling rates are still low in many countries. New regulations require "
    "manufacturers to fund collection schemes.",
    "z1": "Sleep stages. A night of sleep cycles through light sleep, deep sleep and REM sleep. "
    "Deep sleep helps the body repair tissue. REM sleep is when most vivid dreaming happens.",
    "z2": "Blue light and sleep. Screens emit blue light that suppresses melatonin, the hormone "
    "that signals night time. Using phones late can delay falling asleep. Night modes reduce blue "
    "light but do not remove it.",
    "z3": "How much sleep adults need. Most adults need seven to nine hours of sleep per night. "
    "Regular short sleep is linked to poor concentration and weaker immunity. Consistent bed times "
    "help keep the body clock stable.",
    "z4": "Naps and performance. A short nap of twenty minutes can improve alertness without "
    "causing grogginess. Longer naps may lead to sleep inertia. Late afternoon naps can make it "
    "harder to sleep at night.",
}

QUERIES = {
    "q01": "why does caffeine make you feel awake",
    "q02": "how is decaf coffee made",
    "q03": "difference between espresso and french press",
    "q04": "what causes a volcano to erupt",
    "q05": "how do scientists predict eruptions",
    "q06": "dangers of pyroclastic flows and lahars",
    "q07": "immutable sequence types in python",
    "q08": "lazy evaluation with yield",
    "q09": "isolate project dependencies",
    "q10": "how does the third umpire review decisions",
    "q11": "why does the cricket ball swing",
    "q12": "how long does a test match last",
    "q13": "how do photovoltaic cells make electricity",
    "q14": "storing solar power for the night",
    "q15": "does heat affect solar panel output",
    "q16": "phones at night and melatonin",
    "q17": "how many hours of sleep do adults need",
    "q18": "do short naps help alertness",
    "q19": "what happens during REM sleep",
    "q20": "handling errors with try and except",
}

QRELS = {
    "q01": {"c1": 2},
    "q02": {"c4": 2},
    "q03": {"c2": 2},
    "q04": {"v1": 2},
    "q05": {"v4": 2},
    "q06": {"v3": 2},
    "q07": {"p1": 2},
    "q08": {"p4": 2},
    "q09": {"p2": 2},
    "q10": {"k1": 2, "k4": 1},
    "q11": {"k3": 2},
    "q12": {"k2": 2},
    "q13": {"s1": 2},
    "q14": {"s3": 2, "s1": 1},
    "q15": {"s2": 2},
    "q16": {"z2": 2},
    "q17": {"z3": 2},
    "q18": {"z4": 2, "c1": 1},
    "q19": {"z1": 2},
    "q20": {"p3": 2},
}


def toy_dataset() -> Dataset:
    from ragshift.data import Dataset

    return Dataset(
        name="toy",
        corpus=dict(DOCS),
        queries=dict(QUERIES),
        qrels={q: dict(r) for q, r in QRELS.items()},
    )
