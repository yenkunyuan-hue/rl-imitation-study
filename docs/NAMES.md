# Names used in the project and where they are in the code

| name | meaning | file, class or function |
|---|---|---|
| plant | hourly simulator, `hard=True` for every score | `rl1/sim.py` `Sim`, `Sim.step` |
| state grid | one plant hour for all states at once: tank, methanol load, warm modules, price of a tonne | `rl1/grid.py` `Grid`; fast sweep `rl1/fast.py` |
| E | value network, sees only the site's last 48 h of wind and sun, the calendar and the plant sizes | `rl1/vnet.py` `VNet`, `main` without `--own`; checkpoints `c{fold}E`. Encoder start: `rl1/common.py` `enc`, `rl1/qpred.py` `QPred` |
| N4 | E plus 36 numbers of outlook from past weather maps | `rl1/vnet.py --own`, inputs in `rl1/n4.py` `Outlook`; checkpoints `c{fold}N4_u...` |
| price of a missing tonne | 5000 USD/t x chance that the plant cannot make the rest of the year's demand; the same tables (from N4) for all planners | `rl1/n4table.py`; read by `rl1/common.py` `Own` |
| courses | 256 possible courses of the next 72 h; 17 (or 64) of them with weights go to the planner | choice: `rl1/fuse.py` `chosen`, `rl1/p15.py` `World` |
| w3 courses | the final hourly wind courses: head trained with a learned spread, never edited after drawing | `rl1/path72c.py` `Head3`, `write`; folders `p15wh3_b100`, `p15wh3_b000`, chosen with the environment variable `P15` |
| b | level of the forecast: b = 1 uses past maps, b = 0 only the site's own past. In between: maps 6 h or 12 h older (`m06`, `m12`) | `rl1/path72c.py --levels`; `rl1/path72d.py` `HeadD` for `m06`, `m12` |
| S1-min | backward sweep along each of 17 courses for 24 h, closed by E, then the weighted mean | `rl1/cfit.py` `Smin`; in the evaluation `rl1/fuse.py score --arm S` |
| J ("fusion 2") | S1-min, but inside the plan each action uses the mean over the courses that still look alike at that hour | `rl1/fuse.py` `Roll`, weights `odds`, step `least2`; strength r from `fitr`; `score --arm J` |
| J 48 h, 64 courses | J with a longer look ahead and more courses | `rl1/core/play.py --arm J --hours 48 --nc 64` |
| rule B1 | battery discharges only for the lowest allowed load and the electrolysis it needs with an empty tank | `rl1/grid.py` `Grid.LOW = True`; option `--low` |
| teacher (F, foresight) | knows the whole real year; reference only | `rl1/fores.py` `foresight` |
| settled cost | main number, USD per required tonne, tank change over the year counted as methanol | `rl1/settle.py` `settle` |
| folds, exam years, withheld years | `FOLD` = years left out for the exam, `HELD15` = years withheld for choices | `rl1/common.py`, `rl1/p15.py` |
| 30 plant sizes | base plants 0, 3, 9 with one size changed at a time | `rl1/gapmap/plants.py` |
| rolling LP, scenario LP | the comparison: mean forecast; the same 17 courses | `lp_baselines/roll6.py`, `lp_baselines/scen_v14.py` |
