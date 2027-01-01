# Modules

Made from the description at the top of every file. Usage lines are in the files.

## Used by the final method, or imported by it

| file | what it does (first lines of its own description) |
|---|---|
| `rl1/b4check.py` | DESIGN4 step 0a / 0b, evaluation only (val, annual settlement, unserved 2000, shortage 5000): 0a the dispatch layer put on frozen F0 (month target x1.0 and x1.1) and frozen D-year-fade |
| `rl1/bat2.py` | B2: S1-min with the battery level as a state (4 levels) in the first 12 h of every course; after that the sweep knows no battery (as before), so energy stored beyond hour 12 has no value. Battery as in B1 |
| `rl1/bat4.py` | Batch 11, N6: hour model with the battery level as a state (4 levels) and two ways to run the battery in an hour: rule : surplus in, deficit out; modules are kept warm only from what the wind and sun leave (as in E) warm |
| `rl1/calm.py` | Batch 20, calm module, the parts that do not depend on the final formulas (weather only, no plant play). labels --fold k |
| `rl1/cfit.py` | C refitted on S1-min's own play. C closes every course of S1-min; so far C = E, learned from E's own play. Here C = E + g |
| `rl1/closed.py` | Closed loop: evaluation in hard mode (val, whole years, monthly settlement, r = 1.0) and the cost step in soft mode. usage |
| `rl1/common.py` | Batch 8, common test: four folds of source years, siblings with their year; nothing fitted on all years. Score: 14 real years + 10 siblings each, plants 0, 3, 9, 15, 24; mean within a source year, then over the years. Start |
| `rl1/core/fate.py` | Arm B of batch 22, the fate of a kilogram: every extra kg in the tank ends saved (less unserved power, worth c), sold (methanol, worth pi) or spilled (0), plus a small rest (starts, water). labels |
| `rl1/core/game.py` | Arm A of batch 22, the event game. A stance z (USD per kg hydrogen on top of the closing price) is kept from one event to the next. node = start hour of a training year, one plant, 5 tank levels. |
| `rl1/core/lines.py` | Batch 22, first step: lines of 18 days. Hours 1-72 = one course of the head w3 issued at t; then the head is called again every 72 h with the line's own last hours as its past, raw draws appended, nothing changed afterwards. |
| `rl1/core/play.py` | Batch 22: whole withheld years of arms A and B, five plants, exactly as rl1/fuse.py score (aim 8800 t, N4's tonne table, rule B1), hands = arm J. usage |
| `rl1/core/train.py` | Arm A of batch 22: the net of the gain curve A(x, z). Loss (A^ - A)^2 / se^2 (se with a floor) + cross-entropy of the first event + its hour. |
| `rl1/critic.py` | DESIGN2 sections 1-3: critic data from 14-day continuations, value check, critic network, policy step with the critic (runs D and A). A start state = (run, hour tau, plant state before acting at tau, r). Known weather |
| `rl1/data.py` | Read the MILP labels (train + val only, never test), clean them to net flows, pack to one file. |
| `rl1/design/clean34.py` | Batch 34: forecast files with sun days of 2001-2004 only, for every year. Wind trajectories unchanged (files of p15wh3_b100 / r100, 2014 and 2015 new by the same code). |
| `rl1/design/et34.py` | Batch 34: value network Et, structure, loss, optimiser, schedule and seed of Ew (rl1/vnet.py --wide), one network, real weather 1981-2004 (sun of 1981-2000 from days of 2001-2004). |
| `rl1/design/examf.py` | Batch 24, final exam, teacher only: the 14 real left-out years in the teacher's frozen plant 301, the rolling LP's plant 300 and plant 0 (128). Rules of the stored exam rows (out/p15/exam_F_{k}_rlow.pt |
| `rl1/design/examf32.py` | Batch 32: teacher on the 14 exam years in plant 401 (position 151), beside it 301 (157) as a check against the stored rows of batch 24/27. As rl1/design/examf.py. -> out/design/d32_exam_F.pt |
| `rl1/design/examj.py` | Batch 27, set A: J 48 h / merged 16 on the 14 real exam years (b = 1), own frozen plant (157 = 301) and plant 0 (128), Ew and price table of the fold that saw none of them. Once. |
| `rl1/design/export.py` | Batch 24, small files for the LP side (S1): python -m rl1.design.export -> out/share/design/: mean wind and sun of the 256 courses per year (every hour an issue), real weather, the lists of years |
| `rl1/design/export16.py` | The 16 kept trajectories of J 48 h / merged 16 for the LP side (batch 24, 27): the 256 of every hour reduced by rl1/reduce.py exactly as J plays them, first 48 h, own weights. |
| `rl1/design/export16x.py` | Merged-16 trajectories of the 14 exam years for the LP side, as rl1/design/export16.py. P15=p15wh3_b100 python -m rl1.design.export16x -> out/share/c16/courses16_w3_b100_{year}.npz |
| `rl1/design/fine.py` | Batch 28: the grid of the value network with finer tank levels near the full tank, for training only. The network is a function of the level, so it is saved with the usual 48 levels. |
| `rl1/design/fit.py` | Batch 24: smooth surface of the mean settled operating cost over the five sizes and the plant with the lowest total cost. |
| `rl1/design/fitr34.py` | Batch 34: r of arm J again, method of rl1/fuse.py fitr + rpick (no cost |
| `rl1/design/means.py` | Batch 27, for the rolling LP |
| `rl1/design/plants.py` | Batch 24: plants spread evenly over the box (Sobol points, all five sizes free at once). Rows of the capacity table: 31 designs, 27 of batch 23, then these. python -m rl1.design.plants -> out/design/plants.csv |
| `rl1/design/play.py` | Batch 24 plays, same rules as rl1/gapmap/play.py (rule B1, due 8760 t, aim 8800 t, start of the common test), on the selection years. |
| `rl1/design/play34.py` | Batch 34, J (48 h, 256 merged to 16, Et, r of 1981-2004) and the teacher on the 40 candidates. Plants: out/c34/d34_plants.csv (plant, wind_MW, PV_MW, modules, battery_MWh, tank_t). |
| `rl1/design/setb.py` | Batch 27, set B: years after 2020 (real, b = 1) and written years (b = 0), each a series of its own behind the store's. An item is a label such as 2021 or 2021_07 |
| `rl1/design/slope.py` | After batch 27 (order of the design): value of hydrogen near a full tank. |
| `rl1/design/suncheck.py` | Batch 24: is the sun put on 1981-2000 as strongly tied to the wind as the real sun is? python -m rl1.design.suncheck (needs out/design/sun.pt) |
| `rl1/design/teach33.py` | Batch 33, teacher only: 156 known plants on plant 0's years, 2005-2020 real (A) and the 16 synthetic years behind plant 0 (B). Explains only, chooses no frozen plant. |
| `rl1/design/teach34.py` | Batch 34, teacher on real weather. python -m rl1.design.teach34 check / run --part 0/4 / rows |
| `rl1/design/twin.py` | Batch 28, check 1: is the value network's slope near the full tank right for ITS OWN policy? Training years of the fold (real series) only. A grid |
| `rl1/design/world.py` | Batch 24: weather and courses of the selection years 1981-2000 (without 1984, 1993). Real wind; courses of head w3, each year by a head that did not see it (files of p15wh3_b100) |
| `rl1/design/years.py` | Batch 24: the selection years, looked at by their weather only. python -m rl1.design.years |
| `rl1/design/years34.py` | Batch 34: one cut of the years for everything. Printed by every program; stops on an overlap. |
| `rl1/eval2.py` | DESIGN2 section 7: one table per policy. val = real 2021-2023 x 31 plants, hard mode. Main yardstick: ONE delivery per year, unserved at 2000 USD/MWh, month targets by the seasonal shares of the train labels. Second |
| `rl1/extremes.py` | DESIGN2 section 4: extreme weather classes in TRAIN weather (never val, never test). Daily values = means over the 24 hours of a calendar day (first 365 days of a trajectory). L long lull |
| `rl1/fair.py` | Equal-footing check for overfitting to the train weather (evaluation only, annual settlement, unserved 2000, shortage 5000). View 1, same 31 plants on every weather year |
| `rl1/fast.py` | Same numbers as Grid.follow, with fewer and larger steps on the card. The action of an hour is chosen with C (known before the sweep), so the choice can be made for many hours at once (`plan`) |
| `rl1/fcst.py` | Forecasts for the F24 cells (DESIGN4 addition). build : raw GEFS control values (data/gefs/*.jsonl) -> hourly forecast tables of the real years, wind curve, error library; cache/fcst.pt Fc : at run time, for (rows, t) |
| `rl1/first.py` | First-hours fix of the two-level module (27 Dec 17:30): its hours 1-6 forget the present wind (error at hour 1 larger than "wind stays"). |
| `rl1/forecast.py` | Line A: prediction module. Standing at hour t (cf of hour t known), distribution of hours t+1..t+H, coarse to fine. Tokens of the decoder: token 0 = mean of the whole horizon |
| `rl1/fores.py` | Batch 7, 0d / 0e: foresight sweep (knows the whole year) played in the simulator, scored with the settled cost, next to E. End value = tonne price x (H_start - H) / gamma. |
| `rl1/fuse.py` | Batch 18 (28 Dec): one method out of the roll-out and the reading network. arm J: every course is played as if only a forecast issued on the way were known |
| `rl1/gapmap/export.py` | Batch 23, files for the LP side. P15=p15wh3_b100 python -m rl1.gapmap.export --fold 2 [--train] withheld years: one file per fold, year, base plant (axis 'plant' = wind+PV x .9, 1, 1.1 |
| `rl1/gapmap/plants.py` | Batch 23: the 30 plants. Base plants 0, 3, 9 keep their numbers; a changed plant gets the number 100 (base) + position, its row stands behind the 31 designs of the data set. One change at a time. |
| `rl1/gapmap/play.py` | Batch 23 plays on the withheld years, as rl1/fuse.py score (aim 8800 t, N4's price table, rule B1, start of the common test). |
| `rl1/gapmap/table.py` | Price table of the changed plants, exactly the recipe of rl1/n4table.py ('now'): N4 on the fold's training series, first at 5000 USD/t, then with the table of the first pass. |
| `rl1/grid.py` | Batch 6, step 0 (the cluster version): one plant hour as a tensor function on a state grid. State |
| `rl1/heads.py` | DESIGN4: the fixed dispatch layer and the value-curve head. No learned parameters in this file. dispatch(sim, s, wish, cfw, cfp) -> actions [B,4] for Sim.step. Given the wished methanol load: 1 load |
| `rl1/hist.py` | Batch 6, F: history as the weather model, no training. For every train hour i the next hour is one of the K hours that followed the K most similar hours of OTHER source years (same clock hour, season within 30 days) |
| `rl1/lam.py` | Batch 20, calm module: a small learned correction of E's hydrogen price (USD per kg), built into arm J (design file batch20-calm-module.md, final of 28 Dec 16:00). |
| `rl1/longview.py` | Batch 8, N1 / N2: long calms and long past, all from the training years of a fold and from the past. Calm |
| `rl1/maps_fine.py` | Batch 10, module v3: every cell (0.5 x 0.625 degrees, hourly) of U50M, V50M, SLP within about 800 km of Kasso, NASA POWER (MERRA-2). Time chunks 0-4 only (to 30 Dec 2020); chunk 5 is never requested (cube() refuses it). |
| `rl1/maps_get.py` | Batch 9: hourly U50M, V50M, SLP of NASA POWER (MERRA-2), centre cell of every 5 x 5 chunk in 60 W - 35 E, 35 - 72 N, and Kasso's own cell. Time chunks 0-4 only (1980-12-31 .. 2020-12-30) |
| `rl1/mtarget.py` | DESIGN2 section 6: month target network, and its evaluation with finished policies (no policy training). The network learns from the LP labels of the TRAIN runs. Input at the start of month m |
| `rl1/n4.py` | Batch 9, N4: E with outlook numbers as inputs: for the nine windows of rl1/outlook.py the wind mean, 10 % and 90 % and the sun mean (capacity factors) = 36 numbers. Real years |
| `rl1/n4table.py` | Price of a missing tonne = 5000 x chance that the plant cannot make the rest. Two tables of 'production still to come' from the method's own training-year runs: now |
| `rl1/n5.py` | Batch 10, N5: E with the two-level outlook of rl1/outlook3.py (52 wind numbers: 24 hours, days 1-7 mean / calm share / strong share / calm across the end; 13 ranges |
| `rl1/n7.py` | Batch 12, N7: N5 + the 24 numbers of head A (rl1/need.py): need and room of the plant itself for the next 24 / 48 / 72 h, quantiles .5 .8 .9 .95, as shares of the tank. 109 + 24 = 133 inputs. |
| `rl1/need.py` | Batch 12, A: "need and room". For a plant of any size and the next 24, 48, 72 h, as a share of its tank: need = largest hydrogen drawdown if the load stays at 250 kg/h from now on |
| `rl1/outlook.py` | Batch 9, M: own outlook from PAST wind and sea level pressure around Kasso (NASA POWER / MERRA-2, the source of our own series). Trained on 1981-2000, checked on 2001-2004; 2005-2020 are never used for fitting or choosing. |
| `rl1/outlook2.py` | Batch 9, M repairs for the far windows (too little data from one place): (a) `train`: the windows of ALL cells over Europe are targets of one shared head (every cell: its own wind through the same power curve, its own past) |
| `rl1/outlook3.py` | Batch 10. Two modules on the encoder of (a) (rl1/outlook2.py), targets at all cells over Europe, real years 1981-2000, choice on 2001-2004, 2005-2020 only reported; no external forecast, no generated series. two |
| `rl1/p15.py` | Batch 15, network P: the network decides, the 17 courses are its input. V(s') = Cbar(s') + sum_k w_k a(s', z_k) + b(s', g); decision = minimum over the actions of cost now + V; no sweep and no LP at play. |
| `rl1/p15day.py` | Days 4-7 of the wind courses drawn day after day: in new2 the seven day means come out of one shared noise and days 3-7 hang together too closely. Hours 1-72 of new2 stay as they are |
| `rl1/p15gen.py` | Batch 15, section 1: courses at all scales. One course = 7 day means of the wind first, then the 72 hours inside the first three days (day means met exactly). Three generators, cross-fitted on 1981-2004 |
| `rl1/p15mean.py` | Batch 15 repair: the generator gives only the shape of the deviations; the mean of the courses is the two-level module with the regression for hours 1-6 (as in GMcf). |
| `rl1/params.py` | Plant parameters, read from the dataset's params.json and used as written. |
| `rl1/path72.py` | Hours 1-72 of the wind courses with a LEARNED width: in new2, GMcf and GMLf the drawn courses are moved to the mean and stretched by a factor afterwards. |
| `rl1/path72b.py` | Second version of rl1/path72.py: in w1 the change from hour to hour is too rough (sd .066, truth .056) and long calms are too rare. Two changes, the rest is the same file: 1. the noise per hour is a learned process along the path |
| `rl1/path72c.py` | Courses issued EVERY hour. Until now a course was issued every 3 h and used up to 2 h later on old wind. Known at start hour t |
| `rl1/policy.py` | Policy network and imitation training (line B, and the "imitation only" fine-tune with predicted quantiles). usage: python -m rl1.policy --ver B24/B48/B0 [--fut true/pred] [--init TAG] [--tag TAG] [--steps N] [--smoke] |
| `rl1/qfut.py` | Batch 6, F: what the past says about the next days. Small network: past 72 h of cf wind / cf sun + clock hour + season -> quantiles 10 / 50 / 90 % of the mean wind and mean sun over the next 6, 24 and 72 h (18 numbers). |
| `rl1/qpred.py` | Own prediction module of column M (DESIGN4 addition of 26 Dec): past 48 h -> quantiles 10 / 50 / 90 % of the next 24 h. |
| `rl1/realplant/plan.py` | Planner of batch 21 with the number of modules as a choice: rl1/grid.py hour / backup / act, with a believed curve per plant-year instead of the present one. Believed |
| `rl1/realplant/plant.py` | Plant R: rl1/sim.py Sim.step with the electrolyser treated module by module (batch 21, parameters frozen on 28 Dec before any run). |
| `rl1/realplant/prof.py` |  |
| `rl1/realplant/run.py` | Batch 21: planners with the true weather of the whole year, played hour by hour in plant R. Withheld years of folds 2 and 4 x five plants. |
| `rl1/realplant/test1.py` | test 1: all effects off, random actions, the same state every hour: RPlant.step against Sim.step. test 2: balances with all effects on. test 3: check values of the curve (kWh/kg at 10 % load and full load) |
| `rl1/reduce.py` | Batch 26: scenario reduction (fast forward selection, Heitsch and Roemisch). The 256 trajectories of an hour are worth 1/256 each; k of them are kept, every other one gives its probability to the kept one nearest to it. |
| `rl1/s1.py` | Batch 10, S1: decide with 17 possible weather courses. The network E stays as it is (action, value C); only the value of the next state changes |
| `rl1/selector.py` | F2-24: B24 frozen. 8 sampled 3-h paths -> 8 plans; candidate 9 = "keep last hour's plan" (shifted by one hour). |
| `rl1/settle.py` | Settled annual cost: plain cost + correction for the change of the tank over the year. m = (H_start - H_end) / 0.19576 / 1000 t of methanol; shortage = max(0, req - made + m) x 5000 |
| `rl1/sim.py` | Batched plant simulator (equations and parameters of the dataset README / params.json). Actions [B,4]: a0 = P_PEM/(2.5*N_PEM) in 0..1 ; a1 = m_MeOH kg/h in 250..1250 |
| `rl1/store.py` | Everything the trainings need, on the GPU: labels, weather, calendar, month bookkeeping. Cyclic time indexing (mod n_hours). |
| `rl1/tables.py` | Step 5: tables from the saved closed-loop evaluations (out/eval/*.pt), hard-hours report, saved hard states. usage: python -m rl1.tables (CPU only, small) |
| `rl1/vnet.py` | Batch 6, E: value network on real paths. C_theta(state after the hour, price of a tonne; weather up to now) for the whole grid at once |
| `rl1/vtable.py` | DESIGN4 step 0c: value table (no network, past-only information). |
| `rl1/whyE.py` | Why is E dearer than F. facts : real / generated share of E's paths, plants, calms >= 48 h per year in the generated and the real training years, saved points of E on the real plant-years, paired swap : --fold k |

## Earlier experiments, checks and tables

Kept for the record. The final method does not need them.

| file | what it does (first lines of its own description) |
|---|---|
| `rl1/annual.py` | Evaluation only: the finished closed-loop runs, settled once per YEAR instead of per month. |
| `rl1/annual_run.py` | Evaluation only: finished policies run over the continuous year with ONE delivery per year. |
| `rl1/avg.py` | arm mix: g learned with the true energies of hours 27-72, averaged over the courses, on top of A2's small g of the same hours. Needs out/p15/fitavg72_{k}.pt (left-out predictions of scripts/fitavg72.py) for the weights. usage |
| `rl1/bound.py` | How much of the monthly shortage could no operator avoid? A simple energy bound, no solver. For each val run and calendar month |
| `rl1/bound2.py` | Batch 7: lower bound for every policy that only sees the past, with E's own value C and W(s', h_t) = E[C(s', h_t+1) / h_t]. |
| `rl1/calmcheck.py` | Batch 11, free check 2: the calms in which E runs out of hydrogen. For every group of unserved hours of E with an empty tank (< 2 %; groups less than 24 h apart are one) |
| `rl1/cfile.py` | Batch 13 B2: learned value C at the end of each of the 17 fixed courses, for the scenario LP (A4). For every renewal (3 h), plant and course |
| `rl1/check_isolation.py` | Read-only check of what is really loaded (pack.pt, Store pools, exported prediction files). |
| `rl1/checks3.py` | Evaluation-only checks on finished policies: where is the gap to best possible? (b) per design, with plant size; (c) per calendar month and by how much energy the month had. |
| `rl1/checks4.py` | DESIGN3 section 1a: a tank rule with two numbers, no network, no training. methanol load m = hydrogen above the reserve, used up in `tau` hours |
| `rl1/control6.py` | Batch 6 control: who chooses the load, who the electrolyser. usage: python -m rl1.control6 <E tag> |
| `rl1/core/pay.py` | Arm C of batch 22: S1-min over 17 courses, 24 h, closed by E, but what a course knows ahead is charged. |
| `rl1/core/prec.py` | Does rounding cost J anything? J 24 h / 17 courses on withheld years, played as rl1/core/play.py does, with other arithmetic after E's network. --mode f32: as stored / f64 |
| `rl1/core/teacher.py` | Arm C of batch 22, THE TEACHER PAYS: the known real year, but what it knows ahead is charged. charge after hour t |
| `rl1/course.py` | Batch 10, S0: ceiling of all methods that decide with weather courses. The TRUE next H hours are the only course, closed by C of the network after them. Every 3 hours one backward sweep over the course and all states |
| `rl1/diag.py` | Batch 11, free checks: where E loses. E alone and S0 (true next 24 h, policy inside) replayed on the real left-out plant-years with an energy account of every hour. usage |
| `rl1/diag7.py` | Two diagnoses of the design, no training. 1: long low-power spells of 2007 and 2008, E beside foresight. 2: spare production of the runs that reach the requirement. |
| `rl1/diag_inputs.py` | Step 6 check (evaluation only): how often the state inputs leave their 1-99 % training range in closed loop; B0 and B24 evaluated again with the state token clipped to that range; where the unserved energy arises. |
| `rl1/extra.py` | Reporting-only columns for every structure (never used to choose a checkpoint, multiplier or setting): U |
| `rl1/fair2.py` | Second part of the equal-footing check: the train-split runs that were never packed (their plant is one of the 6 held-out designs: 315 runs = real 2014, real 2015 and 313 synthetic trajectories). |
| `rl1/figure.py` | Figure: one long lull on val (design 0): methanol load, tank fill, predicted interval. Static PNG. usage: python -m rl1.figure (CPU only) |
| `rl1/final.py` | Evaluation of one finished structure (evaluation only). Annual settlement, unserved 2000, shortage 5000. 1. every existing checkpoint (selected-in-training, _last, _b10k, _u<N>) |
| `rl1/floor.py` | Section D of batch 16: how much is left for ANY method with our information. Backward sweep with the weather known, but every step pays for what it learns ahead of time (Brown, Smith, Sun 2010) |
| `rl1/g2.py` | Batch 7, G2: search over plant sizes with one operator for all plants (E or E trained on new sizes), beside the foresight sweep. Candidates |
| `rl1/gap.py` | Where the gap to foresight arises. For every hour of a run: r_t = cost of the hour + J(state after) - J(state before), J = backward sweep of that plant-year with the weather known, at ONE fixed tonne price per plant-year |
| `rl1/gapmap/export64.py` | 64 courses (65 with the worst one, own weights) of the exam years for the LP side, first 48 h (as J 48 h plays them). P15=p15wh3_b100 python -m rl1.gapmap.export64 --fold 1 -> out/share/c64/courses64_w3_{level}_{year}_p{1-6}.npz |
| `rl1/gapmap/wide.py` | Ew: E for a wider range of plants (prepared 29 Dec, runs only if the price check of batch 23 says 'not judged' at half a tank). Same network, recipe and number of updates as E. Plants |
| `rl1/gefs_fetch.py` | Fetch archived public NOAA GEFS control forecasts (00 UTC run, 3-hourly, lead 3-54 h) for the grid point nearest to the site (DESIGN4 addition, F24 cells). Only single GRIB messages are read by HTTP Range |
| `rl1/lists.py` | Three separate lists of years, checked at the start of every run: training years, held-out years (choices and batch scores), exam years of the fold. |
| `rl1/month.py` | Batch 9, T: is a known energy of the next 30 days worth anything in the price of a tonne? Evaluation only, with a finished E (or other network) of a fold. Normal |
| `rl1/n4swap.py` | N4 (or any method of common.py) with F's tonne price table: evaluation only, the 70 real years. The tables come from rl1/whyE.py swap (whyE_{k}.pt, saved plant by plant); only the price of a missing tonne changes. |
| `rl1/n6.py` | Batch 11, N6: N5 (two-level outlook as input) with the battery level as a state, keep-warm from the battery, and the value as a sum of three heads by cost type |
| `rl1/near.py` | Batch 10, module v3: the next 24 hours, hour by hour. |
| `rl1/near17.py` | Batch 13 A3 (ii), control: courses that are real days of the training years. For every renewal the 64 most similar moments (same hour, season +-30 days |
| `rl1/net.py` | Batch 15 evaluation 1: tonnes owed with or without the tank (common.NET), N4 on its TRAINING years, plants 0 9 15, same three passes for both: price 5000 -> table -> table -> play. usage: python -m rl1.net --fold 3 --ck c3N4_u4500 |
| `rl1/newsize.py` | Does training on random sizes (G2) help on sizes that were never trained? 256 new plants (the search's candidates, seed 1) x left-out years 2008 / 2013 / 2019, one pass, the SAME price table for every network (E snapshot's own years, the played year left out). |
| `rl1/p15deg.py` | Outlook made worse step by step: mean of the courses = own + b (module - own), b = 1, .66, .33, 0 |
| `rl1/path72d.py` | Middle levels of the uncertainty test: the level is the AGE OF THE MAPS, 6 h or 12 h older than in b = 1 (24 and 48 h were measured first: they know nothing beyond the own site); the own site stays hourly up to now. |
| `rl1/path72r.py` | Batch 27, set B1: maps, module output and trajectories (b = 1) of the real years 2021-2025, by the code of the years before: map module 'Two' (as 2005-2020), own-site ridge, head w3, days 4-7. Nothing is trained here. |
| `rl1/path72s.py` | Batch 24 : forecasts from the own site only. Head w3 at b = 0, fed with nothing but the site's own past: wind speed at 50 m and the power made from it (720 h), calendar. No wind direction, no pressure, no map, no other station. |
| `rl1/path72x.py` | Batch 27, set B2: forecasts for the expanded (written) years of kasso_dataset1.zip, model new_network. There are no maps for them |
| `rl1/path72y.py` | Batch 30, step 1: forecasts WITHOUT maps (b = 0) for the real years 2021-2025, as for the expanded years (rl1/path72x.py: head w3 at b = 0, speed-only own-site ridge). Past of the first hours = the real December before. |
| `rl1/pick.py` | Batch 7: is a plant chosen with a known future worse to run? Choice on 5 train years only (2005/09/12/17/20), frozen; then the picks are operated by E, G6 and the foresight sweep on 2021-2023 and on the 9 other real train years. |
| `rl1/prices.py` | Batch 14, step 1: the price network. The LP decides the hour, the network says what is left at the end of its window (24 h ahead). |
| `rl1/reconcile.py` | Step 2: replay the cleaned labels through the hard-mode simulator with annual settlement, compare with the labels. Also a stress TEST with random actions (invariants only; not a result). |
| `rl1/reserve.py` | Year-end rule on the exam years: E and N4 (their own tonne tables, unchanged) aim at 8760 t + R in the closed loop; the five plants, all series of the left-out years. R was chosen on training years (rl1/yearend.py). usage |
| `rl1/rlstd.py` | Group "standard RL": PPO, SAC, TD3+BC in the hard-mode simulator. Train weather years and the 25 seen designs only. Episode = one calendar month, start state from the label of the hour before, r = 1.0. |
| `rl1/seen25.py` | bench rows on the 25 seen plants (like the in-training val numbers) from stored val results |
| `rl1/slack.py` | Plants 9 and 15 (tonne price near 0 once 8760 t are sure) in long calms, TRAINING years only: is hydrogen worth too little to N4? N4 plays all training series of the fold |
| `rl1/sun_get.py` | Batch 12, head A: hourly sun of Kasso before 2005, as pv capacity factor 0.86 GHI / 1000. NASA POWER archive: CERES hourly time chunk 0 (2001-01 .. |
| `rl1/vbat.py` | Batch 7, G3 (reduced): E with the battery as a state (3 levels) and as part of the action (rule = surplus in / deficit out, hold, full discharge), 48 tank levels, 3 prices, continued from E. |
| `rl1/xlsx.py` | Workbook rl1/out/RL_results.xlsx, regenerated from the evaluation files (out/eval/*.pt), the logs and out/jobs.json. No number is typed by hand. usage: bash scripts/jobs_json.sh (login node) then python -m rl1.xlsx (CPU job) |
| `rl1/yearend.py` | Year-end check, N4 on TRAINING years only. look: plants 9 and 15, years that end short by less than 60 t, last 8 weeks. fix: play all five plants with one changed rule for the tonnes owed |
