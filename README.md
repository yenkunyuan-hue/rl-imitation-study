# RL and planning for an off-grid wind + PV + battery + hydrogen tank + methanol plant

Hourly operation of an islanded power-to-methanol plant that only knows the past weather. The repository holds the plant simulator, the training code of the value networks, the generator of weather courses, the planners built on them, the evaluation, and the linear-programming baselines.

## Start here: `rl_network/`

`rl_network/README.md` (in Chinese) describes the structure of the whole method, the path of every module and the weights. `rl_network/weights/` holds the value networks A, B (main version) and C, the trajectory heads and the price tables. Loading test: `cp -r rl_network/weights/out . && python -m rl_network.load_example`.

**Current version (1 January 2027).** Training 1981-2004, choice of the plant 2005-2015, exam 2016-2025, no folds. Programs in `rl1/design/`: `years34.py` (years and checks), `clean34.py` (weather and forecast files), `teach34.py` (foresight reference), `et34.py` (value networks), `fitr34.py` (setting r), `play34.py` (price tables, J, choice of the plant, exam). The main planner looks 48 h ahead on 256 trajectories merged to 16 (`rl1/reduce.py`).

The sections below describe the earlier version with folds; its steps still hold for the forecast networks.

## The method in short

1. **Value network E** (`rl1/vnet.py`): from the site's own last 48 h of wind and sun it gives the cost still to come for every state of the plant (tank level, methanol load, warm modules).
2. **Weather courses** (`rl1/path72c.py`, head `w3`): every hour, 256 possible courses of the next 72 h of wind, made from past weather maps and the site's own past. Sun courses are real days of the training years (`rl1/s1.py`). No external forecast is used.
3. **S1-min** (`rl1/cfit.py`, `rl1/fuse.py`): 17 of the courses are swept backwards over 24 h, each closed by E, and averaged by weight. The present hour's action is the minimum of cost now + that average.
4. **J** (`rl1/fuse.py`, class `Roll`): as S1-min, but inside a course the action is chosen as if only a forecast issued on the way were known. This is the main planner.
5. **Teacher** (`rl1/fores.py`): knows the whole real year. It is a reference, not a method that can be used.

Main number: settled cost in USD per required tonne of methanol (running cost, unserved power, cold starts, shortage), without the fixed cost, always paired by year.

## Folders

| folder | content |
|---|---|
| `rl1/` | the Python package: simulator, training, courses, planners, evaluation. List of files: `docs/MODULES.md`; names of the methods: `docs/NAMES.md` |
| `rl1/sim.py`, `rl1/params.py` | the plant: `Sim.step`, hard mode for evaluation, soft mode for training |
| `rl1/grid.py`, `rl1/fast.py` | one plant hour as a tensor function on a grid of states, and its fast version |
| `rl1/core/` | event game, fate of a kilogram, charged knowledge: three variants of the planner core |
| `rl1/realplant/` | plant with ageing and unequal electrolyser modules |
| `rl1/gapmap/` | 30 plant sizes: cost of each method against the teacher |
| `rl1/policy.py`, `closed.py`, `critic.py`, `rlstd.py` | earlier line: imitation, cost step, critic, and PPO / SAC / TD3+BC |
| `scripts/` | Slurm templates and the table scripts |
| `lp_baselines/` | rolling LP (`roll6.py`) and scenario LP (`scen_v14.py`) on the same plant and the same courses |

## Environment

Python 3.12, PyTorch 2 with CUDA, numpy, scipy. pandas and openpyxl for the workbook only. The downloads of the weather maps need numcodecs, `rl1/gefs_fetch.py` eccodes. The LP baselines need highspy, pandas and numba. One GPU with 16 GB or more is enough for every step.

The Slurm templates start everything in a Singularity image `~/my_container.sif`. Submit from the root of the repository:

    mkdir -p logs
    sbatch -J NAME scripts/any.sbatch 'python -m rl1.MODULE ...'

## Steps, in order

`k` is the fold (1 to 4), `g` the cross-fit group (0 to 2). The usage line at the top of each file has all options.

    # labels, simulator check
    python -m rl1.data
    python -m rl1.reconcile

    # weather maps (NASA POWER / MERRA-2) and the outlook modules
    python -m rl1.maps_get
    python -m rl1.sun_get
    python -m rl1.outlook2 train --seed 0
    python -m rl1.outlook3 two
    python -m rl1.first fit

    # courses: generator, mean, then the hourly head w3 (course folder p15wh3_b100)
    python -m rl1.p15gen train
    python -m rl1.p15mean train --group g --seed 0
    python -m rl1.p15mean means
    python -m rl1.path72c train --name w3 --g g
    python -m rl1.path72c gate --name w3 --levels 1,0
    python -m rl1.path72c write ...          # see the usage line

    # value network E and the network with outlook N4 (N4 only gives the price of a missing tonne)
    sbatch scripts/chain8.sbatch E k
    sbatch scripts/n4.sbatch k
    python -m rl1.n4table --fold k --ck ckN4_uSTOP --name N4      # ck = c1 ... c4, STOP in rl1/p15.py

    # planners: strength r of J, then whole years. P15 = folder of the courses
    P15=p15wh3_b100 python -m rl1.fuse fitr --fold k
    P15=p15wh3_b100 python -m rl1.fuse score --fold k --where held --arm J --low --name low
    P15=p15wh3_b100 python -m rl1.core.play --arm J --hours 48 --nc 64 --fold k --name h48c64

    # tables
    python scripts/pairtab.py "J|p15wh3_b100|J|low" "S1|p15wh3_b100|S|low" calendar

The list follows the usage lines of the files. It has not been run from an empty folder in one go, so a file from an earlier step may still be asked for.

## Rules of the comparison

- Current version: the years of training, plant choice and exam never overlap; the programs stop if they do.
- Settings are chosen on training and withheld years only. The exam years are played once.
- One set of settings for all levels of forecast quality.
- Folds 2 and 4 share the withheld years 1984, 1993 and 2002: average the folds of the same year first, then take the error over the 7 different years.

## Not in this repository

| missing | where it comes from |
|---|---|
| `data/RL1_MILP_dataset/` (only `params.json` is here) | labels of the MILP with known weather, from the separate design model (GAMSPy + CPLEX). The program that makes them is not here |
| synthetic weather years | separate weather-generation project |
| `../maps/` (one level above the repository) | `rl1/maps_get.py`, `rl1/maps_fine.py`, `rl1/sun_get.py` download them from NASA POWER |
| `out/`, `cache/`: courses, plays, tables and all weights except those in `rl_network/weights/` | made by the steps above |
| logs | made by the jobs |
| input folders of the LP baselines (`data/lp/`, `work/`) | course files written by `rl1/gapmap/export.py` and `rl1.p15 export`, prepared by `lp_baselines/gap_prep.py`, `clean_mean.py`, `join_halves.py` |
