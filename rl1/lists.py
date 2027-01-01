"""Three separate lists of years, checked at the start of every run: training years, held-out years (choices and batch scores), exam years of the fold."""
from .common import FOLD


def check(k, scored, used, strict=True):
    """scored: years played in this run; used: {name of a trained part: its training years}. Stops on an exam year in training, or on a held-out year in training if strict (otherwise the run is a control and says so)."""
    from .p15 import HELD15
    ex, he = set(FOLD[k]), set(HELD15[k]); assert not ex & he, "exam and held-out lists overlap"; assert not set(scored) & ex, f"exam years in this run: {set(scored) & ex}"; assert set(scored) <= he, "years outside the held-out list"
    print(f"lists of fold {k}: exam {sorted(ex)} | held out {sorted(he)}", flush=True)
    for n, y in used.items():
        y = {int(v) for v in y}; assert not y & ex, f"{n}: exam years in training {y & ex}"; bad = sorted(y & he); print(f"   {n}: trained on {sorted(y)}; exam years in it: none; held-out years in it: {bad or 'none'}", flush=True); assert not (strict and bad), f"{n}: held-out years in training {bad}"
        if bad: print(f"   CONTROL RUN: {n} has seen {bad}", flush=True)
