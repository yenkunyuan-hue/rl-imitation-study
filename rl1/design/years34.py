"""Batch 34: one cut of the years for everything. Printed by every program; stops on an overlap."""
TRAIN, DESIGN, EXAM = tuple(range(1981, 2005)), tuple(range(2005, 2016)), tuple(range(2016, 2026)); DONOR = (2001, 2002, 2003, 2004)


def guard(what, trained=(), played=(), part=None):
    """trained: years anything fitted here (or used from a file) has seen; played: years scored; part: 'design' | 'exam' | 'train', where the played years must lie"""
    t, p = sorted({int(y) for y in trained}), sorted({int(y) for y in played}); print(f"batch 34 | {what} | fitted on {t} | played {p} ({part})", flush=True); assert not set(TRAIN) & set(DESIGN) and not set(DESIGN) & set(EXAM) and not set(TRAIN) & set(EXAM)
    assert set(t) <= set(TRAIN), f"STOP: fitted on years outside 1981-2004: {set(t) - set(TRAIN)}"; assert not p or set(p) <= set(dict(design=DESIGN, exam=EXAM, train=TRAIN)[part]), f"STOP: played years outside {part}"; assert part == "train" or not set(t) & set(p), "STOP: overlap"
