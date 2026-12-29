"""join two part files of a withheld play (rows: plant x year) into one: python scripts/merge64.py LEVEL FOLD c64a c64b c64"""
import sys, torch
lev, k, *q = sys.argv[1:]; A, B, N = q
def join(a, b, na, nb, path=""):
    if torch.is_tensor(a):
        ax = [i for i in range(a.dim()) if a.shape[i] == 5 * na and b.shape[i] == 5 * nb]
        if not ax: print("  kept from the first part:", path, tuple(a.shape)); return a
        i = ax[0]; f = lambda x, n: x.movedim(i, 0).reshape(5, n, *x.movedim(i, 0).shape[1:]); z = torch.cat([f(a, na), f(b, nb)], 1); return z.reshape(-1, *z.shape[2:]).movedim(0, i)
    if isinstance(a, dict): return {v: (list(a[v]) + list(b[v]) if v == "years" else join(a[v], b[v], na, nb, path + "/" + str(v))) for v in a}
    print("  kept from the first part:", path, str(a)[:80]); return a
for p in ("held_J", "hours_held_J"):
    a, b = [torch.load(f"out/{lev}/{p}_{k}_r{n}.pt", map_location="cpu") for n in (A, B)]; na, nb = len(a["years"]), len(b["years"]); z = join(a, b, na, nb)
    old = torch.load(f"out/{lev}/{p}_{k}_rlow.pt", map_location="cpu"); assert list(old["years"]) == list(z["years"]), (old["years"], z["years"])
    if "res" in z: assert all(z["res"][v].shape == old["res"][v].shape for v in ("settled", "short", "uns", "coldc"))
    else: assert z["x"].shape == old["x"].shape
    torch.save(z, f"out/{lev}/{p}_{k}_r{N}.pt"); print(p, k, z["years"])
