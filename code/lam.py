"""lambda* = largest Poisson mean such that P(Poisson(lambda) > B) <= alpha (bisection)."""
from scipy.stats import poisson
def lam_star(B, a=0.1):
    lo, hi = 0.0, float(B) + 50
    for _ in range(200):
        m = (lo + hi) / 2
        if poisson.sf(B, m) <= a: lo = m
        else: hi = m
    return lo
if __name__ == "__main__":
    for B in (1, 3, 6, 12):
        print(B, round(lam_star(B), 4), round(lam_star(2 * B), 4), "naive P(>B)", round(poisson.sf(B, B), 4))
    import math; print("n_min CP zero-viol", math.ceil(math.log(0.1) / math.log(0.9)))
