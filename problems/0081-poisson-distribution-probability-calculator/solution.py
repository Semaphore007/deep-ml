import math

def poisson_probability(k, lam):
    """
    Calculate the probability of observing exactly k events in a fixed interval,
    given the mean rate of events lam, using the Poisson distribution formula.
    :param k: Number of events (non-negative integer)
    :param lam: The average rate (mean) of occurrences in a fixed interval
    """
    if lam == 0:
        val = 1.0 if k == 0 else 0.0
    else:
        val = math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))
    return round(val, 5)