"""Numerically check a four-logit equal-tail construction in high precision."""

from decimal import Decimal, localcontext
import json


D = Decimal


def inner(left, right):
    return sum(x * y for x, y in zip(left, right, strict=True))


def bisection(fn, low, high):
    low_value = fn(low)
    if low_value * fn(high) >= 0:
        raise ValueError("A sign-changing bracket is required")
    for _ in range(270):
        middle = (low + high) / 2
        value = fn(middle)
        if value == 0 or middle in (low, high):
            return middle
        if value * low_value > 0:
            low, low_value = middle, value
        else:
            high = middle
    return (low + high) / 2


def moved_probability(start, direction, eta):
    weights = [p * (-eta * v).exp() for p, v in zip(start, direction, strict=True)]
    total = sum(weights)
    return [w / total for w in weights]


def measure(s, q, xi):
    with localcontext() as precision:
        precision.prec = 78
        s, q, xi = map(D, (s, q, xi))
        assert 0 < 4 * q < s < 1 and 0 < xi < q / 3
        start = [s / 3] * 3 + [1 - s]
        g = [(s - q) / 3] * 3 + [q - s]
        d = [xi, -xi, D(0), D(0)]
        full = [[a + sign * b for a, b in zip(g, d, strict=True)] for sign in (-1, 1)]
        normal = inner(g, g).sqrt()
        norm = inner(full[0], full[0]).sqrt()
        nuisance = [D(1) / D(6).sqrt()] * 2 + [-D(2) / D(6).sqrt(), D(0)]
        eta = bisection(lambda h: sum(moved_probability(start, full[0], h)[:3]) - 4 * q, D(0), D(100))

        def direction(length):
            leftover = max(D(0), norm * norm - length * length).sqrt()
            return [length * _g / normal + leftover * u for _g, u in zip(g, nuisance, strict=True)]

        alpha = bisection(lambda a: sum(moved_probability(start, direction(a), eta)[:3]) - 4 * q, D(0), norm)
        v = direction(alpha)
        column = [x / inner(v, g).sqrt() for x in v]
        restricted = [[x * inner(column, a) for x in column] for a in full]
        steps = full + restricted
        final = [moved_probability(start, grad, eta) for grad in steps]
        rms = [eta * inner(a, a).sqrt() / 2 for a in steps]
        mass = [sum(p[:3]) for p in final]
        law = [[x / m for x in p[:3]] for p, m in zip(final, mass, strict=True)]
        direction_tv = [sum(abs(a - b) for a, b in zip(law[i], law[i + 1], strict=True)) / 2 for i in (0, 2)]
        assert max(rms) - min(rms) < D("1e-68")
        assert max(abs(m - 4 * q) for m in mass) < D("1e-68")
        assert direction_tv[0] > D("1e-5") and direction_tv[1] < D("1e-68")
        return {"s": float(s), "q": float(q), "xi": float(xi), "learning_rate": float(eta),
                "centered_rms": [float(x) for x in rms], "attained_tail_masses": [float(x) for x in mass],
                "conditional_tv_full": float(direction_tv[0]), "conditional_tv_restricted": float(direction_tv[1]),
                "maximum_rms_error": float(max(rms) - min(rms)),
                "maximum_attained_tail_mass_error": float(max(abs(m - 4 * q) for m in mass))}


if __name__ == "__main__":
    points = ((".35", ".050", ".012"), (".1", ".013", ".003"), (".8", ".14", ".025"))
    print(json.dumps({"status":"independent_four_logit_construction_checked",
                      "scope":"Deterministic Decimal verification of the analytical example.",
                      "cases":[measure(*point) for point in points]}, indent=2, allow_nan=False))
