import numpy as np
from fractions import Fraction

from game import morra_matrix, LABELS
from equilibrium import compute_equilibrium


def test_morra_equilibrium() -> None:

    A = morra_matrix()
    p1, p2, value = compute_equilibrium(A)

    print(f"Nash equilibrium profiles:\n")
    print("Action | Alice | Bob")
    print("-" * 25)

    for i, label in enumerate(LABELS):

        a = Fraction(float(p1[i])).limit_denominator()
        b = Fraction(float(p2[i])).limit_denominator()

        print(f"{label:6s} | {str(a):5s} | {str(b):5s}")

    print(f"\nGame value: {round(float(value))}")

    # check game value
    assert np.isclose(value, 0.0)

    # check prob distrs
    assert np.isclose(p1.sum(), 1.0)
    assert np.isclose(p2.sum(), 1.0)
    assert np.all(p1 >= -1e-9)
    assert np.all(p2 >= -1e-9)

    # check equilibrium saddle-point gap
    gap = (A @ p2).max() - (p1 @ A).min()
    print(f"Saddle-point gap: {gap:.2f}")
    assert np.isclose(gap, 0.0)

    # ref equilibrium
    reference = np.zeros(9)

    reference[2] = 5 / 12  # action 1-3
    reference[4] = 4 / 12  # action 2-2
    reference[6] = 3 / 12  # action 3-1

    ref_gap = (A @ reference).max() - (reference @ A).min()
    print(f"Reference equilibrium gap: {ref_gap:.2f}")
    assert np.isclose(ref_gap, 0.0)
    