import numpy as np
from fractions import Fraction

from game import matching_pennies_matrix
from equilibrium import compute_equilibrium
from simulation import run_fp


def test_fp_matching_pennies() -> None:

    A = matching_pennies_matrix()
    p1, p2, value = compute_equilibrium(A)
    print(f"Equilibrium: \nAlice: {p1}\nBob: {p2}\nGame value: {round(float(value))}")

    r = run_fp(A, rounds=8, initial=(0, 0), tie_break="first")
    m = r.metrics
    labels = ("H", "T")

    print("\nRound | Alice | Bob | p_A(H) | p_B(H) | Gap")
    print("-" * 50)

    for t in range(8):
        p_a = Fraction(float(m["p1"][t, 0])).limit_denominator()
        p_b = Fraction(float(m["p2"][t, 0])).limit_denominator()
        gap = Fraction(float(m["gap"][t])).limit_denominator()

        print(
            f"{t + 1:5d} | "
            f"{labels[r.actions1[t]]:5s} | "
            f"{labels[r.actions2[t]]:3s} | "
            f"{str(p_a):>6s} | "
            f"{str(p_b):>6s} | "
            f"{str(gap):>4s}"
        )

    print("\nFinal empirical strategies:")
    print("Player 1:", [str(Fraction(float(p)).limit_denominator()) for p in m["p1"][-1]])
    print("Player 2:", [str(Fraction(float(p)).limit_denominator()) for p in m["p2"][-1]])
    print("Final gap:", Fraction(float(m["gap"][-1])).limit_denominator())

    # --- Correctness checks ---
    # ref equilibrium
    np.testing.assert_allclose(p1, [0.5, 0.5])
    np.testing.assert_allclose(p2, [0.5, 0.5])
    assert np.isclose(value, 0.0)
    
    # expected action sequences
    np.testing.assert_array_equal(r.actions1, [0, 0, 0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(r.actions2, [0, 1, 1, 1, 1, 1, 0, 0])

    # final empirical strategies
    np.testing.assert_allclose(m["p1"][-1], [3/8, 5/8])
    np.testing.assert_allclose(m["p2"][-1], [3/8, 5/8])

    # saddle-point gap after each round
    np.testing.assert_allclose(m["gap"], [2, 1, 4/3, 1, 4/5, 2/3, 4/7, 1/2])
    