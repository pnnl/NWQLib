"""Estimate a molecular-model ground energy with guided occupation measurements on Aer."""

from nwqlib import ActiveSpaceProblem, solve
from nwqlib.algorithms import QSCI
from nwqlib.operators import ingest_fermion


# Modes 0..4 are alpha, 5..9 are beta; spatial orbitals 0 and 1 are occupied.
REFERENCE = (0, 1, 5, 6)
HOPS = ((3, 0.30), (4, 0.18))


def example_problem():
    rows = []
    for spin in (0, 5):
        for i, energy in enumerate((-1.0, -0.6, 0.3, 0.5, 0.8)):
            k = spin + i
            rows.append((energy, ((k, 1), (k, 0))))

    # Move the electron pair from spatial orbital 0 to 2, and back.
    rows.extend([
        (-0.4, ((2, 1), (7, 1), (5, 0), (0, 0))),
        (-0.4, ((0, 1), (5, 1), (7, 0), (2, 0))),
    ])
    # Hopping out of orbital 1 requires the opposite spin to occupy orbital 2.
    for spin, spectator in ((0, 7), (5, 2)):
        src = spin + 1
        for target, coupling in HOPS:
            dst = spin + target
            for a, i in ((dst, src), (src, dst)):
                rows.append((coupling, ((a, 1), (spectator, 1), (spectator, 0), (i, 0))))

    return ActiveSpaceProblem(
        H=ingest_fermion(rows, num_modes=10),
        alpha_modes=tuple(range(5)), beta_modes=tuple(range(5, 10)),
        n_alpha=2, n_beta=2, spin_orbitals="restricted",
        orbital_basis="five spatial orbitals", unit="Hartree",
    )


if __name__ == "__main__":
    problem = example_problem()
    result = solve(problem, method=QSCI(reference=REFERENCE), shots=64, seed=7, progress=False)
    print(f"Ground-state energy: {result.eigenvalue:.9f} Ha")
    print(f"Shots: {result.pools.returned_shots}, in sector: {result.pools.sector_shots}")
    print(f"Determinants in the final expansion: {result.dimension}")
