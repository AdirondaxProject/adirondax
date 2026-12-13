# Flux compression

Simulate a pulsed power generator driving an imploding liner

Philip Mocz (2026)

Usage:

```console
python flux_compression.py
```

Needs `spicex` for the circuit, from
[`requirements-examples.txt`](../../requirements-examples.txt).

Takes around 6 minutes to run on my macbook (cpu).

The same problem can also be run on a Cartesian slice across the axis:

```console
python flux_compression.py --geometry cartesian
```

Nothing varies along the axis, so the slice loses nothing: the azimuthal field
lies in the plane, the current runs out of it, and the liner is a ring. The
electrodes are circles cut out of the square mesh and filled in as ghost cells
each step. The 1/r field is not in exact force balance on a square grid, so
this mode uses a heavier pseudo-vacuum (10⁻⁸ kg/m³, still under 1% of the
liner's mass), the more diffusive LLF solver, and a floor on the vacuum's gas
pressure. It writes `output_cartesian.png` and `checkpoints_cartesian/`, and
takes around 20 minutes on a laptop cpu at its default resolution (`--res 1`,
the cell size of the cylindrical mesh at `--res 1`).

A capacitor bank drives current through a coaxial device. An 80 µg liner sits
between a driven vacuum and a trapped one, and is imploded by the current
outside while the flux compressed inside pushes back, so it rings rather than
collapsing. The vacuum is an ideal, perfectly conducting fluid, not a resistive
one. All of the mass is in a thin shell, so the problem also reduces to four
ordinary differential equations, which the script integrates and plots against.


## Simulation snapshots

<div style="display:flex;flex-wrap:wrap;gap:8px">
  <img src="output.png" alt="output" width="45%"/>
  <img src="movie.gif" alt="movie" width="25%"/>
</div>


## References

[Beresnyak, A. et al.; Simulating a pulsed power-driven plasma with ideal MHD (2022)](https://arxiv.org/abs/2205.03358)

[White, D.A.; Using the Sherman-Morrison-Woodbury Formula for Coupling External Circuits With FEM for Simulation of Eddy Current Problems. IEEE Transactions on Magnetics (2009)](https://ieeexplore.ieee.org/document/5257212)
