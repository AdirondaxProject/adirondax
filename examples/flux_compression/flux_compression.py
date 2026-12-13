import argparse
import glob
import os
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import spicex

import adirondax as adx
from adirondax import coupled_step
from adirondax.hydro.common2d import get_avg, get_curl
from adirondax.hydro.geometry import get_geometry
from adirondax.hydro.mhd2d import hydro_mhd2d_fluxes, hydro_mhd2d_timestep

jax.config.update("jax_enable_x64", True)

"""
Flux compression: a pulsed power generator driving an imploding liner

Philip Mocz (2026)

This is the cylindrical verification problem of Beresnyak et al. (2022). A
capacitor bank drives current through a coaxial device. The current sits in the
vacuum outside a thin annular liner, whose magnetic pressure pushes the liner
inwards; the flux trapped inside is compressed and pushes back, so the liner
rings rather than simply collapsing.

The simulation is coupled to a circuit model;ed with SpiceX.

The problem can be run in two geometries ('--geometry'):
  cylindrical  axisymmetric (R, z), with the azimuthal field B_phi out of the
               plane; the electrodes are the boundaries of the mesh.
  cartesian    a slice (x, y) across the axis, which loses nothing as nothing
               varies along it: B_phi lies in the plane, the current runs out of
               it, and the liner is a ring. The electrodes are circles cut out
               of the square mesh, whose cells are filled in each step as ghost
               cells: the gas from its mirror image across the electrode, and
               the field from a vector potential A_z, which is held fixed in
               the inner electrode (freezing the flux inside the liner) and set
               by the generator's current outside the outer one. The 1/r
               field is not in exact force balance on the square grid, so this
               mode uses a heavier pseudo-vacuum, the LLF solver and a floor on
               the vacuum's gas pressure (see RHO_VAC_CARTESIAN).
"""

# Physical constants and parameters.
MU0 = 4.0e-7 * jnp.pi
L_Z = 0.60  # device length (m)
R_MIN = 0.08  # inner electrode (m)
R_0 = 0.18  # initial liner radius (m)
R_MAX = 0.20  # outer electrode, where the generator feeds in (m)
MASS = 80.0e-9  # liner mass (kg), i.e. 80 ug
RHO_VAC = 1.0e-10  # "vacuum" density (kg/m^3)
C_BANK = 1.0e-6  # capacitance (F)
L_BANK = 700.0e-9  # inductance (H)
V_BANK = 6.0e5  # initial capacitor voltage (V)
I_INIT = 2.0e5  # initial current (A)
GAMMA = 5.0 / 3.0
T_END = 2.0e-6  # two full rings (s)

# The magnetic field is carried in units where mu0 = 1, so a current maps to a
# field as B = sqrt(mu0) I / (2 pi r).
SQRT_MU0 = jnp.sqrt(MU0)

# the evolved fields, and their names in the hydro solver
HYDRO_KEYS = {
    "rho": "rho",
    "vx": "vx",
    "vy": "vy",
    "P": "P",
    "bx": "bx",
    "by": "by",
    "vphi": "vz",
    "bphi": "bz",
}
# (A_deep is the vector potential deep inside the inner electrode, which fixes
# the gauge in which the field is rebuilt from its faces each step)
CARTESIAN_KEYS = {k: k for k in ("rho", "vx", "vy", "P", "bx", "by", "A_deep")}

# Cartesian slice: the mesh extends this many cells past the outer electrode.
# The field of the current carried on each electrode is continued for
# FIELD_CELLS into it, so that the staircase edge of the electrode, where the
# field stops, lies among ghost cells (beyond, inside the conductor, there is
# no field).
GHOST_CELLS = 6
FIELD_CELLS = 4

# The 1/r field is not in exact force balance on a square grid, and the error
# drives a vacuum as tenuous as that of the cylindrical mesh to near the speed
# of light, and its gas pressure (a ten-thousandth of the field's) negative. So
# the Cartesian slice uses a heavier pseudo-vacuum (still under 1% of the
# liner's mass, and with ten times the timestep), the more diffusive LLF
# solver, and a floor on the gas pressure of the vacuum, at this fraction of
# its initial value.
RHO_VAC_CARTESIAN = 1.0e-8  # "vacuum" density of the Cartesian slice (kg/m^3)
RIEMANN_SOLVER_CARTESIAN = "llf"
P_FLOOR_FRACTION = 0.1


def b_phi(current, radius):
    """Azimuthal field of a line current, in code units"""
    return SQRT_MU0 * current / (2.0 * jnp.pi * radius)


def a_z(current, radius):
    """Vector potential of a line current, B = curl(A_z z), in code units"""
    return -SQRT_MU0 * current / (2.0 * jnp.pi) * jnp.log(radius)


def inductance_outer(r):
    return (MU0 / (2.0 * jnp.pi)) * L_Z * jnp.log(R_MAX / r)


def inductance_inner(r):
    return (MU0 / (2.0 * jnp.pi)) * L_Z * jnp.log(r / R_MIN)


def reference_solution(n_steps=200000, t_end=T_END):
    mu = float(MU0)

    def dl1(r):
        return -(mu / (2.0 * np.pi)) * L_Z / r

    def l1(r):
        return (mu / (2.0 * np.pi)) * L_Z * np.log(R_MAX / r)

    def l2(r):
        return (mu / (2.0 * np.pi)) * L_Z * np.log(r / R_MIN)

    def deriv(y):
        r, v, q, i = y
        i2 = I_INIT * l2(R_0) / l2(r)  # flux conserved inside
        di = (q / C_BANK - i * dl1(r) * v) / (L_BANK + l1(r))
        dv = 0.5 * dl1(r) * (i**2 - i2**2) / MASS
        return np.array([v, dv, -i, di])

    dt = t_end / n_steps
    y = np.array([R_0, 0.0, C_BANK * V_BANK, I_INIT])
    out = np.empty((n_steps + 1, 4))
    out[0] = y
    for k in range(n_steps):
        k1 = deriv(y)
        k2 = deriv(y + 0.5 * dt * k1)
        k3 = deriv(y + 0.5 * dt * k2)
        k4 = deriv(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out[k + 1] = y
    return np.linspace(0.0, t_end, n_steps + 1), out


def set_up_simulation(resolution_multiplier=4, save=True, geometry="cylindrical"):
    if geometry == "cartesian":
        return set_up_cartesian(resolution_multiplier, save)

    nR = 50 * resolution_multiplier
    nz = 4
    t_stop = T_END

    params = {
        "physics": {
            "hydro": True,
            "magnetic": True,
            "rotation": True,
        },
        "mesh": {
            "geometry": "cylindrical",
            "resolution": [nR, nz],
            "origin": [R_MIN, 0.0],
            "box_size": [R_MAX - R_MIN, L_Z],
            "boundary_condition": ["driven", "periodic"],
        },
        "time": {"span": t_stop, "num_timesteps": -1},
        "output": {"num_checkpoints": 100, "save": save},
        "hydro": {
            "eos": {"type": "ideal", "gamma": GAMMA},
            "riemann_solver": "hlld",
            "slope_limiting": True,
            "cfl": 0.3,
        },
    }

    sim = adx.Simulation(params)

    # Initial conditions
    sim.state["t"] = jnp.array(0.0)
    R, _ = sim.mesh
    dR = (R_MAX - R_MIN) / nR

    # the liner: all of the mass in a thin shell at R_0
    shell = jnp.abs(R - R_0) < 2.0 * dR
    shell_volume = 2.0 * jnp.pi * R_0 * (4.0 * dR) * L_Z
    rho = RHO_VAC + shell * (MASS / shell_volume)

    field = b_phi(I_INIT, R)
    p_gas = 1.0e-4 * 0.5 * jnp.max(field) ** 2

    didt = V_BANK / (L_BANK + inductance_outer(R_0))
    v_r = jnp.where(R > R_0, -(didt / I_INIT) * R * jnp.log(R / R_0), 0.0)

    sim.state["rho"] = rho
    sim.state["vx"] = v_r
    sim.state["vy"] = jnp.zeros(R.shape)
    sim.state["bx"] = jnp.zeros(R.shape)  # b_R
    sim.state["by"] = jnp.zeros(R.shape)  # b_z
    sim.state["vphi"] = jnp.zeros(R.shape)
    sim.state["bphi"] = field
    sim.state["P"] = p_gas + 0.5 * field**2

    return sim


def set_up_cartesian(resolution_multiplier=4, save=True):
    # the same cell size as the cylindrical mesh, on a square that holds the
    # outer electrode and a few cells beyond it
    dx = (R_MAX - R_MIN) / (50 * resolution_multiplier)
    n_half = int(np.ceil(R_MAX / dx)) + GHOST_CELLS
    half_width = n_half * dx

    params = {
        "physics": {
            "hydro": True,
            "magnetic": True,
        },
        "mesh": {
            "geometry": "cartesian",
            "resolution": [2 * n_half, 2 * n_half],
            "origin": [-half_width, -half_width],
            "box_size": [2.0 * half_width, 2.0 * half_width],
            "boundary_condition": ["periodic", "periodic"],
        },
        "time": {"span": T_END, "num_timesteps": -1},
        "output": {"num_checkpoints": 100, "save": save},
        "hydro": {
            "eos": {"type": "ideal", "gamma": GAMMA},
            "riemann_solver": RIEMANN_SOLVER_CARTESIAN,
            "slope_limiting": True,
            "cfl": 0.3,
        },
    }

    sim = adx.Simulation(params)
    lay = cartesian_layout(sim)
    X, Y, r = lay["X"], lay["Y"], lay["r"]

    # Initial conditions
    sim.state["t"] = jnp.array(0.0)

    # the liner: a ring of cells holding exactly the liner's mass per length
    shell = jnp.abs(r - R_0) < 2.0 * dx
    rho_shell = MASS / L_Z / (jnp.sum(shell) * dx**2)
    rho = RHO_VAC_CARTESIAN + shell * rho_shell

    # the field of the initial current, from the vector potential on the cell
    # corners, continued a few cells into the electrodes
    A = a_z(I_INIT, jnp.clip(lay["r_corner"], lay["r_band"], lay["r_field"]))
    bx, by = get_curl(A, dx, dx)
    Bx, By = get_avg(bx, by)
    p_gas = vacuum_gas_pressure(dx)

    didt = V_BANK / (L_BANK + inductance_outer(R_0))
    v_r = jnp.where(r > R_0, -(didt / I_INIT) * r * jnp.log(r / R_0), 0.0)

    sim.state["rho"] = rho
    sim.state["vx"] = v_r * X / r
    sim.state["vy"] = v_r * Y / r
    sim.state["bx"] = bx
    sim.state["by"] = by
    sim.state["P"] = p_gas + 0.5 * (Bx**2 + By**2)
    sim.state["A_deep"] = a_z(I_INIT, lay["r_band"])

    return sim


def vacuum_gas_pressure(dx):
    """The initial gas pressure: a ten-thousandth of the largest field's"""
    return 1.0e-4 * 0.5 * b_phi(I_INIT, R_MIN + 0.5 * dx) ** 2


def cartesian_layout(sim):
    """
    The masks and mirror images of the Cartesian slice: the cells inside the
    inner electrode and outside the outer one are ghost cells, each filled from
    its mirror image across the electrode
    """
    dx = sim.box_size[0] / sim.resolution[0]
    x0 = sim.origin[0]
    X, Y = sim.mesh
    r = jnp.sqrt(X**2 + Y**2)
    e_x, e_y = X / r, Y / r
    # A_z, like the library's curl, lives on the upper-right corner of a cell
    r_corner = jnp.sqrt((X + 0.5 * dx) ** 2 + (Y + 0.5 * dx) ** 2)

    inner = r < R_MIN
    outer = r > R_MAX
    r_image = jnp.where(inner, 2.0 * R_MIN - r, jnp.where(outer, 2.0 * R_MAX - r, r))
    r_image = jnp.clip(r_image, R_MIN, R_MAX)

    return {
        "dx": dx,
        "X": X,
        "Y": Y,
        "r": r,
        "e_x": e_x,
        "e_y": e_y,
        "inner": inner,
        "outer": outer,
        "ghost": inner | outer,
        "fluid": ~(inner | outer),
        # the image of each ghost cell, as fractional cell indices
        "r_image": r_image,
        "image": ((e_x * r_image - x0) / dx - 0.5, (e_y * r_image - x0) / dx - 0.5),
        # how far outside the outer electrode, for extrapolating the inflow
        "dr_out": jnp.clip(r - r_image, 0.0, 3.0 * dx),
        # the fluid cells along the outer electrode, where the voltage is read
        "edge": (r > R_MAX - dx) & (r <= R_MAX),
        "r_corner": r_corner,
        "r_band": R_MIN - FIELD_CELLS * dx,
        "r_field": R_MAX + FIELD_CELLS * dx,
        "inner_corner": r_corner < R_MIN,
        "outer_corner": r_corner > R_MAX,
        # the fluid corners along each electrode, where its current is read off
        "inner_edge_corner": (r_corner >= R_MIN) & (r_corner < R_MIN + 2.0 * dx),
        "edge_corner": (r_corner > R_MAX - 2.0 * dx) & (r_corner <= R_MAX),
        "deep_corner": r_corner < R_MIN - (FIELD_CELLS + 1) * dx,
        "p_floor": P_FLOOR_FRACTION * vacuum_gas_pressure(dx),
    }


def vector_potential(bx, by, lay, A_deep):
    """
    A_z on the cell corners, from the face-centered field (the inverse of
    get_curl, which it matches exactly while div B = 0), in the gauge in which
    it is A_deep deep inside the inner electrode, where there is no field
    """
    dx = lay["dx"]
    # A[i, j] = A[i - 1, j] - by[i, j] dx  and  A[i, j] = A[i, j - 1] + bx[i, j] dx
    first = -dx * (jnp.cumsum(by[:, 0]) - by[0, 0])
    A = first[:, None] + dx * (jnp.cumsum(bx, axis=1) - bx[:, :1])
    deep = lay["deep_corner"]
    offset = jnp.sum(jnp.where(deep, A, 0.0)) / jnp.sum(deep)
    return A - offset + A_deep


def fill_ghost_cells(state, current, didt, lay):
    """
    Fill in the electrodes of the Cartesian slice for the generator current:
    the counterpart of ghost_values for the cylindrical mesh
    """
    dx = lay["dx"]
    inner, outer = lay["inner"], lay["outer"]
    e_x, e_y = lay["e_x"], lay["e_y"]
    r_c = lay["r_corner"]

    # The field, from A_z. The inner electrode is a perfect conductor: A_z is
    # fixed on its surface, which freezes the flux between it and the liner,
    # and continues inwards as the field of the current it carries (read off
    # the fluid just outside it). Outside the outer electrode, the field of
    # the generator's current, continuing the potential at the electrode (read
    # off the fluid just inside it, where the field is that of the enclosed
    # current too).
    A = vector_potential(state["bx"], state["by"], lay, state["A_deep"])
    A_surface = a_z(I_INIT, R_MIN)
    ring = lay["inner_edge_corner"]
    shape = a_z(1.0, r_c) - a_z(1.0, R_MIN)
    current_inner = jnp.sum(jnp.where(ring, shape * (A - A_surface), 0.0)) / jnp.sum(
        jnp.where(ring, shape**2, 0.0)
    )
    A_in = A_surface + current_inner * (
        a_z(1.0, jnp.maximum(r_c, lay["r_band"])) - a_z(1.0, R_MIN)
    )
    A_deep = A_surface + current_inner * (a_z(1.0, lay["r_band"]) - a_z(1.0, R_MIN))

    ring = lay["edge_corner"]
    A_edge = jnp.sum(
        jnp.where(ring, A - a_z(current, r_c) + a_z(current, R_MAX), 0.0)
    ) / jnp.sum(ring)
    A_out = (
        A_edge + a_z(current, jnp.minimum(r_c, lay["r_field"])) - a_z(current, R_MAX)
    )
    A = jnp.where(lay["inner_corner"], A_in, A)
    A = jnp.where(lay["outer_corner"], A_out, A)
    bx, by = get_curl(A, dx, dx)

    # resetting the faces along the electrodes changes the field of the cells
    # beside them; the electrode supplies the change in field energy, and
    # leaves their gas pressure as it was (the gas holds a ten-thousandth of
    # the energy, so it could not absorb the change)
    Bx_old, By_old = get_avg(state["bx"], state["by"])
    Bx, By = get_avg(bx, by)
    B_sq = Bx**2 + By**2
    P = state["P"] + 0.5 * (B_sq - Bx_old**2 - By_old**2)
    # the floor on the gas pressure (see P_FLOOR_FRACTION)
    P = jnp.maximum(P - 0.5 * B_sq, lay["p_floor"]) + 0.5 * B_sq

    def image(f):
        # interpolated from the fluid cells alone: the ghost cells among them
        # still hold whatever the last step made of them
        def interp(g):
            return jax.scipy.ndimage.map_coordinates(
                g, lay["image"], order=1, mode="nearest"
            )

        fluid = lay["fluid"].astype(f.dtype)
        return interp(f * fluid) / jnp.maximum(interp(fluid), 1.0e-12)

    rho_i = image(state["rho"])
    # (floored, as the ghost cells are boundary data that must stay physical)
    pgas_i = jnp.maximum(image(P - 0.5 * B_sq), lay["p_floor"])
    vx_i, vy_i = image(state["vx"]), image(state["vy"])
    v_r = vx_i * e_x + vy_i * e_y
    v_t = vy_i * e_x - vx_i * e_y

    # inner electrode: a wall, mirroring the radial velocity and the density.
    # Outer electrode: vacuum flowing in, its radial velocity extrapolated as
    # for the cylindrical mesh. Both carry the gas pressure of the image, under
    # their own field.
    v_r_out = v_r + lay["dr_out"] * (v_r / lay["r_image"] - didt / current)
    v_r = jnp.where(inner, -v_r, v_r_out)
    ghost = {
        "rho": jnp.where(inner, rho_i, RHO_VAC_CARTESIAN),
        "vx": v_r * e_x - v_t * e_y,
        "vy": v_r * e_y + v_t * e_x,
        "P": pgas_i + 0.5 * B_sq,
    }
    fields = {"rho": state["rho"], "vx": state["vx"], "vy": state["vy"], "P": P}
    filled = {k: jnp.where(lay["ghost"], ghost[k], f) for k, f in fields.items()}
    filled["bx"], filled["by"] = bx, by
    filled["A_deep"] = A_deep
    return filled


def port_voltage_cartesian(state, lay):
    """The device voltage, from E_z = -(v x B)_z along the outer electrode"""
    Bx, By = get_avg(state["bx"], state["by"])
    e_z = -(state["vx"] * By - state["vy"] * Bx) * SQRT_MU0
    edge = lay["edge"]
    return jnp.sum(jnp.where(edge, e_z, 0.0)) / jnp.sum(edge) * L_Z


def build_circuit():
    circuit = spicex.Circuit(n_nodes=3)
    circuit.add_capacitor(1, 0, C_BANK)
    circuit.add_inductor(1, 2, L_BANK)
    circuit.add_voltage_source(0, 2, 0.0)  # the device; driven by the plasma
    return circuit


def port_voltage(state, geom_r_edge):
    e_z = -state["vx"][-1, :] * state["bz"][-1, :] * SQRT_MU0
    return jnp.mean(e_z) * L_Z


def ghost_values(state, current, didt, r_edge, r_ghost, dR):
    rho, vx, vy, P = state["rho"], state["vx"], state["vy"], state["P"]
    by, vz, bz = state["by"], state["vz"], state["bz"]
    zeros = jnp.zeros_like(rho[0:1, :])

    v_edge = vx[-1:, :]
    v_ghost = v_edge + dR * (v_edge / r_edge - didt / current)
    field_ghost = b_phi(current, r_ghost) * jnp.ones_like(zeros)
    p_gas = P[-1:, :] - 0.5 * bz[-1:, :] ** 2

    return {
        "rho": (rho[0:1, :], RHO_VAC * jnp.ones_like(zeros)),
        "vx": (-vx[0:1, :], v_ghost),
        "vy": (vy[0:1, :], vy[-1:, :]),
        "P": (P[0:1, :], p_gas + 0.5 * field_ghost**2),
        "bx": (zeros, zeros),
        "by": (by[0:1, :], by[-1:, :]),
        "vz": (vz[0:1, :], vz[-1:, :]),
        "bz": (bz[0:1, :], field_ghost),
    }


def cylindrical_model(sim):
    """The plasma step, timestep and diagnostics of the cylindrical mesh"""
    nR, nz = sim.resolution
    dR = (R_MAX - R_MIN) / nR
    geom = get_geometry("cylindrical", sim.box_size, sim.resolution, r_min=R_MIN)
    geom_work = get_geometry(
        "cylindrical", sim.box_size, sim.resolution, num_ghost_x=1, r_min=R_MIN
    )
    r_edge = R_MAX - 0.5 * dR
    r_ghost = R_MAX + 0.5 * dR
    radius = np.asarray(sim.mesh[0])

    def load(state, current, didt, dt):
        ghost = ghost_values(state, current, didt, r_edge, r_ghost, dR)
        new = hydro_mhd2d_fluxes(
            state,
            geom_work,
            dt,
            gamma=GAMMA,
            riemann_solver="hlld",
            slope_limiting=True,
            bc_x="driven",
            ghost_x=ghost,
        )
        return new, port_voltage(new, r_edge)

    return {
        "keys": HYDRO_KEYS,
        "load": load,
        "timestep": lambda state: hydro_mhd2d_timestep(state, GAMMA, dR, L_Z / nz),
        "weights": np.asarray(geom["vol"]) * np.ones(sim.resolution),
        "radius": radius,
        "radial_velocity": lambda state: np.asarray(state["vx"]),
        "snapshot": lambda state: np.asarray(state["rho"]).mean(axis=1),
        "plot": lambda rho, filename: plot_density(rho, radius[:, 0], filename),
        "output": "output.png",
        "checkpoint_dir": "checkpoints",
    }


def cartesian_model(sim):
    """The plasma step, timestep and diagnostics of the Cartesian slice"""
    lay = cartesian_layout(sim)
    dx = lay["dx"]
    geom = get_geometry("cartesian", sim.box_size, sim.resolution)
    fluid = np.asarray(lay["fluid"])
    e_x, e_y = np.asarray(lay["e_x"]), np.asarray(lay["e_y"])

    def load(state, current, didt, dt):
        state = fill_ghost_cells(state, current, didt, lay)
        A_deep = state.pop("A_deep")
        new = hydro_mhd2d_fluxes(
            state,
            geom,
            dt,
            gamma=GAMMA,
            riemann_solver=RIEMANN_SOLVER_CARTESIAN,
            slope_limiting=True,
        )
        new["A_deep"] = A_deep
        return new, port_voltage_cartesian(new, lay)

    def snapshot(state):
        return np.where(fluid, np.asarray(state["rho"]), RHO_VAC_CARTESIAN)

    return {
        "keys": CARTESIAN_KEYS,
        "load": load,
        "timestep": lambda state: hydro_mhd2d_timestep(state, GAMMA, dx, dx),
        # the mass per unit length, of the cells between the electrodes
        "weights": dx**2 * fluid,
        "radius": np.asarray(lay["r"]),
        "radial_velocity": lambda state: (
            np.asarray(state["vx"]) * e_x + np.asarray(state["vy"]) * e_y
        ),
        "snapshot": snapshot,
        "plot": lambda rho, filename: plot_density_2d(rho, sim, filename),
        "output": "output_cartesian.png",
        "checkpoint_dir": "checkpoints_cartesian",
    }


def run_simulation(sim, t_end=T_END, cfl=0.3, record_every=20, n_frames=101):
    """
    Step the plasma and the generator forward together.
    """
    model = (
        cartesian_model(sim) if sim.geometry == "cartesian" else cylindrical_model(sim)
    )

    circuit = build_circuit()
    v_nodes = jnp.array([0.0, V_BANK, 0.0])
    i_bank = jnp.array([I_INIT])
    currents = jnp.array([I_INIT])

    state = {h: sim.state[k] for k, h in model["keys"].items()}

    @jax.jit
    def advance(state, v_nodes, i_bank, currents, dt, didt):
        def load_step(port_currents):
            new, voltage = model["load"](state, port_currents[0], didt, dt)
            return new, jnp.array([voltage])

        def circuit_step(voltages):
            v_new, _, i_new, _ = circuit.transient_step(
                v_nodes, i_bank, dt, vsrc_values=voltages
            )
            return (v_new, i_new), i_new

        return coupled_step(load_step, circuit_step, currents)

    # Run a block of steps inside one compiled scan. The timestep is set by
    # the Alfven speed in the tenuous pseudo-vacuum, so there are a lot of
    # them; pulling the state back to the host on each one costs far more than
    # the step itself.
    @jax.jit
    def block(carry):
        def one_step(carry, _):
            state, v_nodes, i_bank, currents, t, i_prev, didt = carry
            dt = cfl * model["timestep"](state)
            # A block always runs its full length, so the final steps of a run
            # would otherwise be clamped to zero length. The circuit's backward
            # Euler companion models go as C/dt, so the step has to stay
            # strictly positive; the overshoot past t_end is a millionth of one
            # step.
            dt = jnp.clip(jnp.minimum(dt, t_end - t), 1.0e-6 * dt, None)
            state, (v_nodes, i_bank), currents, voltages = advance(
                state, v_nodes, i_bank, currents, dt, didt
            )
            i_now = currents[0]
            carry = (
                state,
                v_nodes,
                i_bank,
                currents,
                t + dt,
                i_now,
                (i_now - i_prev) / dt,
            )
            return carry, voltages[0]

        carry, voltages = jax.lax.scan(one_step, carry, None, length=record_every)
        return carry, voltages[-1]

    weights, radius = model["weights"], model["radius"]
    carry = (state, v_nodes, i_bank, currents, jnp.array(0.0), I_INIT, 0.0)
    history = []
    # snapshots of the density at evenly spaced times, for the movie
    frames = [model["snapshot"](state)]
    frame_dt = t_end / (n_frames - 1)
    while float(carry[4]) < t_end * (1.0 - 1e-12):
        carry, voltage = block(carry)
        state = carry[0]
        t = float(carry[4])
        mass = np.asarray(state["rho"]) * weights
        total = mass.sum()
        if t >= len(frames) * frame_dt * (1.0 - 1e-12):
            frames.append(model["snapshot"](state))
        history.append(
            (
                t,
                float((radius * mass).sum() / total),
                float((model["radial_velocity"](state) * mass).sum() / total),
                float(carry[1][1]),
                float(carry[3][0]),
                float(voltage),
            )
        )
    state = carry[0]

    return state, np.array(history), frames, model


def plot_density(profile, radius, filename, n_pixels=256):
    extent = R_MAX
    xs = np.linspace(-extent, extent, n_pixels)
    xx, yy = np.meshgrid(xs, xs, indexing="ij")
    rr = np.sqrt(xx**2 + yy**2)

    logrho = np.interp(rr, radius, np.log10(profile), left=np.nan, right=np.nan)
    logrho = np.where((rr >= radius[0]) & (rr <= radius[-1]), logrho, np.log10(RHO_VAC))
    show_density(logrho, filename)


def plot_density_2d(rho, sim, filename):
    """The density of the Cartesian slice, over the same square as plot_density"""
    X, Y = (np.asarray(c) for c in sim.mesh)
    keep_x = np.abs(X[:, 0]) <= R_MAX
    keep_y = np.abs(Y[0, :]) <= R_MAX
    show_density(np.log10(rho[keep_x][:, keep_y]), filename)


def show_density(logrho, filename):
    extent = R_MAX
    plt.clf()
    ax = plt.gca()
    ax.imshow(
        logrho.T,
        cmap="inferno",
        origin="lower",
        extent=[-extent, extent, -extent, extent],
        vmin=np.log10(RHO_VAC),
        vmax=np.log10(RHO_VAC) + 6.0,
    )
    ax.set_aspect("equal")
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    plt.savefig(filename, bbox_inches="tight", pad_inches=0)
    plt.close()


def write_frames(frames, plot, checkpoint_dir="checkpoints"):
    """Write the frames of the imploding liner."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(checkpoint_dir, "*.png")):
        os.remove(stale)
    for i, frame in enumerate(frames):
        plot(frame, os.path.join(checkpoint_dir, f"rho{i:03d}.png"))


def make_plot(history, filename="output.png", title_suffix=""):
    """Reproduce figure 4 of Beresnyak et al. (2022)."""
    t, r, v, v_cap, current, v_dev = history.T
    t_ref, y = reference_solution(n_steps=40000, t_end=float(t[-1]))

    _, axes = plt.subplots(2, 1, figsize=(7, 8), dpi=80, sharex=True)

    ax = axes[0]
    ax.plot(t_ref * 1e6, y[:, 2] / C_BANK / 1e3, "k-", lw=1.0, label="exact")
    ax.plot(t_ref * 1e6, y[:, 3] / 1e3, "k-", lw=1.0)
    ax.plot(t * 1e6, v_cap / 1e3, "o", ms=3, color="tab:blue", label="capacitor")
    ax.plot(t * 1e6, current / 1e3, "o", ms=3, color="tab:green", label="current")
    ax.plot(t * 1e6, v_dev / 1e3, "o", ms=3, color="tab:red", label="device")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylabel("voltage [kV],  current [kA]")
    ax.set_title(
        "Flux compression: generator driving an imploding liner" + title_suffix
    )
    ax.legend(loc="lower left", ncol=2, framealpha=1.0)

    ax = axes[1]
    ax.plot(t_ref * 1e6, y[:, 0] * 100, "k-", lw=1.0, label="exact")
    ax.plot(t_ref * 1e6, y[:, 1] / 1e4, "k-", lw=1.0)
    ax.plot(t * 1e6, r * 100, "o", ms=3, color="tab:blue", label="radius [cm]")
    ax.plot(t * 1e6, v / 1e4, "o", ms=3, color="tab:green", label="velocity [cm/us]")
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel("time [us]")
    ax.set_ylabel("liner radius [cm],  velocity [cm/us]")
    ax.legend(loc="upper right", framealpha=1.0)

    plt.tight_layout()
    plt.savefig(filename, dpi=240)
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--res",
        type=int,
        default=None,
        help="resolution multiplier (default 4 cylindrical, 1 cartesian)",
    )
    parser.add_argument(
        "--geometry",
        choices=["cylindrical", "cartesian"],
        default="cylindrical",
        help="axisymmetric (R, z) mesh, or a Cartesian (x, y) slice across the axis",
    )
    parser.add_argument(
        "--t-stop", type=float, default=T_END * 1e6, help="stop time in us"
    )
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write density frames",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="make the summary plot",
    )
    args = parser.parse_args()

    res = (
        args.res if args.res is not None else (1 if args.geometry == "cartesian" else 4)
    )
    sim = set_up_simulation(res, save=False, geometry=args.geometry)

    t0 = time.time()
    _, history, frames, model = run_simulation(sim, t_end=args.t_stop * 1e-6)
    print("Run time (s): ", time.time() - t0)

    t, r, _, v_cap, current, _ = history.T
    _, y = reference_solution(n_steps=40000, t_end=float(t[-1]))
    print(
        f"peak current   : {current.max() / 1e3:7.1f} kA   (exact {y[:, 3].max() / 1e3:7.1f})"
    )
    print(
        f"min radius     : {r.min() * 100:7.2f} cm   (exact {y[:, 0].min() * 100:7.2f})"
    )
    print(
        f"final capacitor: {v_cap[-1] / 1e3:7.1f} kV   "
        f"(exact {y[-1, 2] / C_BANK / 1e3:7.1f})"
    )

    if args.save:
        write_frames(frames, model["plot"], model["checkpoint_dir"])

    if args.plot:
        suffix = " (Cartesian slice)" if args.geometry == "cartesian" else ""
        make_plot(history, model["output"], suffix)

    return history


if __name__ == "__main__":
    main()
