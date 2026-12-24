"""CHARMM36m AQP1 dynamics with PME and force-switched Lennard-Jones terms."""

import sys

import numpy as np
import openmm as mm
from openmm import app, unit

from scripts.aquaporin.protocol import (
    ARG_K,
    ARG_LIMIT,
    CA_K,
    CHARMM_FILES,
    DRIVE_PN,
    HALF_WIDTH,
    P_K,
    SEED,
    SEGMENT,
    STRIDE,
    TEMPERATURE,
)


def force_switch(system):
    """Apply the CHARMM 1.0–1.2 nm force switch to NBFIX and 1–4 pairs."""
    forces = system.getForces()
    nb = next(f for f in forces if isinstance(f, mm.NonbondedForce))
    pairs = next(
        f
        for f in forces
        if isinstance(f, mm.CustomNonbondedForce) and f.getNumTabulatedFunctions() == 2
    )
    switch = (
        "select(step(r-on),"
        "a*off^6/(off^6-on^6)*(1/r^6-1/off^6)^2-b*off^3/(off^3-on^3)*(1/r^3-1/off^3)^2,"
        "a/r^12-b/r^6-a/(on*off)^6+b/(on*off)^3);on=1.0;off=1.2;"
    )
    pairs.setEnergyFunction(switch + "a=acoef(type1,type2)^2;b=bcoef(type1,type2)")
    pairs.setUseLongRangeCorrection(False)
    bonds = mm.CustomBondForce(switch + "a=4*epsilon*sigma^12;b=4*epsilon*sigma^6")
    bonds.addPerBondParameter("sigma")
    bonds.addPerBondParameter("epsilon")
    for i in range(nb.getNumExceptions()):
        left, right, charge, sigma, epsilon = nb.getExceptionParameters(i)
        nb.setExceptionParameters(i, left, right, charge, 0.0, 0.0)
        bonds.addBond(left, right, [sigma, epsilon])
    system.addForce(bonds)


class BoundaryForce:
    """OpenMM PythonForce callback in nm and kJ/mol."""

    def __init__(self, sites, state, sign):
        ca, phosphorus, self.oxygen = sites.groups()
        self.springs = ((ca, 418.4 * CA_K, slice(2, 3)), (phosphorus, 418.4 * P_K, slice(None)))
        self.reference = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        self.drive = sign * DRIVE_PN / 1.66053906660

    def __call__(self, state):
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = np.diag(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
        length = box[2]
        force = np.zeros_like(positions)
        energy = 0.0
        for indices, k, axes in self.springs:
            delta = positions[indices, axes] - self.reference[indices, axes]
            delta -= box[axes] * np.round(delta / box[axes])
            force[indices, axes] = -k * delta
            energy += 0.5 * k * np.sum(delta**2)
        z = positions[self.oxygen, 2] % length
        inside = (z < HALF_WIDTH / 10) | (z >= length - HALF_WIDTH / 10)
        force[self.oxygen[inside], 2] = self.drive
        return energy, force


def build_system(psf, sites, state, sign):
    """Build the driven all-atom system, including the boundary force."""
    params = app.CharmmParameterSet(*map(str, CHARMM_FILES))
    system = psf.createSystem(
        params,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.2 * unit.nanometer,
        constraints=None,
        rigidWater=False,
        ewaldErrorTolerance=0.0005,
        removeCMMotion=False,
    )
    force_switch(system)
    bias = mm.PythonForce(BoundaryForce(sites, state, sign))
    bias.setUsesPeriodicBoundaryConditions(True)
    system.addForce(bias)
    wall = mm.CustomBondForce("0.5*k*max(r-r0,0)^2")
    wall.addGlobalParameter("k", ARG_K * 418.4)
    wall.addGlobalParameter("r0", ARG_LIMIT / 10)
    wall.setUsesPeriodicBoundaryConditions(True)
    for a, b in sites.arg197_pairs():
        wall.addBond(int(a), int(b))
    system.addForce(wall)
    return system


def run_charmm(psf, sites, state, sign, output, steps, platform):
    system = build_system(psf, sites, state, sign)
    integrator = mm.LangevinIntegrator(TEMPERATURE, 1.0, 0.001)
    integrator.setRandomNumberSeed(SEED)
    properties = {"Precision": "single"} if platform == "CUDA" else {}
    sim = app.Simulation(
        psf.topology,
        system,
        integrator,
        mm.Platform.getPlatformByName(platform),
        properties,
    )
    restart = output / "nvt.chk"
    if restart.exists():
        sim.loadCheckpoint(str(restart))
        for i in range(1, (sim.currentStep + SEGMENT - 1) // SEGMENT + 1):
            if not (output / f"nvt_bias_z_{i}.dcd").is_file() and steps >= STRIDE:
                raise ValueError(f"Missing trajectory segment {i}")
    else:
        # Initialize CUDA force evaluation before resetting the production state.
        sim.context.setState(state)
        energy = sim.context.getState(getEnergy=True).getPotentialEnergy()
        if not np.isfinite(energy.value_in_unit(unit.kilojoule_per_mole)):
            raise FloatingPointError("Nonfinite initial CHARMM potential energy")
        print(f"Initial potential energy: {energy}", flush=True)
        sim.context.setState(state)
        sim.currentStep = 0
    while sim.currentStep < steps:
        i = sim.currentStep // SEGMENT + 1
        path = output / f"nvt_bias_z_{i}.dcd"
        try:
            sim.reporters = [
                app.DCDReporter(str(path), STRIDE),
                app.StateDataReporter(
                    sys.stdout,
                    STRIDE,
                    step=True,
                    temperature=True,
                    potentialEnergy=True,
                ),
            ]
            sim.step(min(SEGMENT, steps - sim.currentStep))
        finally:
            sim.reporters.clear()
        temporary = restart.with_suffix(".tmp")
        sim.saveCheckpoint(str(temporary))
        temporary.replace(restart)
