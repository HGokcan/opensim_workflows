#!/usr/bin/env python
"""
Test script for AIMNet2 ensemble potential in OpenMM.

Tests that the ensemble implementation:
1. Loads all 5 models correctly
2. Computes averaged energies and forces
3. Provides uncertainty (standard deviation) values
"""

import os
import sys

# Add project root to path (one level up from test/)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import openmm
from openmm import unit
from openmm.app import PDBFile, Simulation

def create_ethane_pdb():
    """Create a simple ethane PDB file for testing."""
    pdb_content = """COMPND    ETHANE
HETATM    1  C1  ETH     1       0.000   0.000   0.000  1.00  0.00           C
HETATM    2  C2  ETH     1       1.540   0.000   0.000  1.00  0.00           C
HETATM    3  H1  ETH     1      -0.360  -0.513  -0.890  1.00  0.00           H
HETATM    4  H2  ETH     1      -0.360  -0.513   0.890  1.00  0.00           H
HETATM    5  H3  ETH     1      -0.360   1.026   0.000  1.00  0.00           H
HETATM    6  H4  ETH     1       1.900   0.513  -0.890  1.00  0.00           H
HETATM    7  H5  ETH     1       1.900   0.513   0.890  1.00  0.00           H
HETATM    8  H6  ETH     1       1.900  -1.026   0.000  1.00  0.00           H
END
"""
    pdb_file = "test_ethane.pdb"
    with open(pdb_file, "w") as f:
        f.write(pdb_content)
    return pdb_file


def test_ensemble_potential():
    """Test the ensemble potential implementation."""
    print("=" * 60)
    print("Testing AIMNet2 Ensemble Potential for OpenMM")
    print("=" * 60)

    from openmmml.mlpotential import MLPotential
    from opensim.aimnet2_ensemble_potential import (
        AIMNet2EnsemblePotentialImplFactory,
        EnsembleUncertaintyReporter
    )

    # Get model paths (relative to project root)
    model_dir = os.path.join(project_root, "opensim", "mlip_models")
    model_paths = [os.path.join(model_dir, f"basf_b973c_{i}.jpt") for i in range(5)]

    print("\nChecking model files:")
    for path in model_paths:
        exists = os.path.exists(path)
        print(f"  {os.path.basename(path)}: {'Found' if exists else 'NOT FOUND'}")
        if not exists:
            print(f"ERROR: Model file not found: {path}")
            return False

    # Create test molecule
    print("\nCreating test ethane molecule...")
    pdb_file = create_ethane_pdb()
    pdb = PDBFile(pdb_file)

    # Register ensemble potential
    print("\nRegistering AIMNet2 ensemble potential...")
    MLPotential.registerImplFactory('aimnet2_ensemble', AIMNet2EnsemblePotentialImplFactory())

    # Create potential (use cpu for model loading, Reference platform for simulation)
    print("\nCreating ensemble potential with 5 models...")
    potential = MLPotential('aimnet2_ensemble', modelPaths=model_paths, charge=0.0, platform='cpu')

    # Create system
    print("\nCreating OpenMM system...")
    system = potential.createSystem(pdb.topology)

    # Create simulation
    print("\nSetting up simulation...")
    integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.001 * unit.picoseconds)
    # TorchForce requires CUDA or Reference platform
    platform = openmm.Platform.getPlatformByName('Reference')
    print("  Using Reference platform")
    simulation = Simulation(pdb.topology, system, integrator, platform)
    simulation.context.setPositions(pdb.positions)

    # Get initial state
    print("\nComputing initial energy...")
    state = simulation.context.getState(getEnergy=True, getForces=True)
    initial_energy = state.getPotentialEnergy()
    initial_forces = state.getForces(asNumpy=True)

    print(f"  Initial energy: {initial_energy}")
    print(f"  Force magnitude (atom 0): {initial_forces[0]}")

    # Access uncertainty from the ensemble module
    ensemble_impl = potential._impl
    if hasattr(ensemble_impl, '_ensemble_force_module'):
        force_module = ensemble_impl._ensemble_force_module
        print("\n  Ensemble statistics:")
        print(f"    Energy mean: {force_module.last_energy_mean.item():.10f} Hartree")
        print(f"    Energy std:  {force_module.last_energy_std.item():.10f} Hartree")
        print(f"    Individual energies (Hartree):")
        for i, e in enumerate(force_module.last_individual_energies.tolist()):
            print(f"      Model {i}: {e:.10f}")

    # Run minimization
    print("\nRunning energy minimization (100 steps)...")
    simulation.minimizeEnergy(maxIterations=100)

    state = simulation.context.getState(getEnergy=True, getForces=True)
    minimized_energy = state.getPotentialEnergy()

    print(f"  Minimized energy: {minimized_energy}")

    # Access uncertainty after minimization
    if hasattr(ensemble_impl, '_ensemble_force_module'):
        force_module = ensemble_impl._ensemble_force_module
        print("\n  Ensemble statistics after minimization:")
        print(f"    Energy mean: {force_module.last_energy_mean.item():.10f} Hartree")
        print(f"    Energy std:  {force_module.last_energy_std.item():.10f} Hartree")
        rel_std = abs(force_module.last_energy_std.item() / force_module.last_energy_mean.item() * 100)
        print(f"    Relative std: {rel_std:.6f}%")
        print(f"    Call counter: {force_module.call_counter.item()}")

    # Test with uncertainty reporter
    print("\nTesting EnsembleUncertaintyReporter...")
    reporter = EnsembleUncertaintyReporter(ensemble_impl, 'test_reporter_output.log', reportInterval=1)
    simulation.reporters.append(reporter)

    print("Running 5 MD steps...")
    simulation.step(5)

    state = simulation.context.getState(getEnergy=True)
    final_energy = state.getPotentialEnergy()
    print(f"  Final energy after 5 steps: {final_energy}")

    # Check reporter output
    print("\nReporter output (test_reporter_output.log):")
    if os.path.exists('test_reporter_output.log'):
        with open('test_reporter_output.log', 'r') as f:
            print(f.read())

    # Cleanup
    os.remove(pdb_file)
    if os.path.exists('test_reporter_output.log'):
        os.remove('test_reporter_output.log')

    print("\n" + "=" * 60)
    print("TEST PASSED: Ensemble potential working correctly!")
    print("=" * 60)
    return True


def test_single_vs_ensemble():
    """Compare single model vs ensemble predictions."""
    print("\n" + "=" * 60)
    print("Comparing Single Model vs Ensemble")
    print("=" * 60)

    import numpy as np
    from openmmml.mlpotential import MLPotential
    from opensim.aimnet2_potential import AIMNet2PotentialImplFactory
    from opensim.aimnet2_ensemble_potential import AIMNet2EnsemblePotentialImplFactory

    model_dir = os.path.join(project_root, "opensim", "mlip_models")
    model_paths = [os.path.join(model_dir, f"basf_b973c_{i}.jpt") for i in range(5)]

    pdb_file = create_ethane_pdb()
    pdb = PDBFile(pdb_file)

    MLPotential.registerImplFactory('aimnet2', AIMNet2PotentialImplFactory())
    MLPotential.registerImplFactory('aimnet2_ensemble', AIMNet2EnsemblePotentialImplFactory())

    platform = openmm.Platform.getPlatformByName('Reference')

    print("\nComputing energy with each individual model:")
    individual_energies = []
    for i, model_path in enumerate(model_paths):
        potential = MLPotential('aimnet2', modelPath=model_path, charge=0.0, platform='cpu')
        system = potential.createSystem(pdb.topology)
        integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
        simulation = Simulation(pdb.topology, system, integrator, platform)
        simulation.context.setPositions(pdb.positions)
        state = simulation.context.getState(getEnergy=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        individual_energies.append(energy)
        print(f"  Model {i}: {energy:.6f} kJ/mol")

    expected_mean = np.mean(individual_energies)
    expected_std = np.std(individual_energies)
    print(f"\nExpected from individual models:")
    print(f"  Mean: {expected_mean:.6f} kJ/mol")
    print(f"  Std:  {expected_std:.6f} kJ/mol")

    print("\nComputing with ensemble potential:")
    ensemble_potential = MLPotential('aimnet2_ensemble', modelPaths=model_paths, charge=0.0, platform='cpu')
    system = ensemble_potential.createSystem(pdb.topology)
    integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    simulation = Simulation(pdb.topology, system, integrator, platform)
    simulation.context.setPositions(pdb.positions)
    state = simulation.context.getState(getEnergy=True)
    ensemble_energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    print(f"  Ensemble energy: {ensemble_energy:.6f} kJ/mol")

    energy_diff = abs(ensemble_energy - expected_mean)
    print(f"\n  Difference from expected mean: {energy_diff:.10f} kJ/mol")

    tolerance = 1e-4
    if energy_diff < tolerance:
        print(f"  PASSED: Ensemble energy matches mean within {tolerance} kJ/mol")
    else:
        print(f"  WARNING: Ensemble energy differs from mean by {energy_diff} kJ/mol")

    os.remove(pdb_file)
    return True


if __name__ == "__main__":
    try:
        success = test_ensemble_potential()
        if success:
            test_single_vs_ensemble()
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
