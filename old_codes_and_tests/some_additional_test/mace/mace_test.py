import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

from openmmml import MLPotential

#pip install mace-torch
#install -c conda-forge nnpops
model_name="MACE-OFF23_small.model" 
model_name="MACE-omol-0-extra-large-1024.model"
model_path="/Users/gokcan/Documents/GitRepos/simulate_with_openmm/mace_test/mace_models/"+model_name
potential = MLPotential("mace", modelPath=model_path)
print("potential",potential)

pdb = app.PDBFile("di_ala.pdb")
mm_system = potential.createSystem(pdb.topology)
mm_context = mm.Context(mm_system, mm.VerletIntegrator(0.001)) #, platform_openmm)
mm_context.setPositions(pdb.positions)
energy = mm_context.getState(getEnergy=True).getPotentialEnergy()
print(energy)


"""
from mace.calculators import mace_mp
from ase import Atoms

# Load the MACE-MH-1 model (using the OMAT/PBE head)
calc = mace_mp(model=model_path, default_dtype="float64", device="cpu", head="omol")

# Create an example structure
atoms = Atoms('H2O', positions=[[0, 0, 0], [0, 0, 1], [0, 1, 0]])
atoms.calc = calc

# Calculate energy and forces
energy = atoms.get_potential_energy()
forces = atoms.get_forces()

print(f"Energy: {energy} eV")
print(f"Forces:\n{forces}")
"""