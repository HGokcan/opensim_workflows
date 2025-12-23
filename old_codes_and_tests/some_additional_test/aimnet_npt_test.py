from openmm.unit import *
from openmm.app import PDBFile
from openmm.app import Modeller
from openmm.app import HBonds
from openmm.app import ForceField
from openmm.app import PME
from openmm.app import NoCutoff
from openmm import *
import openmm as mm
  
  
import openmm
from openmm import app 

from openmm import LangevinIntegrator
from openmm.app import Simulation
from openmm.openmm import CustomExternalForce
from openmm import MonteCarloBarostat
  
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from openmm import unit
from openmm.vec3 import Vec3
import sys,os

hartree2kjmol = 2625.499638

prot = app.PDBFile("ala_water_box.pdb")
box_dim=[13.0,13.0,13.0] #with 1A buffer

a = (box_dim[0]/10) * unit.nanometer #mm.Vec3(box_a, 0.0, 0.0) * unit.nanometer
b = (box_dim[1]/10) * unit.nanometer #mm.Vec3(box_a, 0.0, 0.0) * unit.nanometer
c = (box_dim[2]/10) * unit.nanometer #mm.Vec3(box_a, 0.0, 0.0) * unit.nanometer

box_vectors_vec3 = (Vec3(a.value_in_unit(unit.nanometer), 0, 0), 
                    Vec3(0, b.value_in_unit(unit.nanometer), 0), 
                    Vec3(0, 0, c.value_in_unit(unit.nanometer)))
                             
box_vectors_array=np.array([[a.value_in_unit(unit.nanometer), 0, 0],
                            [0, b.value_in_unit(unit.nanometer), 0],
                            [0, 0, c.value_in_unit(unit.nanometer)]])
                                                     


from openmm.app import Topology
from copy import deepcopy

modeller = Modeller(prot.topology, prot.positions)
newTopology = Topology()
newTopology.setPeriodicBoxVectors(box_vectors_vec3)
newAtoms = {}
newPositions = []*unit.nanometer
for chain in modeller.topology.chains():
    newChain = newTopology.addChain(chain.id)
    for residue in chain.residues():
        newResidue = newTopology.addResidue(residue.name, newChain, residue.id, residue.insertionCode)
        for atom in residue.atoms():
            newAtom = newTopology.addAtom(atom.name, atom.element, newResidue, atom.id, atom.formalCharge)
            newAtoms[atom] = newAtom
            newPositions.append(deepcopy(modeller.positions[atom.index]))
 
for bond in modeller.topology.bonds():
    newTopology.addBond(newAtoms[bond[0]], newAtoms[bond[1]], bond.type, bond.order)
modeller.topology= deepcopy(newTopology)
modeller.positions= deepcopy(newPositions) 
 

models="/Users/gokcan/Documents/GitRepos/simulate_with_openmm/openmm_run/mlip_models/"

ff_kwargs = {'constraints': HBonds, 
             'rigidWater': True, 
             'removeCMMotion': False, 
             'hydrogenMass': 4*amu }

#pip install mace-torch
#install -c conda-forge nnpops
model_name="aimnet2_b973c_0.jpt" 
model_path=models+model_name

from openmmml.mlpotential import MLPotential, MLPotentialImpl, MLPotentialImplFactory           
from openmm_run.aimnet2_potential import AIMNet2PotentialImplFactory
MLPotential.registerImplFactory('aimnet2', AIMNet2PotentialImplFactory())
forcefield= MLPotential('aimnet2', 
                         modelPath=model_path,
                         charge=1,
                         platform='cpu') 


system=forcefield.createSystem(modeller.topology,
                               nonbondedMethod=PME,
                               nonbondedCutoff=1.0 * nanometer,
                               constraints=ff_kwargs['constraints'],
                               rigidWater=ff_kwargs['rigidWater'],
                               removeCMMotion=ff_kwargs['removeCMMotion'],
                               hydrogenMass=ff_kwargs['hydrogenMass'],
                               ewaldErrorTolerance=0.0005)  
 

#box_vectors=box_vectors_vec3,
#system_box_vectors=box_vectors_array
system.setDefaultPeriodicBoxVectors(*box_vectors_array)
                               
if (system.usesPeriodicBoundaryConditions()):  
    print('   System has box', file=sys.stdout , flush=True)
    a_vec, b_vec, c_vec = box_vectors_vec3
    print(f"     Box vector a: {a_vec}")
    print(f"     Box vector b: {b_vec}")
    print(f"     Box vector c: {c_vec}")                      
                                 

#box_vectors_array=box_vectors_array,
#box_vectors_vec3=box_vectors_vec3                            
                                 
integrator = LangevinIntegrator(300*unit.kelvin, 0.01/unit.picosecond,0.0005)
integrator.setConstraintTolerance(0.00001)

barostat = openmm.MonteCarloBarostat(1.0*unit.bar, 300*unit.kelvin, 25)
system.addForce(barostat) 

simulation = Simulation(modeller.topology, system,integrator)
context = simulation.context
context.setPositions(modeller.positions) 

a,b,c=box_vectors_vec3
context.setPeriodicBoxVectors(a, b, c)

state = context.getState(getPositions=True)
a,b,c = state.getPeriodicBoxVectors()

simulation.minimizeEnergy(tolerance=0.05*hartree2kjmol,maxIterations=1000)                                       
print(f"       Box Vectors: ", file=sys.stdout , flush=True)
print(f"          {a}", file=sys.stdout , flush=True)
print(f"          {b}", file=sys.stdout , flush=True)
print(f"          {c}", file=sys.stdout , flush=True)                                       

tolh=0.05
h2kjmol=2625.499638
tol=tolh*h2kjmol
simulation.minimizeEnergy(tolerance=tol,maxIterations=1000)

from openmm.app import StateDataReporter
simulation.reporters.append(StateDataReporter(sys.stdout, 100, step=True, 
                                              potentialEnergy=True, 
                                              temperature=True,
                                              volume=True))
context.setVelocitiesToTemperature(200*unit.kelvin)
simulation.step(500)

context.setVelocitiesToTemperature(300*unit.kelvin)
simulation.step(500)          
                       
                                 
                                 