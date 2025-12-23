import openmm as mm
from openmm import unit
from openmm.app import PDBFile
from openmm.app import Modeller
from openmm.app import HBonds
from openmm.app import ForceField
from openmm.app import PME
from openmm.app import NoCutoff
from openmm import *

from openmm.app import Simulation
from openmm import LangevinIntegrator

from openff.toolkit import Molecule


molfile="waterbox.sdf"
total_chg=0

boxmol = Molecule.from_file(molfile,allow_undefined_stereo=True,file_format="sdf")
box_top = boxmol.to_topology()
box_crd = box_top.get_positions().to_openmm()
modeller = Modeller(box_top.to_openmm(), box_crd)

modelpath="/Users/gokcan/Documents/GitRepos/simulate_with_openmm/openmm_run/mlip_models/aimnet2_b973c_0.jpt"
from openmmml.mlpotential import MLPotential, MLPotentialImpl, MLPotentialImplFactory
from openmm_run.aimnet2_potential import AIMNet2PotentialImplFactory
MLPotential.registerImplFactory('aimnet2', AIMNet2PotentialImplFactory())
forcefield= MLPotential('aimnet2', 
                         modelPath=modelpath,
                         charge=total_chg) #,platform=mlplatform)

ff_kwargs = {'constraints': HBonds,
             'rigidWater': True,
             'removeCMMotion': False,
             'hydrogenMass': 4*unit.amu }
             
system=forcefield.createSystem(modeller.topology,
                               periodic=False,
                               nonbondedMethod=NoCutoff,
                               rigidWater=ff_kwargs['rigidWater'],
                               constraints=ff_kwargs['constraints'],
                               removeCMMotion=ff_kwargs['removeCMMotion'],
                               hydrogenMass=ff_kwargs['hydrogenMass'])
                        


integrator = LangevinIntegrator(300.0, 1,0.002)
integrator.setConstraintTolerance(0.00001)

simulation = Simulation(modeller.topology,
                        system, 
                        integrator) #, platform=self.platform)
                        
context = simulation.context          
context.setPositions(modeller.positions)           

simulation.minimizeEnergy(tolerance=0.05,maxIterations=1000)
min_state = context.getState(getVelocities=True,
                             getPositions=True,
                             getForces=True) #,enforcePeriodicBox=self.enforce_PBC)

print(min_state.getPositions())


