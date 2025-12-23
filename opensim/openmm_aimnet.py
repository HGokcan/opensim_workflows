import os
import sys
import numpy as np
from openbabel import pybel

from openmm import unit
from openmm.app import PDBFile


class aimnet_mm:

  def __init__(self,insdf,
                    model_path,
                    temperature=300,
                    timestep=0.5,
                    system_type="gas",
                    maxstep=5000,
                    restrain_dihs=None,
                    output_dir=None):




    self.insdf=insdf
    self.model_path=model_path
    self.temperature=temperature
    self.timestep=timestep
    self.system_type=system_type
    self.maxstep=maxstep
    self.restrain_dihs=restrain_dihs
    self.output_dir=output_dir     
    self.charges=None
    self.initsdf=[self.insdf]
    self.initpdb=[]
    
    
    self.system=None
    self.periodicity=1 
    self.forcefield=None
    self.simulation=None
    
    self.minE=[]
    self.outpdbs=[]
    self.minxyz=[]
    self.topologies=[]
    
    if(self.output_dir is None): self.output_dir=os.getcwd()
    else:
      if not os.paths.exists(self.output_dir): os.mkdir(self.output_dir)
    
    
 
  def get_arrays(self):
  
    mols = list(pybel.readfile('sdf', self.insdf))        
    self.charges = np.array([mol.charge for mol in mols])     

    #if there are more than 1 molecule
    #save them separately
    if(len(mols)>1):
       self.initsdf=[]
       for mol in mols:
           mtitle=mol.title.replace(" ","_")
           molout=os.path.join(self.output_dir,mtitle+".sdf") 
           self.initsdf.append(molout)
           with open(molout, 'w') as f_out:
                f_out.write(mol.write('sdf'))       

            
  def sdf2pdb(self):  
    import parmed
    for i,sdf in enumerate(self.initsdf):
   
        mol=parmed.load_file(sdf, structure=True) 
        pdb=sdf.split(".")[0]+".pdb"
        mol.save(pdb, overwrite=True)
        self.initpdb.append(pdb)
        if(sdf!=self.insdf): os.remove(sdf)

    
  def register_aimnet(self,charge):   
  
    from openmmml.mlpotential import MLPotential 
    from aimnet2_potential import AIMNet2PotentialImplFactory
    
    MLPotential.registerImplFactory('aimnet2', AIMNet2PotentialImplFactory())
    self.forcefield = MLPotential('aimnet2', modelPath=self.model_path, charge=charge)
  
    
  def get_system(self,pdb):
  
    from openmm.app import NoCutoff
    from openmm.app import HBonds
    
    # Create system based on system_type
    if self.system_type == "gas":
        self.system = self.forcefield.createSystem(pdb.topology, nonbondedMethod=NoCutoff, constraints=HBonds)
    elif self.system_type == "solvent":
        self.system = self.forcefield.createSystem(pdb.topology, nonbondedCutoff=15*unit.angstrom, constraints=HBonds)
    else:
        raise ValueError(f"Unknown system type '{system_type}'.")


  def restrain_tor(self):

    from openmm import PeriodicTorsionForce 
    restraint = PeriodicTorsionForce()
    self.system.addForce(restraint)
    for d in self.restrain_dihs:
        #print(f"Applying restraints to {d[0]}-{d[1]}-{d[2]}-{d[3]}")
        restraint.addTorsion(d[0], d[1], d[2], d[3], 
                             self.periodicity, 
                             0*unit.radians, 
                             100*unit.kilojoules_per_mole)
           
  
  def set_sim(self,pdb):
     
     
    from openmm import LangevinIntegrator
    from openmm.app import Simulation
     
    integrator = LangevinIntegrator(self.temperature * unit.kelvin, 1.0 / unit.picosecond, 
                                    self.timestep * unit.femtosecond)
                                                
    self.simulation = Simulation(pdb.topology, self.system, integrator)
    self.simulation.context.setPositions(pdb.positions)


  
                      
  def minimize(self,pdb):
    E0=self.simulation.context.getState(getEnergy=True).getPotentialEnergy()                                           
    #print(f'Minimizing energy for {fname} (charge={charge}) ... MaxIterations: {maxstep}')
    self.simulation.minimizeEnergy(maxIterations=maxstep)

    outpdb=inpdb.split('.')[0] + '_aimnet2_min.pdb'
       
    with open(outpdb, 'w') as f:
        PDBFile.writeFile(pdb.topology, 
                          self.simulation.context.getState(getPositions=True, enforcePeriodicBox=False).getPositions(), 
                          file=f, 
                          keepIds=True)  


    
    state=self.simulation.context.getState(getPositions=True,getEnergy=True)
    Elast=state.getPotentialEnergy()
    positions=state.getPositions()
    
    self.minE.append(Elast)    
    self.outpdbs.append(outpdb)
    self.minxyz.append(positions)
    self.topologies.append(pdb.topology)


  def run(self)
    
    self.get_arrays()
    self.sdf2pdb()
    
    for i,inpdb in enumerate(self.initpdb):
        
        
       #hartree2kjmol = 2625.499638  # Hartree to kJ/mol
       pdb = PDBFile(inpdb)
       fname=inpdb.split('.')[0].split('/')[-1]  
       
       chg=self.charges[i]
       
       self.register_aimnet(chg)
       self.get_system(pdb)
       
       if(restrain_dihs is not None):
          self.restrain_tor()
       
       self.set_sim(pdb)
       self.minimize(pdb)
       
       

    return self.minE,self.outpdbs,self.minxyz,self.topologies

  
"""  
    
mpath='/Users/gokcan/Documents/GitRepos/simulate_with_openmm/mlip_models/'
model_path=mpath+'aimnet2_wb97m-d3_0.jpt'

insdf=sys.argv[1]
restrain_dihs=[[6,7,8,9],[9,8,10,15]]
mols = list(pybel.readfile('sdf', insdf))
charges = np.array([mol.charge for mol in mols])

if(len(mols)>1):
   molouts=[]
   for mol in mols:
       mtitle=mol.title.replace(" ","_")
       molout=mtitle+".sdf" 
       molouts.append(molout)
       with open(molout, 'w') as f_out:
            f_out.write(mol.write('sdf'))       
            
else:molouts=[insdf]
          
for i,sdf in enumerate(molouts):
   
    mol=parmed.load_file(sdf, structure=True) 
    pdb=sdf.split(".")[0]+".pdb"
    mol.save(pdb, overwrite=True)
    
    run_md(pdb,model_path,charges[i],restrain_dihs=restrain_dihs)
    
    if(len(mols)>1): os.remove(sdf)
    os.remove(pdb)
    
"""      
    

