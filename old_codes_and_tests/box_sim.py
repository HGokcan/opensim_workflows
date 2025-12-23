#installation for mbuild
#mamba install -c conda-forge -c mosdef -c omnia mbuild
import os
import sys
#import yaml
#import numpy as np
#import glob

import warnings
warnings.filterwarnings("ignore")
import timeit
from datetime import datetime

from openmm_run.prep_complex import get_system
from openmm_run.perform_md import perform_md
from openmm_run.utilities import generate_random_string

class box_simulation():
  def __init__(self,settings):
  
      self.settings=settings
      self.box_file=settings.box_input

  def build_box(self):
      from openmm_run.make_box import mbuild_box 

      builder=mbuild_box(self.settings.box_molecules,
                         mol_names=self.settings.box_molnames,
                         outfile=self.settings.box_outsdf,
                         box_length=self.settings.box_length,
                         density=self.settings.box_density,
                         ratio=self.settings.box_mol_ratio,
                         box_mol_charges=self.settings.box_mol_charges,
                         save_all=self.settings.box_save_all)
          
      self.box_file,self.settings.box_charge,savedmols=builder.run()
      
      return savedmols
               
  def run(self):
      
      if(self.settings.build_box): 
          savedmols=self.build_box()
          for m in savedmols:
              fname=m.split("/")[-1]
              destf=os.path.join(self.settings.savedir,fname)
              os.rename(m,destf)
              
      self.settings.protpdb=self.box_file
          
      start = timeit.default_timer()
      #normally we should have box info but SDF doesnt have it
      #we get it only when we have PDB but this lets modeller to not function properly
      #so we will need to send box information to openmm

      #we need charges especially when we want to write to json
      box_dim=[self.settings.box_length,self.settings.box_length,self.settings.box_length]
      creator=get_system(self.settings,
                         protchg=self.settings.box_charge,
                         box_dimensions=box_dim)
      omm_system,modeller,total_chg,box_vectors=creator.run()

      #run MD
      conformer_dict=dict() 
      mykey=generate_random_string()
      pdbid=self.box_file.split('.')[0]
      md_runner=perform_md(pdbid,
                           self.settings.box_charge,
                           0,
                           omm_system,
                           modeller,
                           tol_hartree=self.settings.tolerance,
                           nsteps=self.settings.nsteps,
                           step_size=self.settings.step_size,
                           heat_steps=self.settings.heat_steps,
                           eq_steps=self.settings.eq_steps,
                           report_interval=self.settings.report_interval,
                           temp=self.settings.temperature,
                           restraint_force=self.settings.restraint_force,
                           friction_coeff=1,
                           explicit=self.settings.explicit,
                           savedir=self.settings.savedir,
                           report_heat=self.settings.report_heat,
                           report_equib=self.settings.report_equib,
                           platform=self.settings.platform,
                           writetrj=self.settings.writetrj,
                           ismlpot=self.settings.mlpot,
                           pbc=self.settings.pbc,
                           ensemble=self.settings.ensemble,
                           max_min_step=10000,
                           box_vectors=box_vectors,
                           box_sim=True)


      #try 3 times at most
      success = False
      attempts = 0
      while attempts < (self.settings.maxattempt) and not success:                
             try:
                
                conformer_dict[mykey]=md_runner.run()    
                success = True 
                if(self.settings.xtb): os.remove('gfnff_topo')
                                     
             except:     
                print("\n")
                print("     ERROR: Simulation couldnt finish...\n",file=sys.stdout , flush=True) 
                if(attempts<(self.settings.maxattempt-1)):
                  print("     Attempting to simulate again...\n",file=sys.stdout , flush=True)
                else:
                  print(f"     Max attempts ({self.settings.maxattempt}) is reached...\n",file=sys.stdout , flush=True)  
                attempts += 1    
                                
      end = timeit.default_timer()
      time2sim=(end - start)
      time2sim_min=time2sim/60.0
          
      print(f"Total time for openmm system preparation & simulation = {time2sim_min:.2f} min ...\n",file=sys.stdout , flush=True)
      #time2sim= datetime.now() - start 
      #print('Total time for preparation & simulation = (hh:mm:ss.ms) {}'.format(time2sim))
      print("%s\n"%('='*90), file=sys.stdout , flush=True)  


