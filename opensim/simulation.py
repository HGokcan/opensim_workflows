import os
import sys
import yaml
import numpy as np
import glob

import warnings
warnings.filterwarnings("ignore")
import timeit
from datetime import datetime

from opensim.prep_complex import get_system
from opensim.perform_md import perform_md
from opensim.utilities import generate_random_string


class simulation():
  def __init__(self,settings):
      self.settings=settings
      #self.settings.explicit=False
      
      #Lets define openmm box vectors
      self.box_vectors=None
      self.box_vectors_vec3=None
      self.box_vectors_array=None
      
      if len(self.settings.box_dimensions)!=0:
         from openmm import unit
         from openmm.vec3 import Vec3
         
         #self.edge is in nm so convert it to angs
         
         self.box_a=self.settings.box_dimensions[0]+self.settings.box_edge*10
         self.box_b=self.settings.box_dimensions[1]+self.settings.box_edge*10
         self.box_c=self.settings.box_dimensions[2]+self.settings.box_edge*10

         
         a = (self.box_a/10) * unit.nanometer #mm.Vec3(self.box_a, 0.0, 0.0) * unit.nanometer
         b = (self.box_b/10) * unit.nanometer #mm.Vec3(0.0, self.box_b, 0.0) * unit.nanometer
         c = (self.box_c/10) * unit.nanometer #mm.Vec3(0.0, 0.0, self.box_c) * unit.nanometer
         
         box = Vec3(a.value_in_unit(unit.nanometer), 
                    b.value_in_unit(unit.nanometer), 
                    c.value_in_unit(unit.nanometer))
                    
         self.box_vectors_vec3 = (Vec3(a.value_in_unit(unit.nanometer), 0, 0), 
                                  Vec3(0, b.value_in_unit(unit.nanometer), 0), 
                                  Vec3(0, 0, c.value_in_unit(unit.nanometer)))
            
 
         self.box_vectors_array=np.array([[a.value_in_unit(unit.nanometer), 0, 0],
                                            [0, b.value_in_unit(unit.nanometer), 0],
                                            [0, 0, c.value_in_unit(unit.nanometer)]])

         print(f'Input box dimension: {self.settings.box_dimensions}...', file=sys.stdout , flush=True)
         print(f'  To make sure we do not have molecules at the edge', file=sys.stdout , flush=True)
         print(f'  of the box, the edge value ({self.settings.box_edge*10}) is added.', file=sys.stdout , flush=True)
         print(f'Final box dimensions: [{self.box_a},{self.box_b},{self.box_c}]\n', file=sys.stdout , flush=True)
               
  def prepper(self):
      from opensim.protonate_pdb import protonate_pdb
      start = timeit.default_timer()
      print('Preparing Protein(s) ...', file=sys.stdout , flush=True)
      protme=protonate_pdb(self.settings.pdblist)   
      newpdb,oldpdb=protme.run()
      end = timeit.default_timer()
      prottime=end - start
      prottime_min=prottime/60.0
      
      return newpdb,oldpdb,prottime_min
      
  def run(self):    
      prottime=0.0        
      #first decide protonation states
      #automated with pkaani
      if(self.settings.protonate): 
         newpdb,oldpdb,prottime_min=self.prepper()
         
         
      
      conformer_dict=dict()   
      for idx,pdb in enumerate(self.settings.pdblist):
          mykey=generate_random_string()
          
          #start = datetime.now()
          start = timeit.default_timer()
          
          pdbid=pdb.split('/')[-1].split('.')[0]
          self.settings.protpdb=pdb

          if(len(self.settings.liglist)!=0):
             ligsdf=self.settings.liglist[idx]
             self.settings.ligsdf=ligsdf
             chg=self.settings.ligcharges[idx]
          else: 
             self.settings.ligsdf=None
             chg=0
            
          #create system
          print("\n", file=sys.stdout , flush=True)
          print(f'Creating System for Simulation of {pdbid}...', file=sys.stdout , flush=True)
          
           
          #we need charges especially when we want to write to json
          creator=get_system(self.settings,
                             ligchg=chg,
                             protchg=self.settings.protcharge,
                             box_vectors=self.box_vectors_vec3,
                             system_box_vectors=self.box_vectors_array)
                             
          omm_system,modeller,total_chg,box_vectors,starting_structures=creator.run()   
         
          #run MD
          pdbid=self.settings.protpdb.split('.')[0]

          md_runner=perform_md(pdbid,total_chg,chg,omm_system,modeller,
                               isprotein=self.settings.protein_sim,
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
                               writetrj_pdb=self.settings.writetrj_pdb,
                               ismlpot=self.settings.mlpot,
                               pbc=self.settings.pbc,
                               ensemble=self.settings.ensemble,
                               max_min_step=self.settings.min_steps,
                               box_vectors_array=self.box_vectors_array,
                               box_vectors_vec3=self.box_vectors_vec3,
                               mlpot=self.settings.mlpot,
                               reporter_type=self.settings.reporter_type,
                               strip_waters=self.settings.strip_waters)
            
          conformer_dict[mykey]=md_runner.run() 
          """
          success=False                     
          try:
             conformer_dict[mykey],topfile=md_runner.run() 
             if(self.settings.xtb): os.remove('gfnff_topo')
             success=True
          except:
             print("\n")
             print("     ERROR: Simulation couldnt finish...\n",file=sys.stdout , flush=True)
          """             
             
                
          """      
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
          
          """
                                            
          end = timeit.default_timer()
          time2sim=(end - start)+prottime
          time2sim_min=time2sim/60.0
          
          print(f"Total time for openmm system preparation & simulation = {time2sim_min:.2f} min ...\n",file=sys.stdout , flush=True)

          #time2sim= datetime.now() - start 
          #print('Total time for preparation & simulation = (hh:mm:ss.ms) {}'.format(time2sim))
          print("%s\n"%('='*90), file=sys.stdout , flush=True)  
          


      if(len(starting_structures)!=0):
         for f in starting_structures:
             fname=f.split('/')[-1]
             destf=os.path.join(self.settings.savedir,fname)
             os.rename(f,destf)
             
      if((self.settings.h5file is not None or self.settings.jsonfile is not None) and 
         len(conformer_dict.keys())>0 and 
         not self.settings.writetrj):
         
         if(self.settings.h5file is not None):
            import h5py
            from opensim.utilities import nested_dict_to_h5
            with h5py.File(self.settings.h5file, 'w') as h5file:
                 nested_dict_to_h5(h5file,'', conformer_dict)
               
            myout=self.settings.h5file
         else:   
            from opensim.utilities import write_json
            write_json(self.settings.jsonfile,conformer_dict)
            myout=self.settings.jsonfile
            
         if(os.path.exists(self.settings.savedir)): 
            dest=os.path.join(self.settings.savedir,myout.split('/')[-1])
            os.rename(myout,dest)
                                                  
      if(self.settings.protonate):
      
         print(f"Total time spent to protonate protein(s) = {prottime_min:.2f} min ...\n",file=sys.stdout , flush=True)

         #cleanup again
         for i,f in enumerate(newpdb):
            import shutil
            import copy
            
            pdb=os.path.join(self.settings.pdbdir,f)
            
            src=pdb.split('.')[0]+"_pka.log"
            dest=self.settings.savedir+'/'+f.split('.')[0]+"_pka.log"
            os.rename(src,dest)
         
            dest=self.settings.savedir+'/'+f.split('.')[0]+"_protonated.pdb"
            shutil.copy(pdb,dest)
            
            opdb=os.path.join(self.settings.pdbdir,oldpdb[i])
            os.rename(opdb,pdb)
         
            print("Protonated protein PDB file can be found :", file=sys.stdout , flush=True)
            print(f"     {dest}\n", file=sys.stdout , flush=True)



