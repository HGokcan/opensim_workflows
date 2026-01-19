import os
import sys
import yaml
import numpy as np
import glob

from opensim.mm_platform import get_platform


#from opensim.prep_complex import get_system
#from opensim.perform_md import perform_md
#from opensim.utilities import generate_random_string

import warnings
warnings.filterwarnings("ignore")

import timeit
from datetime import datetime

class calculation_settings():

    def __init__(self):
    
       self.protpdb=None
       self.pdbdir=None
       self.pdblist=[] 
       self.protcharge=None
       
       self.ligsdf=None
       self.ligdir=None
       self.liglist=[]
       self.ligcharges=[]
       
       self.logfile=None
       self.savedir=None

       self.fmax=0.003
       self.frms=0.002
       self.drift_restraint=None       
       
       self.device = None #'cpu' #torch.device('cuda' if torch.cuda.is_available() else 'cpu')
       
       self.mlpot=False
       self.aimnetsol=False
       self.mlpot_name='aimnet2'
       self.theory='b973c'
       self.custom_aimnet=False
       
       #define default model paths
       root = os.path.dirname(os.path.abspath(__file__))
       self.mlips_path=os.path.join(root,'mlip_models')
       self.modelpath=os.path.join(self.mlips_path,'b973c_cpcm_0.jpt')
       
       self.xtb=False
       self.gfnff='xtb/gfnff.xml'

       
       self.ligand_force_field="gaff-2.11"
       #self.protein_force_field='amber/ff14SB.xml'
       self.protein_force_field='amber14/protein.ff14SB.xml'
       
       self.protonate=False #for now I set it up to False, we need new pkaani for new scipy
 
       # Explicit water model
       self.explicit=True
       self.water_model='tip3p'
       #self.water_force_field='amber/tip3p_standard.xml'
       self.water_force_field='amber14/tip3p.xml'

       self.solvent_padding=12
       self.ionic_strength=0.15 #molar
       self.ion_positive="Na+"
       self.ion_negative="Cl-"
       self.pbc = True
       self.vacuum=False
       
       self.chg_method='aimnet'
       
       self.maxattempt=1
       self.tolerance=0.05 #hartrees
       self.min_steps=1000
       self.nsteps=10000 #md steps
       self.step_size=0.002
       self.heat_steps=5000
       self.eq_steps=5000
       self.report_interval=100
       self.temperature=300
       self.restraint_force=500     
       self.ensemble='nvt' 
       
       #for implicit solvents
       self.soluteDielectric=1.0
       self.solventDielectric=80.0
       self.implicitSolventSaltConc=0.1 #*u.moles/u.liter
                  
       self.platform = None #get_platform() 
       self.report_heat=False
       self.report_equib=False     
       self.writetrj=True
       self.writetrj_pdb=True
       self.h5file=None
       self.jsonfile=None
       
       self.nthreads=1 #this is for openmm threads
       self.gpuidx=0 #this is for CUDA device selection

       self.box_sim=False
       self.build_box=False
       
       self.box_molecules=None
       self.box_addH2mols=False
       self.box_pack_tolerance=2.0 #angstrom
       self.box_output_file="mbuild_box_5nm.sdf"       
       self.box_molnames=[]
       self.box_nmols=[]
       self.box_dimensions = [] # nm       
       self.box_density=1000 #kg/m3
       self.box_mol_ratio=[] #should be between (0,1]
       self.box_edge=0.2 #nm, buffer region
       self.box_save_all=True

       self.box_mol_charges=None
       self.box_charge=None
       
       self.box_input=None 
       self.total_charge=None
       
       self.perform_simulation=True

       self.reporter_type='amber',
       self.strip_waters=True
       self.protein_sim=True
                      
                                    
    def read_config(self,config_file):
    
       config = yaml.load(open(config_file).read(), Loader=yaml.SafeLoader)        
       
         
       if('box_sim' in config.keys()): self.box_sim=config['box_sim']
       if('build_box' in config.keys()): self.build_box=config['build_box']

       if(self.box_sim or self.build_box):
          #not a protein simulation, we will simulate a box of molecules
          if(self.build_box):
             #want to build box from scratch
             if('box_molecules' not in config.keys()):  
                 print("ERROR: Cannot find list of molecules to build the box.",file=sys.stdout , flush=True)
                 print("       they can be given as [pdb1,pdb2,...] or [smi1,smi2,...]",file=sys.stdout , flush=True)
                 sys.exit(-1)
             
             self.box_molecules=config['box_molecules']
                 
          else:
             #we already have box
             if('box_input' in config.keys()): self.box_input=config['box_input']
             else:
                 print("ERROR: Cannot find box pdb file.",file=sys.stdout , flush=True)
                 sys.exit(-1)                
     
            
       else: 
          if('in_pdb' not in config.keys() and 
             'pdbdir' not in config.keys()):
           
              #print("ERROR: Provide the PDB file for protein or the directory where it is located.",file=sys.stdout , flush=True)
              #sys.exit(-1)
              self.pdbdir=os.getcwd()
              print(f'PDB directory : {self.pdbdir}', file=sys.stdout , flush=True)
              for f in glob.glob1(self.pdbdir,"*.pdb"): self.pdblist.append(f)
           
              if(len(self.pdblist)==0):
                 print("ERROR: Cannot find protein (pdb) file(s) in the current directory.",file=sys.stdout , flush=True)
                 sys.exit(-1)
          else:
              if('in_pdb' in config.keys()): 
                 self.protpdb=config['in_pdb']
                 self.pdblist.append(self.protpdb)   
              elif ('pdbdir' in config.keys()):      
                  self.pdbdir=config['pdbdir']            
                  for f in glob.glob1(self.pdbdir,"*.pdb"):
                      #self.pdblist.append(os.path.join(self.pdbdir,f)) 
                      self.pdblist.append(f)
           
          if(len(self.pdblist)==0): 
               print("ERROR: No PDB file is found in the given path(pdbdir).",file=sys.stdout , flush=True)
               print("       Check your input.",file=sys.stdout , flush=True)
               sys.exit(-1)
               
               
          if('ligand' in config.keys()): 
             self.ligsdf=config['ligand']
             self.liglist.append(self.ligsdf)
          
          elif('ligdir' in config.keys()): 
              self.ligdir=config['ligdir']
              for f in glob.glob1(self.ligdir,"*.sdf"):
                  self.liglist.append(os.path.join(self.ligdir,f)) 
          else:
              if(self.pdbdir is not None): self.ligdir=self.pdbdir
              else: self.ligdir=os.getcwd()
              print(f'SDF directory : {self.ligdir}', file=sys.stdout , flush=True)
              for f in glob.glob1(self.ligdir,"*.sdf"): 
                  lf=os.path.join(self.ligdir,f)
                  self.liglist.append(lf)
              if(len(self.liglist)==0):
                 print(" Cannot find ligand (sdf) file(s) in the current directory.",file=sys.stdout , flush=True)
                 print(" Simulation will be performed for only PDB files.",file=sys.stdout , flush=True)

       
          #multiple molecules in sdf file(s)
          sdflist=[]
          ligchgs=[]
       
          for ligsdf in self.liglist:
              from openbabel import pybel
              mols = list(pybel.readfile('sdf', ligsdf))     
              charges = np.array([mol.charge for mol in mols])  
              ligchgs.extend(charges)      
              if(len(mols)>1):
                 for mol in mols:
                     mtitle=mol.title.replace(" ","_")
                     molout=ligsdf.split('.')[0]+"_"+mtitle+"_aimnet.sdf"
                     with open(molout, 'w') as f_out:
                          f_out.write(mol.write('sdf')) 
                     sdflist.append(molout)
              else:
                  sdflist.append(ligsdf)      
            
                 
          self.liglist=sdflist
          self.ligcharges=ligchgs
       
       
          if(len(self.pdblist)!=1 and len(self.liglist)>1):
             sdflist=[]
             ligchgs=[]
             #multiple protein-ligand pairs
             for i,pdb in enumerate(self.pdblist):
                 pf=pdb.split('/')[-1].split('.')[0]
                 lf=pdb.split('/')[-1].split('.')[0].split('protein')[0]+'ligand.sdf'
                 lig=os.path.join(self.ligdir,lf)
           
                 if(lig not in self.liglist):
                    print('Error: protein and ligand file names do not match', file=sys.stdout , flush=True)
                    print(' For multiple protein-ligand pairs', file=sys.stdout , flush=True)
                    print(' files should be named as NAME_protein.pdb and NAME_ligand.sdf', file=sys.stdout , flush=True)
                    sys.exit(-1)

                 else:
                    #update to match protein-ligand
                    sdflist.append(lig)
                    idx=[ii for ii,x in enumerate(self.liglist) if x==lig][0]
                    ligchgs.append(self.ligcharges[idx])
                 
          
             self.liglist=sdflist
             self.ligcharges=ligchgs

          elif(len(self.pdblist)!=1 and len(self.liglist)==1):  
              #single ligand multiple proteins  
              lf=self.liglist[0]
              chg=self.ligcharges[0]
              self.liglist=[lf for pdb in self.pdblist] 
              self.ligcharges=[chg for pdb in self.pdblist]  
                                                 
          elif(len(self.pdblist)==1 and len(self.liglist)>1):
              #single protein multiple ligands    
              pdb=self.pdblist[0]
              self.pdblist=[pdb for lf in self.liglist]             


           
                      
       '''
       ###############################################################################
       #
       # Platform related variables
       #
       ###############################################################################       
       ''' 
       if('device' in config.keys()): self.device=config['device']
       if('nthreads' in config.keys()): self.nthreads=config['nthreads']
       if('gpuidx' in config.keys()): self.gpuidx=config['gpuidx']
       if(self.device is not None): 
          self.platform=get_platform(device=str(self.device).upper(),
                                     nthreads=self.nthreads,
                                     gpuidx=self.gpuidx)
                                     
       else: self.platform=get_platform(nthreads=self.nthreads)


       '''
       ###############################################################################
       #
       # Biomolecule (protein & ligand) related variables
       #
       ###############################################################################       
       ''' 

       #create system specific vars
       if('ligand_force_field' in config.keys()): 
          self.ligand_force_field=config['ligand_force_field']
       if('protein_force_field' in config.keys()): 
          self.protein_force_field=config['protein_force_field']

       #if we want to automatically protonate protein
       if('protonate' in config.keys()): 
          self.protonate=config['protonate']
       
       if('protcharge' in config.keys()): self.protcharge=config['protcharge']
       if('chg_method' in config.keys()): self.chg_method=config['chg_method']
       if('drift_restraint' in config.keys()): self.drift_restraint=config['drift_restraint']
       if('protein_sim' in config.keys()): self.protein_sim=config['protein_sim']
       
       '''
       ###############################################################################
       #
       # Box related variables
       #
       ###############################################################################       
       ''' 
       """
       build_box| This is to ask to build a box from smiles/pdb.
       box_pdbs| Input file where the box is | None | Yes|
       """       
       if('perform_sim' in config.keys()): self.perform_simulation=config['perform_sim'] #this ensures that we only build a box
       
       if('box_addH2mols' in config.keys()): self.box_addH2mols=config['box_addH2mols']
       if('box_pack_tolerance' in config.keys()): self.box_pack_tolerance=float(config['box_pack_tolerance'])
       if('box_output_file' in config.keys()): self.box_output_file=config['box_output_file']
       if('box_molnames' in config.keys()): self.box_molnames=config['box_molnames']
       if('box_nmols' in config.keys()): self.box_nmols=config['box_nmols']
       if('box_dimensions' in config.keys()): self.box_dimensions=list(config['box_dimensions'])
       if('box_density' in config.keys()): self.box_density=float(config['box_density'])
       if('box_mol_ratio' in config.keys()): self.box_mol_ratio=config['box_mol_ratio']
       if('box_edge' in config.keys()): self.box_edge=float(config['box_edge'])
       if('box_save_all' in config.keys()): self.box_save_all=config['box_save_all']   
              
       if('box_charge' in config.keys()): self.box_charge=float(config['box_charge']) 
       
       if('box_mol_charges' in config.keys()): 
          self.box_mol_charges=config['box_mol_charges']            
        
       if(len(self.box_dimensions)!=0 and not self.build_box):   
          if(self.box_charge is None):
             print("ERROR:   Input indicates that a box is already exist in the input structure")
             print("         (box_dimensions keyword), but charge is not provided.")
             print("         Provide the total charge of the system with box_charge keyword")
             sys.exit("-1") 
          
          self.protcharge=self.box_charge
          #since input dimension is in nm 
          #and we are not building a box from scratch
          #convert it to angstroms
          self.box_dimensions=[float(x)*10 for x in self.box_dimensions]
                      
       '''
       ###############################################################################
       #
       # Solvent and box related  related variables
       #
       ###############################################################################       
       '''                           
    
       if('explicit' in config.keys()):  self.explicit=config['explicit']
       if('water_model' in config.keys()): self.water_model=config['water_model']
       if('water_force_field' in config.keys()): self.water_force_field=config['water_force_field']    
       if('ion_positive' in config.keys()): self.ion_positive=config['ion_positive']
       if('ion_negative' in config.keys()): self.ion_negative=config['ion_negative']
       if('solvent_padding' in config.keys()): self.solvent_padding=float(config['solvent_padding'])
       if('ionic_strength' in config.keys()): self.ionic_strength=float(config['ionic_strength'])  
       if('soluteDielectric' in config.keys()): self.soluteDielectric=float(config['soluteDielectric'])
       if('solventDielectric' in config.keys()): self.solventDielectric=float(config['solventDielectric']) 
       if('implicitSolventSaltConc' in config.keys()): self.implicitSolventSaltConc=float(config['implicitSolventSaltConc']) 
       if('pbc' in config.keys()): self.pbc=config['pbc']   
       if('vacuum' in config.keys()): self.vacuum=config['vacuum']
       
       if (self.explicit): 
          self.pbc = True
          self.vacuum = False
          
       if(not self.explicit and 'water_force_field' not in config.keys()):
          self.water_force_field='implicit/obc2.xml'       
   
 
       '''
       ###############################################################################
       #
       # MD specific vars
       #
       ###############################################################################       
       ''' 
          
       if('max_attempt' in config.keys()): self.maxattempt=int(config['max_attempt'])
       if('mm_tolerance' in config.keys()): self.tolerance=int(config['mm_tolerance'])
       if('nsteps' in config.keys()): self.nsteps=int(config['nsteps'])
       if('step_size' in config.keys()): self.step_size=float(config['step_size'])
       if('heat_steps' in config.keys()): self.heat_steps=int(config['heat_steps'])
       if('eq_steps' in config.keys()): self.eq_steps=int(config['eq_steps'])
       if('report_interval' in config.keys()): self.report_interval=int(config['report_interval'])
       if('temperature' in config.keys()): self.temperature=float(config['temperature'])
       if('restraint_force' in config.keys()): self.restraint_force=float(config['restraint_force'])
       if('ensemble' in config.keys()): self.ensemble=str(config['ensemble']).lower()
       if('min_steps' in config.keys()): self.min_steps=config['min_steps']
         
       '''
       ###############################################################################
       #
       # ML, XTB related vars
       #
       ###############################################################################       
       '''       
       
       if('mlpot' in config.keys()): self.mlpot=config['mlpot']   
       if('mlpot_name' in config.keys()): self.mlpot_name=config['mlpot_name']   
             
       if('aimnetsol' in config.keys()): self.aimnetsol=config['aimnetsol']   
       if(self.aimnetsol): self.mlpot=True

       if('xtb' in config.keys()): self.xtb=config['xtb']      
       if('gfnff' in config.keys()): self.gfnff=config['gfnff']   

       if('fmax' in config.keys()): self.fmax=float(config['fmax'])              
       if('frms' in config.keys()): self.frms=float(config['frms'])
       if('theory' in config.keys()): self.theory=config['theory']              
       
       if('custom_aimnet' in config.keys()): self.custom_aimnet=config['custom_aimnet'] 

       #ML model path and device
       if (self.mlpot):
          
          import torch

          #we set explicit to false to make sure to not add water 
          #to system with classical force field
          self.explicit = False
          
          if(self.platform.getName()!='CUDA'):
            self.device = torch.device('cpu') 
          else:
            self.device = torch.device(f"cuda:{self.gpuidx}")
            
          if(self.mlpot_name=='aimnet2'):
             #model_file='aimnet2_b973c_ens.jpt'
             model_file='aimnet2_b973c_0.jpt'
             if(self.aimnetsol): 
               model_file= 'b973c_cpcm_0.jpt' #'wb97m_cpcms_v2_0.jpt'
             else: 
               if(self.theory=='b973c'): model_file= 'aimnet2_b973c_0.jpt' #'aimnet2_b973c_ens.jpt'
               else: model_file='aimnet2_wb97m-d3_0.jpt' #'aimnet2_wb97m-d3_ens.jpt' 
       
          elif(self.custom_aimnet):
              model_file=self.mlpot_name+'.jpt'
          elif('mace' in str(self.mlpot_name).lower()):
               model_file=self.mlpot_name+".model"             
               
          
          self.modelpath=os.path.join(self.mlips_path,model_file)      
       
       
       '''
       ###############################################################################
       #
       # Reporting and outputs
       #
       ###############################################################################       
       '''      
       if('report_heat' in config.keys()): self.report_heat=config['report_heat']
       if('report_equil' in config.keys()): self.report_equib=config['report_equil']

              
       if('logfile' in config.keys()): self.logfile=config['logfile']        
       if('writetrj' in config.keys()): self.writetrj=config['writetrj'] 
       if('writetrj_pdb' in config.keys()): self.writetrj_pdb=config['writetrj_pdb'] 
       if('h5file' in config.keys()): self.h5file=config['h5file'] 
       if('jsonfile' in config.keys()): self.jsonfile=config['jsonfile'] 
       
       if(self.writetrj_pdb): self.writetrj=True
          
       if('savedir' in config.keys()): self.savedir=config['savedir'] 
       else: 
          if(self.perform_simulation):
             if(len(self.pdblist)==1):
                self.savedir =  self.pdblist[0].split(".")[0]+'_MD'  
             else:
                self.savedir =  self.pdbdir+'/MD_results'  
       
       if(self.perform_simulation):
          if(not os.path.exists(self.savedir) and self.writetrj): os.mkdir(self.savedir)

       if('reporter_type' in config.keys()): self.reporter_type=config['reporter_type'] 
       if('strip_waters' in config.keys()): self.strip_waters=config['strip_waters']  
           
       return config
              
              
class md_tool:

  def __init__(self,config=None, 
                    config_dict=None,
                    logfile=None):
                   
      self.config=config
      self.settings=None
      self.logfile=logfile



  def run(self):
      if self.config is None:  
         print('Error: there is no settings file is provided', file=sys.stdout , flush=True)
         sys.exit(-1)  
         
      if(self.config is not None):
         self.settings=calculation_settings() 
         inputdict=self.settings.read_config(self.config)   
         

      if(self.settings.logfile is not None):
         old_stdout = sys.stdout
         log_file = open(self.settings.logfile,"w")
         sys.stdout = log_file
        
      #first print out config in case we lose so we now detail of each run
      print("\n", file=sys.stdout , flush=True)
      print("Input Details:\n", file=sys.stdout , flush=True)
      for k,v in inputdict.items():
          print(f"{k} : {v}", file=sys.stdout , flush=True)
      print("\n", file=sys.stdout , flush=True)     
      print("%s\n"%('='*90), file=sys.stdout , flush=True)     
      
      if(self.settings.build_box): 
            from opensim.build_box import build_box
            builder=build_box(molecules=self.settings.box_molecules,
                              inputdir=self.settings.pdbdir,
                              add_hydrogen=self.settings.box_addH2mols,
                              pack_tolerance=self.settings.box_pack_tolerance,
                              output_file=self.settings.box_output_file,
                              mol_names=self.settings.box_molnames,
                              nmols=self.settings.box_nmols,
                              box_dimensions = self.settings.box_dimensions,
                              density = self.settings.box_density,
                              ratios=self.settings.box_mol_ratio,
                              edge=self.settings.box_edge,
                              mol_charges=self.settings.box_mol_charges,
                              save_all=self.settings.box_save_all,
                              outdir=self.settings.pdbdir)
                 
            _o=builder.run()
            #self.settings.total_charge=_o[-1]
            self.settings.pdblist=[_o[0]]
            self.settings.box_dimensions=_o[1]
            self.settings.protcharge=_o[-1]
            if(not self.settings.perform_simulation):
               print(f'Total charge of box: {_o[-1]}\n', file=sys.stdout , flush=True)
               
      
      
      if(self.settings.perform_simulation) :   
         from opensim.simulation import simulation
         simulator=simulation(self.settings)
         simulator.run()
         
         """        
         if not self.settings.box_sim :
            from opensim.bio_sim import bio_simulation
            simulator=bio_simulation(self.settings)
            simulator.run() 
         else:
            from opensim.box_sim import box_simulation
            simulator=box_simulation(self.settings)
            simulator.run()
         """             
         
      if(self.settings.logfile is not None):
         sys.stdout = old_stdout
         log_file.close() 
    
           
#if __name__ == '__main__':
def main():     
   config=sys.argv[1]
   if config is None:  
      print('Error: there is no settings file is provided', file=sys.stdout , flush=True)
      sys.exit(-1)


   if(config is not None):      
      
      md=md_tool(config=config)
      md.run()
      
