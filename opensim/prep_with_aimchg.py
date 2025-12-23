import openmm
import parmed
from openff.toolkit.topology import Molecule #, Topology
from rdkit import Chem
from rdkit.Chem import AllChem
from openmm import app, unit
from openmm.app import PDBFile
from openmmforcefields.generators import SystemGenerator

import os,sys
import numpy as np
from openmm_run.get_aimnet_charges import get_aimnet_charges

     
       
 
class get_system:

    def __init__(self,insdf,inpdb=None):

       self.insdf=insdf
       self.fhead=self.insdf.split(".")[0]
       self.protpdb=inpdb
       self.fmax=0.003
       self.frms=0.002
       
       self.ligand_force_field="gaff-2.11"
       #self.protein_force_field='amber/ff14SB.xml'
       self.protein_force_field='amber14/protein.ff14SB.xml'
       self.water_model='tip3p'
       #self.water_force_field='amber/tip3p_standard.xml'
       self.water_force_field='amber14/tip3p.xml'
       self.solvent_padding=12
       self.ionic_strength=0.15 #molar
       self.positive="Na+"
       self.negative="Cl-"

       
       
       self.forcefields=[self.protein_force_field, self.water_force_field]
       self.ff_kwargs = {'constraints': app.HBonds, 
                         'rigidWater': True, 
                         'removeCMMotion': False, 
                         'hydrogenMass': 4*unit.amu }
                         
                         
    def convert_file(self):
    
       smiles=[]
       pdbfiles=[]
       suppl=Chem.SDMolSupplier(self.insdf,removeHs=False) 
       mols = [x for x in suppl]
       molnames=[]
       for mol in mols:
           #smi=None
           #lig_pdbfile=None
           if(mol is not None): 
              smi=Chem.MolToSmiles(mol)
              mname=mol.GetProp("_Name")
              mtitle=mname.replace(" ","_")
              lig_pdbfile=self.fhead+"_"+mtitle+".pdb"
              
              AllChem.MolToPDBFile(mol,lig_pdbfile)
              
              smiles.append(smi)
              pdbfiles.append(lig_pdbfile)
              molnames.append(mtitle)
       
       return smiles,mols,pdbfiles,molnames 
    


    def get_liglib(self,mol2f,frcmodf,libf):

       import subprocess as sp
       t="source leaprc.gaff2 \n"
       t=t+"loadamberparams "+frcmodf+" \n"
       t=t+"ligand= loadmol2 "+mol2f+" \n"
       t=t+"check ligand \n"
       t=t+"saveoff ligand "+libf+" \n"
       t=t+"quit \n"
    
       in_file = open("tleap.in", 'w')
       in_file.write(t)
       in_file.close()
       p = sp.call('tleap -s -f tleap.in > tleap.log', shell=True)
       
       if(os.path.exists("leap.log")): os.remove('leap.log')
       if(os.path.exists("tleap.log")): os.remove('tleap.log')
       #if(os.path.exists("tleap.in")): os.remove('tleap.in')
    
    def handle_ligand(self,pdb,charges):
    
       from parmed.tools.checkvalidity import check_validity
       from parmed.tools.exceptions import WarningList
       
       fhead=pdb.split('.')[0]
       lig_top =fhead+'.prmtop'
       lig_rst =fhead+'.rst7'
       lig_mol2=fhead+'.mol2'
       lig_frcmod=fhead+'.frcmod'
       lig_lib=fhead+'.lib'
       ligand_mol = Molecule.from_file(pdb)

       lig_outs=[lig_top,lig_rst,lig_mol2,lig_frcmod]
       for f in lig_outs: 
           if(os.path.exists(f)): os.remove(f)   
    
       #register ff
       forcefield=self.get_ff(pdb,charges)
       
       #read pdb to openmm
       lig_pdb = PDBFile(pdb)
       #create system with forcefield
       chain=lig_pdb.topology.addChain()
       #create system with forcefield
       lsystem = forcefield.createSystem(lig_pdb.topology)
       
       #create structure for parmed
       parmed_structure = parmed.openmm.load_topology(lig_pdb.topology, 
                                                      lsystem, 
                                                      lig_pdb.positions, 
                                                      condense_atom_types=False)
       
       #save amber topology, rst and mol2 files
       parmed_structure.save(lig_top, overwrite=True)
       parmed_structure.save(lig_rst, overwrite=True)
       parmed_structure.save(lig_mol2, overwrite=True) 
       
       #load topology & rst and check it, 
       #we will need to do it for frcmod
       p = parmed.load_file(lig_top,lig_rst)

       warning_log = WarningList(empty_msg=('%s looks OK to me!' % p))
       check_validity(p, sys.stdout)
       warning_log.dump(sys.stdout)
       
       
       #save frcmod
       try:
          print('Handling frcmod %s'%(lig_frcmod))
          parmed.tools.writeFrcmod(p,lig_frcmod).execute()
          if(not os.path.exists(lig_frcmod)):
             print('Error while handling frcmod %s'%(lig_frcmod))
       except: 
          print('Error while handling frcmod %s'%(lig_frcmod))
       try:
          print('Handling lig_lib %s'%(lig_lib))
          self.get_liglib(lig_mol2,lig_frcmod,lig_lib)  
          if(os.path.exists(lig_lib)): os.remove('tleap.in')
          else: 
             print('Error while handling library %s'%(lig_lib))
             os.rename('tleap.in',lig_lib.split('.')[0]+'_tleap.in')
       except:
          print('Error while handling library %s'%(lig_lib))
          if(os.path.exists("tleap.in")): 
              os.rename('tleap.in',lig_lib.split('.')[0]+'_tleap.in')

         
       return parmed_structure,lig_mol2,lig_frcmod,lig_lib,ligand_mol      
    
    def handle_complex_solv(self,ligstruct,lig_mol,compl_name):
    
        prot = PDBFile(self.protpdb)   
        
        modeller = openmm.app.modeller.Modeller(prot.topology, prot.positions)
        print('Protein has %d atoms' % modeller.topology.getNumAtoms())

        # Initialize a SystemGenerator using the GAFF 
        # for the ligand and tip3p for the water.        
        system_generator = SystemGenerator( forcefields=self.forcefields,
                                            small_molecule_forcefield=self.ligand_force_field,
                                            forcefield_kwargs=self.ff_kwargs)


        system = system_generator.create_system(modeller.topology, molecules=lig_mol)  
        
        parmed_structure = parmed.openmm.load_topology(modeller.topology, 
                                                       system, modeller.positions)
                                                       
        complex_rst=compl_name.strip("_solv")+'_prot.rst7'        
        complex_top=compl_name.strip("_solv")+'_prot.prmtop'
        if(os.path.exists(complex_rst)): os.remove(complex_rst)
        if(os.path.exists(complex_top)): os.remove(complex_top)
        parmed_structure.save(complex_rst, overwrite=True)
        print("Saved ",complex_rst)
        parmed_structure.save(complex_top, overwrite=True)
        print("Saved ",complex_top)

        
        modeller.add(ligstruct.topology, ligstruct.positions) #lig_pdb.positions)
        print('Complex has %d atoms' % modeller.topology.getNumAtoms())
        
        # Initialize a SystemGenerator using the GAFF 
        # for the ligand and tip3p for the water.        
        system_generator = SystemGenerator( forcefields=self.forcefields,
                                            small_molecule_forcefield=self.ligand_force_field,
                                            molecules=[lig_mol],
                                            forcefield_kwargs=self.ff_kwargs)


        system = system_generator.create_system(modeller.topology, molecules=lig_mol)  
        
        
        parmed_structure = parmed.openmm.load_topology(modeller.topology, 
                                                       system, modeller.positions)
                                                       
        complex_rst=compl_name.strip("_solv")+'_gas.rst7'
        complex_top=compl_name.strip("_solv")+'_gas.prmtop'
        if(os.path.exists(complex_rst)): os.remove(complex_rst)
        if(os.path.exists(complex_top)): os.remove(complex_top)
        parmed_structure.save(complex_rst, overwrite=True)
        parmed_structure.save(complex_top, overwrite=True)

                                                       
        # Solvate
        print('Adding solvent...')
        modeller = openmm.app.modeller.Modeller(modeller.topology, modeller.positions)
        modeller.addSolvent(system_generator.forcefield, 
                            model=self.water_model, 
                            padding=self.solvent_padding * unit.angstroms,
                            positiveIon=self.positive, 
                            negativeIon=self.negative,
                            ionicStrength=self.ionic_strength * unit.molar, 
                            neutralize=True)

        print('Solvated system has %d atoms' % modeller.topology.getNumAtoms())
        system = system_generator.create_system(modeller.topology, molecules=lig_mol)
        parmed_structure = parmed.openmm.load_topology(modeller.topology, 
                                                       system, modeller.positions)
        
        complex_rst_s=compl_name+'.rst7'
        complex_top_s=compl_name+'.prmtop'

  
        if(os.path.exists(complex_rst_s)): os.remove(complex_rst_s)
        if(os.path.exists(complex_top_s)): os.remove(complex_top_s)
        
        parmed_structure.save(complex_rst_s, overwrite=True)
        parmed_structure.save(complex_top_s, overwrite=True)


    def run(self):
       
        #get smiles and pdb
        smiles,mols,pdbfiles,molnames = self.convert_file()
        #print(smiles)
        #chrg_method=get_aimnet_charges(pdbfiles,fmax=self.fmax,frms=self.frms)
        chrg_method=get_aimnet_charges(pdbfiles,fmax=0.3,frms=0.2)
        #chrg_method=get_aimnet_charges(self.insdf,fmax=0.3,frms=0.2)
        
        partial_charges=chrg_method.run()        
        
        for i,pdb in enumerate(pdbfiles):
            charges=partial_charges[i]
            lig_struct,lig_mol2,lig_frcmod,lig_lib,lig_mol=self.handle_ligand(pdb,charges)
                         
            """
            lfhead=pdb.split("/")[-1].split('.')[0]
            lfpath=pdb.split(lfhead+'.pdb')[0]
            protname=self.protpdb.split('/')[-1].split('.')[0]
            compl_name=lfpath+protname+'_'+molnames[i]+"_solv" #+'.pdb'

            self.handle_complex_solv(lig_struct,lig_mol,compl_name)
            """



insdf=sys.argv[1]
#inpdb=sys.argv[2]

prepper=get_system(insdf)#,inpdb)
prepper.run()