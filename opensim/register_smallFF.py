from openmm import unit
from openmm.app import ForceField
from openmmforcefields.generators import GAFFTemplateGenerator

from openff.toolkit.topology import Molecule, Topology

import numpy as np

from openmm_run.get_aimnet_charges import get_aimnet_charges


def ff_options(force_field):
     small_ff_options = ['gaff-1.4', 'gaff-1.8', 'gaff-1.81', 'gaff-2.1', 'gaff-2.11', 'smirnoff99Frosst-1.1.0', 'smirnoff99Frosst-1.0.0', 'smirnoff99Frosst-1.0.9', 'smirnoff99Frosst-1.0.1', 
                         'smirnoff99Frosst-1.0.6', 'smirnoff99Frosst-1.0.5', 'smirnoff99Frosst-1.0.7', 'smirnoff99Frosst-1.0.8', 'smirnoff99Frosst-1.0.2', 'smirnoff99Frosst-1.0.4', 
                         'smirnoff99Frosst-1.0.3', 'openff-1.0.0-RC1', 'openff-1.0.1', 'openff-1.3.1-alpha.1', 'openff-1.0.0', 'openff-1.2.0', 'openff-2.0.0-rc.2', 'openff-2.0.0-rc.1', 
                         'openff-2.0.0', 'openff-1.1.0', 'openff-1.3.1', 'openff-1.1.1', 'openff-1.0.0-RC2', 'openff-1.3.0', 'openff-1.2.1']

     type_generator_options = ('GAFF', 'GAFF', 'GAFF', 'GAFF', 'GAFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF',
                            'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF', 'SMIRNOFF')

     small_ff_include = ["'gaff-1.4'", "'gaff-1.8'", "'gaff-1.81'", "'gaff-2.1'", "'gaff-2.11'", "'smirnoff99Frosst-1.1.0'", "'smirnoff99Frosst-1.0.0'", "'smirnoff99Frosst-1.0.9'", "'smirnoff99Frosst-1.0.1'", 
                         "'smirnoff99Frosst-1.0.6'", "'smirnoff99Frosst-1.0.5'", "'smirnoff99Frosst-1.0.7'", "'smirnoff99Frosst-1.0.8'", "'smirnoff99Frosst-1.0.2'", "'smirnoff99Frosst-1.0.4'", 
                         "'smirnoff99Frosst-1.0.3'", "'openff-1.0.0-RC1'", "'openff-1.0.1'", "'openff-1.3.1-alpha.1'", "'openff-1.0.0'", "'openff-1.2.0'", "'openff-2.0.0-rc.2'", "'openff-2.0.0-rc.1'", 
                         "'openff-2.0.0'", "'openff-1.1.0'", "'openff-1.3.1'", "'openff-1.1.1'", "'openff-1.0.0-RC2'", "'openff-1.3.0'", "'openff-1.2.1'"]

     small_ff_id = small_ff_options.index(force_field)
     type_generator = type_generator_options[small_ff_id]
     small_ff = small_ff_include[small_ff_id]
    
     return type_generator, small_ff, type_generator_options

def register_lig(inputf,
                 type_generator,
                 small_ff,
                 forcefield,
                 intype='pdb',
                 chgmethod='aimnet',
                 charges=None,
                 fmax=0.003,frms=0.002): 

    
    if(intype=='smi'):
       ligmol = Molecule.from_smiles(inputf)
       #need to convert to PDB for aimnet charges
    elif (intype=='sdf'):
       ligmol=Molecule.from_file(inputf,file_format='sdf')
       #need to convert to PDB for aimnet charges since we have done it before computing
       #for i,a in enumerate(ligmol.atoms): print(i,a)
       
    elif (intype=='pdb'):
       ligmol=Molecule.from_file(inputf,file_format='pdb')
    
    """
    if(charges is not None):
       
    elif(chgmethod=='aimnet'):
    """
    if(chgmethod=='aimnet'):
        print ("   Computing AIMNet2 charges for %s"%(inputf))
        
        charger=get_aimnet_charges(sdf_in=inputf,fmax=fmax,frms=frms)
        chgs=charger.run()[0]
        charges=np.asarray(chgs) * unit.elementary_charge
        ligmol.partial_charges = charges
        
    else:  
        ligmol.assign_partial_charges(partial_charge_method="am1bcc")

    # Teach OpenMM about the ligand molecule and force field
    ligand_generator = type_generator + "TemplateGenerator(forcefield=" + small_ff + ", molecules=[ligmol])"
    #print('ligand_generator',ligand_generator)
    type_generator_options = eval(ligand_generator)

    # Create an OpenMM ForceField object with AMBER ff14SB and TIP3P with compatible ions
    #forcefield = ForceField('amber/protein.ff14SB.xml', 'amber/tip3p_standard.xml', 'amber/tip3p_HFE_multivalent.xml')

    # Register the  template generator
    forcefield.registerTemplateGenerator(type_generator_options.generator)

                  
    return forcefield 

def get_chg_dict(ligand,init_FF):
       
    sdf_out='ligands.sdf'  
    initffs=[] 
    
    #combine SDF files 
    mols=[]
    files=[]
    for f in ligand:
           mol = list(pybel.readfile('pdb', f))
           for m in mols:
               #filename_moltitle
               mt=f.split('/')[-1].split('.')[0]+"_"+m.title
               m.title=mt
               
           mols.extend(mol)
        
    with open(sdf_out, 'w') as f_out:    
            for mol in mols:
                f_out.write(mol.write('sdf'))
                initffs.append(init_FF)


    print ("   Computing AIMNet2 charges for %s"%(inputf))
        
    charger=get_aimnet_charges(sdf_in=inputf,fmax=fmax,frms=frms)
    chgs=charger.run()[0]
    charges=np.asarray(chgs) * unit.elementary_charge
    ligmol.partial_charges = charges
                      
    return  sdf_out,initffs
       
              
def get_small_ff(ligand,
                 ligand_force_field,
                 init_FF_list=None,
                 chg_details=[None,0.003,0.002]):
    
        
    #get forcefield register and aimnet charges
    type_generator, small_ff,type_generator_options=ff_options(ligand_force_field)
    small_ff_options=[type_generator, small_ff,type_generator_options]

    # Create an OpenMM ForceField object with AMBER ff14SB and TIP3P with compatible ions
    if(init_FF_list is None):
       #init_FF = ForceField('amber/protein.ff14SB.xml', 'amber/tip3p_standard.xml', 'amber/tip3p_HFE_multivalent.xml')
       init_FF = ForceField('amber14/protein.ff14SB.xml', 'amber14/tip3p.xml')

    else:
       init_FF=ForceField(init_FF_list[0],init_FF_list[1])


    if(type(ligand)==list):get_chg_dict
             
    forcefield=register_lig(ligand,
                            type_generator,
                            small_ff,
                            init_FF,
                            intype=ligand.split('.')[-1],
                            chgmethod=chg_details[0],
                            fmax=chg_details[1],
                            frms=chg_details[2])
                               
       
    return forcefield
       
       