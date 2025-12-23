#installation
#mamba install -c conda-forge -c mosdef -c omnia mbuild

class mbuild_box():
   def __init__(self,molecules,
                     mol_names=[],
                     outfile="mbuild_box.sdf",
                     box_length = 5.0,
                     density = 500,
                     ratio=[],
                     box_mol_charges=dict(),
                     save_all=False):
   
    
      self.molecules=molecules
      #this should be 3 space like HEX,ETO,ALA etc.
      #and they should correspond to smiles
      self.mol_names=mol_names 
      self.outfile=outfile
      self.box_l=box_length # nanometers, orthogonal cubic box
      self.density=density # kg/m^3 - typical for a liquid/gas phase
      #ratio if there will be multiple molecules, each smiles should have one
      #values are 0 to 1
      self.ratio=ratio 
      self.save_all=save_all
      self.box_mol_charges=box_mol_charges

   
   def run(self):
   
       import mbuild as mb
       
       ftypes=['pdb','xyz','sdf','mol2']
       build_mols=[]
       savedmols=[]
       for i,molecule in enumerate(self.molecules):
           if(molecule.split(".")[-1] not in ftypes):
                mol=mb.load(molecule, smiles=True)
           else:
                mol=mb.load(molecule)

           if(len(self.mol_names)==len(self.molecules)):
               mol.name = self.mol_names[i]
           else:
               name="MO"+str(i+1)
               mol.name = name
           
           #minimize with oplsa if we used smiles
           if(molecule.split(".")[-1] not in ftypes):    
              mol.energy_minimize(forcefield='oplsaa', steps=10**4)
           if(self.save_all): 
              mol2save=mol.name+".sdf"
              mol.save(mol2save,overwrite=True)
              savedmols.append(mol2save)
              
           build_mols.append(mol)
       
       if(len(self.ratio)!=0):
           mybox = mb.fill_box(compound=build_mols,
                               density=self.density,
                               compound_ratio=self.ratio,
                               box=[self.box_l, self.box_l, self.box_l])

       else:
           mybox = mb.fill_box(compound=build_mols,
                               density=self.density,
                               box=[self.box_l, self.box_l, self.box_l])

       mybox.energy_minimize(forcefield='oplsaa', steps=10**4)
       
       molecule_counts = {}
       for child in mybox.children:
           # The 'name' attribute refers to the name assigned during creation (e.g., "_CH4")
           name = child.name
           if name in molecule_counts:
               molecule_counts[name] += 1
           else:
               molecule_counts[name] = 1
        
       total_chg=0 
       for k,v in  self.box_mol_charges.items():
           total_chg=total_chg+(molecule_counts[k]*v)

       mybox.save(self.outfile, overwrite=True) 
        
       return self.outfile,total_chg,savedmols
       
       
       

"""
box_length=4 # nanometers, orthogonal cubic box
density=500 # kg/m^3 - typical for a liquid/gas phase

molecules=['CCCCCC','CCO']
mol_names=['HEX','ETO']
mol_ratio=[0.5,0.5]
outpdb='hex_eto_box_4nm.pdb'

builder=mbuild_box(molecules,
                   mol_names=mol_names,
                   outpdb=outpdb,
                   box_length = box_length,
                   density = density,
                   ratio=mol_ratio,
                   save_all=True)

boxpdb=builder.run()


#READ A MOLECULE FROM PDB
molecules=["HEX.pdb"]
mol_names=['HEX']
outpdb='hex_box_4nm.pdb'
builder=mbuild_box(molecules,
                   mol_names=mol_names,
                   outpdb=outpdb,
                   box_length = box_length,
                   density = density)
            
boxpdb=builder.run()


"""



"""
# 1. Create an hexane and ethanol molecules 
hexane = mb.load('CCCCCC', smiles=True)
hexane.name = 'HEX'
hexane.energy_minimize(forcefield='oplsaa', steps=10**4)
#hexane.save('hexane.pdb', overwrite=True)


ethanol = mb.load('CCO', smiles=True)
ethanol.name = 'ETO'
ethanol.energy_minimize(forcefield='oplsaa', steps=10**4)
#ethanol.save('ethanol.pdb', overwrite=True)


# 2. Define box dimensions (e.g., 2 nm cubic box) 
#    density, and ratio
box_length = 4.0  # nanometers, orthogonal cubic box
density = 500 # kg/m^3 - typical for a liquid/gas phase
ratio= [0.5, 0.5] # 50/50 mol ratio of hexane and ethanol

#3. Fill the box
mybox = mb.fill_box(compound=[hexane, ethanol],
                    density=density,
                    compound_ratio=ratio,
                    box=[box_length, box_length, box_length])

# 4. Save
outpdb= 'ethanol_hexane_box_4nm.pdb'
mybox.save(outpdb, overwrite=True)
#mybox.save('ethanol_hexane_box.xyz', overwrite=True)


from openmm.app import PDBFile
from openmm.unit import nanometer
pdb = PDBFile(outpdb)
box_vectors = pdb.topology.getPeriodicBoxVectors()

if box_vectors is not None:
    # You can access the individual vectors and their components
    a_vec, b_vec, c_vec = box_vectors
    print(f"Box vector a: {a_vec}")
    print(f"Box vector b: {b_vec}")
    print(f"Box vector c: {c_vec}")

    # You can also extract the box dimensions if it's an orthogonal box
    # Note: This assumes an orthogonal box. For non-orthogonal boxes,
    # the box vectors themselves are the primary information.
    box_x = a_vec[0]
    box_y = b_vec[1]
    box_z = c_vec[2]
    print(f"Box dimensions (x, y, z): {box_x}, {box_y}, {box_z}")
else:
    print("No periodic box information found in the PDB file.")
    
"""
    
"""
#1. define molecule
ethane = mb.lib.molecules.Ethane()

# 2. Define box dimensions (e.g., 2 nm cubic box) 
box_length = 5.0  # nanometers, orthogonal cubic box
density = 500 # kg/m^3 - typical for a liquid/gas phase

# 3. Fill the box
mybox = mb.fill_box(compound=ethane,
                    density=density,
                    box=[box_length, box_length, box_length])
                      
# 4. Save 
mybox.save('ethane_box.pdb', overwrite=True)
#mybox.save('ethane_box.xyz', overwrite=True)

"""

"""
#In openmm we can define the box as 
# Define the periodic box vectors in nanometers
# For a cubic box of 3 nm side length
a = mm.Vec3(3.0, 0.0, 0.0) * unit.nanometer
b = mm.Vec3(0.0, 3.0, 0.0) * unit.nanometer
c = mm.Vec3(0.0, 0.0, 3.0) * unit.nanometer
# Set the periodic box vectors for the system
system.setPeriodicBoxVectors(a, b, c)
"""


