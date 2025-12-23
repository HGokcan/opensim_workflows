import numpy as np
import subprocess as sp
import os,sys
import shutil 

from openbabel import pybel

"""
molecules     : self.box_molecules
add_hydrogen  : self.box_addH2mols
pack_tolerance: self.box_pack_tolerance
output_file   : self.box_output_file
mol_names     : self.box_molnames
nmols         : self.box_nmols
box_dimensions: self.box_length
density       : self.box_density
ratios        : self.box_mol_ratio
edge          : self.box_edge
mol_charges   : self.box_mol_charges
save_all      : self.box_save_all
outdir        : self.settings.pdbdir
"""

class build_box():
   def __init__(self,molecules,
                     inputdir=None,
                     add_hydrogen=False,
                     pack_tolerance=2.0,
                     output_file="packmol_output.pdb",
                     mol_names=[],
                     nmols=[],
                     box_dimensions = [],
                     density = None,
                     ratios=None,
                     edge=0.2,
                     mol_charges=[],
                     save_all=False,
                     outdir=None):
   
    
      self.molecules=molecules #can be pdb/sdf/smiles
      self.add_hydrogen=add_hydrogen
      self.tolerance=pack_tolerance
      self.output_file=output_file
      if(os.path.exists(self.output_file)): os.remove(output_file)
      
      self.nmols=nmols
      self.mol_names=mol_names
      self.box_dimensions=box_dimensions
      if(len(box_dimensions)!=0):
         self.box_a=box_dimensions[0]
         self.box_b=box_dimensions[1]
         self.box_c=box_dimensions[2]
      else:
         self.box_a=None
         self.box_b=None
         self.box_b=None
            
      self.density=density
      self.ratios=ratios
      # Since PACKMOL does not account for PBC, we should define a buffer region
      # to not put molecules
      self.edge=edge 
      self.mol_charges=mol_charges
      
      if(len(list(set(box_dimensions)))!=1): self.cube=False
      else: self.cube=True 
      
      self.mol_files=[]
      self.molwts=[]
      self.center_mol_file=None
      self.center_mol_idx=None
      
      self.amu2g=1.66054e-24 #atomic mass unit to grams
      self.amu2kg=1.66054e-27 #atomic mass unit to kg
      
      self.save_all=save_all

      if inputdir is None:
         self.inputdir=os.getcwd()
      else:
         self.inputdir=inputdir
               
      if outdir is None:
         self.outdir=os.getcwd()
      else:
         self.outdir=outdir
            
      self.total_charge=None
      
      """
      self.box_mol_charges=box_mol_charges
      """
      
   def assign_residue(self,mol,idx=None,ispdb=False,finalstr=False):
   
       import string
       uppercase = string.ascii_uppercase
       counter=0
       
       if(idx is not None and not ispdb):
          residue = pybel.ob.OBResidue()
          residue.SetNum(idx+1)
          residue.SetName(self.mol_names[idx])
          residue.SetChain(uppercase[idx])
       
          for atom in mol.atoms:
              #atom.SetData(pybel.ob.OB_ATOM_HETATM, 1)
              atom.OBAtom.SetResidue(residue)
          #mol.AddResidue(residue)
          return mol  
          
       else:

          obmol = mol.OBMol
          for i,obresidue in enumerate(pybel.ob.OBResidueIter(obmol)):            
              obresidue.SetNum(i+1)
              rname=obresidue.GetName()
              
              obresidue.SetChain(uppercase[counter])
              if(rname=='UNK' or rname==''):
                 obresidue.SetName(self.mol_names[idx])
              else:
                 obresidue.SetName(rname)
              
              counter+=1
              if(counter>=len(uppercase)): counter=0
              anames=[]
              idx=1
              for atom in pybel.ob.OBResidueAtomIter(obresidue):
                  atom.SetResidue(obresidue)
                  aname = obresidue.GetAtomID(atom)
                  x=aname+rname+str(obresidue.GetNum())+obresidue.GetChain()
                  if(x in anames):
        
                     orig_len=len(aname)
                     aid=aname.strip(" ")
                     aidx = aname.find(aid)
                     newname=''

                     for _i,_ch in enumerate(aname):
                         if(_i<orig_len):
                           if(_i<=aidx or _i==aidx+2): newname+=_ch
                           else: newname+=str(idx) 

                     obresidue.SetAtomID(atom,newname)
                     idx+=1
 
                  anames.append(x)
                  
          total_charge=0
          for i,mname in enumerate(self.mol_names):
              res=[r for r in pybel.ob.OBResidueIter(obmol) if obresidue.GetName()==mname]
              chg=len(res)*self.mol_charges[i]
              total_charge+=chg
          self.total_charge=total_charge
          
          """
          if(finalstr):
             uc = pybel.ob.OBUnitCell()
             uc.SetData(self.box_a, self.box_a, self.box_a, 90.0, 90.0, 90.0)

 
             #obmol.SetUnitCell(uc) 
             uc.FillUnitCell(obmol)
             existing_uc = obmol.GetData()
             #print(existing_uc)
             #uc_data = pybel.ob.OBUnitCell(self.box_a, self.box_a, self.box_a, angles[0], angles[1], angles[2])
             #uc_data=unit_cell.SetData(self.box_a, self.box_a, self.box_a, angles[0], angles[1], angles[2])
             #obmol.pybel.ob.SetData(uc_data)
             #mymol = pybel.Molecule(uc)
          """
                       
          #else:
          mymol = pybel.Molecule(obmol) 

          return mymol           
                   
   def scan_molecules(self):

          for i,m in enumerate(self.molecules):
               
               mtype=m.split('.')[1]
               mname=m.split(".")[0]
               ofile = "molecule_"+str(i)+".pdb"
               
               if(mtype=='sdf'):
                   
                   mol = list(pybel.readfile('sdf', m))[0]
                   new_mol=self.assign_residue(mol,idx=i)
                   new_mol.write("pdb", ofile, overwrite=True)
                   #mol.write("pdb", ofile, overwrite=True)
                   
                   self.molwts.append(mol.exactmass) #*self.amu2kg)
  
                   self.mol_files.append(ofile)
                   
               elif(mtype=='pdb'):
                   mol = list(pybel.readfile('pdb', m))[0]
                   #new_mol=self.assign_residue(mol,idx=i)
                   #new_mol.write("pdb", ofile, overwrite=True)
                   #mol.write("pdb", ofile, overwrite=True)
                   #shutil.copy(m,ofile)
                   new_mol=self.assign_residue(mol,idx=i,ispdb=True)
                   new_mol.write("pdb", ofile, overwrite=True)
                   
                   self.molwts.append(mol.exactmass) #*self.amu2kg)
                   self.mol_files.append(ofile)
                               
               else:
                   #it is smiles
                   mol = pybel.readstring("smi", m)
                   if(self.add_hydrogen):
                       mol.addh()
                       
                   mol.make3D()  
                   
                   new_mol=self.assign_residue(mol,idx=i)
                   new_mol.write("pdb", ofile, overwrite=True)
                   
                   self.molwts.append(mol.exactmass) #*self.amu2kg) 
                   self.mol_files.append(ofile)

               
               #
               #check if we want a central single molecule
               if(len(self.nmols)!=0):
                  if(self.nmols[i]==1):
                     self.center_mol_idx=i
                     self.center_mol_file=self.mol_files[i]
               elif(self.ratios is not None):
                  if(self.ratios[i]==1):
                     self.center_mol_idx=i
                     self.center_mol_file=self.mol_files[i]                   
                   
   def central_mol(self,mfile):
          #if we want a single central molecule to be packed with others
          x="\n"
          x=x+f"structure {mfile} \n"
          x=x+"  number 1 \n"
          x=x+"  fixed 0. 0. 0. 0. 0. 0. \n"          
          x=x+"  center \n"
          x=x+f"end structure\n"
          x=x+"\n"
          
          return x
       
   def packing_mol(self,mfile,nmols):
      
          x="\n"
          x=x+f"structure {mfile} \n"
          x=x+f"  number {nmols} \n"
          
          
          if(self.center_mol_file is not None):
             a=-1*(self.box_a/2)
             b=-1*(self.box_b/2)
             c=-1*(self.box_c/2)
             #if length is 10 and we have a molecule at center
             #inside cube -5. -5. -5. 10.
             if(self.box_a==self.box_b and self.box_a==self.box_c):
                x=x+f"  inside cube {a} {b} {c} {self.box_a}\n"
             else:
                #This somehow gives an issue
                x=x+f"  inside box {a} {b} {c} {self.box_a} {self.box_b} {self.box_c}\n"
                
                
          else:
             if(self.box_a==self.box_b and self.box_a==self.box_c):
                 x=x+f"  inside cube 0. 0. 0. {self.box_a}\n"
             else:
                 x=x+f"  inside box 0. 0. 0. {self.box_a} {self.box_b} {self.box_c}\n"
                 
                 
          x=x+f"end structure\n"
          x=x+"\n"
          
          return x
              
   def get_nmols_from_density(self):
             # procedure is similar to mbuild : 
             #   https://github.com/mosdef-hub/mbuild/blob/0.10.11/mbuild/packing.py
                
             if(len(self.nmols)!=0 and len(self.box_dimensions)==0):
                print(f"   Computing required box dimension for density={self.density}", file=sys.stdout , flush=True)
                #we have number of molecules 
                #but not the dimension 
                #of the box
                total_mass=np.sum([self.molwts[i]*n for i,n in enumerate(self.nmols)])
                # Conversion from (amu/(kg/m^3))**(1/3) to nm
                L = ((total_mass / self.density) ** (1 / 3)) * 1.1841763
                volume=L*L*L
                ## Convert nm to angstroms for PACKMOL.
                #self.box_a=(L+self.edge)*10
                #self.box_b=(L+self.edge)*10
                #self.box_c=(L+self.edge)*10
                self.box_a=(L)*10
                self.box_b=(L)*10
                self.box_c=(L)*10
                
                self.box_dimensions=[self.box_a,self.box_b,self.box_c]
                
                print(f"   Required box dimension is [L,L,L] (nm)", file=sys.stdout , flush=True)
                print(f"   After adding buffer region for PBC", file=sys.stdout , flush=True)
                print(f"   box length for packmol is f{self.box_dimensions} (ang)", file=sys.stdout , flush=True)

                
             elif(len(self.nmols)==0 and len(self.box_dimensions)!=0):  
                #we have box dimensions
                #but not the number of molecules 
                print(f"   Computing required number of molecules for density={self.density}", file=sys.stdout , flush=True)

                #since we need box dimensions in nm, convert Ang. to nm for volume
                volume = (self.box_a)*(self.box_b)*(self.box_c) #nm3
                
                if len(self.mol_files) == 1 : 
                   #pack only 1 molecule
                   print(f"   Computing number of molecules for 1 input", file=sys.stdout , flush=True)  
                   total_mass=np.sum([self.molwts[i]*n for i,n in enumerate(self.mol_files)])
                   n_compounds = int(self.density / total_mass * volume * 0.60224)
                   self.nmols.append(n_compounds)
                   
                else:
                   if(self.ratios is None):
                       print(f"ERROR : There is more than one molecule but no ratio is given")
                       print(sys.exit(-1))
                   if len(self.mol_files) != len(self.ratios):
                       print(f"ERROR : Number of compounds and the length of ratio doesnt match")
                       print(sys.exit(-1))
                 
 
                   predicted_total_mass = 0
                   for mass, ratio in zip(self.molwts, self.ratios):
                       predicted_total_mass += (ratio) * mass 
                       #print(ratio,mass,predicted_total_mass, file=sys.stdout , flush=True)
                
                   #print(self.density,predicted_total_mass, volume, file=sys.stdout , flush=True)
                   # Conversion from kg/m^3 / amu * nm^3 to dimensionless units
                   total_mol =   int(self.density / predicted_total_mass * volume * 0.60224)  
                   #print(total_mol, file=sys.stdout , flush=True)
                   
                   for ratio in self.ratios:
                       self.nmols.append( int(total_mol*ratio) )
                    
                print(f"   Defined number of molecules as f{self.nmols}", file=sys.stdout , flush=True)
                print(f"   for a box with lengths={self.box_dimensions} (nm)", file=sys.stdout , flush=True)

                #now update length to add edge buffer
                #self.box_a=(self.box_a+self.edge)*10
                #self.box_b=(self.box_b+self.edge)*10
                #self.box_c=(self.box_c+self.edge)*10
                self.box_a=(self.box_a)*10
                self.box_b=(self.box_b)*10
                self.box_c=(self.box_c)*10
                
                self.box_dimensions=[self.box_a,self.box_b,self.box_c]
                                
                print(f"   After adding buffer region for PBC", file=sys.stdout , flush=True)
                print(f"   box length for packmol is  f{self.box_dimensions} (ang)", file=sys.stdout , flush=True)

           
   def run_packmol(self):
          
          x=f'tolerance {self.tolerance} \n'
          x=x+"filetype pdb \n" 
          x=x+f"output {self.output_file} \n"   
          
          
          if(self.density is not None and 
             (len(self.nmols)==0 or len(self.box_dimensions)==0)): 
             self.get_nmols_from_density()
          else:
             #convert nm to angs from packmol
             self.box_a=self.box_a*10
             self.box_b=self.box_b*10
             self.box_c=self.box_c*10
             self.box_dimensions=[self.box_a,self.box_b,self.box_c]
             
             
          for i,mfile in enumerate(self.mol_files):
              if(mfile==self.center_mol_file): 
                  x=x+self.central_mol(mfile)
              else: 
                  x=x+self.packing_mol(mfile,self.nmols[i])

          
          with open("packmol_box.inp", "w") as file:
               file.write(x)

          print("PACKMOL input",file=sys.stdout , flush=True) 
          print("%s"%('-'*40), file=sys.stdout , flush=True) 
          indented_string = "   " + x.replace("\n", "\n   ")
          print(indented_string.rstrip(),file=sys.stdout , flush=True) 
          print("%s"%('-'*40), file=sys.stdout , flush=True)
          
          cmd='packmol < packmol_box.inp > packmol.log'  
          p = sp.call(cmd, shell=True)

          if not self.save_all:
             if(os.path.exists("packmol_box.inp")): os.remove("packmol_box.inp")
             if(os.path.exists("packmol.log")): os.remove("packmol.log")
                 
   def run(self):  
   
          print("Building a box using PACKMOL\n",file=sys.stdout , flush=True)         
          self.scan_molecules()
          self.run_packmol()

          #for some reason packmol starts each molecule type with residue number 1
          #we need to fix it for openmm etc
          mol = list(pybel.readfile('pdb', self.output_file))[0]
          new_mol=self.assign_residue(mol,ispdb=True,finalstr=True)
          new_mol.write("pdb", self.output_file, overwrite=True)
          
          destf=os.path.join(self.outdir,self.output_file.split("/")[-1])
          if(destf!=self.output_file):
             os.rename(self.output_file,destf)
             
          print("\n", file=sys.stdout , flush=True) 
          print("%s\n"%('='*90), file=sys.stdout , flush=True)  

                    
          #clean things
          return_vals=[destf,self.box_dimensions]
          if not self.save_all:
             for f in self.mol_files: 
                 os.remove(f)
             
          else:
             return_vals.extend(self.mol_files)
             return_vals.extend("packmol_box.inp")
             
          return_vals.append(self.total_charge)   
          return return_vals
                      
"""
# EXAMPLE RUNS
"""

"""            
d=1000 #  it is in k/m3, corresponds to 1 g/cm3   
#molfiles=['oh.pdb','water.pdb']   
molfiles=['ure.pdb','water.pdb']    

builder=build_box(molecules=molfiles,
                  add_hydrogen=False,
                  pack_tolerance=2.0,
                  output_file="urea_solvated_density_nmols_ratios.pdb",
                  mol_names=['URE','HOH'],
                  nmols=[1,64],
                  box_dimensions = [],
                  density = d,
                  ratios=[0.1,0.9],
                  edge=0.2,
                  mol_charges=[0,0],
                  save_all=False)
                 
_o=builder.run()  
print(_o[-1])                 
"""

"""
         
builder=build_box(molecules=molfiles,
                  add_hydrogen=False,
                  pack_tolerance=2.0,
                  output_file="urea_solvated_density_boxdim_ratios.pdb",
                  mol_names=['URE','HOH'],
                  nmols=[],
                  box_dimensions = [1.2,1.2,1.2],
                  density = d,
                  ratios=[0.1,0.9],
                  edge=0.2,
                  mol_charges=[0,0],
                  save_all=False)
                 
_o=builder.run()  
print(_o[-1])   
"""
          