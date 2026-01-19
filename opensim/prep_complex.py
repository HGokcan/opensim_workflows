from openmm import unit
from openmm.app import PDBFile
from openmm.app import Modeller
from openmm.app import HBonds
from openmm.app import ForceField
from openmm.app import PME
from openmm.app import NoCutoff
from openmm import *
import openmm as mm
  
import numpy as np
import warnings
warnings.filterwarnings("ignore")
 
class get_system:

    def __init__(self,settings,ligchg=None,protchg=None,
                      box_vectors=None,system_box_vectors=None):    

       self.aimnetsol=settings.aimnetsol
       self.isprotein=settings.protein_sim
       self.protein=settings.protpdb
       self.ligand=settings.ligsdf
       self.ligand_force_field=settings.ligand_force_field
       #self.smallff=settings.smallff
       self.prot_atom_id=[]
       self.lig_atom_id=[]
       
       self.chg_method=settings.chg_method
       self.fmax=settings.fmax
       self.frms=settings.frms
              
       self.protein_force_field=settings.protein_force_field
       self.water_model=settings.water_model
       self.water_force_field=settings.water_force_field
       self.solvent_padding=settings.solvent_padding
       self.ionic_strength=settings.ionic_strength #molar
       self.positive=settings.ion_positive
       self.negative=settings.ion_negative
       self.explicit=settings.explicit

       self.vacuum=settings.vacuum
       self.mlpot=settings.mlpot
       self.mlpot_name=settings.mlpot_name
       self.aimnetsol=settings.aimnetsol
       self.modelpath=settings.modelpath
       self.custom_aimnet=settings.custom_aimnet
       self.ligcharge=ligchg
       self.protcharge=protchg
       self.total_chg=None
       
       
       self.drift_restraint=settings.drift_restraint
       
       self.xtb=settings.xtb
       self.gfnff=settings.gfnff

       self.box_vectors=box_vectors
       self.system_box_vectors=system_box_vectors
       
       self.platform=settings.platform
       #if(self.platform.getName()=='CUDA'): self.platform='cuda'
       
       #implicit solvent terms
       
       self.soluteDielectric=settings.soluteDielectric
       self.solventDielectric=settings.solventDielectric
       
       self.solvent_kappa=367.434915 * np.sqrt(self.ionic_strength/(self.solventDielectric*settings.temperature))
       
       self.implicitSolventSaltConc=settings.implicitSolventSaltConc * unit.moles/unit.liter
       
       self.box_sim=settings.box_sim
       
       self.pbc=settings.pbc
       
       self.ensemble=settings.ensemble
             
       self.ligmol=None
       self.ligtop=None
       self.system=None
       self.modeller=None
       
       #for periodic boundary conditions when using explicit
       self.PBC_ff_kwargs = {'nonbondedMethod': PME, 
                             'nonbondedCutoff': 1.0 * unit.nanometer,
                             'ewaldErrorTolerance': 0.0005 }

       self.ff_kwargs = {'constraints': HBonds, 
                         'rigidWater': False, 
                         'removeCMMotion': False, 
                         'hydrogenMass': 4*unit.amu }
                                
       
       if not self.mlpot and not self.xtb:
          self.forcefield=None
          self.forcefields=[self.protein_force_field, self.water_force_field]

          if(self.ligand is None): 
             self.forcefield=ForceField(self.protein_force_field,self.water_force_field)

             
    def get_forcefield(self):
    
       if(not self.mlpot and not self.xtb): 
          
          if(self.ligand is not None):
             from opensim.register_smallFF import  get_small_ff   
          
             chg_details=[self.chg_method,self.fmax,self.frms]

             self.forcefield=get_small_ff(self.ligand,
                                          self.ligand_force_field,
                                          init_FF_list=self.forcefields,
                                          chg_details=chg_details)

       elif(self.mlpot):
         #if we want to use aimnet
         if(self.platform.getName()!='CUDA'):
            mlplatform='cpu'
         else:
            mlplatform='cuda'       
         
         if(self.mlpot_name=="aimnet2" or self.custom_aimnet):
            from openmmml.mlpotential import MLPotential, MLPotentialImpl, MLPotentialImplFactory 
            from opensim.aimnet2_potential import AIMNet2PotentialImplFactory
            MLPotential.registerImplFactory('aimnet2', AIMNet2PotentialImplFactory())
            self.forcefield= MLPotential('aimnet2', 
                                          modelPath=self.modelpath,
                                          charge=self.total_chg,
                                          platform=mlplatform) 

                                       
         else:
            from openmmml import MLPotential
            self.forcefield=MLPotential("mace", modelPath=self.modelpath,platform=mlplatform)
                               

       elif(self.xtb):
         self.forcefield = ForceField(self.gfnff)

    def define_box(self):    
      
       from openmm.app import Topology
       from copy import deepcopy
       
       newTopology = Topology()
       #print("self.box_vectors",self.box_vectors)
       newTopology.setPeriodicBoxVectors(self.box_vectors)
       newAtoms = {}
       newPositions = []*unit.nanometer
       #newResidueTemplates=dict()
       
       #we need something else for box_sim for non-bio systems
       #but for now lets only do for PDB
       if (not self.box_sim):   
          #From Modeller addsolvent
          for chain in self.modeller.topology.chains():
              newChain = newTopology.addChain(chain.id)
              for residue in chain.residues():
                   newResidue = newTopology.addResidue(residue.name, newChain, residue.id, residue.insertionCode)
                   #if residue in residueTemplates:
                   #    newResidueTemplates[newResidue] = residueTemplates[residue]
                   for atom in residue.atoms():
                       newAtom = newTopology.addAtom(atom.name, atom.element, newResidue, atom.id, atom.formalCharge)
                       newAtoms[atom] = newAtom
                       newPositions.append(deepcopy(self.modeller.positions[atom.index]))
                       
          for bond in self.modeller.topology.bonds():
               newTopology.addBond(newAtoms[bond[0]], newAtoms[bond[1]], bond.type, bond.order)
          #newbonds=newTopology.bonds()   
          
          """
          #this is for water but we may need to check afterwards?
          vdwRadiusPerSigma = 0.5612310241546864907
          waterRadius = 0.31507524065751241*vdwRadiusPerSigma
          maxCutoff=waterRadius 
          
          # Sort the solute atoms into cells for fast lookup.
          if len(self.modeller.positions) == 0:
              positions = []
          else:
              positions = deepcopy(self.positions.value_in_unit(nanometer))
          
          from openmm.app.Modeller import  _CellList  
          cells = _CellList(positions, maxCutoff, self.box_vectors, True)
          """    
          self.modeller.topology=deepcopy(newTopology) 
          self.modeller.positions= deepcopy(newPositions)  

          
                                
    def handle_input_mol(self):
       
       if ((self.box_sim and self.protein.split(".")[-1]!='pdb')): #or 
          # not self.isprotein):
          from openff.toolkit import Molecule
          fformat=self.protein.split(".")[-1]
          boxmol = Molecule.from_file(self.protein,allow_undefined_stereo=True,file_format=fformat)
          box_top = boxmol.to_topology()
          box_crd = box_top.get_positions().to_openmm()

          self.modeller = Modeller(box_top.to_openmm(), box_crd)
          if(len(self.box_vectors)!=0): self.define_box()
             
          print('   Box has %d atoms' % self.modeller.topology.getNumAtoms(), file=sys.stdout , flush=True)
          #box_vectors=box_top.to_openmm().getPeriodicBoxVectors()

       else:

          #prot = PDBFile(self.protein) 
          #self.modeller = Modeller(prot.topology, prot.positions)
          
          import parmed as pmd
          parmed_structure = pmd.load_file(self.protein)
          openmm_topology = parmed_structure.topology
          openmm_positions = parmed_structure.positions
          self.modeller = Modeller(openmm_topology, openmm_positions)
          
          if(self.box_vectors is not None):
             if(len(self.box_vectors)!=0): 
                 #self.define_box()
                 self.modeller.topology.setPeriodicBoxVectors(self.box_vectors)
         
          print('   Input has %d atoms' % self.modeller.topology.getNumAtoms(), file=sys.stdout , flush=True)
          #print(f'{self.modeller.topology.bonds()}')
          #for bond in self.modeller.topology.bonds():
          #     print(bond[0],bond[1],bond.type, bond.order)
          #print("%s\n"%("="*50), file=sys.stdout , flush=True) 
              
       
    def handle_ligand(self):
        
       from openff.toolkit import Molecule
        
       self.ligmol = Molecule.from_file(self.ligand,allow_undefined_stereo=True)
       self.ligtop = self.ligmol.to_topology()

       self.total_chg=self.ligcharge+self.protcharge
       print('     Protein charge = %d & ligand charge = %d' % (int(self.protcharge),int(self.ligcharge)), file=sys.stdout , flush=True)       
                                        
       if self.modeller is not None:
          
          
          self.prot_atom_id=[i for i in range(0,self.modeller.topology.getNumAtoms())]

          if(self.ligtop is not None):
              self.modeller.add(self.ligtop.to_openmm(), 
              self.ligtop.get_positions().to_openmm())
                                       
          
          self.lig_atom_id=[i for i in range(0,self.modeller.topology.getNumAtoms()) if i not in self.prot_atom_id]
         
          print('   Complex has %d atoms' % self.modeller.topology.getNumAtoms(), file=sys.stdout , flush=True)
          pdbout=self.protein.split('.')[0]+'_ligand_complex.pdb'
  
   
    def classical_system(self):
        # Initialize a SystemGenerator using the GAFF 
        # for the ligand and tip3p for the water.
        if(self.explicit):
           print(f'   Explicit solvent', file=sys.stdout , flush=True)
           #USE PME
           self.system=self.forcefield.createSystem(self.modeller.topology,
                                                      nonbondedMethod=PME, 
                                                      nonbondedCutoff=1.0 * unit.nanometer,
                                                      constraints=self.ff_kwargs['constraints'],
                                                      rigidWater=self.ff_kwargs['rigidWater'],
                                                      removeCMMotion=self.ff_kwargs['removeCMMotion'],
                                                      hydrogenMass=self.ff_kwargs['hydrogenMass'],
                                                      ewaldErrorTolerance=0.0005) 

        else:             
           print(f'   Implicit solvent', file=sys.stdout , flush=True)
           ##implicitSolventSaltConc=0.1*unit.moles/unit.liter,
           self.system=self.forcefield.createSystem(self.modeller.topology,
                                                         nonbondedMethod=NoCutoff,
                                                         implicitSolventKappa=1.0/unit.nanometer,
                                                         soluteDielectric=self.soluteDielectric,
                                                         solventDielectric=self.solventDielectric,
                                                         rigidWater=self.ff_kwargs['rigidWater'],
                                                         constraints=self.ff_kwargs['constraints'],
                                                         removeCMMotion=self.ff_kwargs['removeCMMotion'],
                                                         hydrogenMass=self.ff_kwargs['hydrogenMass'])
   

    def qm_system_pbc(self,aimn):
    
        print(f'      simulation with PBC', file=sys.stdout , flush=True)

        if(not self.xtb):
            self.system=self.forcefield.createSystem(self.modeller.topology,
                                                     nonbondedMethod=PME,
                                                     nonbondedCutoff=1.0 * unit.nanometer,
                                                     constraints=self.ff_kwargs['constraints'],
                                                     rigidWater=self.ff_kwargs['rigidWater'],
                                                     removeCMMotion=self.ff_kwargs['removeCMMotion'],
                                                     hydrogenMass=self.ff_kwargs['hydrogenMass'],
                                                     ewaldErrorTolerance=0.0005)     

        else:                                            
            self.system=self.forcefield.createSystem(self.modeller.topology,
                                                     charge=int(self.total_chg),
                                                     multiplicity=1,
                                                     nonbondedMethod=PME,
                                                     nonbondedCutoff=1.0 * unit.nanometer,
                                                     constraints=self.ff_kwargs['constraints'],
                                                     rigidWater=self.ff_kwargs['rigidWater'],                         
                                                     removeCMMotion=self.ff_kwargs['removeCMMotion'],
                                                     hydrogenMass=self.ff_kwargs['hydrogenMass'],
                                                     ewaldErrorTolerance=0.0005)           

        
    def qm_system_isolated(self,aimn):
    
        if(not self.aimnetsol):
           print(f'      in vacuoo simulation', file=sys.stdout , flush=True)
        
        if(not self.xtb):
            self.system=self.forcefield.createSystem(self.modeller.topology,
                                                     periodic=False,
                                                     nonbondedMethod=NoCutoff,
                                                     rigidWater=self.ff_kwargs['rigidWater'],
                                                     constraints=self.ff_kwargs['constraints'],
                                                     removeCMMotion=self.ff_kwargs['removeCMMotion'],
                                                     hydrogenMass=self.ff_kwargs['hydrogenMass'])     

        else:                                            
            self.system=self.forcefield.createSystem(self.modeller.topology,
                                                     charge=int(self.total_chg),
                                                     multiplicity=1,
                                                     periodic=False,
                                                     nonbondedMethod=NoCutoff,
                                                     rigidWater=self.ff_kwargs['rigidWater'],
                                                     constraints=self.ff_kwargs['constraints'],
                                                     removeCMMotion=self.ff_kwargs['removeCMMotion'],
                                                     hydrogenMass=self.ff_kwargs['hydrogenMass'])                                                                                                                                                                      


                                                                                                                                   
    def handle_system(self):       

       if(not self.mlpot and not self.xtb): 
          self.classical_system()
          
       else:
          print(f'   Using QM potential', file=sys.stdout , flush=True)
          
          if(self.mlpot and not self.xtb):
             if(not self.aimnetsol):
                aimn=self.modelpath.split('/')[-1]
                print(f'      with ML model {aimn}', file=sys.stdout , flush=True)
             else:
                aimn=self.modelpath.split('/')[-1]   
                print(f'      with aimnet2 cpcm model {aimn}', file=sys.stdout , flush=True)
          else:
             print(f'      with {self.gfnff}', file=sys.stdout , flush=True)
             aimn=None
               
          if(not self.pbc):   self.qm_system_isolated(aimn)  
          else:   self.qm_system_pbc(aimn)    

          #self.get_box_vectors()
                                                         
                                                             
    def solvate_system(self):    
        print('   Adding solvent...', file=sys.stdout , flush=True)
        # we use the 'padding' option to define the periodic box.
        # we just create a box that has a 10A (default) padding around the complex.
        if(self.mlpot): neutralize=False
        else: neutralize=True

        self.modeller.addSolvent(self.forcefield, 
                                 model=self.water_model, 
                                 padding=self.solvent_padding * unit.angstroms,
                                 positiveIon=self.positive, 
                                 negativeIon=self.negative,
                                 ionicStrength=self.ionic_strength * unit.molar, 
                                 neutralize=neutralize)
                            
                            
                            
        print('     Solvated system has %d atoms' % self.modeller.topology.getNumAtoms(), file=sys.stdout , flush=True)


    def save_topology(self):

        import parmed
        
        parmed_structure = parmed.openmm.load_topology(self.modeller.topology, 
                                                       self.system, 
                                                       self.modeller.positions,
                                                       condense_atom_types=False)
             
        topf=self.protein.split('.')[0]+'.prmtop'    
        rstf=self.protein.split('.')[0]+'_000.rst'                                 
        parmed_structure.save(topf, overwrite=True)
        parmed_structure.save(rstf, format='rst7',overwrite=True)

        return [topf,rstf] 
            
    def get_pdb_chg(self):
        
        AA_chg={'ASP':-1,'GLU':-1,'LYS':1,'HIP':1,'ARG':1,'CYM':-1}
        aa_keys=AA_chg.keys()
        with open(self.protein, 'r') as f: content = f.read()
        self.protcharge=sum([AA_chg[aa] for aa in aa_keys if (aa in content)])

    def get_atom_ids(self):
    
        #find indices of protein and ligand atoms
        non_prot_res=['HOH','WAT','NA','CL','K','UNK', "Na", "Cl"]
        wat_salt=['HOH','WAT','NA','CL','K', "Na", "Cl"]
        
        prot_residues=[r for r in self.modeller.topology.residues() if r.name not in non_prot_res]
        prot_atoms=[]
        for r in prot_residues: prot_atoms.extend([a.index for a in r.atoms()])
        self.prot_atom_id=prot_atoms 
          
        lig_residue=[r for r in self.modeller.topology.residues() if (r.name not in wat_salt and r not in prot_residues)]
        lig_atoms=[]
        for r in lig_residue: lig_atoms.extend([a.index for a in r.atoms()])     
        self.lig_atom_id=lig_atoms
        
        waters=['HOH','WAT']
        wat_resids=[r for r in self.modeller.topology.residues() if (r.name in waters)]
        ion_res=[r for r in self.modeller.topology.residues() if (r not in prot_residues and r not in lig_residue and r not in wat_resids)]
        
        if(len(prot_residues)<=10):
           rnames=[r.name for r in prot_residues]
           print(f'   Protein residues: {rnames}', file=sys.stdout , flush=True)
           
           rnames=[r.name for r in lig_residue]
           print(f'   Ligand residues: {rnames}', file=sys.stdout , flush=True)
           
           if(len(wat_resids)!=0):
               print(f'   Number of waters: {len(wat_resids)}', file=sys.stdout , flush=True)           
           if(len(ion_res)!=0):
               print(f'   Number of ions: {len(ion_res)}', file=sys.stdout , flush=True) 

        
    def prevent_drift(self):  
    
        #setup harmonic restraint
        from openmmtools.forces import HarmonicRestraintForce         
        spring_k=self.drift_restraint*unit.kilocalories_per_mole/unit.angstrom**2
        print(f"   Imposing a single harmonic restraint between the", file=sys.stdout , flush=True)
        print(f"    centroids (mass-weighted average) of protein and ligand atoms", file=sys.stdout , flush=True)
        print(f"    k={spring_k}", file=sys.stdout , flush=True)
    
        harmonic_restraint = HarmonicRestraintForce(spring_constant=spring_k,
                                                    restrained_atom_indices1=self.prot_atom_id,
                                                    restrained_atom_indices2=self.lig_atom_id)
        self.system.addForce(harmonic_restraint)


                                            
    def run(self):
    
        if(self.protcharge is None): self.get_pdb_chg()

        self.handle_input_mol()
        
        if(self.ligand is not None): 
           self.handle_ligand()
        else: self.total_chg=self.protcharge
        
        self.get_forcefield()

        print(f"   Total charge of the system is {self.total_chg}", file=sys.stdout , flush=True)

        if self.explicit and not self.vacuum:
           self.solvate_system()  
                         
        """
        #IF YOU ARE WORKING WITH BOX
        
        1.  
        inside: openmm_sim/lib/python3.12/site-packages/openmm/app/pdbfile.py
        go to def writeFooter(topology, file=sys.stdout)
        in this function a dictionary created when: 
            if len(conectBonds) > 0: 
                
                atomIndex={}
        
        the keys for this dictionary uses atoms like this:
            atomIndex[atom] = nextAtomIndex
            
        but this gives an error for cases such as when atom is:
            <Atom 0 (O) of chain 0 residue 0 (OH)>
            
        so we need to convert these keys to str
           
           inside loop after # Work out the index used in the PDB file for each atom.
           
               atomIndex[atom] = nextAtomIndex   -->   atomIndex[str(atom)] = nextAtomIndex   
        
           inside loop after # Record which other atoms each atom is bonded to.
               index1 = atomIndex[atom1]   -->   index1 = atomIndex[str(atom1)]
               index2 = atomIndex[atom2]   -->   index2 = atomIndex[str(atom2)]
              


        2. Inside openmm_sim/lib/python3.12/site-packages/parmed/openmm/topsystem.py
            
           Inside first loop block (for c in topology.chains():) 
           after the following line  
              struct.add_atom(atom, resname, resnum, chain, inscode)  
           replace
              atommap[a] = atom  
           with
              atommap[str(a)] = atom
              
           
           Inside second loop block (for b in topology.bonds():) 
              replace
                 struct.bonds.append(Bond(atommap[b.atom1], atommap[b.atom2], order=order))
              with 
                 struct.bonds.append(Bond(atommap[str(b.atom1)], atommap[str(b.atom2)], order=order))
                      
        """ 
        starting_structure=self.protein.split('.')[0].split("_protein")[0]+"_000.pdb"
        with open(starting_structure, 'w') as output_handle:
           PDBFile.writeFile(self.modeller.topology, self.modeller.positions, output_handle)
                    
        self.handle_system() 
 
        self.get_atom_ids()
        
          
        if (self.box_vectors is not None and self.system.usesPeriodicBoundaryConditions()):
        
          self.system.setDefaultPeriodicBoxVectors(*self.system_box_vectors) 
          print('   System has box', file=sys.stdout , flush=True)
          a_vec, b_vec, c_vec = self.box_vectors
          
          print(f"     Box vector a: {a_vec}", file=sys.stdout , flush=True)
          print(f"     Box vector b: {b_vec}", file=sys.stdout , flush=True)
          print(f"     Box vector c: {c_vec}", file=sys.stdout , flush=True)
         
        if self.drift_restraint is not None: self.prevent_drift()

        #starting_structures=self.save_topology()
        #starting_structures.append(starting_structure)
        #print('     %d atoms' % self.modeller.topology.getNumAtoms(), file=sys.stdout , flush=True)
    
                  
        return self.system,self.modeller,self.total_chg,self.box_vectors,[starting_structure]
            

    
    
  