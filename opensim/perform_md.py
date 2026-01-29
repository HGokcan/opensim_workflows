import sys,os
import shutil
from copy import deepcopy
import numpy as np

import openmm
from openmm import app 

from openmm.unit import *
from openmm import LangevinIntegrator
from openmm.app import PDBFile
from openmm.app import Simulation
from openmm.app import Modeller


from openmm.openmm import CustomExternalForce


from opensim.mm_platform import get_platform



def get_array_val(x,y,interval,steps):
    a=np.arange(x,y+interval,interval)
    b=int(steps/len(a))
    return a,b

def select_equal_intervals(data, n, minval=100,maxval=None):
    if n <= 0:
        return []
    if n > len(data):
        return data
    
    if(maxval is None):
       datasel=[a for a in data if a>=minval]
    else:
       datasel=[a for a in data if a<maxval]
              
    indices = [round(i * (len(datasel) - 1) / (n - 1)) for i in range(n)]
    return [float(datasel[i]) for i in indices]

               
class perform_md():

    def __init__(self,pdbid,total_chg,lig_chg,
                      system,
                      modeller,
                      isprotein=True,
                      tol_hartree=0.05,
                      nsteps=1000,
                      step_size=0.002,
                      heat_steps=5000,
                      eq_steps=5000,
                      report_interval=100,
                      temp=300,
                      restraint_force=500,
                      friction_coeff=0.5,
                      explicit=True,
                      savedir="MD",
                      report_heat=True,
                      report_equib=True,
                      platform=None,
                      writetrj=True,
                      writetrj_pdb=True,
                      ismlpot=False,
                      pbc=False,
                      ensemble='nvt',
                      max_min_step=1000,
                      box_sim=False,
                      box_vectors_array=None,
                      box_vectors_vec3=None,
                      mlpot=False,
                      reporter_type='amber',
                      strip_waters=True):
    
       self.mlpot=mlpot
       
       self.reporter_type=reporter_type
       self.strip_waters=strip_waters
       self.isprotein=isprotein
       
       self.kcal2hartree=1/627.51
       self.hartree2kjmol = 2625.499638 #from opnemm ml code
       self.tolerance=tol_hartree*self.hartree2kjmol
       
       
       self.pdbid=pdbid.split("/")[-1]
       if(self.pdbid.split("_")[-1]=='protein'): self.pdbid=self.pdbid.strip('_protein')
          
       self.total_chg=total_chg
       self.lig_chg=lig_chg
       self.prot_chg=total_chg-lig_chg
       
       self.system=system
       self.modeller=modeller
       self.copy_system = None #restrained system
       
       
       self.nsteps=nsteps
       self.step_size = step_size * picoseconds
       self.sim_time = (self.step_size * self.nsteps).value_in_unit(nanoseconds)
       self.step_time=report_interval*step_size
       
       self.temp= temp*kelvin

       #total number of heating/equilibration steps, 
       #can be slightly smaller since we will divide by number of Ts/restraints
       # when heating they used 50000 steps  --> with 0.002ps total=100ps
       #but in equib they used  500000 steps --> with 0.002ps total=1000ps=1ns
       #self.he_steps=500000  
       self.heat_steps=heat_steps
       self.Tsim,self.Tsteps=get_array_val(10,temp,10,heat_steps)
       
       self.restraint_force=restraint_force
       self.eq_steps=eq_steps  
       Rsim,self.Rsteps=get_array_val(0,restraint_force,50,eq_steps) 
       self.Rsim=-np.sort(-Rsim) #np.sort(Rsim)  
              
       self.report_int=report_interval
       self.report_heat=report_heat
       self.report_equib=report_equib
       
       #if(ismlpot): friction_coeff=step_size*
       self.friction_coeff = friction_coeff / picosecond
       
       self.integrator=None
       self.simulation=None 
       self.context=None   

       self.explicit=explicit

       self.min_struct=False
       self.min_state = None
       self.min_positions = None
       self.min_velocities = None
       
       self.warm_state = None
       self.warm_positions = None
       self.warm_velocities = None
       
       self.eq_state=None
       self.eq_positions = None
       self.eq_velocities = None             

       
       ## get the chosen or fastest platform
       if(platform is None):
          self.platform = get_platform() 
       else: self.platform = platform
       
       self.writetrj=writetrj
       self.writetrj_pdb=writetrj_pdb

       self.symbols=[]
       self.atomnames=[]
       self.residues=[]
       self.coordinates=[]
       self.energies=[]
       self.forces=[]
          
       self.savedir=savedir
       #min-heat-equilibrate directory
       self.prepdir=savedir+'/'+self.pdbid+'_min_heat_equil'
       #production directory 
       self.proddir=savedir+'/'+self.pdbid+'_production'
                              
       self.heat_traj=None
       self.equib_traj=None
       self.heat_selint=None
       self.equib_selint=None
       self.confkeys=[]
       self.confdict=dict()
       self.conformer_idx=0
       
       self.topfile = os.path.join(self.savedir,self.pdbid)
       
       if (self.report_heat): 
           self.heat_traj = os.path.join(self.prepdir,self.pdbid + '_heating.')  
       if (self.report_equib):
           self.equib_traj = os.path.join(self.prepdir,self.pdbid + '_equilib.')
           
       self.min_traj = os.path.join(self.prepdir,self.pdbid + '_minimized_') 
       self.min_traj_files=[]
       
       self.prod_traj = os.path.join(self.proddir,self.pdbid + '_production.')
           
       if(self.writetrj):
          
          if(not os.path.exists(self.savedir)): os.mkdir(self.savedir)
          if(not os.path.exists(self.prepdir)): os.mkdir(self.prepdir)
          if(not os.path.exists(self.proddir)): os.mkdir(self.proddir) 


       self.symbols=[a.element.symbol for a in self.modeller.topology.atoms()]
       self.atomnames=[a.name for a in self.modeller.topology.atoms()]
       self.residues=[a.residue.name for a in self.modeller.topology.atoms()]      

       self.ismlpot=ismlpot       
       self.species = {'H':1, 'C':6, 'N':7, 'O':8, 'F':9, 'Si':14, 'P':15,
                       'S':16, 'Cl':17, 'As':33, 'Se':34, 'Br':35, 'I':53,
                       'B':5}    
                
       self.ensemble=ensemble 
       self.pbc=pbc 
       if(self.explicit or self.pbc):
          self.enforce_PBC=True
       else:
          self.enforce_PBC=False   

       self.maxIterations=max_min_step                               
       self.box_sim=box_sim
       self.box_vectors_array=box_vectors_array
       self.box_vectors_vec3=box_vectors_vec3
       
       self.sim_box=None
               
    def h5reporter(self):  
        from mdtraj.reporters import HDF5Reporter
        h5_reporter = HDF5Reporter(self.h5traj, self.report_int)  
        self.simulation.reporters.append(h5_reporter)    
     
    def save_topology(self):
        #self.reporter_type
        #self.modeller.topology

        if(self.reporter_type=='charmm'):
        
           topfile=self.topfile+".psf"
           self.topfile=topfile
           import parmed as pmd
           structure = pmd.openmm.load_topology(self.simulation.topology,
                                                system=self.system, 
                                                xyz=self.modeller.positions)
           structure.save(topfile)
           
        elif(self.reporter_type=='gromacs'):
           #print(f"System particles: {self.system.getNumParticles()}")
           #print(f"Topology atoms: {self.simulation.topology.getNumAtoms()}")
           
           import parmed as pmd
           #structure = pmd.openmm.load_topology(self.simulation.topology,
           #                                     xyz=self.modeller.positions)  
           #structure.save(topfile)                                        
           structure = pmd.openmm.load_topology(self.simulation.topology, 
                                                system=self.system, 
                                                xyz=self.modeller.positions)
           structure.save(self.topfile+".top") 
           structure.save(self.topfile+".gro") 
           self.topfile=self.topfile+".gro"
                                              
   
        elif(self.reporter_type=='amber'):
           #print("Inside reporter", file=sys.stdout , flush=True)
           #for bond in self.simulation.topology.bonds():
           #    print(bond[0],bond[1],bond.type, bond.order)
           #print("%s\n"%("="*50), file=sys.stdout , flush=True)    
           topfile=self.topfile+".prmtop"
           self.topfile=topfile
           import parmed as pmd
           #topology_from_sim = simulation.topology
           #self.modeller.topology,
           structure = pmd.openmm.load_topology(self.simulation.topology,
                                                self.system,
                                                self.modeller.positions)
           structure.save(topfile, overwrite=True)
        
                    
    def sim_reporters(self,intraj,interval,ismin=False):
     
       #-----------------------------------------------------------------------
       if(self.reporter_type=='pdb'):
       
          from openmm.app import PDBReporter
          traj=intraj+"pdb" 
          ftail="pdb"
          if(not ismin):
             traj_reporter=PDBReporter(traj, 
                                      interval,
                                      enforcePeriodicBox=self.enforce_PBC)   
           
          else:
             traj_reporter=PDBReporter(traj,1,enforcePeriodicBox=self.enforce_PBC) 
             self.min_traj_files.append(traj) 
       #-----------------------------------------------------------------------                                    
       if(self.reporter_type=='charmm'):
          
          from openmm.app import DCDReporter
          traj=intraj+"dcd"
          traj_reporter=DCDReporter(traj, 
                                       interval,
                                       enforcePeriodicBox=self.enforce_PBC)   

          ftail="dcd" 

          if(ismin): 
             self.min_traj_files.append(traj) 
       #-----------------------------------------------------------------------                                   
       elif(self.reporter_type=='gromacs'):
          
          from openmm.app import XTCReporter  
          traj=intraj+"xtc"     
          traj_reporter=XTCReporter(traj, 
                                   interval,
                                   enforcePeriodicBox=self.enforce_PBC)   
          ftail="xtc" 
          if(ismin): 
             self.min_traj_files.append(traj)           
       #----------------------------------------------------------------------- 
       elif(self.reporter_type=='amber'):
          if(not ismin):
             from mdtraj.reporters import NetCDFReporter    
             traj=intraj+"nc"   
             traj_reporter=NetCDFReporter(traj, 
                                          interval)                             
             ftail="nc"                              
          else:
             import parmed as pmd
             # Convert OpenMM → ParmEd
             structure = pmd.openmm.load_topology(self.modeller.topology,
                                                  self.system,
                                                  positions=self.min_state.getPositions(),
                                                  velocities=self.min_state.getVelocities())
 
             # Write AMBER restart (NetCDF)
             traj=intraj+"ncrst"
             self.min_traj_files.append(traj)
             structure.save(traj,format="ncrestart", overwrite=True)

             ftail="ncrst" 
       #-----------------------------------------------------------------------
       elif(self.reporter_type=='hdf'):
          
          from mdtraj.reporters import HDF5Reporter  
          traj=intraj+"h5"     
          traj_reporter=NetCDFReporter(traj, 
                                       interval)
          ftail="h5"  
          if(ismin): 
             self.min_traj_files.append(traj)           
       #-----------------------------------------------------------------------  
       if(not ismin):                                                     
          self.simulation.reporters.append(traj_reporter) 

       #if(production):
       #if logtype=="prod": state_log=intraj+"prod.log"
       #elif logtype=="heat": state_log=intraj+"heat.log"
       #elif logtype=="equil": state_log=intraj+"equil.log"
       state_log=intraj+"mdlog"
       
       #Reporter for energies etc.
       from openmm.app import StateDataReporter
           
       state_reporter=StateDataReporter(state_log, 
                                           interval, 
                                           step=True,
                                           time=True,
                                           potentialEnergy=True, 
                                           kineticEnergy=True, 
                                           totalEnergy=True, 
                                           temperature=True,
                                           volume=True,
                                           density=True,
                                           separator=',')

       self.simulation.reporters.append(state_reporter) 
         
       return traj_reporter,ftail                    
      
    def add_force(self,rest_force,system,rest_type):
    
        pos=self.modeller.positions
        atoms=self.modeller.topology.atoms()
        
        force = CustomExternalForce("k*periodicdistance(x, y, z, x0, y0, z0)^2")
        #force_amount = self.restraint_force * kilocalories_per_mole/angstroms**2
        force_amount = rest_force * kilocalories_per_mole/angstroms**2
        force.addGlobalParameter("k", force_amount)
        force.addPerParticleParameter("x0")
        force.addPerParticleParameter("y0")
        force.addPerParticleParameter("z0")
        print("       Restraint force constant k={} ".format(force_amount), file=sys.stdout , flush=True)


        for i, (atom_crd, atom) in enumerate(zip(pos, atoms )):
            
            if(rest_type==1 and atom.element.symbol!='H'):
                #apply restraint to all heavy atoms
                force.addParticle(i, atom_crd.value_in_unit(nanometers))
            elif(rest_type==2 and 
                (atom.element.symbol!='H' and 
                 atom.residue.name!='HOH' and 
                 atom.name not in ('Na','Cl')) ):
                    #apply restraint to all heavy atoms except water and ions
                    force.addParticle(i, atom_crd.value_in_unit(nanometers))

            elif(rest_type==3 and atom.name in  ('CA')): # ('CA', 'C', 'N', 'O')):  
                #apply restrain to backbone atoms                             
                force.addParticle(i, atom_crd.value_in_unit(nanometers)) 

        system.addForce(force)
        
                                                  
    def add_posres(self,system,rest_type=1,rest_force=10):
        
        #rest_type=1 : all but hydrogen
        #rest_type=2 : all but hydrogen+WATER
        #rest_type=3 : backbone
        #rest_type=4 : none
        
        #https://github.com/openmm/openmm/issues/3782
        # add backbone position restraints

        have_external=False
        force_index = None
        for i in range(self.system.getNumForces()):
            force = self.system.getForce(i)
            if isinstance(force, CustomExternalForce):
                print("     Removing previous CustomExternalForce", file=sys.stdout , flush=True)
                self.system.removeForce(i)
                self.context.reinitialize(preserveState=True)
                force_index=i
                break
        
        _pr=False        
        if(force_index is None): 
           print("     There is no CustomExternalForce", file=sys.stdout , flush=True)
           _pr=True
        
   
        if(rest_type!=4 and rest_force!=0):
   
           #atom.name,atom.element,atom.element.symbol,atom.residue,atom.residue.name,atom.id
           #H2 <Element hydrogen> H <Residue 488 (HOH) of chain 2> HOH 1524
           if(rest_type==1): 
              print("     Applying restraint to heavy atoms", file=sys.stdout , flush=True)
              self.add_force(rest_force,system,rest_type)
              have_external=True
                 
           elif(rest_type==2): 
              print("     Applying restraint to heavy atoms if they are not on water or are not ions", file=sys.stdout , flush=True)
              self.add_force(rest_force,system,rest_type)
              have_external=True
              
           elif(rest_type==3 and self.isprotein): 
              self.add_force(rest_force,system,rest_type)
              have_external=True
              print("     Applying restraint to protein backbone atoms", file=sys.stdout , flush=True)
              #print("       Restraint force constant k={} ".format(force_amount), file=sys.stdout , flush=True)
                 
           #if(rest_type!=4): 
           #   if(rest_force!=0):  
           #       print("       Restraint force constant k={} ".format(force_amount), file=sys.stdout , flush=True)

           
 
        force_index = None
        for i in range(self.system.getNumForces()):
            force = self.system.getForce(i)
            if isinstance(force, CustomExternalForce): 
                force_index=i
                break
                  
        if(force_index is None and rest_type==4 and not _pr): 
            print("     There is no CustomExternalForce", file=sys.stdout , flush=True)
        if(force_index is not None): 
            self.context.reinitialize(preserveState=True)
            print(f"     Reinitialized context.\n", file=sys.stdout , flush=True)
            



     
         
    def set_up_context(self,rest_type=1,
                            positions=None,
                            velocities=None,
                            isnpt=False):


       print("     Setting up simulation context. ", file=sys.stdout , flush=True) 
       
       self.integrator = LangevinIntegrator(self.temp, 
                                            self.friction_coeff, 
                                            self.step_size)

       self.integrator.setConstraintTolerance(0.00001)
 
       self.copy_system = deepcopy(self.system)
                                 
       if(rest_type!=4): 
                                    
          if(not self.min_struct):
             #for minimization
             self.add_posres(self.copy_system,rest_type=rest_type,rest_force=10)
             
          else:
             #for equilibration, only backbone atoms
             self.add_posres(self.copy_system,rest_type=3,rest_force=self.restraint_force)

       else:
          print("     No positional restraint on atoms", file=sys.stdout , flush=True) 


       if isnpt:
       
          if(self.system.usesPeriodicBoundaryConditions()):            
             print(f"     Using MonteCarloBarostat at 1bar & T={self.temp}. ", file=sys.stdout , flush=True)
             from openmm import MonteCarloBarostat
             #target pressure, temperature for metropolis, MC attempt period
             barostat = openmm.MonteCarloBarostat(1.0*bar, self.temp, 25)
             self.copy_system.addForce(barostat) 
          else:
             print(f"     NPT is requested but there is no PBC. ", file=sys.stdout , flush=True)
             print(f"     Cannot do NPT and add MonteCarloBarostat when there is no PBC.", file=sys.stdout , flush=True)
             print(f"     It will default to NVT.", file=sys.stdout , flush=True)

       
       self.simulation = Simulation(self.modeller.topology, 
                                       self.copy_system, 
                                       self.integrator, 
                                       platform=self.platform)

       self.context = self.simulation.context    

       #set up positions and velocities from where we have left
       if(self.min_state is None):
          print("     Setting up positions to starting structure.", file=sys.stdout , flush=True)
          self.context.setPositions(self.modeller.positions) 

          if self.system.usesPeriodicBoundaryConditions():
             if(self.box_vectors_vec3 is not None):
                print("     Setting up PBC for context.", file=sys.stdout , flush=True)
                a,b,c=self.box_vectors_vec3
                self.context.setPeriodicBoxVectors(a, b, c)

             else:   
                print("     Context has PBC", file=sys.stdout , flush=True)
                vect=self.context.getState().getPeriodicBoxVectors()
                a=vect[0]
                b=vect[1]
                c=vect[2]

             print(f"       Box Vectors: ", file=sys.stdout , flush=True)
             print(f"          {a}", file=sys.stdout , flush=True)
             print(f"          {b}", file=sys.stdout , flush=True)
             print(f"          {c}", file=sys.stdout , flush=True)
                               
       else: 
             print("     Setting up PBC for context.", file=sys.stdout , flush=True)
             a=self.sim_box[0]
             b=self.sim_box[1]
             c=self.sim_box[2]
             self.context.setPeriodicBoxVectors(a, b, c)
             print(f"       Box Vectors: ", file=sys.stdout , flush=True)
             print(f"          {a}", file=sys.stdout , flush=True)
             print(f"          {b}", file=sys.stdout , flush=True)
             print(f"          {c}", file=sys.stdout , flush=True)
                 
       if(positions is not None):
       
          if(not self.min_struct):
             print("     Continue where we left of. ", file=sys.stdout , flush=True)
          
          else:
             if(self.warm_state is None):
                print("     Continue from minimized structure.", file=sys.stdout , flush=True)
                

             elif(self.warm_state is not None and 
                  self.eq_state is None):
                print("     Continue from heated up structure.", file=sys.stdout , flush=True)
                
             elif(self.eq_state is not None):
                print("     Continue from equilibrated up structure.", file=sys.stdout , flush=True)                


          print("       Setting up positions", file=sys.stdout , flush=True)
          self.context.setPositions(positions)
          
       if(velocities is not None):    
          print("       Setting up velocities", file=sys.stdout , flush=True)    
          self.context.setVelocities(velocities) 
        
       self.system = deepcopy(self.copy_system)
          
    #################################################
    def collect_state(self):
        #allow collecting data instead of writing trajectory    
        mystate = self.context.getState(getVelocities=True, 
                                        getPositions=True,
                                        getForces=True,
                                        getEnergy=True,   
                                        enforcePeriodicBox=self.enforce_PBC)
            
        #in openmm positions are in nm                                      
        mycrd_nm = mystate.getPositions()
        coordinates=[ [c.x*10,c.y*10,c.z*10] for c in mycrd_nm ]  #nm to angstrom
        
        ekcal=mystate.getPotentialEnergy() / kilocalories_per_mole
        energy_hartree = ekcal*self.kcal2hartree

        self.coordinates.append(coordinates)
        self.energies.append(energy_hartree)                 

    #################################################
    def minimize(self,idx=1,final=False):
            
       cst = self.context.getState()
       volume = cst.getPeriodicBoxVolume() 
       vol = volume._value
       print("\n", file=sys.stdout , flush=True)
       print(f"     Start minimizing    {'|':^3} {'System volume =':<2}{vol:.4f} nm^3", file=sys.stdout , flush=True)  

       #we are minimizing while applying positional
       #restraints to backbone atoms
       self.simulation.minimizeEnergy(tolerance=self.tolerance,maxIterations=self.maxIterations)

       #after min get the current simulation state
       self.min_state = self.context.getState(getVelocities=True, 
                                              getPositions=True,  
                                              getForces=True,
                                              enforcePeriodicBox=self.enforce_PBC)
        
                                              
       self.min_positions = self.min_state.getPositions()
       self.min_velocities = self.min_state.getVelocities() 
       self.sim_box = self.min_state.getPeriodicBoxVectors()

       
       if self.writetrj:          
          outpdb=self.min_traj+str(idx)+".pdb"

          with open(outpdb, 'w') as f:
               PDBFile.writeFile(self.simulation.topology, 
                                 self.context.getState(getPositions=True,enforcePeriodicBox=self.enforce_PBC).getPositions(), 
                                 file=f, 
                                 keepIds=True)   
             
          self.min_traj_files.append(outpdb) 
          last_min_traj=outpdb
                   
       else:
           if(final): 
              print("\n", file=sys.stdout , flush=True)
              print(f"     Collecting data (minimized conformer)\n", file=sys.stdout , flush=True) 
              self.collect_state()
              mykey="conformer_"+str(self.conformer_idx)
              self.confkeys.append(mykey)
              self.conformer_idx=self.conformer_idx+1 
  
       cst = self.context.getState()
       volume = cst.getPeriodicBoxVolume()
       vol = volume._value
       print(f"     Finished minimizing {'|':^3} {'System volume =':<2}{vol:.4f} nm^3\n", file=sys.stdout , flush=True) 
       
       return last_min_traj
    #################################################       
      
    def warm_up_nvt(self,idx=5):

       #first, lets set the current time and step to 0 
       self.context.setTime(0*picoseconds)
       self.simulation.currentStep = 0
       
       cst = self.context.getState()
       volume = cst.getPeriodicBoxVolume()  
       vol = volume._value
       print(f"     Start heating...\n", file=sys.stdout , flush=True)  
               
       if(self.report_heat and self.writetrj):
          traj_reporter,ftail=self.sim_reporters(self.heat_traj,self.Tsteps) 
          self.heat_traj=self.heat_traj+ftail
       if(not self.writetrj):
          self.heat_selint=select_equal_intervals(self.Tsim,5,minval=100)
                                                    
       #we are heating up system while applying positional
       #restraints to backbone atoms  

       tsteps=0
       #set velocities for a start at 10K which is the T we start at
       self.context.setVelocitiesToTemperature(10*kelvin)
       
       for i,T in enumerate(self.Tsim):
       
           if(i==len(self.Tsim)-1): 
              #find the remaining value 
              #then do twice longer
              self.Tsteps=2*(self.heat_steps-tsteps)
         
           print(f"     ({i:^3}) {'Simulation Temperature (K) =':<2} {T:^6} {'|':^3} {'Nsteps =':<2} {self.Tsteps} {'|':^3} {'Volume =':<2}{vol:.4f} nm^3 ", file=sys.stdout , flush=True)
           self.integrator.setTemperature(T*kelvin)
           #print(f"        TEMP={self.integrator.getTemperature()}" , file=sys.stdout , flush=True)  
               
           self.simulation.step(self.Tsteps)
           
           collect=False

           if(tsteps!=0 and self.heat_selint is not None): 
               if(float(T) in self.heat_selint): collect=True
           if(not self.writetrj and collect): 
               print("\n", file=sys.stdout , flush=True)
               print(f"     Collecting data T={T}\n", file=sys.stdout , flush=True) 
               self.collect_state()
               mykey="conformer_"+str(self.conformer_idx)
               self.confkeys.append(mykey)
               self.conformer_idx=self.conformer_idx+1 
           
           
           cst = self.context.getState()
           volume = cst.getPeriodicBoxVolume()
           vol = volume._value
           
           #if(i<len(self.Tsim)):
           #   self.integrator.setTemperature(T*kelvin)
           #   print(f"     setting temp T={T}\n", file=sys.stdout , flush=True)
              
           tsteps=tsteps+self.Tsteps
 

       print('\n', file=sys.stdout , flush=True)       
       print(f"     Total number of heat steps requested is {self.heat_steps}", file=sys.stdout , flush=True) 
       print(f"     Heating is performed in {tsteps} steps\n", file=sys.stdout , flush=True)
           
       self.warm_state = self.context.getState(getVelocities=True, 
                                               getPositions=True, 
                                               enforcePeriodicBox=self.enforce_PBC)
                                              
       self.warm_positions = self.warm_state.getPositions()
       self.warm_velocities = self.warm_state.getVelocities()
       self.sim_box = self.warm_state.getPeriodicBoxVectors()  

       if self.writetrj: 
          if(self.report_heat): self.simulation.reporters.remove(traj_reporter)    
          
       
    #################################################       
                 
    def equilibrate_npt(self,idx=6):  

       #first, lets set the current time and step to 0 
       self.context.setTime(0*picoseconds)
       self.simulation.currentStep = 0
       
       cst = self.context.getState()
       volume = cst.getPeriodicBoxVolume()
       vol = volume._value                                             
       print(f"     Start equilibrating \n", file=sys.stdout , flush=True)  
     
       if(self.report_equib and self.writetrj):     
          if(len(self.Rsim)!=1): interval=self.Rsteps
          else:interval= self.report_int     
          traj_reporter,ftail=self.sim_reporters(self.equib_traj,interval)
          self.equib_traj=self.equib_traj+ftail

       if(not self.writetrj):
          if(len(self.Rsim)!=1):
             self.equib_selint=select_equal_intervals(self.Rsim,5,maxval=400)
          else: self.equib_selint=self.Rsim
                            
       tsteps=0   
          
       #print(f"        TEMP={self.integrator.getTemperature()}" , file=sys.stdout , flush=True)   
       # equilibrate
       for i,rest in enumerate(self.Rsim): 
            
           if(len(self.Rsim)!=1): 
              newk=rest*kilocalories_per_mole/angstroms**2    
              if(rest==0):
                 #perform a little bit more with k=0
                 old_rsteps=self.Rsteps
                 self.Rsteps=self.Rsteps*2
               
              print(f"     ({i:^3}) {'Restraint constant =':<2} {rest:^6} kcal/(A**2 mol) {'|':^3} {'Nsteps =':<2} {self.Rsteps} {'|':^3} {'Volume =':<2}{vol:.4f} nm^3 ", file=sys.stdout , flush=True)
        
              self.context.setParameter('k', newk)
              
           #else:
           #  print(f"     ({i:^3}) {'Nsteps =':<2} {self.Rsteps} {'|':^3} {'Volume =':<2}{vol:.4f} nm^3 ", file=sys.stdout , flush=True)
           
           self.simulation.step(self.Rsteps)
           
           collect=False
           
           if(len(self.Rsim)==1): collect=True  
           elif(tsteps!=0 and self.equib_selint is not None): 
              if(float(rest) in self.equib_selint): collect=True       
              
           if(not self.writetrj and collect): 
              print("\n", file=sys.stdout , flush=True)
              print(f"     Collecting data k={rest}\n", file=sys.stdout , flush=True)
              self.collect_state()
              mykey="conformer_"+str(self.conformer_idx)
              self.confkeys.append(mykey)
              self.conformer_idx=self.conformer_idx+1 
                     
           #get volume
           cst = self.context.getState()
           volume = cst.getPeriodicBoxVolume()
           vol = volume._value    
            
           if(len(self.Rsim)!=1):                            
              #change restrained value
              #self.context.setParameter('k', newk)
              tsteps=tsteps+self.Rsteps
              if(rest==0): self.Rsteps=old_rsteps

           else:
              print(f"     ({i:^3}) {'Nsteps =':<2} {self.Rsteps} {'|':^3} {'Volume =':<2}{vol:.4f} nm^3 ", file=sys.stdout , flush=True) 
              
       
       print('\n', file=sys.stdout , flush=True)
       
       if(len(self.Rsim)!=1): 
          print(f"     Total number of equilibration steps requested is {self.eq_steps}", file=sys.stdout , flush=True)
          print(f"     Equilibration is performed in {tsteps} steps\n", file=sys.stdout , flush=True)
       else:
          print(f"     Equilibration is performed in {self.eq_steps} steps\n", file=sys.stdout , flush=True)
       
       #after equilibration get the current simulation state
       self.eq_state = self.context.getState(getVelocities=True, 
                                             getPositions=True,
                                             enforcePeriodicBox=self.enforce_PBC)
                                              
       self.eq_positions = self.eq_state.getPositions()
       self.eq_velocities = self.eq_state.getVelocities()  
       self.sim_box = self.eq_state.getPeriodicBoxVectors() 
                     
       if(self.writetrj):        
          if(self.report_equib): self.simulation.reporters.remove(traj_reporter) 
     
       
    #################################################

    def production(self,idx=7):
    
       #first, lets set the current time and step to 0 
       self.context.setTime(0*picoseconds)
       self.simulation.currentStep = 0
       
       if(self.writetrj):
          traj_reporter,ftail=self.sim_reporters(self.prod_traj, self.report_int)
          self.prod_traj=self.prod_traj+ftail
       simsteps=int(self.nsteps/self.report_int)  

       cst = self.context.getState()
       volume = cst.getPeriodicBoxVolume()                                                   
       vol = volume._value 

       #print(f"        TEMP={self.integrator.getTemperature()}" , file=sys.stdout , flush=True)  
       print(f"     Start simulation with {self.nsteps} steps ...\n", file=sys.stdout , flush=True) 
       
       time=0
       for step in range(0,simsteps):
       
           self.simulation.step(self.report_int)
           
           time=time+self.step_time

           if(not self.writetrj): 
              print(f"     Collecting data time={time:.2f} ps", file=sys.stdout , flush=True)
              self.collect_state()
              mykey="conformer_"+str(self.conformer_idx)
              self.confkeys.append(mykey)
              self.conformer_idx=self.conformer_idx+1 
              
           else:
              cst = self.context.getState()
              volume = cst.getPeriodicBoxVolume() 
              vol = volume._value 
              print(f"       Finished {time:.2f} ps {'|':^3} {'System volume =':<2}{vol:.4f} nm^3 ", file=sys.stdout , flush=True)
                     
    #################################################

    def manage_outputs(self,files,odir,
                       prev_traj=None,
                       strip_wat=True,
                       append=False,
                       align='backbone',
                       image=True,
                       save_pdb=True):                                          
                                           
        from opensim.utilities import align_trajectory
        
        out_pdbs=[]
        out_trajs=[]
        
        for f in files:
            #need to figure out which atoms to be aligned  
            #when there is no protein
            outpdb, outtrj= align_trajectory(f,self.topfile,
                                             prev_traj=prev_traj, 
                                             strip_wat=self.strip_waters,
                                             append=append,
                                             align='backbone',
                                             image=self.pbc,
                                             save_pdb=save_pdb)
                                             
            if(outpdb is not None):
               ofile=outpdb.split("/")[-1]
               destf= os.path.join(odir,ofile)
               if(not os.path.exists(destf)): os.rename(outpdb,destf) 
 
            ofile=outtrj.split("/")[-1]
            destf= os.path.join(odir,ofile)
            if(not os.path.exists(destf)): os.rename(outtrj,destf) 
                     
    #################################################
      
    def run(self):   
    
       print("%s\n"%('='*90), file=sys.stdout , flush=True)       
          
       if self.system.usesPeriodicBoundaryConditions():
          print('Using Periodic Boundry Conditions', file=sys.stdout , flush=True)
       else:
          print('No Periodic Boundry Conditions', file=sys.stdout , flush=True)       
       
       print("\n", file=sys.stdout , flush=True)
 
       """
       -----------------------------------------------------------------------
       # BEFORE STARTING IF THE REPORTER TYPE IS NOT PDB 
       # WE SHOULD SAVE TOPOLOGY FOR FUTURE USE
       -----------------------------------------------------------------------
       """
       #self.save_topology()
             
       """
       -----------------------------------------------------------------------
       # MINIMIZATION
       -----------------------------------------------------------------------
       """
       #perform min with restrain while changing the atoms
       #
       print('Minimizing ...\n', file=sys.stdout , flush=True)
       
       #1: restrain on heavy
       #2: restraint to heavy atoms if they are not on water or are not ions
       #3: restrain on protein backbone
       #4: no restrain
       if(self.box_sim or not self.isprotein): rtype=[1,4] 
       else: 
          rtype=[1,2,3,4]
          if(not self.explicit): rtype=[1,3,4]

       for i,r in enumerate(rtype):
           print(f"     Step {i+1}.\n", file=sys.stdout , flush=True)
           self.temp=self.Tsim[0]
           
           if(r==1):
              self.set_up_context(rest_type=r,
                                  positions=self.min_positions,
                                  velocities=self.min_velocities)
                                  
              #after we generated simulation lets save out topology
              self.save_topology()
                                  
           else:
              self.add_posres(self.system,rest_type=r,rest_force=10)
              #self.context.reinitialize(preserveState=True) 
              #print(f"     Reinitialized context.\n", file=sys.stdout , flush=True)
                                               
           isfinal=False
           if(i==len(rtype)-1):isfinal=True
           last_min_traj=self.minimize(idx=r,final=isfinal)
           
           if(r<4): print("     %s\n"%('~'*60), file=sys.stdout , flush=True)

           
       self.min_struct=True
       self.min_traj=last_min_traj
       print("\n", file=sys.stdout , flush=True)
       print("%s\n"%('-'*90), file=sys.stdout , flush=True)
       
       """
       -----------------------------------------------------------------------
       # HEATING UP WHILE APPLYING POSITIONAL RESTRAINTS TO BACKBONE ATOMS
       #   USING NVT ENSEMBLE
       -----------------------------------------------------------------------
       """
       
       #now apply restrain to backbones only to warm system up
       step=len(rtype)+1
       enstxt=''
       self.temp=self.Tsim[0]
       if(self.pbc): enstxt=' with NVT ensemble'
       print(f'Warming up the system {enstxt}...', file=sys.stdout , flush=True)
       print("\n", file=sys.stdout , flush=True)
       print(f"     Step {step}.\n", file=sys.stdout , flush=True)

       #backbone
       self.add_posres(self.system,rest_type=3,rest_force=self.restraint_force)
       #self.context.reinitialize(preserveState=True)
       #print(f"     Reinitialized context.\n", file=sys.stdout , flush=True)
       
       self.warm_up_nvt(idx=step)

       
       print("\n", file=sys.stdout , flush=True)
       print("%s\n"%('-'*90), file=sys.stdout , flush=True)
       
       
       """
       -----------------------------------------------------------------------
       # EQUILIBRATION WHILE REDUCING POSITIONAL RESTRAINTS 
       #   AT FINAL TEMPERATURE
       #   IF PBC (BOX INFORMATION EXISTS), USING NPT ENSEMBLE
       -----------------------------------------------------------------------
       """
              
       #equilibrations
       step=step+1
       
       enstxt=''
       if ((self.box_vectors_array is not None) or self.explicit):
          isnpt=True
          if(self.pbc): enstxt=' with NPT ensemble'
       else:          
          isnpt=False
       
       print(f'Equilibrating {enstxt}...', file=sys.stdout , flush=True)
          
       print("\n", file=sys.stdout , flush=True) 
       print(f"     Step {step}.\n", file=sys.stdout , flush=True) 
        
       self.temp=self.Tsim[-1]  

       #first check if have applied any restraint
       force_index = None
       for i in range(self.system.getNumForces()):
           force = self.system.getForce(i)
           #print(f"force : {force}")
           if isinstance(force, CustomExternalForce): 
              force_index=i
              break
              
       if(force_index is None):
          #make sure to run npt without restraints
          self.Rsim=[0]
          self.Rsteps=self.eq_steps
              
       if(isnpt and self.system.usesPeriodicBoundaryConditions()):
          print(f"     Using MonteCarloBarostat at 1bar & T={self.temp}. ", file=sys.stdout , flush=True)
          from openmm import MonteCarloBarostat
          #target pressure, temperature for metropolis, MC attempt period
          #barostat = openmm.MonteCarloBarostat(1.0*bar, self.temp*kelvin, 25)
          self.system.addForce(MonteCarloBarostat(1*bar, self.temp*kelvin, 25)) 
          
       
       force_index = None
       for i in range(self.system.getNumForces()):
           force = self.system.getForce(i)
           #print(f"force: {force}")
           if isinstance(force, CustomExternalForce): 
              force_index=i
              break
              
       if(force_index is None): print("     There is no CustomExternalForce", file=sys.stdout , flush=True)
       else: print("     Using last CustomExternalForce", file=sys.stdout , flush=True)
            
            
       self.context.reinitialize(preserveState=True) 
       #if(isnpt and self.system.usesPeriodicBoundaryConditions()):
       #   self.context.setParameter(MonteCarloBarostat.Temperature(), self.temp*kelvin)
          
       print(f"     Reinitialized context.\n", file=sys.stdout , flush=True)
                                 
       self.equilibrate_npt(idx=step)
       
       print("\n", file=sys.stdout , flush=True)
       print("%s\n"%('-'*90), file=sys.stdout , flush=True)
       
       step=step+1
    

       """
       -----------------------------------------------------------------------
       # PRODUCTION WITH FINAL TEMPERATURE AND WITOUT RESTRAINTS 
       -----------------------------------------------------------------------
       """
       if(self.ensemble=='npt'):
          print('Production (NPT)...', file=sys.stdout , flush=True)
          isnpt=True
       elif(self.ensemble=='nvt'):
          print('Production (NVT)...', file=sys.stdout , flush=True)
          isnpt=False
       else:
          print('Production (no PBC)...', file=sys.stdout , flush=True)
          isnpt=False
          
       print("\n", file=sys.stdout , flush=True)
       print(f"     Step {step}.\n", file=sys.stdout , flush=True) 
                
       self.add_posres(self.system,rest_type=4,rest_force=0)
       if not isnpt and self.system.usesPeriodicBoundaryConditions():
          for i in range(self.system.getNumForces()):
              force = self.system.getForce(i)
              if isinstance(force, MonteCarloBarostat):                 
                 print("      Removing previous MonteCarloBarostat force ", file=sys.stdout , flush=True)
                 self.system.removeForce(i)
                 break

       self.context.reinitialize(preserveState=True)
                                                 
       self.production(idx=step)    
       
       print('   Finished simulation...', file=sys.stdout , flush=True)
       print("\n", file=sys.stdout , flush=True)
       print("%s\n"%('-'*90), file=sys.stdout , flush=True)
        

       """
       -----------------------------------------------------------------------
       # FINAL OUTPUTS 
       -----------------------------------------------------------------------
       """
                                                    
       if(self.writetrj):
       
          print('Aligning trajectories...', file=sys.stdout , flush=True)
          print(self.prod_traj)
          min_files_exist=True
          for f in self.min_traj_files:
              if(not os.path.exists(f)): 
                 min_files_exist=False
                 break
          
          if(min_files_exist):  
             if(self.isprotein):
               try:  
                 self.manage_outputs(self.min_traj_files,self.prepdir,save_pdb=self.writetrj_pdb)    
                 print('Aligned minimum files can be found under:', file=sys.stdout , flush=True)
                 print(f'   {self.prepdir}', file=sys.stdout , flush=True) 
               except:
                 print('Will not align minimized trajectories', file=sys.stdout , flush=True)
               
          if(os.path.exists(self.heat_traj)): 
             if(self.isprotein):
               self.manage_outputs([self.heat_traj],self.prepdir,save_pdb=self.writetrj_pdb)    
               print('Aligned trajectories for heating can be found under:', file=sys.stdout , flush=True)
               print(f'   {self.prepdir}', file=sys.stdout , flush=True) 
          
          if(os.path.exists(self.equib_traj)): 
             if(self.isprotein):
               self.manage_outputs([self.equib_traj],self.prepdir,save_pdb=self.writetrj_pdb)    
               print('Aligned trajectories for equilibration can be found under:', file=sys.stdout , flush=True)
               print(f'   {self.prepdir}', file=sys.stdout , flush=True)                                       

          if(os.path.exists(self.prod_traj)): 
             if(self.isprotein):
               self.manage_outputs([self.prod_traj],self.proddir,save_pdb=self.writetrj_pdb)    
               print('Aligned trajectories for production can be found under:', file=sys.stdout , flush=True)
               print(f'   {self.proddir}', file=sys.stdout , flush=True)  
             
       else:

          self.confdict['fragment_id']=self.pdbid
          self.confdict['protein_charge']=int(self.prot_chg)
          self.confdict['ligand_charge']=int(self.lig_chg)
          self.confdict['total_charge']=int(self.total_chg) 
           
          self.confdict['chemical_symbols']=self.symbols
          atomic_nums=[self.species[sym] for sym in self.symbols]
          self.confdict['species']=atomic_nums
          
          self.confdict['atom_names']=self.atomnames
          self.confdict['residue_names']=self.residues
          
                            
          for i,k in enumerate(self.confkeys):
              confdict=dict()
              if(self.ismlpot):
                 confdict['energy_hartrees']=self.energies[i]
                 
              confdict['coordinates']=self.coordinates[i]          
              self.confdict[k]=confdict

       print("\n", file=sys.stdout , flush=True)               
       self.conformer_idx=0
       
       return self.confdict     

       




