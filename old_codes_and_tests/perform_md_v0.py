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


from openmm_run.mm_platform import get_platform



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
                      tol_hartree=0.05,
                      nsteps=1000,
                      step_size=0.002,
                      heat_steps=5000,
                      eq_steps=5000,
                      report_interval=100,
                      temp=300,
                      restraint_force=500,
                      friction_coeff=0.05,
                      explicit=True,
                      savedir="MD",
                      report_heat=True,
                      report_equib=True,
                      platform=None,
                      writetrj=True,
                      ismlpot=False,
                      pbc=False,
                      ensemble='nvt',
                      max_min_step=1000,
                      box_sim=False,
                      box_vectors_array=None,
                      box_vectors_vec3=None,
                      mlpot=False):
    
       self.mlpot=mlpot
       self.kcal2hartree=1/627.51
       self.hartree2kjmol = 2625.499638 #from opnemm ml code
       self.tolerance=tol_hartree*self.hartree2kjmol
       
       
       self.pdbid=pdbid.split("/")[-1].strip('_protein')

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
       self.Tsim,self.Tsteps=get_array_val(0,temp,10,heat_steps)
       
       self.restraint_force=restraint_force
       self.eq_steps=eq_steps  
       Rsim,self.Rsteps=get_array_val(0,restraint_force,50,eq_steps) 
       self.Rsim=-np.sort(-Rsim) #np.sort(Rsim)  
              
       self.report_int=report_interval
       self.report_heat=report_heat
       self.report_equib=report_equib
       
       
       friction_coeff=step_size*25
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
                              
       self.heat_dcdtraj=None
       self.equib_dcdtraj=None
       self.heat_selint=None
       self.equib_selint=None
       self.confkeys=[]
       self.confdict=dict()
       self.conformer_idx=0
       
       if (self.report_heat): 
           self.heat_dcdtraj = os.path.join(self.prepdir,self.pdbid + '_heating.dcd')  
       if (self.report_equib):
           self.equib_dcdtraj = os.path.join(self.prepdir,self.pdbid + '_equilib.dcd')
          
       self.eqpdb=os.path.join(self.prepdir,self.pdbid+"_eq.pdb")     

       self.nctraj = os.path.join(self.proddir,self.pdbid + '_production.nc')   #netcdf, amber compatible
       self.dcdtraj = os.path.join(self.proddir,self.pdbid + '_production.dcd') #dcd, gromax compatible
       self.h5traj = os.path.join(self.proddir,self.pdbid + '_production.h5') 
       self.mdlog= os.path.join(self.proddir,self.pdbid + '_production.log')
           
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
                    
    def sim_reporters(self,simtype='prod'):

       if(simtype=='prod'):
                 
          from openmm.app import DCDReporter
          dcd_reporter=DCDReporter(self.dcdtraj, 
                                   self.report_int,
                                   enforcePeriodicBox=self.enforce_PBC)   
                                   
          self.simulation.reporters.append(dcd_reporter) 
          
          return dcd_reporter 
       
       elif(simtype=='heat'):
          from openmm.app import DCDReporter
          dcd_reporter=DCDReporter(self.heat_dcdtraj, 
                                   self.Tsteps,
                                   enforcePeriodicBox=self.enforce_PBC)  
                                   
          self.simulation.reporters.append(dcd_reporter)
          return dcd_reporter 
          
       elif(simtype=='equil'):
          from openmm.app import DCDReporter
          dcd_reporter=DCDReporter(self.equib_dcdtraj, 
                                   self.Rsteps,
                                   enforcePeriodicBox=self.enforce_PBC)  
                                   
          self.simulation.reporters.append(dcd_reporter)
          return dcd_reporter 
                    
        
    def add_posres(self,system,rest_type=1,rest_force=10):
        
        #rest_type=1 : all but hydrogen
        #rest_type=2 : all but hydrogen+WATER
        #rest_type=3 : backbone
        #rest_type=4 : none
        
        #https://github.com/openmm/openmm/issues/3782
        # add backbone position restraints

        force_index = None
        for i in range(self.system.getNumForces()):
            print(i)
            force = self.system.getForce(i)
            if isinstance(force, CustomExternalForce):
                print("     Removing previous CustomExternalForce", file=sys.stdout , flush=True)
                self.system.removeForce(i)
                force_index=i
                break
                
        if(force_index is None): 
           print("     There is no CustomExternalForce", file=sys.stdout , flush=True)
        
   
        if(rest_type!=4):
           force = CustomExternalForce("k*periodicdistance(x, y, z, x0, y0, z0)^2")
           #force_amount = self.restraint_force * kilocalories_per_mole/angstroms**2
           force_amount = rest_force * kilocalories_per_mole/angstroms**2
           force.addGlobalParameter("k", force_amount)
           force.addPerParticleParameter("x0")
           force.addPerParticleParameter("y0")
           force.addPerParticleParameter("z0")
        
           pos=self.modeller.positions
           atoms=self.modeller.topology.atoms()
        
           #atom.name,atom.element,atom.element.symbol,atom.residue,atom.residue.name,atom.id
           #H2 <Element hydrogen> H <Residue 488 (HOH) of chain 2> HOH 1524
           if(rest_type==1): 
              print("     Applying restraint to heavy atoms", file=sys.stdout , flush=True)
           elif(rest_type==2): 
              print("     Applying restraint to heavy atoms if they are not on water or are not ions", file=sys.stdout , flush=True)
           elif(rest_type==3): 
              if(rest_force!=0):
                 print("     Applying restraint to protein backbone atoms", file=sys.stdout , flush=True)  
           if(rest_type!=4): 
              if(rest_force!=0):  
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
           
        else:
           force_index = None
           for i in range(self.system.getNumForces()):
               force = self.system.getForce(i)
               if isinstance(force, CustomExternalForce): 
                  force_index=i
                  break
                  
           if(force_index is None): print("     There is no CustomExternalForce", file=sys.stdout , flush=True)
            
     
         
    def set_up_context(self,rest_type=1,
                            positions=None,
                            velocities=None,
                            isnpt=False):


       print("     Setting up simulation context. ", file=sys.stdout , flush=True) 
       
       self.integrator = LangevinIntegrator(self.temp, 
                                            self.friction_coeff, 
                                            self.step_size)

       self.integrator.setConstraintTolerance(0.00001)

                  
       #print("     Create copy of the original system and use it. ", file=sys.stdout , flush=True)  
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
             print("     Setting up PBC for context.", file=sys.stdout , flush=True)
             a,b,c=self.box_vectors_vec3
             self.context.setPeriodicBoxVectors(a, b, c)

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
          # Write out the minimised PDB.
          minpdb=self.pdbid+"_minimized_"+str(idx)+".pdb"
          with open(minpdb, 'w') as f:
               
               PDBFile.writeFile(self.modeller.topology, 
                                 self.context.getState(getPositions=True, enforcePeriodicBox=self.enforce_PBC).getPositions(), 
                                 file=f, 
                                 keepIds=True)
                                             
          os.rename(minpdb,self.prepdir+'/'+minpdb)  
          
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
       
    #################################################       
      
    def warm_up_nvt(self,idx=5):

       cst = self.context.getState()
       volume = cst.getPeriodicBoxVolume()  
       vol = volume._value
       print(f"     Start heating...\n", file=sys.stdout , flush=True)  
               
       if(self.report_heat and self.writetrj):
          dcd_reporter=self.sim_reporters(simtype='heat') 
       if(not self.writetrj):
          self.heat_selint=select_equal_intervals(self.Tsim,5,minval=100)
                                                    
       #we are heating up system while applying positional
       #restraints to backbone atoms  
       print('\n', file=sys.stdout , flush=True)
       tsteps=0
       for i,T in enumerate(self.Tsim):

           print(f"     ({i:^3}) {'Simulation Temperature (K) =':<2} {T:^6} {'|':^3} {'Nsteps =':<2} {self.Tsteps} {'|':^3} {'Volume =':<2}{vol:.4f} nm^3 ", file=sys.stdout , flush=True)
      
           if(i==len(self.Tsim)-1): 
              #make it so we have exact value at last
              self.Tsteps=self.heat_steps-tsteps
               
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
           
           self.integrator.setTemperature(T*kelvin)
           cst = self.context.getState()
           volume = cst.getPeriodicBoxVolume()
           vol = volume._value
           self.integrator.setTemperature(T)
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
          # Write out the minimised PDB.
          outpdb=self.pdbid+"_"+str(idx)+"_warmed.pdb"

          with open(outpdb, 'w') as f:
               PDBFile.writeFile(self.modeller.topology, 
                                 self.context.getState(getPositions=True, enforcePeriodicBox=self.enforce_PBC).getPositions(), 
                                 file=f, 
                                 keepIds=True)
                                        
          os.rename(outpdb,self.prepdir+'/'+outpdb)
       
          if(self.report_heat): self.simulation.reporters.remove(dcd_reporter)
       
    #################################################       
                 
    def equilibrate_npt(self,idx=6):  

       cst = self.context.getState()
       volume = cst.getPeriodicBoxVolume()
       vol = volume._value                                             
       print(f"     Start equilibrating \n", file=sys.stdout , flush=True)  
               
       if(self.report_equib and self.writetrj):
          dcd_reporter=self.sim_reporters(simtype='equil')

       if(not self.writetrj):
          self.equib_selint=select_equal_intervals(self.Rsim,5,maxval=400)
                                                         
       #self.context.reinitialize(preserveState=True)
                         
       tsteps=0   
       # equilibrate
       for i,rest in enumerate(self.Rsim): 
           newk=rest*kilocalories_per_mole/angstroms**2    
           if(rest==0):
              #perform a little bit more with k=0
              old_rsteps=self.Rsteps
              self.Rsteps=self.Rsteps*2
               
           print(f"     ({i:^3}) {'Restraint constant =':<2} {rest:^6} kcal/(A**2 mol) {'|':^3} {'Nsteps =':<2} {self.Rsteps} {'|':^3} {'Volume =':<2}{vol:.4f} nm^3 ", file=sys.stdout , flush=True)

           self.simulation.step(self.Rsteps)
           
           collect=False
           
           #if(tsteps!=0 and tsteps%self.report_int==0): collect=True  
           if(tsteps!=0 and self.equib_selint is not None): 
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
           #change restrained value
           #self.context.reinitialize(preserveState=True)
           self.context.setParameter('k', newk)
           tsteps=tsteps+self.Rsteps
           if(rest==0): self.Rsteps=old_rsteps
       
       
       print('\n', file=sys.stdout , flush=True)
       print(f"     Total number of equilibration steps requested is {self.eq_steps}", file=sys.stdout , flush=True) 
       print(f"     Equilibration is performed in {tsteps} steps\n", file=sys.stdout , flush=True)
       
       
       #after equilibration get the current simulation state
       self.eq_state = self.context.getState(getVelocities=True, 
                                             getPositions=True,
                                             enforcePeriodicBox=self.enforce_PBC)
                                              
       self.eq_positions = self.eq_state.getPositions()
       self.eq_velocities = self.eq_state.getVelocities()  
       self.sim_box = self.eq_state.getPeriodicBoxVectors() 
                     
       if(self.writetrj):        

          # Write out the equilibrated PDB..
          outpdb=self.pdbid+"_"+str(idx)+"_equilibrated.pdb"
          self.eqpdb=os.path.join(self.prepdir,outpdb)
          with open(self.eqpdb, 'w') as f:
               PDBFile.writeFile(self.modeller.topology, 
                                 self.context.getState(getPositions=True, enforcePeriodicBox=self.enforce_PBC).getPositions(), 
                                 file=f, 
                                 keepIds=True)
                              
          if(self.report_equib): self.simulation.reporters.remove(dcd_reporter)       
       
    #################################################

    def production(self,idx=7):
    
       if(self.writetrj):
          dcd_reporter=self.sim_reporters(simtype='prod')
   
       simsteps=int(self.nsteps/self.report_int)  
       print(simsteps,self.report_int,self.nsteps)

       cst = self.context.getState()
       volume = cst.getPeriodicBoxVolume()                                                   
       vol = volume._value 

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
      
    def run(self):   
    
       print("%s\n"%('='*90), file=sys.stdout , flush=True)       
          
       if self.system.usesPeriodicBoundaryConditions():
          print('Using Periodic Boundry Conditions', file=sys.stdout , flush=True)
       else:
          print('No Periodic Boundry Conditions', file=sys.stdout , flush=True)       
       
       print("\n", file=sys.stdout , flush=True)
       
       """
       -----------------------------------------------------------------------
       """
       #perform min with restrain while changing the atoms
       #
       print('Minimizing ...\n', file=sys.stdout , flush=True)
       
       #1: restrain on heavy
       #2: restraint to heavy atoms if they are not on water or are not ions
       #3: restrain on protein backbone
       #4: no restrain
       if(self.box_sim): rtype=[1,4] 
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
           else:
              self.add_posres(self.system,rest_type=r,rest_force=10)
              self.context.reinitialize(preserveState=True) 
              print(f"     Reinitialized context.\n", file=sys.stdout , flush=True)
                                               
           isfinal=False
           if(i==len(rtype)-1):isfinal=True
           self.minimize(idx=r,final=isfinal)
           
           if(r<4): print("     %s\n"%('~'*60), file=sys.stdout , flush=True)

           
       self.min_struct=True
       print("\n", file=sys.stdout , flush=True)
       print("%s\n"%('-'*90), file=sys.stdout , flush=True)
       
       """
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
       
       
       #self.set_up_context(rest_type=3,
       #                    positions=self.min_positions,
       #                    velocities=self.min_velocities,
       #                    isnpt=False)
         
       #backbone
       self.add_posres(self.system,rest_type=3,rest_force=self.restraint_force)
       self.context.reinitialize(preserveState=True)
       print(f"     Reinitialized context.\n", file=sys.stdout , flush=True)
       
       self.warm_up_nvt(idx=step)

       
       print("\n", file=sys.stdout , flush=True)
       print("%s\n"%('-'*90), file=sys.stdout , flush=True)
       
       
       """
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
       
       
       #self.set_up_context(rest_type=3,
       #                    positions=self.warm_positions,
       #                    velocities=self.warm_velocities,
       #                    isnpt=isnpt)
       
       
       if(isnpt and self.system.usesPeriodicBoundaryConditions()):
          print(f"     Using MonteCarloBarostat at 1bar & T={self.temp}. ", file=sys.stdout , flush=True)
          from openmm import MonteCarloBarostat
          #target pressure, temperature for metropolis, MC attempt period
          barostat = openmm.MonteCarloBarostat(1.0*bar, self.temp, 25)
          self.system.addForce(MonteCarloBarostat(1*bar, 300*kelvin)) 
       
       force_index = None
       for i in range(self.system.getNumForces()):
           force = self.system.getForce(i)
           if isinstance(force, CustomExternalForce): 
              force_index=i
              break
              
       if(force_index is None): print("     There is no CustomExternalForce", file=sys.stdout , flush=True)
       else: print("     Using last CustomExternalForce", file=sys.stdout , flush=True)
            
            
       self.context.reinitialize(preserveState=True) 
       print(f"     Reinitialized context.\n", file=sys.stdout , flush=True)
                                 
       self.equilibrate_npt(idx=step)
       
       print("\n", file=sys.stdout , flush=True)
       print("%s\n"%('-'*90), file=sys.stdout , flush=True)
       
       step=step+1
    

       """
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
       
       
       #self.set_up_context(rest_type=4,
       #                    positions=self.eq_positions,
       #                    velocities=self.eq_velocities,
       #                    isnpt=isnpt)             
       self.add_posres(self.system,rest_type=4,rest_force=0)
       if not isnpt:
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
       """

       if(self.writetrj):
          from openmm_run.utilities import align_trajectory        
          #align traj and save to pdb
          print('Aligning trajectory...', file=sys.stdout , flush=True)
       
          outpdb, outtrj=align_trajectory(self.dcdtraj,self.eqpdb,
                                          hdcd=self.heat_dcdtraj,
                                          edcd=self.equib_dcdtraj,
                                          explicit=self.explicit)
       
          #clean up
          cleanfs=[outpdb, outtrj] #,self.eqpdb,self.nctraj,self.dcdtraj,self.h5traj,self.h5traj,self.mdlog]
          clenafnames=[f.split('/')[-1] for f in cleanfs]
          dirs=[self.proddir,self.proddir]#,self.prepdir,self.proddir,self.proddir,self.proddir,self.proddir,self.proddir]
          print('Aligned trajectory can be found in :', file=sys.stdout , flush=True)
          for i,f in enumerate(cleanfs): 
              dest= dirs[i]+'/'+clenafnames[i]
              if(os.path.exists(f)):
                 os.rename(f,dest)
              if(i<2): 
                 print(f"     {dest}", file=sys.stdout , flush=True)  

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

       




