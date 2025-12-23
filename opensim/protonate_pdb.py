import sys,os
import numpy as np
import subprocess as sp
import shutil


from openmm_run.pkaani.pkaani import calculate_pka
from openmm_run.pkaani.prep_pdb import prep_pdb


class protonate_pdb:
      def __init__(self,pdbfiles):
      
          
          self.pdbfile=pdbfiles
          self.pdbids=[]
          self.logfiles=[]
          self.original_pdbs=[]
          
          for pdb in pdbfiles:
              pdbid=pdb.rsplit('.', 1)[0]
              self.pdbids.append(pdbid) #pdbfile.rsplit('.', 1)[0]
              self.logfiles.append(pdbid+'_pka.log')#self.pdbid+'_pka.log'
              self.original_pdbs.append(pdbid+"_original.pdb")
              shutil.copy(pdb,pdbid+"_original.pdb")
              #shutil.copy(self.pdbfile,self.original_pdb)
          
          self.proteinResidues = ['ALA', 'ASN', 'CYS', 'GLU', 'HIS', 
                                  'LEU', 'MET', 'PRO', 'THR', 'TYR', 
                                  'ARG', 'ASP', 'GLN', 'GLY', 'ILE', 
                                  'LYS', 'PHE', 'SER', 'TRP', 'VAL',
                                  'HID', 'HIE', 'HIP', 'LYN', 'CYX',
                                  'CYM','GLH','ASH']          


      def prep4amber(self):

         for i,pdbid in enumerate(self.pdbids):
            pdbout=pdbid+"_1.pdb"
            cmd="pdb4amber -i" + self.pdbfile[i] +" --prot -l pdb4amber.log -o "+pdbout
            p = sp.call(cmd, shell=True)
    
            #clean up
            if(os.path.exists(pdbid+"_1_nonprot.pdb")): os.remove(pdbid+"_1_nonprot.pdb")
            if(os.path.exists(pdbid+"_1_renum.txt")): os.remove(pdbid+"_1_renum.txt")
            if(os.path.exists(pdbid+"_1_sslink")): os.remove(pdbid+"_1_sslink")
            os.remove('pdb4amber.log')
            os.rename(pdbout,self.pdbfile[i])
         
         
      def get_amber_res_type(self,residue,pka):
         # pka in water: 
         #   glu 4.5, 
         #   asp 3.8, 
         #   his 6.5, 
         #   lys 10.5, 
         #   tyr 10.0 --> no different 
         #                amber type so it will skip it
         # I want to use ~0.5 tolerance 
         # my models mse are below and about 0.5
         #but we can talk about it
         newres=residue   
         if(residue=='GLU' and pka>5.0):
            newres='GLH'
         if(residue=='ASP' and pka>4.3):
            newres='ASH'       
         if(residue=='HIS' and pka>7.0):
            newres='HIP'  
         if(residue=='LYS' and pka<9.0):
            # I want to be more relaxed for LYS 
            newres='LYN'  
         
         return newres   
          
      def decision(self,logfile):

         newres=dict()   
         #with open(self.logfile, 'r+') as fd:
         with open(logfile, 'r+') as fd:
           contents = fd.readlines()[1:]
           #Residue	Chain	pKa
           #TYR-3	A	10.85  
           #first find if there is an SSBOND
           for line in contents:
               row=line.strip().split()
               resname=row[0].split('-')[0]
               resno=row[0].split('-')[1]
               chain=row[1]
               pka=row[2]
         
               restyp=self.get_amber_res_type(resname,float(pka))
               if(restyp!=resname):
                 key=resname+'-'+chain+'-'+resno
                 newres[key]=[restyp,float(pka)]
               
         
         return newres  



      def replace_res_pdb(self,pdbin,protonation=None):

        prot_clean=[]
        #with open(self.pdbfile, 'r+') as fd:
        with open(pdbin, 'r+') as fd:
            contents = fd.readlines()
            for line in contents:
                row=line.strip().split()
                resname="EMPYT"
                if(row[0]=='ATOM' or row[0]=='HETATM'):
                   resname=row[3]
                   
                if(row[0]=='ATOM' and protonation is not None):
                   for key,values in protonation.items(): 
                       #key: ASP-A-71
                       #values: ['ASH',pka]
                       key_split=key.split('-')
                       if(key_split[0]==row[3] and 
                          key_split[1]==row[4] and 
                          key_split[2]==row[5]):
                          
                          newline = line[0:16] + " " + values[0] + line[20:]
                          line=newline
        
                if(resname in self.proteinResidues or 
                   'TER' in line or 
                   'END' in line or 
                   'CONECT' in line):
                   
                   prot_clean.append(line)

        
        #with open(self.pdbfile, 'w') as f:
        with open(pdbin, 'w') as f:
           for line in prot_clean:
               f.write(line)      

       
      def prep_final_pdb(self,pdb):
      
          txt="source leaprc.protein.ff14SB \n"
          txt=txt+"source leaprc.water.tip3p \n"
          #txt=txt+"protein = loadpdb "+self.pdbfile+" \n"
          txt=txt+"protein = loadpdb "+pdb+" \n"
          txt=txt+"saveamberparm protein protein.top protein.rst \n"
          txt=txt+"quit \n"
          if os.path.exists("tleap.in"): os.remove("tleap.in")
          
          with open("tleap.in", 'w') as f:
               f.write(txt)
          #run tleap
          p = sp.call('tleap -s -f tleap.in > tleap.log', shell=True)
          if os.path.exists("leap.log"): os.remove("leap.log")  
          
          #os.rename(self.pdbfile,self.pdbid+'_noH.pdb')
          #cmd="ambpdb -p  protein.top -c protein.rst> "+self.pdbfile
          cmd="ambpdb -p  protein.top -c protein.rst> "+pdb
          p = sp.call(cmd, shell=True)     
          
          os.remove('protein.top')
          os.remove('protein.rst')      
          os.remove('tleap.in')      
          os.remove('tleap.log')  
          


      
          
      def run(self):

         #prep for amber
         #I do this so that we do not have water etc and just protein
         #it makes life easier when we start from residue number 1
         self.prep4amber()
         
         #################################################
         #following is from pkaani
         #prep for pkaani so we do not have clashes etc
         for pdb in self.pdbfile:
             prep_pdb(pdb)
         
         #CALCULATER PKA
         pkadict=calculate_pka(self.pdbfile,writefile=True)
         #################################################
         #print(pkadict.keys(), file=sys.stdout , flush=True)
                  
         #clean up
         for i,pdbid in enumerate(self.pdbids):
            oldf=pdbid+"_0.pdb"
            os.remove(self.pdbfile[i])
            os.rename(oldf,self.pdbfile[i])
         
         #change residue names according to pkadict/logfile
         for k,v in pkadict.items():
            if(len(v.keys())>0):
               
               idx=[i for i,x in enumerate(self.pdbfile) if k==x.split('/')[-1]]
               logfile=self.logfiles[idx[0]]
               pdb=self.pdbfile[idx[0]]
               
               
               protonations=self.decision(logfile)
            
               if(len(protonations.keys())>0):
                  print("\n", file=sys.stdout , flush=True)
                  print(f"Replacing residue names for protonation states in {k}", file=sys.stdout , flush=True)
                  print('%-10s %12s %6s'%("Res-Ch-Rno","Amber_name","pka"), file=sys.stdout , flush=True)
                  for key,values in protonations.items():
                     print('%-10s %10s %8.2f'%(key,values[0],values[1]), file=sys.stdout , flush=True) 

                  self.replace_res_pdb(pdb,protonation=protonations)          

               #add missing atoms
               self.prep_final_pdb(pdb)

         return self.pdbfile,self.original_pdbs

    
#pdbfile=sys.argv[1]
#protme=protonate_pdb(pdbfile)
#protme.run()



		
