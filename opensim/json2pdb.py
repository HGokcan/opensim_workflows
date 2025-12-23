import sys,os
import json
import numpy as np
import mdtraj as md

def superpose(inpdb):

   pdb = md.load_pdb(inpdb)
   backbone= pdb.top.select('backbone')
   if(len(backbone)!=0):
      pdb.superpose(pdb[0], atom_indices=backbone)  
   else:
      pdb.superpose(pdb[0])
      
   os.remove(inpdb)   
   pdb.save(inpdb)   

def wrt2pdb(file,confids,atom_names,residue_names,coords,chemical_symbols,mode='w'):
    #ATOM      5    C ACE B  79      91.812  52.612  24.805  1.00  0.00           C
    pdbformat="{:6s}{:5d} {:>4s}{:1s}{:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}           {:<4s}\n"
    
    fo = open(file, mode)

    for i,c in enumerate(confids):
    
        modelno=i+1
        conf_crd=coords[i]

        fo.write('MODEL      %s\n'%str(modelno))

        rno=1
        prev_rname='X'
        for idx,atom in enumerate(atom_names):

            if(idx!=0 and d!=prev_rname): rno=rno+1
            
            a='HETATM'
            e='A'                 #chain
            if(residue_names[idx]!='UNK'):
               a='ATOM'
               e='B'
               
            b=idx+1                 #atom no   
            c=atom                  #atom name
            d=residue_names[idx]    #residue name
            f=rno                   #residue number 
            x=conf_crd[idx][0]
            y=conf_crd[idx][1]
            z=conf_crd[idx][2]
            g=1.0
            k=chemical_symbols[idx] #element/atomtype
            j=' '                 #alternate location or empty space
            h=1.0                 #bfactor
            
            if(prev_rname!='UNK' and d=='UNK'): fo.write('TER\n') 
 
            fo.write(pdbformat.format(a,b,c,j,d,e,f,j,x,y,z,g,h,k))
            
            if(idx==len(atom_names)-1): fo.write('TER\n')   
              
            prev_rname=residue_names[idx]
           
              
        fo.write('ENDMDL\n')
        
        
    fo.write('END\n')     
    fo.close()
    
    #superpose(file)
    
          
jsonin=sys.argv[1]
#if(len(sys.argv)>2): outpdb=sys.argv[2]+'.pdb'
#else: outpdb=jsonin.split('.')[0]+'.pdb'

main_keys=['fragment_id',
           'protein_charge',
           'ligand_charge',
           'total_charge',
           'chemical_symbols',
           'species',
           'atom_names',
           'residue_names']

with open(jsonin) as json_file:
   mydata = json.load(json_file) 

for key,json_data in mydata.items():
   

   frid=json_data['fragment_id']
   outpdb="MD_"+frid+'.pdb'
   
   pchg=int(json_data['protein_charge']) 
   lchg=int(json_data['ligand_charge'])
   totchg=int(json_data['total_charge'])
   chemical_symbols=json_data['chemical_symbols']
   atom_names=json_data['atom_names']
   residue_names=json_data['residue_names']

   confids=[]
   coords=[]
   energies=[]
   for k,v in   json_data.items():
       if k not in  main_keys:
          crd=v['coordinates']
          coords.append(crd)
          confids.append(k)
          if('energy_hartrees' in v.keys()):
             energies.append(v['energy_hartrees'])
        
   wrt2pdb(outpdb,confids,atom_names,residue_names,coords,chemical_symbols,mode='w')
                

   


