import sys,os
import numpy as np

def superpose(inpdb):
   import mdtraj as md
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
    
import h5py
def h5_to_dict(h5_object):
    """
    Recursively converts an h5py Group or File object into a Python dictionary.
    """
    data = {}
    for key, item in h5_object.items():
        if isinstance(item, h5py.Dataset):
            # If it's a dataset, convert to a NumPy array
            data[key] = item[()] # Use item[()] to load the entire dataset into memory
        elif isinstance(item, h5py.Group):
            # If it's a group, recursively call the function
            data[key] = h5_to_dict(item)
    return data

def data_for_pdb(mydata):
    
    frid=str(mydata['fragment_id'][0].decode('utf-8'))
    outpdb=frid+'_Complex_MD.pdb'
      
    pchg=int(mydata['protein_charge']) 
    lchg=int(mydata['ligand_charge'])
    totchg=int(mydata['total_charge'])

    _dd=mydata['chemical_symbols']
    chemical_symbols=[x.decode('utf-8') for x in _dd]

    _dd=mydata['atom_names']
    atom_names=[x.decode('utf-8') for x in _dd]

    _dd=mydata['residue_names']
    residue_names=[x.decode('utf-8') for x in _dd]

      
    confids=[]
    coords=[]
    energies=[]
    main_keys=['fragment_id',
               'protein_charge',
               'ligand_charge',
               'total_charge',
               'chemical_symbols',
               'species',
               'atom_names',
               'residue_names']
           
    for k,v in   mydata.items():
        if k not in  main_keys:
            crd=v['coordinates']
            coords.append(crd)
            confids.append(k)
            if('energy_hartrees' in v.keys()):
                energies.append(v['energy_hartrees'])
    
    coordinates=[]
    conformers=[]
    conformer_e=[]
    
    for i in range(len(confids)):
        confnum=  'conformer_'+str(i)
        idx=np.where(np.array(confids)==confnum)[0][0]   
        #print(idx,confids[idx])
        coordinates.append(coords[idx])
        conformers.append(confids[idx])
        if(len(energies)!=0): conformer_e.append(energies[idx])
        
    #wrt2pdb(outpdb,confids,atom_names,residue_names,coords,chemical_symbols,mode='w')
    wrt2pdb(outpdb,conformers,atom_names,residue_names,coordinates,chemical_symbols,mode='w')
    
                  



file_path = sys.argv[1]#'6ser_PEG_302_A_VAL189_protein_md.h5' # Replace with your HDF5 file path
simulation_data=[]

try:
    with h5py.File(file_path, 'r') as h5file:
        h5mydata_dict = h5_to_dict(h5file)
    print("HDF5 file successfully loaded into a dictionary.")
    # You can now work with h5mydata_dict
    # print(h5mydata_dict)
    for k,d in h5mydata_dict.items():
        simulation_data.append(d)
        #print(d.keys())
        
except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
except Exception as e:
    print(f"An error occurred: {e}")
    

            
if(len(simulation_data)==1): 
   mydata=simulation_data[0]
   data_for_pdb(mydata)
else:
   for mydata in simulation_data:
       print(mydata.keys())
       data_for_pdb(mydata)


   


