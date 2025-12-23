import sys
import numpy as np

def get_anchor_molecules(traj,frame=0):
    import mdtraj
    
    #Compute COM for all atoms 
    system_com = mdtraj.compute_center_of_mass(traj[frame])

    mol_coms = []
    residues = list(traj.topology.residues)
    res_indices = [i+1 for i,r in enumerate(residues)]

    #Compute COM for each residue
    for i,res_idx in enumerate(residues):
        atoms_in_res = [a.index for a in res_idx.atoms]
  
        #masses = np.array([a.element.mass for a in res.atoms])
        masses = np.array([traj.topology.atom(a).element.mass for a in atoms_in_res])
        masses = masses / masses.sum()
        
        coords = traj.xyz[frame, atoms_in_res, :]
        
        com=np.sum(coords * masses[:, None], axis=0)

        mol_coms.append(com)
 
    
    #Compute distances with periodic boundary conditions         
    box = traj.unitcell_lengths[frame]
    delta = mol_coms - system_com
    delta -= box * np.round(delta / box)   # minimum-image
    distances = np.linalg.norm(delta, axis=1)
    
    #chose the closes molecule
    N = 1
    close_idx = np.argsort(distances)[:N]
    """       
    #chose all molecules withing cutoff
    cutoff = min(box)/10  # nm 
    close_idx = np.where(distances < cutoff)[0]
    """
    close_molecules = [residues[i] for i in close_idx]
    #print('close_molecules',close_molecules)
    close_atoms=[set(res.atoms) for res in close_molecules]
    #print('close_atoms',close_atoms)
    
    return close_atoms
        
def align_trajectory(intrj,topf,
                     prev_traj=None,
                     strip_wat=True,
                     append=False,
                     align='backbone',
                     image=True,
                     save_pdb=False):
    
    import mdtraj
    
    outpdb=None
    if(save_pdb):
        outpdb=intrj.split('.')[0]+"_superposed.pdb"
        
        
    outtrj=intrj.split('.')[0]+"_superposed."+intrj.split('.')[-1]
    if(intrj.split('.')[-1]=='xtc'): 
       outtrj=intrj.split('.')[0]+"_superposed.gro"
       
       
    if(append and pre_traj is not None):
    
       p1 = mdtraj.load(prev_traj, top=topf)
       p2 = mdtraj.load(intrj, top=topf)
       traj=mdtraj.join([p1,p2])
       
    else: traj=mdtraj.load(intrj, top=topf)  
      
    #image/unwrap
    if(image):

       #t0=traj.image_molecules(inplace=True)
       #t0=traj.center_coordinates(mass_weighted=True,inplace=True)
       #t0=traj.image_molecules(anchor_molecules=traj.topology.select("protein"),
       #                        inplace=True)         

       success=False
       try:  
          t0=traj.image_molecules(inplace=True)  
          success=True
       except:   
          success=False
          
       if(success):    
          traj=t0
       else:  
          try:
             anchor_atoms=get_anchor_molecules(traj,frame=0)
             t0=traj.image_molecules(anchor_molecules=anchor_atoms,inplace=True)    
             success=True
             traj=t0
            
          except:            
             success=False
             print("Cannot unwrap box", file=sys.stdout , flush=True)  

       
    if(strip_wat):
       print("Stripping waters,ions and lipids", file=sys.stdout , flush=True)
       mtraj = traj.atom_slice(traj.top.select('not resname HOH POPC CL NA'))
    else:
       mtraj=traj

       
    align_atoms=mtraj.top.select(align)
    if(len(align_atoms)!=0):
       mtraj.superpose(mtraj[0], atom_indices=align_atoms)  
    else:  
       mtraj.superpose(mtraj[0])
       
       
       
    """
    # Image trajectory
    #traj = mdtraj.load(intrj, top=topf)

    # Align all states onto first frame
    align_atoms = traj.topology.select("backbone")
    traj.superpose(traj, frame=0, atom_indices=align_atoms)
    
    # Image water back into box
    traj.image_molecules()

    #traj.save(outtrj)
    
    #now remove waters etc
    #outtrj=intrj.split('.')[0]+"_prot.pdb"
    mtraj = traj.atom_slice(traj.top.select('not resname HOH POPC CL NA'))
    """
    
    mtraj.save(outtrj)

    if(save_pdb):
       mtraj.save(outpdb)

    return outpdb, outtrj


def generate_random_string():

    import random
    import datetime

    """Generates a random string of length n using date and time."""
    now = datetime.datetime.now()
    # Convert the date and time to a string
    string = now.strftime("%Y%m%d%H%M%S%f")
    # Use the string to seed the random number generator
    random.seed(string)
    # Generate a random string of length n
    characters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    
    random_string=''
    n=15
    for i in range(3):
        result = "".join(random.choice(characters) for i in range(n))
        if(i==0): random_string=result
        else: random_string=random_string+'-'+result
    return random_string


def write_json(jsonfile,outdict):
    import json
    import io
    #write jsonfile
    #self.settings.jsonfile
    try:
        to_unicode = unicode
    except NameError:
        to_unicode = str    
        
    with io.open(jsonfile, 'w', encoding='utf8') as outfile:
        str_ = json.dumps(outdict,
                          indent=4, 
                          sort_keys=False,
                          separators=(',', ': '), 
                          ensure_ascii=False)
                          
        outfile.write(to_unicode(str_))

def nested_dict_to_h5(h5file, path, dictionary):
    
    import h5py
                        
    for key, value in dictionary.items():
        new_path = path + '/' + key if path else key

        if isinstance(value, dict):
            nested_dict_to_h5(h5file, new_path, value)

        else: 
           if(key=='chemical_symbols' or 
              key=='atom_names' or 
              key=='residue_names'):
              
              mydata=np.array(value,dtype=object)
               
           elif(key=='fragment_id'): mydata=np.array([value],dtype=object)
           else: mydata=np.array(value)      
             
           h5file.create_dataset(new_path, data=mydata)
           
           
           