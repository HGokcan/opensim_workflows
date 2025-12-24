# Simulations with opensim
Check out the [opensim documentation](./opensim_documentation.ipynb) for details. 

#### RUN 
```bash
export PYTHONPATH=PATH_TO_DIRECTORY/opensim
python -m opensim CONFIG.yaml
```

* The platform (CPU,OpenCL, CUDA) is assigned automatically or with device keyword.
* If cuda is the device, gpuidx can be used to make sure which cuda device is gping to be used


## CONDA ENV 

### Install using YAML file

* Conda version: For my system the version is 24.7.1, you can check version with
    ```conda --version```
  
* Update: you can update everything by the following 2 lines
  
    ```mamba update conda```
  
    ```mamba update all```

* Clean cached etc
  
    ```mamba clean --all```

* Install: Please check the cuda version in the yaml file and adjust to your system
  
    ```mamba env create -f sim_env_gpu.yaml```
    
    ```conda activate opensim```
  
    ```export PYTHONPATH=PATH_TO_PACKAGE/opensim```
  
* Tests
  
    1. test to see if openmm sees CUDA
       
        ```python test_openmm_cuda.py```
       
    3. under test/classical_FF/no_ligand, check config_implicit_gpu.yaml and update the ```gpuidx```.
       Then run the test
       
       ```python -m opensim config_implicit_gpu.yaml ```


* If you have issues with urllib3, you can always ```run pip install urllib3 --upgrade```
  It is used by torchani only the first time (for pkaani for protonation of proteins).
  
  
## XTB
#for some reason this keeps pending so I didnt install now

#mamba install -c conda-forge openmm-xtb



## Aimnet, Mace and XTB 
* If you want to use MACE models, download *.model files and put them under ```mlip_models/``` directory
* Make sure that you do not use large time steps since these are ml and qm  potentials.
* The MLIP (when ```mlpot: True```) can be given with ```mlpot_name``` (e.g. ```mlpot_name: "MACE-OFF23_small" ```). Default ```mlpot_name:``` is aimnet2
* When Aimnet is used, the model can be selected like ```theory: 'b973c' ```
* If Aimnet-CPCM model is wanted set ```aimnetsol: True```
* Check tests folder for example runs
   * AIMNET : ```test/aimnet_test_json_out```  where the snapshots (dictionary) are saved into json file
   * XTB    : ```test/xtb_test_h5_out``` where snapshots (dictionary) are saved into h5 file
   * MACE   : ```test/mace_test```  example run with "MACE-OFF23_small.model". the snapshots are in pdb files

* When a json/hdf file is requested instead of trajectories (will be helpful when running large number of short simulations to generate datasets), if you want to visualise the trajectory you can use
    * jsong file to pdb : ```src/json2pdb.py JSONFILE``` to generate a PDB file containing the trajectory.
    * h5 file to pdb    : ```src/hdf2pdb.py H5FILE``` to generate a PDB file containing the trajectory.
      
* If you use pymol to visualise, in the command line run ```dss``` to calculate and assign secondary structures for all loaded protein objects. 



### Simulation of a box of organic molecules

You can simulate a box containing organic molecules (not protein/protein-ligand complex basically) using MLIP. The box can have one type of molecule or a mixture of molecules.

  * Since we do not have PBC with MLIPs we can perform simulation only with NVT ensemble and not NPT (I have some issues with barostat too)
  * You can find a very short test case under ```test/box_sim```
  * Minimization is performed with 2 steps, 1st positional restraints are applied to heavy atoms, 2nd without restraints
  * Heating,Equilibration, and Production is performed almost same as in bio systems
  * Since we already have ambertools (you need it for box generation), you can use packmol to generate your box. See examples under ```test/box_sim/packmol```
  * I re-saved the packmol generated PDB files to SDF. An SDF file is required because sometimes openmm Modeller causes issues when residue numbers etc are not correctly assigned
  * You can get the length of the box from your input to packmol. So basically remember what size you used while generating the box
  * You also need to make sure to give correct charge. You can do this as long as you know which molecules and how many of them in your box. You can check your input to packmol since the numbers for each molecule are usually given there.
     





