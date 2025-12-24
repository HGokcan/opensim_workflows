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
  
   
### Install individually
```bash
conda create -n "openmm_sim" python=3.12
```

```bash
conda activate openmm_sim
```
#### If you want to simulate using only XTB following packages are enough:
```bash
mamba install anaconda::pyyaml 
mamba install conda-forge::h5py
mamba install conda-forge::openbabel
mamba install -c conda-forge openmm
mamba install conda-forge::openff-toolkit
mamba install openmmtools
mamba install -c conda-forge openmm-xtb
```

#### If you want to simulate using only AIMNet2/MACE following packages are enough:
```bash
mamba install anaconda::pyyaml 
mamba install conda-forge::h5py
mamba install conda-forge::openbabel
mamba install -c conda-forge openmm
mamba install conda-forge::openff-toolkit
mamba install openmmtools
mamba install -c conda-forge openmm-ml
#for mace
mamba install -c conda-forge nnpops
pip install mace-torch
```

#### If you want all of the options:

```bash
conda create -n "openmm_sim" python=3.12
conda activate openmm_sim
conda config --add channels omnia --add channels conda-forge


mamba install anaconda::pyyaml 
mamba install conda-forge::h5py
mamba install conda-forge::openbabel
mamba install numba::numba

#OPENMM
#please check openmm for installation, I installed and tested on MacOS and linux
#This is enough for CPU
#but if you want to install on a device with CUDA you need to give
#cuda version with cuda-version
#for example on cidatel I used
#mamba install -c conda-forge openmm cuda-version=12.4
mamba install -c conda-forge openmm
mamba install conda-forge::openff-toolkit
mamba install openmmtools
mamba install conda-forge::openmmforcefields
mamba install -c conda-forge openmm-ml

#MACE
mamba install -c conda-forge nnpops
pip install mace-torch

#ANI AND PKAANI
mamba install conda-forge::torchani
mamba install conda-forge::ase
mamba install anaconda::scikit-learn
mamba install conda-forge::ambertools

# needed to save aligned trajectory when requested
mamba install -c conda-forge mdtraj

#XTB
#for some reason this keeps pending
#so I didnt install now
#mamba install -c conda-forge openmm-xtb

```

## Defining simulation time:


* Arrange your number of steps with *nsteps* keyword accordigly to reach total simulation time you want.

  For example if our  
    * step size is dt=0.002 (keyword is *step_size*),
    * number of steps is Nsteps=10000, which we can define using keyword(s) 
        * *nsteps* for production,
        * *heat_steps* for heating, and
        * *eq_steps* for equilibration

    we will have 20ps of simulation.

  
* Depending on system size a couple of ns (1 to 3/4 max) of heating and equilibration is suggested. So chose *heat_steps* and *eq_steps* values accordingly.

* Using larger dt is not suggested, 0.002 is a fair number when classical force fields are used. It should be even smaller when NNPs or XTB is used 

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


### Simulation of a protein/protein-ligand complex
* Simulation can be performed with explicit/implicit solvent or in vacuum
* While the simulation procedure is more or less same for any type of solvent/vacuum, when there is PBC (assigned when explicit water is used), the ensmeble for heating is by default NVT while equilibration is NPT.
* A rough workflow for simulation with explicit solvent with PBC can be found below:
  
![alt text](./steps.png)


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
     
## Keywords (input yaml)

### Platform specific settings
keyword|explanation|default|required to be given|
| :------------ |:----------| :-----|-----:|
device| Platform to use. cpu/cuda/opencl. By default openmm check which platform is faster and select that one. If cuda is selected, openmm directly uses gpu with id:0 | None/openmm decision| No|
nthreads| When platform is cpu, number of threads to use. For very small systems you can use 1. For larger systems, select value according to your calculation platform (4/8/16) | 1| No|
gpuidx| When platform is cuda, select the device you want to use with this. | 0| No|


### Variables that are specific for biomolecules (protein, ligands etc)
keyword|explanation|default|required to be given|
| :------------ |:----------| :-----|-----:|
protein|PDB file for protein| None| If not given, pdbdir should be provided|
pdbdir|Directory where the input stuctures are located | None| No |
ligand| SDF file for ligand| None|if not given only protein is handled|
ligdir|Directory where the input stuctures are located | None| If not given, it is set to pdbdir/current directory|
protein_force_field| MM force field for protein| amber14/protein.ff14SB.xml| No|
ligand_force_field| MM force field for organic molecules| gaff-2.11| No|
protonate| The simulation needs protonated protein PDB file. You can use this to prepare protein automatically using pkaani results. But never trust any pka predictor 100%, always check your protein. This is useful to actually add missing atoms and see added H atoms to and visualize titratable residues. It can also be usefull if there is dozens of PDB you have for some projects. Another importang thing is,automated protonation assigns all neutral HIS as HIE. |False|No|
chg_method| if we define it as aimnet partial charges of the ligand atoms will be computed with AIMNet2. Currently only aimnet2 and aim1bcc charges are implemented. | aimnet| No|
drift_restraint| This is the spring constant to apply HarmonicRestraintForce. We use this to prevent the drift of the ligand when pocket is not well defined and/or ligand is very exposed.  This value is None by default, and HarmonicRestraintForce is applied when its value is given. | None| No|

### Variables that are specific for box of organic molecules (not protein etc)
keyword|explanation|default|required to be given|
| :------------ |:----------| :-----|-----:|
box_sim | To set simulation type to organic molecule in box | False | Yes|
box_input | Input box of molecules in SDF format | None | Yes|
box_charge| Charge of the box | 0 | Yes|
box_length| Dimensions of the box in nm | [5.0, 5.0, 5.0] | Yes |


### Solvent and simulation box related variables 
keyword|explanation|default|required to be given|
| :------------ |:----------| :-----|-----:|
explicit| If solvent(water) will be explicitly added (when false implicit solvent is used)| True| No|
water_model| Model for water (most widely used is TIP3P)| tip3p| No|
water_force_field| MM force field for water. You can find solvents under CONDA_PATH/envs/YOUR_ENV_NAME_FOR_THIS_REPO/lib/python3.12/site-packages/openmm/app/data/ such as opc3 water | amber14/tip3p.xml for explicit and 'implicit/obc2.xml' for implicit| No|
solvent_padding| The padding distance for explicit solvent in angstrom|12| No|
ionic_strength| In explicit solvation simulations this will be used for adding ions after solvating system (unit in molar)|0.15|No|
ion_positive| positive ions to explicitly add|Na+|No |
ion_negative| negative ions to explicitly add|Cl-|No |
soluteDielectric| dielectric constant for solute molecules if implicit solvent is use (when explicit is set to False)| 1| No|
solventDielectric| dielectric constant for implicit solvent (default is set to water when explicit is set to False and )| 80| No|

### Simulation run related settings  
keyword|explanation|default|required to be given|
| :------------ |:----------| :-----|-----:|
max_attempt| Max number of attempts to run the simulation from scratch |2| No|
mm_tolerance| Tolerance for minimization in Hartrees | 0.05 | No|
step_size| Step size for simulation steps (default is an acceptible value)| 0.002| Yes|
nsteps| Number of production simulation steps (default is very small with default value and step size as 0.002 simulation will correspond to 20ps)| 10000|Yes|
heat_steps| Number of simulation steps to warm up system from 0 to requested simulation temperature (default is very small)|5000| Yes|
eq_steps| Number of simulation steps to equilibrate system from 0 to requested simulation temperature (default is very small)|5000| Yes|
report_interval| In how many steps the simulation report is requested (it is up to you so you can chose according to step size and total simulation time)|100|Yes|
temperature| Simulation temperature| 300|No|
restraint_force| the force for restraining positions during minimization and heating which will be reduced to 0 gradually while equilibrating|500| No|
pbc| If PBC will be applied. Defaults to True if explicit water is used, otherwise box information (box_length) should be provided. | True | No|
ensemble| The simulation ensemble. It can be nvt (constant volume) or npt (constant pressure). It can only be performed if PBC is true | True | No|
vacuum| If the simulation in vacuum (currently this is useless)| False| No|

### MLIP and XTB specific settings
keyword|explanation|default|required to be given|
| :------------ |:----------| :-----|-----:|
mlpot| Set it to true if MLIP is goign to be used |False| No|
mlpot_name| Name of the ML potential |aimnet2| No|
aimnetsol| fSet it to true if Aimnet2 CPCM model is requested|False| No|
theory| Theory of the AIMNet2 model| b973c| No|
xtb| If xtb is requested |False| No|
gfnff | The FF for xtb |xtb/gfnff.xml| No|
fmax| force convergence criteria for AIMNet2 optimization for ligand|0.003| No|
frms| coordinate convergence criteria for AIMNet2 optimization for ligand|0.002 | No|


### Reporting/output settings
keyword|explanation|default|required to be given|
| :------------ |:----------| :-----|-----:|
report_heat| Set to True if heating steps are asked to be reported  | False| No|
report_heat| Set to True if equilibration steps are asked to be reported  | False| No|
savedir| Output directory to save  | MD_results| No|
logfile| Log file for printing. If nothing is given stdout is used  | None| No|
writetrj| Log file for printing. If nothing is given stdout is used  | None| No|
h5file| If simulation trajectory (no velocity) is asked to be saved in h5 file format | None| No|
jsonfile| If simulation trajectory (no velocity) is asked to be saved in json file format | None| No|





