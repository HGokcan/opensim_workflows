# Simulations with opensim

**A workflow for running protein–ligand complex simulations in OpenMM with classical force fields or the AIMNet2 and MACE machine-learned interatomic potentials (MLIPs).**

> [!WARNING]
> **THIS REPO IS CURRENTLY UNDER DEVELOPMENT.**
> APIs, file formats and results may change without notice, and parts of the code have not yet been fully tested or validated. Use it at your own discretion, and check results carefully before relying on them in production or published work.


Check out the [opensim documentation](./opensim_documentation.ipynb) for details. 

#### RUN 
```bash
export PYTHONPATH=PATH_TO_DIRECTORY/opensim_workflows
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
  
    ```export PYTHONPATH=PATH_TO_PACKAGE/opensim_workflows```
  
* Tests
  
    1. test to see if openmm sees CUDA
       
        ```python test_openmm_cuda.py```
       
    3. under test/classical_FF/no_ligand, check config_implicit_gpu.yaml and update the ```gpuidx```.
       Then run the test
       
       ```python -m opensim config_implicit_gpu.yaml ```


* If you have issues with urllib3, you can always ```run pip install urllib3 --upgrade```
  It is used by torchani only the first time (for pkaani for protonation of proteins).
  
  

