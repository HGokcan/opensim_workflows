export PYTHONPATH=/Users/gokcan/Documents/GitRepos/simulate_with_openmm


cd classical_FF/

cd no_ligand/
echo "RUNNING VERY SHORT SIMULATION FOR SMALL PROTEIN SUBUNITS"
echo ""
python -m openmm_run config_explicit.yaml
echo ""
python -m openmm_run config_implicit.yaml
echo ""
cd ../

cd with_ligand/
echo "RUNNING VERY SHORT SIMULATION FOR SMALL PEPTIDE-LIGAND COMPLEXES"
echo ""
python -m openmm_run config_explicit.yaml
echo ""
python -m openmm_run config_implicit.yaml
echo ""
cd ../

cd ..
