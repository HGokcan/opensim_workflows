export PYTHONPATH=/Users/gokcan/Documents/GitRepos/simulate_with_openmm

#echo "RUNNING IMPLICIT"
#echo ""
#python -m openmm_run config_implicit.yaml
#echo ""

echo "RUNNING EXPLICIT"
echo ""
python -m openmm_run config_explicit.yaml
echo ""
