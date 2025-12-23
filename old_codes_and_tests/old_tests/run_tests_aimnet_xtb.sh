export PYTHONPATH=/Users/gokcan/Documents/GitRepos/simulate_with_openmm

cd xtb_test_h5_out
echo "RUNNING VERY SHORT SIMULATION FOR SMALL PEPTIDE-LIGAND COMPLEXES WITH XTB "
echo "WHILE APPLYING HARMONIC RESTRAINTS BETWEEN LIGAND AND PROTEIN ATOMS"
echo "WE ARE ALSO SAVING OUR SNAPSHOTS INTO A H5 FILE"
echo ""
python -m openmm_run config_xtb_harmonic_h5.yaml

cd ../

#AIMNET
cd aimnet_test_json_out/
echo "RUNNING VERY SHORT SIMULATION FOR SMALL PEPTIDE-LIGAND COMPLEXES WITH AIMNET "
echo "WHILE APPLYING HARMONIC RESTRAINTS BETWEEN LIGAND AND PROTEIN ATOMS"
echo "WE ARE ALSO SAVING OUR SNAPSHOTS INTO A JSON FILE"
echo ""
python -m openmm_run config_aimnet_harmonic.yaml 
echo ""
cd ../

################################################################


 