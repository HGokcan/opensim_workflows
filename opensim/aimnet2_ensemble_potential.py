import openmm
from openmmml.mlpotential import MLPotentialImpl, MLPotentialImplFactory
from typing import Iterable, Optional, List

class AIMNet2EnsemblePotentialImplFactory(MLPotentialImplFactory):
    """Factory that creates AIMNet2EnsemblePotentialImpl objects."""

    def createImpl(self, name: str, modelPaths: List[str], charge: float = 0.0, platform: str = 'cpu', **args) -> MLPotentialImpl:
        """
        Create an AIMNet2EnsemblePotentialImpl instance.

        Parameters
        ----------
        name : str
            The name of the potential (e.g., 'aimnet2_ensemble').
        modelPaths : List[str]
            List of paths to AIMNet2 model files.
        charge : float
            The total charge of the system (default 0.0).
        platform : str
            Device to run on ('cpu' or 'cuda').
        """
        return AIMNet2EnsemblePotentialImpl(name, modelPaths, charge, platform)

class AIMNet2EnsemblePotentialImpl(MLPotentialImpl):
    """Implementation of AIMNet2 ensemble potential for OpenMM.

    This class integrates multiple AIMNet2 models into OpenMM using TorchForce.
    At each step, energies from all models are averaged. Forces are derived via
    automatic differentiation of the averaged energy. Standard deviation is
    computed for uncertainty quantification.

    Example usage:
    >>> from openmmml.mlpotential import MLPotential
    >>> from opensim.aimnet2_ensemble_potential import AIMNet2EnsemblePotentialImplFactory
    >>>
    >>> MLPotential.registerImplFactory('aimnet2_ensemble', AIMNet2EnsemblePotentialImplFactory())
    >>> model_paths = [f'basf_b973c_{i}.jpt' for i in range(5)]
    >>> potential = MLPotential('aimnet2_ensemble', modelPaths=model_paths, charge=0.0)
    >>> system = potential.createSystem(topology)
    """

    def __init__(self, name: str, modelPaths: List[str], charge: float, platform: str):
        """
        Initialize the AIMNet2EnsemblePotentialImpl.

        Parameters
        ----------
        name : str
            The name of the potential.
        modelPaths : List[str]
            List of paths to AIMNet2 model files.
        charge : float
            The total charge of the system.
        platform : str
            Device to run on ('cpu' or 'cuda').
        """
        self.name = name
        self.modelPaths = modelPaths if isinstance(modelPaths, list) else [modelPaths]
        self.charge = charge
        self.device = platform.lower()
        self.n_models = len(self.modelPaths)

    def addForces(
        self,
        topology: openmm.app.Topology,
        system: openmm.System,
        atoms: Optional[Iterable[int]],
        forceGroup: int,
        precision: Optional[str] = None,
        **args
    ) -> None:
        import torch
        import openmmtorch

        # Load all models
        models = []
        for path in self.modelPaths:
            model = torch.jit.load(path, map_location=self.device)
            models.append(model)

        # Determine precision from first model
        model_default_dtype = next(models[0].parameters()).dtype
        dtype = model_default_dtype

        # Get atomic numbers from topology
        included_atoms = list(topology.atoms())
        if atoms is not None:
            included_atoms = [included_atoms[i] for i in atoms]
        numbers = torch.tensor([atom.element.atomic_number for atom in included_atoms], dtype=torch.long)

        n_models = self.n_models

        class AIMNet2EnsembleForce(torch.nn.Module):
            """PyTorch module wrapping multiple AIMNet2 models for ensemble predictions."""

            def __init__(
                self,
                models: list,
                numbers: torch.Tensor,
                charge: float,
                atoms: Optional[Iterable[int]],
                dtype: torch.dtype,
                n_models: int
            ):
                super(AIMNet2EnsembleForce, self).__init__()
                self.models = torch.nn.ModuleList([m.to(dtype) for m in models])
                self.n_models = n_models
                self.numbers = torch.nn.Parameter(numbers.unsqueeze(0), requires_grad=False)
                self.charge = torch.nn.Parameter(torch.tensor([charge], dtype=dtype), requires_grad=False)
                self.dtype = dtype
                self.hartree2kjmol = 2625.499638  # Hartree to kJ/mol
                self.ev2hartree = 1.0 / 27.211386245988  # eV to Hartree
                if atoms is None:
                    self.indices = None
                else:
                    self.indices = torch.tensor(sorted(atoms), dtype=torch.int64)

                # Buffers for uncertainty tracking (accessible externally)
                self.register_buffer('last_energy_mean', torch.tensor(0.0, dtype=dtype))
                self.register_buffer('last_energy_std', torch.tensor(0.0, dtype=dtype))
                self.register_buffer('last_individual_energies', torch.zeros(n_models, dtype=dtype))
                self.register_buffer('call_counter', torch.tensor(0, dtype=torch.long))

            def forward(self, positions: torch.Tensor, boxvectors: Optional[torch.Tensor] = None) -> torch.Tensor:
                """
                Compute ensemble-averaged energy.

                Parameters
                ----------
                positions : torch.Tensor
                    Atomic positions in nm.
                boxvectors : torch.Tensor, optional
                    Periodic box vectors in nm.

                Returns
                -------
                energy : torch.Tensor
                    Ensemble-averaged energy in kJ/mol.
                """
                positions = positions.to(self.dtype)
                if self.indices is not None:
                    positions = positions[self.indices]

                coord = positions * 10.0  # nm to Angstrom
                coord.requires_grad_(True)

                input_dict = {
                    'coord': coord.unsqueeze(0),
                    'numbers': self.numbers,
                    'charge': self.charge
                }

                # Compute energy from each model
                energies_ev = []
                for model in self.models:
                    out = model(input_dict)
                    energies_ev.append(out['energy'])

                # Stack energies and compute statistics
                energies_ev_tensor = torch.stack(energies_ev)
                energies_hartree = energies_ev_tensor * self.ev2hartree

                # Compute mean and std
                energy_mean_hartree = torch.mean(energies_hartree)
                energy_std_hartree = torch.std(energies_hartree)

                # Store for external access (detached to not affect gradients)
                self.last_energy_mean = energy_mean_hartree.detach()
                self.last_energy_std = energy_std_hartree.detach()
                self.last_individual_energies = energies_hartree.detach().squeeze()
                self.call_counter = self.call_counter + 1

                # Convert mean energy to kJ/mol for OpenMM
                energy_kjmol = energy_mean_hartree * self.hartree2kjmol

                return energy_kjmol

        ensemble_force = AIMNet2EnsembleForce(models, numbers, self.charge, atoms, dtype, n_models)

        module = torch.jit.script(ensemble_force)

        force = openmmtorch.TorchForce(module)
        force.setForceGroup(forceGroup)
        is_periodic = (topology.getPeriodicBoxVectors() is not None) or system.usesPeriodicBoundaryConditions()

        force.setUsesPeriodicBoundaryConditions(is_periodic)
        system.addForce(force)

        # Store reference to ensemble force for external access to uncertainties
        self._ensemble_force_module = ensemble_force


class EnsembleUncertaintyReporter:
    """OpenMM Reporter for logging ensemble uncertainties during simulation.

    Example usage:
    >>> reporter = EnsembleUncertaintyReporter(ensemble_impl, 'uncertainties.log', reportInterval=100)
    >>> simulation.reporters.append(reporter)
    """

    def __init__(self, ensemble_impl: AIMNet2EnsemblePotentialImpl, file: str, reportInterval: int = 100):
        self._ensemble_impl = ensemble_impl
        self._file = open(file, 'w')
        self._reportInterval = reportInterval
        self._hasInitialized = False

    def _initialize(self):
        self._file.write("# Step, Energy_Mean(Hartree), Energy_Std(Hartree), Rel_Std(%), Individual_Energies(Hartree)\n")
        self._file.flush()
        self._hasInitialized = True

    def describeNextReport(self, simulation):
        steps = self._reportInterval - simulation.currentStep % self._reportInterval
        return (steps, False, False, False, False)

    def report(self, simulation, state):
        if not self._hasInitialized:
            self._initialize()

        try:
            ensemble_force = self._ensemble_impl._ensemble_force_module
            energy_mean = ensemble_force.last_energy_mean.item()
            energy_std = ensemble_force.last_energy_std.item()
            individual = ensemble_force.last_individual_energies.tolist()
            rel_std = abs(energy_std / energy_mean * 100) if energy_mean != 0 else 0.0
            step = simulation.currentStep
            individual_str = ",".join([f"{e:.10f}" for e in individual])
            self._file.write(f"{step}, {energy_mean:.10f}, {energy_std:.10f}, {rel_std:.6f}, [{individual_str}]\n")
            self._file.flush()
        except Exception as e:
            print(f"Warning: Could not log uncertainty at step {simulation.currentStep}: {e}")

    def __del__(self):
        if hasattr(self, '_file') and self._file:
            self._file.close()
