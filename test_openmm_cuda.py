from openmm.app import *
from openmm import *
from openmm.unit import *

# Create a simple system (e.g., a single particle in a box)
system = System()
system.addParticle(1.0 * dalton)
integrator = VerletIntegrator(1.0 * femtoseconds)

# Attempt to create a Context using the CUDA platform
try:
    platform = Platform.getPlatformByName('CUDA')
    context = Context(system, integrator, platform)
    print("OpenMM is successfully using the CUDA platform.")
    #context.release() # Release the context when done
except Exception as e:
    print(f"Error: Could not initialize CUDA platform. {e}")
    print("OpenMM might not be configured for CUDA, or there's a CUDA issue.")

