import os,sys
from openmm import Platform


#https://github.com/tdudgeon/simple-simulate-complex/tree/master
"""
          from openmm.openmm import Platform
          platform = Platform.getPlatform('CUDA')
          properties = {'DeviceIndex': '0,1', 'Precision': 'double'}
"""
def get_platform(device=None,nthreads=1,gpuidx=0):

    if(device is None):
       os_platform = os.getenv('PLATFORM')
       if os_platform:
           platform = Platform.getPlatformByName(os_platform)
       else:
           # work out the fastest platform
           speed = 0
           for i in range(Platform.getNumPlatforms()):
               p = Platform.getPlatform(i)
               # print(p.getName(), p.getSpeed())
               if p.getSpeed() > speed:
                   platform = p
                   speed = p.getSpeed()

    else:
       platform = Platform.getPlatformByName(device)

    print("\n", file=sys.stdout , flush=True)
    print('Using platform', platform.getName(), file=sys.stdout , flush=True)
    print("\n", file=sys.stdout , flush=True)

    # if it's GPU platform set the precision to mixed
    """
    #this one is giving me error on my laptop saying
    #openmm.OpenMMException: No compatible OpenCL platform is available
    #when I run test (python -m openmm.testInstallation) I got no issues on OpenCL
    #I need to check for GPU 
    
    # if it's GPU platform set the precision to mixed
    if platform.getName() == 'CUDA' or platform.getName() == 'OpenCL':
        platform.setPropertyDefaultValue('Precision', 'mixed')
        print('Set precision for platform', platform.getName(), 'to mixed')
    """ 
    
    if platform.getName() == 'CUDA':
        platform.setPropertyDefaultValue('Precision', 'mixed')
        print('Set precision for platform', platform.getName(), 'to mixed', file=sys.stdout , flush=True)
        platform.setPropertyDefaultValue('DeviceIndex', str(gpuidx))
    
    if(platform.getName() == 'CPU'):
       platform.setPropertyDefaultValue('Threads', str(nthreads))
        
    return platform


