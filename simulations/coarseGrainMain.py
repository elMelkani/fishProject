import numpy as np
from pathlib import Path
import pandas as pd
from sys import platform
from multiprocessing import Pool

import sys
sys.path.append('/Volumes/Home Bartololab3/fishProject')

import init_phycalc
from fishTools.fileManagement import loadDictFromCSV, REPO_PATH, SHARED_PATH, createFolder
import coarseGraining

def launchCoarseGrain(seed):
    path = f"{folder}/run{seed}/{fileNamePrefix}"
    row = df.iloc[seed]
    
    startIter = int(row['startIter'])
    # endIter = startIter + 20
    endIter = int(row['endIter'])

    print(f'Now loading data from {path}')

    pickleFile = f"{path}/{fileNamePrefix}{seed}.pkl"

    cg = coarseGraining.CoarseGrainer(pickleFile, params = params)
    cg.loaddata(startIter, endIter)
    cg.coarseGrain(coarseGrainingSpecification)
    cg.coarseGrainingSpecification['iterationsSkippedInDataLoading'] = startIter
    cg.coarseGrainingSpecification['whichSimulation'] = f"{folder}"
    cg.coarseGrainingSpecification['seedNumber'] = seed
    cg.save_results(whereToSave)

    return 1

if platform=='darwin': #mac
    numRealizations = 12
    nProcesses = min(numRealizations, 8)
else:
    numRealizations = 12
    nProcesses = min(numRealizations, 25)

newF = '26jan19'
folder = Path(REPO_PATH) / "simulations" / "saves" / newF
params = loadDictFromCSV(f"{folder}/params.csv")
df = pd.read_csv(f'{folder}/analysesManual.csv', sep=',')
fileNamePrefix = ""

coarseGrainingSpecification = {
    'sigma': 2.0,
    'N_grid': 450, # 200 for 20k fish with 282 size; 25jan19 has 190 L so let's do 100; 26jan19 has L = 550 so lets do N = 450
    'densityThreshold': 1e-4,
    'normalizationThreshold': 0.15
}
masterSavePath = Path(SHARED_PATH) / "Abhijeet" / "coarseGrained"
whereToSave = f'{masterSavePath}/coarse_{newF}_sigma2'
createFolder(whereToSave)

seeds = np.arange(12)

if __name__ == '__main__':
    with Pool(processes = nProcesses) as pool: # Create a pool of processes
        # Map the function to the array elements
        returnedValues = pool.map(launchCoarseGrain, list(seeds)) #use integers 0 to numRealizations as the seed value
