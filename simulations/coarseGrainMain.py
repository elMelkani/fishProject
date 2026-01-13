import numpy as np
from pathlib import Path
import pandas as pd

import sys
sys.path.append('/Volumes/Home Bartololab3/fishProject')

import init_phycalc
from fishTools.fileManagement import loadDictFromCSV, REPO_PATH, SHARED_PATH, createFolder
import coarseGraining

boolParticular = True

newF = 'may14'
folder = Path(REPO_PATH) / "simulations" / "saves" / newF
params = loadDictFromCSV(f"{folder}/params.csv")
df = pd.read_csv(f'{folder}/analysesManual.csv', sep=',')
fileNamePrefix = ""

coarseGrainingSpecification = {
    'sigma': 6.0,
    'N_grid': 200,
    'densityThreshold': 1e-4,
    'normalizationThreshold': 0.15
}
masterSavePath = Path(SHARED_PATH) / "Abhijeet" / "coarseGrained"
createFolder(f'{masterSavePath}/coarse_{newF}')

seeds = np.arange(0,12)

for seed in seeds:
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
    cg.save_results(f'{masterSavePath}/coarse_{newF}')

# if boolParticular:
#     seed = 3

#     startIter = 500
#     endIter = 15000

#     path = folder / f"run{seed}"

#     print(path)
#     pickleFile = f"{path}/{fileNamePrefix}{seed}.pkl"

#     cg = coarseGraining.CoarseGrainer(pickleFile, params = params)
#     cg.loaddata(startIter, endIter)
#     cg.coarseGrain(coarseGrainingSpecification)
#     cg.coarseGrainingSpecification['iterationsSkippedInDataLoading'] = startIter
#     cg.coarseGrainingSpecification['whichSimulation'] = f"{folder}"
    
