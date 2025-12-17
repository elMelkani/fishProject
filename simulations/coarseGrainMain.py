import numpy as np
from pathlib import Path

import sys
sys.path.append('/Volumes/Home Bartololab3/fishProject')

from fishTools.fileManagement import loadDictFromCSV, REPO_PATH, SHARED_PATH
import coarseGraining

newF = 'May19'
folder = Path(REPO_PATH) / "simulations" / "saves" / newF
seed = 3
fileName = ""

startIter = 500
endIter = 15000
# endIter = 550

params = loadDictFromCSV(f"{folder}/params.csv")

path = folder / f"run{seed}"

print(path)
pickleFile = f"{path}/{fileName}{seed}.pkl"

coarseGrainingSpecification = {
    'sigma': 6.0,
    'N_grid': 200,
    'densityThreshold': 1e-4,
    'normalizationThreshold': 0.15
}

cg = coarseGraining.CoarseGrainer(pickleFile, params = params)
cg.loaddata(startIter, endIter)
cg.coarseGrain(coarseGrainingSpecification)
cg.coarseGrainingSpecification['iterationsSkippedInDataLoading'] = startIter
cg.coarseGrainingSpecification['whichSimulation'] = f"{folder}"
cg.save_results(Path(SHARED_PATH) / "Abhijeet" / "coarseGrained")