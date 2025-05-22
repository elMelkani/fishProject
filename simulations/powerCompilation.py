import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

from fishTools.fileManagement import SHARED_PATH
from fishTools.handler import VideoHandler
from fishTools.fitting import fitPowerLaw
eventX = VideoHandler(year = 2022, month = "March", day = 1, number = 8, version = 0, N = 10)

rowIndices = np.arange(0, 70)
def getString(row):
    string = str(row['Month'])[:3]+str(row['Year'])[-2:]+"_"+str(row['Day'])+"_"+str(row['Number'])+"_"+str(row['Version'])
    return string

def getCampaignString(campaign):
    string = str(campaign['month']) +" "+ str(campaign['year']) + " Day "+str(campaign['day'])
    return string

def campaignChecker(row):
    if row['Year'] == campaign['year'] and row['Month'] == campaign['month'] and row['Day'] == campaign['day']:
        return True
    else:
        return False

campaign = {
    "year": 2022,
    "month": "March",
    "day": 3
}

strings = []
totalAmps = []
gsds = []
radii = []

df = pd.read_csv(os.path.join(SHARED_PATH, "Maxime/csv_files/vortices.csv"), sep=';')
for ind in rowIndices:
    row = df.iloc[ind]
    if not campaignChecker(row):
        continue
    eventX = VideoHandler(year = row['Year'], month = row['Month'], day = row['Day'], number = row['Number'], version = row['Version'], N = 10)
    folder = str(eventX.path_to_save) + "/dataAnalysisBackground/"
    print(f"Working on row {ind}: Day {row['Day']} {row['Month']} {row['Year']} video {row['Number']} version {row['Version']}")
    try:
        analysisDict = np.load(f'{folder}analysis.npy', allow_pickle=True).item()
    except FileNotFoundError:
        print("No contours found")
        continue
    strings.append(getString(row))
    gsds.append(row['GSD'])
    corrs = analysisDict['correlations']
    qMax = corrs.shape[0]
    qArray = np.arange(2, qMax)

    amps = corrs[2:,0].real #it is already real but added for safety.
    totalAmps.append(amps)
    radii.append(analysisDict['meanRadius'])

print(gsds)
print(radii)

fig, axs = plt.subplots(1, 3, constrained_layout=True, figsize = (18, 6))
fig.suptitle(f"Power function $C_n(0) = \\langle \\Delta_n(\\tau)\\Delta^*_n(\\tau) \\rangle_\\tau$ for {getCampaignString(campaign)}")

# plot raw data
for ind, string in enumerate(strings):
    amps = totalAmps[ind]
    qArray = np.arange(2, amps.shape[0]+2)
    axs[0].loglog(qArray, totalAmps[ind], label = string)

# now make new data arrays which are scaled properly
x_list = []
y_list = []
radiiInMeters = np.array(radii) * np.array(gsds)

for ind, string in enumerate(strings):
    amps = totalAmps[ind]
    ys = amps/amps[8]
    xs = np.arange(2, amps.shape[0]+2)/radiiInMeters[ind]
    x_list.append(xs)
    y_list.append(ys)
    axs[1].loglog(xs, ys, label = string)

numPoints = 500 #for interpolation
x_min = max(xn.min() for xn in x_list)# avoid extrapolation
x_max = min(xn.max() for xn in x_list)
x_common = np.linspace(x_min, x_max, numPoints)

y_interp_list = []
for xn, yn in zip(x_list, y_list):
    interp_fn = interp1d(xn, yn, kind='linear', bounds_error=False, fill_value=np.nan)
    y_interp = interp_fn(x_common)
    y_interp_list.append(y_interp)
Y = np.vstack(y_interp_list)  # shape: (num_curves, numPoints)

# Mean and std, ignoring NaNs (from possible extrapolation)
mean_y = np.nanmean(Y, axis=0)
std_y = np.nanstd(Y, axis=0)



print(x_common[numPoints // 3])

#adjust the ranges below to fit the data
coef1, power1 = fitPowerLaw(x_common[10:numPoints // 4], mean_y[10:numPoints // 4])
coef2, power2 = fitPowerLaw(x_common[2*numPoints // 3:-1], mean_y[2*numPoints // 3:-1])

axs[2].loglog(x_common, mean_y, label='Mean')
axs[2].fill_between(x_common, mean_y - std_y, mean_y + std_y, alpha=0.3, label='±1 Std Dev')
axs[2].loglog(x_common, coef1 * x_common**(power1), label = rf"{coef1:.2e}$q^{{{power1:.2f}}}$", linestyle='--', color='r')
axs[2].loglog(x_common, coef2 * x_common**(power2), label = rf"{coef2:.2e}$q^{{{power2:.2f}}}$", linestyle='--', color='g')

axs[0].legend()
axs[0].set_ylabel("$C_n(0)$")
axs[0].set_xlabel("Mode number $n$")

axs[1].axvline(x = 4*np.pi, color='k', linestyle=':')
axs[1].legend()
axs[1].set_ylabel(r"$C_n(0)/C_{10}(0)$")
axs[1].set_xlabel("Wave vector $q = \frac{n}{\langle r_0 \rangle}$ [m$^{-1}$]")

axs[2].legend()
axs[2].axvline(x = 4*np.pi, color='k', linestyle=':')
axs[2].legend()
axs[2].set_ylabel(r"$\langle C_n(0)/C_{10}(0) \rangle$")
axs[2].set_xlabel("Wave vector $q = \frac{n}{\langle r_0 \rangle}$ [m$^{-1}$]")

#plt.show()
plt.savefig(f"{getCampaignString(campaign)}", dpi = 600, bbox_inches="tight")