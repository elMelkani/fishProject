import numpy as np
from scipy.linalg import lu_factor, lu_solve
from tqdm import tqdm
import os
import pickle
import matplotlib.pyplot as plt
from scipy.sparse import diags, bmat, csc_matrix
from scipy.sparse.linalg import splu

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

import init_phycalc
from fishTools.fileManagement import remoteBool, REPO_PATH, createFolder
from fishTools.fitting import fitPowerLawNew, getFit

def getDerivatives():
    # First derivative
    D = np.zeros((Ny, Ny))
    for i in range(1, Ny-1):
        D[i, i-1] = -1/(2*dy)
        D[i, i+1] = 1/(2*dy)
    D[0,0] = -1/dy
    D[0,1] = 1/dy
    D[-1,-2] = -1/dy
    D[-1,-1] = 1/dy

    # Second derivative
    D2 = np.zeros((Ny, Ny))
    for i in range(1, Ny-1):
        D2[i, i-1] = 1/dy**2
        D2[i, i] = -2/dy**2
        D2[i, i+1] = 1/dy**2
    D2[0,0] = 1/dy**2
    D2[0,1] = -2/dy**2
    D2[0,2] = 1/dy**2
    D2[-1,-3] = 1/dy**2
    D2[-1,-2] = -2/dy**2
    D2[-1,-1] = 1/dy**2

    return D, D2

def theoryCalcs(q):

    denom = 2*(bb*bb*v1 - v0)
    renum = -v0*(v0 - 2*aa*bb*v1 - 2*bb*bb*v1 + ll)
    repart = renum*q/denom

    deter = v0*v0 + 4*aa*aa*v0*v1 + 4*aa*bb*v0*v1 - 2*v0*ll - 4*aa*bb*v1*ll + ll*ll
    sqrt = np.sqrt(deter + 0*1j)
    imnum = -v0*sqrt
    impart = imnum*q/denom 
    impart = impart if np.imag(impart)<0 else -impart

    root = repart + impart

    om1BP = ll*q - 1j*kk*q*q
    om2BP = v0*q - 1j*dd*q*q
    return om1BP, om2BP, root

def getLUDecomp(omega):
    """
    Our equation is A dot (r, n)^T = b
    r occupies indices 0 to Ny-1
    n occupies indices Ny to 2*Ny-1
    """
    A = np.zeros((2*Ny, 2*Ny), dtype=complex) 

    # r-equation: (-iω + i v0 q + dd q^2) * r + v0 * n_y
    A[:Ny, :Ny] = (-1j*omega + 1j*v0*q + dd*q**2) * np.eye(Ny)
    A[:Ny, Ny:] = v0 * D

    # n-equation: (-iω + i ll q + kk q^2) * n + kk n_yy + v1 * r_y
    A[Ny:, :Ny] = v1 * D
    A[Ny:, Ny:] = (-1j*omega + 1j*ll*q + kk*q**2) * np.eye(Ny) + kk * D2

    # set n(-Ly) to zero
    A[Ny, Ny:] = 0 #previously A[Ny, :] = 0 to get rid of rs too
    A[Ny, Ny] = 1

    # set r(-Ly) to zero
    # A[0, :] = 0
    # A[0, 0] = 1

    # (v0​q−ω)r(0)−[(v0​q−ω)b+av0​q]n(0)=0.
    A[-1, :] = 0
    A[-1, Ny-1] = (v0*q - omega)
    A[-1, -1]   = -((v0*q - omega)*bb + aa*v0*q)

    # lu, piv = lu_factor(A)
    # return lu, piv

    A_sparse = csc_matrix(A)  # or build directly with diags
    lu = splu(A_sparse)       # sparse LU factorization
    return lu

Ny = 4096

nRealizations = 100

# Simulation parameters
sigma = 0.01
v0 = 1.0
ll = 0.8 #lambda_1
v1 = 1.1
kk = 9.7
dd = 0.5

bb = 2
aa = -0.1

newF = 'stepTest2'
folder = os.path.join(REPO_PATH, f"sde/newBC/{newF}/")
createFolder(folder) #makes folder only if it does not already exist
createFolder(rf'{folder}ensemble/') #makes folder only if it does not already exist
fileName = ""

omValues = 100

qs = np.array([0.01])
powerMeans = np.zeros(len(qs))
powerStds = np.zeros(len(qs))

for qIndex, q in enumerate(qs):
    om1BP, om2BP, omRoot = theoryCalcs(q)
    qyIm = np.imag(omRoot)*bb/v0
    penDepth = -1/qyIm
    print(f"Penetration depth is {penDepth:.2f} for q={q:.4f}")

    Ly = int(150*penDepth)
    y = np.linspace(-Ly, 0, Ny)
    dy = y[1] - y[0]
    D, D2 = getDerivatives()
    omArr = [np.real(om1BP), np.real(om2BP)]

    omegas = np.linspace(0.7*np.min(omArr), 1.3*np.max(omArr), omValues)
    # omegas = np.array([0.01])
    if len(omegas) == 1:
        dOmega = 0
    else:
        dOmega = omegas[1] - omegas[0]
    means = np.zeros(len(omegas))
    stds = np.zeros(len(omegas))

    for omIndex, omega in tqdm(enumerate(omegas), total=len(omegas)):
        bigName = rf'{fileName}_q={q:.4f}_om={omega:.5f}_Ly={Ly}'
        ensembleName = rf'{folder}ensemble/{bigName}.pkl'
        # lu, piv = getLUDecomp(omega)
        lu = getLUDecomp(omega)
        # print('Done LU decomposition')

        rSols = np.zeros((nRealizations, Ny), dtype=complex)
        nSols = np.zeros((nRealizations, Ny), dtype=complex)

        for realization in range(nRealizations):
            fRe = np.random.randn(Ny) 
            fIm = np.random.randn(Ny)

            b = np.zeros(2*Ny, dtype=complex)
            b[Ny:] = sigma*(fRe + 1j*fIm)
            b[-1] = 0

            # sol = lu_solve((lu, piv), b)
            sol = lu.solve(b)
            rSols[realization, :] = sol[:Ny]
            nSols[realization, :] = sol[Ny:]

        nTop = np.array([nSols[k,-1] for k in range(nRealizations)])
        h_Ensemble = -1j*v0*nTop/(q*v0 - omega)
        pickle.dump(h_Ensemble, open(ensembleName,'wb'), protocol=4)
        correlationValue = np.mean(np.abs(h_Ensemble)**2, axis=0) # this is the physical quantity, averaged over the ensemble
        correlationStd = np.std(np.abs(h_Ensemble)**2, axis=0) # this is the standard deviation; gives an idea of convergence
        powerMeans[qIndex] += dOmega*correlationValue # integrating to get the power spectrum
        means[omIndex] = correlationValue
        stds[omIndex] = correlationStd

        figEnsemble, axes = plt.subplots(2, 3, figsize = (15, 10), constrained_layout = True)
        labels = [r'$\delta \rho$', r'$\delta n$']
        labelType = ['Re', 'Im']

        sols = [rSols, nSols]
        for row, temp in enumerate(axes):
            for col, axis in enumerate(temp):
                if col == 2:
                    if row == 1: # nothing to plot here
                        continue
                    axis.plot(h_Ensemble.real, label='Re@h')
                    axis.plot(h_Ensemble.imag, label='Im@h')
                    axis.plot(np.abs(h_Ensemble), label='Sqrt@<hh>')
                    axis.axhline(y = np.sqrt(correlationValue), color='black', linestyle='--')
                    axis.set_ylabel(r'Statistics of $h$')
                    axis.legend()
                    continue
                field = sols[col]
                for i, f in enumerate(field):
                    if row == 1:
                        axis.plot(y, f.imag, label=f's{i+1}', alpha = 0.3)
                    elif row == 0:
                        axis.plot(y, f.real, label=f's{i+1}', alpha = 0.3)
                axis.set_xlabel('y')
                axis.set_ylabel(f'{labelType[row]} {labels[col]} ($q = ${q:.4f}, $\\omega =$ {omega:.4f})')
        figEnsemble.savefig(f'{folder}ensembleFields{bigName}.png')
        plt.close(figEnsemble)
    fig, ax = plt.subplots(constrained_layout = True, figsize = (8.0, 4.5))
    ax.set_title(rf"Spectral density plot: $q={q:.4f}$")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\langle |h(q,\omega)|^2 \rangle$")
    line1, = ax.plot(omegas, means, 'o-')
    ax.fill_between(omegas, means - stds/nRealizations, means + stds/nRealizations, color=line1.get_color(), alpha=0.3)
    ax.axvline(x = np.real(om1BP), color = 'blue', linestyle=':', label='bulk mode 1')
    ax.axvline(x = np.real(om2BP), color = 'blue', linestyle=':', label='bulk mode 2')
    ax.axvline(x = np.real(omRoot), color = 'red', linestyle='--', label='boundary mode (linear)')
    print(f"Saving dispersion plot for q={q:.4f}")
    ax.legend()
    ax.set_yscale('log')
    ax.set_xlim([omegas[0], omegas[-1]])
    fig.savefig(f'{folder}dispersionPlot{bigName}.png', dpi=350)
    plt.close(fig)