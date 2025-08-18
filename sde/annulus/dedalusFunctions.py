
import matplotlib.pyplot as plt
import matplotlib.colors as colors

def eqn(lhs, rhs, tauIndices = [], tauLifts = []):
    string = ""
    for i, tau in enumerate(tauIndices):
        string += f" + lift(tau{tau}, {tauLifts[i]})"
    string += f" = {rhs}"
    string = lhs + string
    return string

bk_rho_LHS, bk_rho_RHS = "dt(rho) + v0*reci*dPhi(rho) + rho0*reci*vR + rho0*logR*(dr(vR) + reci*vR + reci*dPhi(vPhi))", "0"
bk_vR_LHS, bk_vR_RHS = "dt(vR) + lamda*v0*reci*(dPhi(vR) - 2*vPhi) + zeta*dr(rho) - kk*(laplac(vR) - reci**2*vR - 2*reci**2*dPhi(vPhi))", "nR"
bk_vPhi_LHS, bk_vPhi_RHS = "dt(vPhi) + lamda*v0*reci*(dPhi(vPhi) + vR) + 2*alpha*v0*v0*vPhi + zeta*reci*dPhi(rho) -kk*(laplac(vPhi) - reci**2*vPhi + 2*reci**2*dPhi(vR))", "-kk*v0*reci**2 + nPhi"

bk2_rho_LHS, bk2_rho_RHS = "dt(rho) + v0*reci*dPhi(rho) + rho0*reci*vR + rho0*logR*(dr(vR) + reci*vR)", "0"
bk2_vR_LHS, bk2_vR_RHS = "dt(vR) + lamda*v0*reci*dPhi(vR) + zeta*dr(rho) - kk*(laplac(vR) - reci**2*vR)", "nR"

def plotComponents(fieldList, rCoord, tList, stride, xlabel):
    labels = [r'$\delta \rho$', r'$\delta v_r$', r'$\delta v_\theta$']
    labelType = ['Re', 'Im']
    toSkip = 0

    fig, axes = plt.subplots(2, 3, figsize = (15, 10), constrained_layout=True)
    for row, temp in enumerate(axes):
        for col, ax in enumerate(temp):
            field = fieldList[col][toSkip:].real if row == 0 else fieldList[col][toSkip:].imag
            c = ax.pcolormesh(rCoord, tList[toSkip:][::stride], field[::stride], norm=colors.CenteredNorm(), shading='auto', cmap='RdBu_r')  # Plot for n(x,t) #cmap='inferno' RdBu_r
            plt.colorbar(c, ax=ax)
            ax.set_ylabel('t')
            ax.set_xlabel(f'{labelType[row]} {labels[col]} {xlabel}')
    return fig, axes
    plt.show()