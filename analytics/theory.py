from scipy.optimize import root
import numpy as np
import matplotlib.pyplot as plt

def getParamsString(*params):
    return f'|$v_0={params[0]:.2f}|\lambda_1={params[1]:.2f}| v_1={params[2]:.2f}| D={params[3]:.2f}| K={params[4]:.2f}| \gamma={params[5]:.2f}| \Delta={params[6]:.2f}|$'

def branchPoints(qx, *params):
    v0, lambda1, v1, dd, kk, gamma, Delta = params
    branchPoint1 = v0*qx - 1j*dd*(qx**2)
    branchPoint2 = lambda1*qx - 1j*kk*(qx**2)
    return branchPoint1, branchPoint2

def kappa(qx, omega, *params):
    v0, lambda1, v1, dd, kk, _, _ = params
    branchPoint1, branchPoint2 = branchPoints(qx, *params)
    kappaSquared = (omega - branchPoint1)*(omega-branchPoint2)/(v0*v1-1j*kk*(omega - branchPoint1))
    kappaValue = np.sqrt(kappaSquared)
    if np.imag(kappaValue) > 0:
        kappaValue = -kappaValue
    return kappaValue

def kappaTilda(qx, omega, *params):
    v0, lambda1, v1, dd, kk, _, _ = params
    branchPoint1, branchPoint2 = branchPoints(qx, *params)
    kappaTildaSquared = (-omega + np.conj(branchPoint1))*(-omega + np.conj(branchPoint2))/(v0*v1-1j*kk*(-omega + np.conj(branchPoint1)))
    kappaTildaValue = np.sqrt(kappaTildaSquared)
    if np.imag(kappaTildaValue) > 0:
        kappaTildaValue = -kappaTildaValue
    return kappaTildaValue

def omegaBulk(qx, kappa, *params, selection = None):
    v0, lambda1, v1, dd, kk, _, _ = params
    branchPoint1, branchPoint2 = branchPoints(qx, *params)
    a = 1
    b = 1j*kk*kappa**2 - branchPoint1 - branchPoint2
    c = branchPoint1*branchPoint2 - 1j*kk*branchPoint1*kappa**2 - v0*v1*kappa**2
    roots = np.roots([a, b, c])
    if selection == "left" or selection == "right":
        if np.real(roots[0]) > np.real(roots[1]):
            rightRoot, leftRoot = roots[0], roots[1]
        else:
            rightRoot, leftRoot = roots[1], roots[0]
        if selection == "left":
            return leftRoot
        else: 
            return rightRoot
    else: 
        return roots

def checkQuadDamping(*params):
    v0, lambda1, v1, dd, kk, gamma, Delta = params
    aa = gamma*np.sqrt(v0*v1)
    det = (v0 + lambda1)**2 - 4*v0*lambda1*(1-aa**2)
    if det>0:
        print(f'Quad damping at {getParamsString(*params)}')
    return det

def dispersionRelation(qx, omega, *params):
    v0, lambda1, v1, dd, kk, gamma, Delta = params
    
    kappaValue = kappa(qx, omega, *params)
    bp1, _ = branchPoints(qx, *params)

    if dd == 0:
        fraction = -1.0
    else:
        fraction = (qx*v0 - omega)/(omega - bp1)
    return (gamma*omega + fraction*kappaValue)

def dispersionRelationWrapped(omegaWrapped, *params2): # note omega comes first here
    params = params2[1:]
    qx = params2[0]
    result = dispersionRelation(qx, omegaWrapped[0] + 1j*omegaWrapped[1], *params)
    return [np.real(result), np.imag(result)] 

def analyticalRoot(qx, *params):
    v0, lambda1, v1, dd, kk, gamma, Delta = params
    aa = gamma*np.sqrt(v0*v1)
    sqrtPart = np.sqrt((v0 - lambda1)**2 + 4*v0*lambda1*aa*aa + 0*1j)
    denom = 2*(1 - aa*aa)
    guess1 = (v0 + lambda1 + sqrtPart)/denom
    guess2 = (v0 + lambda1 - sqrtPart)/denom
    return guess1, guess2

def getRoot(qx, *params):
    v0, lambda1, v1, dd, kk, gamma, Delta = params
    params2 = np.insert(params, 0, qx, axis=0)

    aa = gamma*np.sqrt(v0*v1)
    det = (v0 - lambda1)**2 + 4*v0*lambda1*aa*aa
    if det>0:
        print(f'Quad damping at {getParamsString(*params)}')

    denom = 2*(1 - aa*aa)

    if det < 0:
        numerator = v0 + lambda1 + np.sqrt(det + 0*1j)
        guess = numerator/denom
        if np.imag(guess)>0:
            guess = np.conj(guess)
        rootValue = root(lambda omega: dispersionRelationWrapped(omega, *params2), [qx*guess.real, qx*guess.imag])
    else:
        numerator = v0 + lambda1 + np.sqrt(det)
        guess = numerator/denom
        rootValue = root(lambda omega: dispersionRelationWrapped(omega, *params2), [qx*guess.real, qx*guess.imag])
        if not rootValue.success:
            guess = (v0 + lambda1 - np.sqrt(det))/denom
            rootValue = root(lambda omega: dispersionRelationWrapped(omega, *params2), [qx*guess.real, qx*guess.imag])

    if not rootValue.success:
        print(rootValue.message)
    return rootValue

def realSpectraAtPoint(qx, omega, *params):
    v0, lambda1, v1, dd, kk, gamma, Delta = params
    kappaValue = kappa(qx, omega, *params)
    branchPoint1, branchPoint2 = branchPoints(qx, *params)
    noisePart = -Delta/(2*np.imag(kappaValue))
    denom1 = np.abs((omega - branchPoint2))**2
    denom2 = np.abs((omega*gamma-kappaValue)*(omega-branchPoint1) + 1j*kappaValue*dd*qx*qx)**2
    chiSquared = v0**2 *np.abs(kappaValue)**4 /(denom1*denom2)
    return noisePart*chiSquared

def spectralDensity(qx, arg, *params, selection = None):

    if selection == 'kappaRight':
        kappaValue = arg
        omega = omegaBulk(qx, kappaValue, *params, selection = 'right')
    elif selection == 'kappaLeft':
        kappaValue = arg
        omega = omegaBulk(qx, kappaValue, *params, selection = 'left')
    elif selection == 'omega':
        omega = arg
        kappaValue = kappa(qx, omega, *params)
    else:
        raise ValueError('provide either kappaRight or kappaLeft or omega')

    v0, lambda1, v1, dd, kk, gamma, Delta = params
    kappaTildaValue = kappaTilda(qx, omega, *params)
    bp1, bp2 = branchPoints(qx, *params)
    bp1C, bp2C = np.conj(bp1), np.conj(bp2)

    noisePart = -1j*Delta/(kappaValue + kappaTildaValue)

    pha      = v0/(v0*v1 - 1j*kk*(omega - bp1))
    phaTilda = v0/(v0*v1 - 1j*kk*(-omega + bp1C))

    dispersion = -1j*omega*gamma + 1j*kappaValue*(omega - v0*qx)/(omega - bp1)
    dispersionTilda = +1j*omega*gamma + 1j*kappaTildaValue*(-omega + v0*qx)/(-omega + bp1C)

    chi = pha/dispersion
    chiTilda = phaTilda/dispersionTilda
    return kappaValue, omega, noisePart*chi*chiTilda

def branchDiscontinuity(qx, kappaValue, *params, selection = None):

    if kappaValue < 0:
        raise ValueError('Supply positive kappa')

    if selection == 'right' or selection == 'left':
        omega = omegaBulk(qx, kappaValue, *params, selection = selection)
    else:
        raise ValueError('provide either right or left branch specification')

    v0, lambda1, v1, dd, kk, gamma, Delta = params
    kappaTildaValue = kappaTilda(qx, omega, *params)
    bp1, bp2 = branchPoints(qx, *params)
    bp1C, bp2C = np.conj(bp1), np.conj(bp2)

    pha      = v0/(v0*v1 - 1j*kk*(omega - bp1))
    phaTilda = v0/(v0*v1 - 1j*kk*(-omega + bp1C))

    dispersionTilda = +1j*omega*gamma + 1j*kappaTildaValue*(-omega + v0*qx)/(-omega + bp1C)
    chiTilda = phaTilda/dispersionTilda

    leftFactor = 2*1j*kappaValue/(kappaValue**2 - kappaTildaValue**2)

    bNum = 1j*(omega - v0*qx)/(omega - bp1)
    dispFactor = (bNum*kappaTildaValue - 1j*omega*gamma)/(kappaValue**2 * bNum**2 + omega**2 * gamma**2)

    fullDisc = Delta*leftFactor*chiTilda*pha*dispFactor

    return kappaValue, omega, fullDisc

# different ways to approximate

def fakeOmegaBulkQ(qx, kappa, *params):
    v0, lambda1, v1, dd, kk, _, _ = params
    theta = np.arctan2(2*kappa*np.sqrt(v0*v1), (qx*(v0-lambda1)))
    const = (v0 + lambda1)*qx/2
    omega = const + (v0 - lambda1)*qx/(2*np.cos(theta))
    return omega

def branchDiscontinuityQ(qx, kappaValue, *params, ddZero = False):

    v0, lambda1, v1, dd, kk, gamma, Delta = params
    if ddZero:
        dd = 0
    r1 = kappaValue/qx
    theta = np.arctan2(2*r1*np.sqrt(v0*v1), (v0-lambda1))
    const = (v0 + lambda1)/2
    om1 = const + (v0 - lambda1)/(2*np.cos(theta))

    overallFactor = Delta*v0/(v1*kk*qx**4)
    denom1 = (r1 + gamma*om1)**2
    denom2 = (om1 - v0)*(1 + r1**2) + dd*(om1 - lambda1)/kk

    fullDisc = -r1*overallFactor/(denom1*denom2)

    return kappaValue, om1*qx, fullDisc

def theoreticalSpectraReal(qs, oms, *params):
    results = np.zeros((len(qs), len(oms)))
    for i, qx in enumerate(qs):
        for j, om in enumerate(oms):
            results[i, j] = realSpectraAtPoint(qx, om, *params)
    return results

def theoreticalSpectraGeneral(qs, oms, *params):
    results = np.zeros((len(qs), len(oms))).astype(complex)
    for i, qx in enumerate(qs):
        for j, om in enumerate(oms):
            _, _, temp = spectralDensity(qx, om, *params, selection = 'omega')
            results[i, j] = temp
    return results

def integratePath(zs, fzs, uniformStraight = False):
    if len(zs) != len(fzs):
        raise ValueError("zs and fzs must have the same length")
    if uniformStraight:
        return (zs[1] - zs[0])*np.sum(fzs)
    totalSum = 0
    N = len(zs)
    for n in range(N-1):
        dz = zs[n+1] - zs[n]
        avgF = 0.5 * (fzs[n+1] + fzs[n])
        totalSum += avgF * dz
    return totalSum

def calculateStuff(qx, *params, kValSamples = 1000, kValRangeFactor = 10, omegaSamples = 2000, omegaRangeFactors = [3, 8], residueSamples = 1000, residueFactor = 0.001):

    result = {}

    bp1, bp2 = branchPoints(qx, *params)
    kVals = np.linspace(0.0001*qx, kValRangeFactor*qx, kValSamples)
    omegas = np.linspace(omegaRangeFactors[0]*np.real(bp2), omegaRangeFactors[1]*np.real(bp1), num = omegaSamples)

    spectra = theoreticalSpectraReal([qx], omegas, *params)
    spectra = spectra.reshape(spectra.shape[1])
    result['omegasLine'] = omegas
    result['spectralDensity'] = spectra
    result['bp1'] = bp1
    result['bp2'] = bp2
    result['kVals'] = kVals

    omsRight = np.zeros_like(kVals).astype(complex)
    omsLeft = np.zeros_like(kVals).astype(complex)
    discsRight = np.zeros_like(kVals).astype(complex)
    discsLeft = np.zeros_like(kVals).astype(complex)
    for i, kap in enumerate(kVals):
        _, omsRight[i], discsRight[i] = branchDiscontinuity(qx, kap, *params, selection = 'right')
        _, omsLeft[i], discsLeft[i] = branchDiscontinuity(qx, kap, *params, selection = 'left')
    result['omsRight'] = omsRight
    result['omsLeft'] = omsLeft
    result['discsRight'] = discsRight
    result['discsLeft'] = discsLeft

    rootObj = getRoot(qx, *params)
    result['rootObject'] = rootObj

    if not rootObj.success:
        print('Unable to find root')
        result['omsResidue'] = None
        result['spectraResidue'] = None
    else:
        rootWrapped = rootObj.x
        rootVal = rootWrapped[0] + 1j*rootWrapped[1]
        thetas = np.linspace(0, 2*np.pi, residueSamples)
        omegasAround = rootVal + residueFactor*qx*np.exp(-1j*thetas)
        residuePart = theoreticalSpectraGeneral([qx], omegasAround, *params)
        residuePart = residuePart.reshape(residuePart.shape[1])
        result['omsResidue'] = omegasAround
        result['spectraResidue'] = residuePart

    return result

def addTimeInformation(rD, tSequence):
    signals = []
    omegaValues = [rD['omsLeft'], rD['omsRight'], rD['omsResidue'], rD['omegasLine']]
    fValues = [-rD['discsLeft'], -rD['discsRight'], rD['spectraResidue'], rD['spectralDensity']]

    for j in range(4):
        if omegaValues[j] is None or fValues is None:
            print('Incomplete information')
            signals.append(None)
            continue
        signal = np.zeros_like(tSequence).astype(complex)
        for tInd, t in enumerate(tSequence):
            toIntegrate = np.exp(-1j*omegaValues[j]*t)* fValues[j]
            integralValue = integratePath(omegaValues[j], toIntegrate)
            signal[tInd] = integralValue
        signals.append(signal)
    rD['tSequence'] = tSequence
    rD['left_C'] = signals[0]
    rD['right_C'] = signals[1]
    rD['residue_C'] = signals[2]
    rD['full_C'] = signals[3]
    return rD
    
plotColors = ['#2b83ba', '#008837', '#7b3294', '#d7191c']
plotLabels = ['Left branch', 'Right branch', 'Surface root', 'Full power']

def characterize(qx, *params, **kwargs):

    cs, labels = plotColors, plotLabels
    
    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(2, 3)
    ax1 = fig.add_subplot(gs[0, 0])  
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)  
    ax3 = fig.add_subplot(gs[:, 1], projection='polar') 
    ax4 = fig.add_subplot(gs[0, 2]) 
    ax5 = fig.add_subplot(gs[1, 2], sharex=ax4) 

    rD = calculateStuff(qx, *params, **kwargs) #result dictionary
    rootWrapped = rD['rootObject'].x

    ax1.plot(rD['omegasLine'], rD['spectralDensity'], color = cs[3])
    ax1.axvline(x = rD['bp1'].real, linestyle = '--', color = 'gray')
    ax1.axvline(x = rD['bp2'].real, linestyle = '--', color = 'gray')
    ax1.set_yscale('log')
    ax1.set_ylabel('$S_q(\omega)$')

    ax2.plot(rD['omsRight'].real, rD['omsRight'].imag, linestyle='-', color = cs[1])
    ax2.scatter(rD['bp1'].real, rD['bp1'].imag, color=cs[1])
    ax2.plot(rD['omsLeft'].real, rD['omsLeft'].imag, linestyle = '-', color = cs[0])
    ax2.scatter(rD['bp2'].real, rD['bp2'].imag, color=cs[0])
    ax2.scatter(rootWrapped[0], rootWrapped[1], color=cs[2])
    ax2.plot(rD['omsResidue'].real, rD['omsResidue'].imag, linestyle = ':', color = cs[2])
    ax2.set_ylabel('Im@$\omega$')

    ax2.tick_params(axis='x', top=True, bottom=False, labeltop=True, labelbottom=False)
    ax1.set_xlabel('Re@$\omega$')

    powerLeft = integratePath(rD['omsLeft'], -rD['discsLeft'])
    powerRight = integratePath(rD['omsRight'], -rD['discsRight'])
    powerFull = integratePath(rD['omegasLine'], rD['spectralDensity'], uniformStraight = True)
    powerRoot = integratePath(rD['omsResidue'], rD['spectraResidue'])

    allPows = np.array([powerLeft, powerRight, powerRoot, powerFull])
    angles = [np.angle(z) for z in allPows]
    logMags = [np.log(np.abs(z)) for z in allPows]

    ax3.set_xticklabels([])
    tick_locations = np.arange(int(min(logMags)) , int(max(logMags)) + 1.)
    ax3.set_rticks(tick_locations)
    ax3.set_yticklabels([f"$10^{{{t}}}$" for t in tick_locations])
    ax3.spines['polar'].set_visible(False)

    ax3.grid(True, linestyle='--', alpha=1.0)

    for i in range(len(allPows)):
        ax3.scatter(angles[i], logMags[i], color=cs[i], label=labels[i])

    totalPowerCalculated = powerLeft + powerRight + powerRoot
    powerDiff =  powerFull - totalPowerCalculated
    ax3.scatter(np.angle(powerDiff), np.log(np.abs(powerDiff)), color='k', label='Error', marker = '^')

    ax3.legend(loc='upper left')
    ax3.set_title('Power contributions')

    ax4.plot(rD['kVals'], np.abs(rD['discsRight'].real), label='|Re@disc|', color = cs[1])
    ax4.plot(rD['kVals'], np.abs(rD['discsRight'].imag), label='|Im@disc|', color = cs[1], linestyle = ':')
    ax4.set_yscale('log')
    ax4.legend()

    ax5.plot(rD['kVals'], np.abs(rD['discsLeft'].real), label='|Re@disc|', color = cs[0])
    ax5.plot(rD['kVals'], np.abs(rD['discsLeft'].imag), label='|Im@disc|', color = cs[0], linestyle = ':')
    ax5.set_yscale('log')
    ax5.legend()

    ax5.tick_params(axis='x', top=True, bottom=False, labeltop=True, labelbottom=False)
    ax4.set_xlabel('$q_y$')

    fig.suptitle(f'{getParamsString(*params)}')
    plt.tight_layout()
    return fig, rD