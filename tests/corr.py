import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate

from fishTools.fit import complexExpSum, formEquation, fitZeroesFast, getFit, processParameters

def slicer(axes, inds):
    """Renvie un objet de slicing pour les arrays numpy qui peut Ãªtre rÃ©utilisÃ© plusieurs fois

    Args:
        axes (tuple): Tuple d'entiers donnant les axes sur lesquels rÃ©aliser le slice
        inds (tuple): tuple d'indices de slicing. Pour chaque axe on peut rÃ©cupÃ©rer un seul Ã©lÃ©ment, ou prendre un slice

    Returns:
        tuple: Objet de slicing pour slicer un numpy array
    """
    if not hasattr(axes, '__iter__') :
        axes = [axes]
        inds = [inds]
    s = [slice(None)] * (max(axes) + 1) + [Ellipsis] + [slice(None)] * -min(axes)
    for axis,ind in zip(axes,inds) :
        s[axis] = slice(*ind) if isinstance(ind, tuple) else ind
    return tuple(s)

def autocorrelation(x, size=None, axis=-1): #this is gaspard/s code
    #Calculates the autocorrelation of the array x along the axis axis and on a window of size size

    #Determining the calculation window size
    n = x.shape[axis]
    if size == None:
        size = n
    if size > n:
        raise ValueError(f"Specified size ({size}) to compute autocorrelation is greater than the array size over the specfied axis ({n}) ")
    shape = list(x.shape)
    shape[axis] = size
    res = np.empty(shape, dtype=x.dtype)

    x_star = x.conj()
    for i in range(size):
        res[slicer(axis,i)] = np.mean((x_star * np.roll(x,i, axis=axis))[slicer(axis,(i,None))], axis=axis) #calcul de l'autocorrÃ©lation pour un point
    return res

def normalizedTimeCorrelation(x):
    """
    Compute the time-correlation array <x(t)x(t+T)> for a time series x.

    Parameters:
        x (numpy.ndarray): The input time series.

    Returns:
        numpy.ndarray: The time-correlation array as a function of lag T.
    """
    n = len(x)
    #x = x - np.mean(x)       # Demean the time series
    correlation = correlate(x, x, mode = 'full', method = 'fft')
    normalizer = np.arange(n, 0, -1)  # Generates [n, n-1, ..., 1], this is required because of scipy's generated fft.
    #return correlation[n-1:]
    return correlation[n-1:]/normalizer #Returns only non-negative lags.

def normalizedTimeCorrelation2(x):
    """
    Compute the time-correlation array <x(t)x(t+T)> for a time series x.

    Parameters:
        x (numpy.ndarray): The input time series.

    Returns:
        numpy.ndarray: The time-correlation array as a function of lag T.
    """
    n = int(len(x)/2)
    #x = x - np.mean(x)       # Demean the time series
    correlation = correlate(x, x, mode = 'same', method = 'fft')
    normalizer = np.arange(n, 0, -1)  # Generates [n, n-1, ..., 1], this is required because of scipy's generated fft.
    #return correlation[n-1:]
    return correlation[n:] #Returns only non-negative lags.

# Compute autocorrelation function
def npautocorrelation(signal, max_lag):
    signal = signal - np.mean(signal)  # Remove mean
    result = np.correlate(signal, signal, mode='full')
    mid = len(result) // 2
    result = result[mid:mid + max_lag]  # Extract positive lags
    return result / result[0]  # Normalize by zero-lag value

def theoretical_autocorrelation(T, gamma, omega_0, sigma):
    if omega_0**2 > gamma**2:
        omega_d = np.sqrt(omega_0**2 - gamma**2)
        return np.exp(-gamma * T) * np.cos(omega_d * T)
    else:
        omega_od = np.sqrt(gamma**2 - omega_0**2)
        lambda1 = -gamma + omega_od
        lambda2 = -gamma - omega_od
        return 0.5 * np.exp(lambda1 * T) + 0.5 * np.exp(lambda2 * T)
    #return (sigma**2 / (2 * gamma * omega_d)) * np.exp(-gamma * T) * np.cos(omega_d * T)

# Parameters
dt = 0.005  # Time step
T_total = 500  # Total simulation time
gamma = 0.5  # Damping coefficient
#gamma = 1.5  # Damping coefficient
omega_0 = 1.0  # Natural frequency
sigma = 1.0  # Noise strength

# Derived parameters
num_steps = int(T_total / dt)
times = np.arange(0, T_total, dt)

num_realizations = 50  # Number of independent runs for ensemble averaging
max_lag = int(20 / dt)  # Compute up to lag 10
# Initialize arrays
x = np.zeros(num_steps*num_realizations)
v = np.zeros(num_steps*num_realizations)


# Simulate stochastic differential equation
np.random.seed(42)
for i in range(1, num_steps):
    noise = np.sqrt(2 * gamma * sigma**2 * dt) * np.random.randn()
    v[i] = v[i-1] + dt * (-2*gamma * v[i-1] - omega_0**2 * x[i-1]) + noise
    x[i] = x[i-1] + dt * v[i]
print("Done computing")

corrMine = normalizedTimeCorrelation(x)[:max_lag]
corrMine = corrMine/corrMine[0]

# Initialize arrays
x_ensemble = np.zeros((num_realizations, num_steps))
for j in range(num_realizations):
    x = np.zeros(num_steps)
    v = np.zeros(num_steps)
    if j%5 == 0:
        print(j)
    for i in range(1, num_steps):
        noise = np.sqrt(2 * gamma * sigma**2 * dt) * np.random.randn()
        v[i] = v[i-1] + dt * (-2*gamma * v[i-1] - omega_0**2 * x[i-1]) + noise
        x[i] = x[i-1] + dt * v[i]
    x_ensemble[j, :] = x



corr_avg = np.mean([autocorrelation(x_ensemble[j, :], max_lag) for j in range(num_realizations)], axis=0)
corr_avg = corr_avg/corr_avg[0]
#corr = npautocorrelation(x, max_lag)


#corrGaspard =autocorrelation(x)
#corrGaspard = corrGaspard[:max_lag]
# Theoretical autocorrelation function

lags = np.arange(0, max_lag * dt, dt)
theoretical_corr = theoretical_autocorrelation(lags, gamma, omega_0, sigma)

(complexExpFit, errorsFit, fittedTime, fitter, eqn) = getFit(lags, corr_avg, 2, 9000)
# Plot results
fig, axs = plt.subplots(2, 1, figsize=(18, 12))
axs[0].plot(lags, theoretical_corr, label='Theoretical Autocorrelation', linestyle='-')
axs[0].plot(lags, corr_avg, label='Numpy average Autocorrelation', linestyle='--')
#axs[0].plot(lags, corr, label='Numpy Autocorrelation', linestyle='--')
axs[0].plot(lags, corrMine, label='My Autocorrelation', linestyle=':')
#axs[0].plot(lags, corrGaspard, label='Gaspards Autocorrelation', linestyle='-.')

axs[0].plot(lags, fitter.real, linestyle='-.')
axs[0].set_xlabel('Lag T')
axs[0].set_ylabel('Correlation')
axs[0].set_title(rf'Autocorrelation of Damped Oscillator Position fitted with {eqn}')
axs[0].legend()
axs[0].grid()

axs[1].plot(times[:int(50 / dt)], x[:int(50 / dt)])
plt.show()
