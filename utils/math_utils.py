import numpy as np

def normalize(signal, range = (0,1)):
    if np.all(signal == 0):
        return signal
    return (signal - np.nanmin(signal, axis = -1, keepdims = True)) / (np.nanmax(signal, axis = -1, keepdims = True) - np.nanmin(signal, axis = -1, keepdims = True)) * (range[1] - range[0]) + range[0]
