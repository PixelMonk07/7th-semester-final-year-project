
import numpy as np
import scipy
import matplotlib
import pandas as pd
import streamlit as st
import plotly

print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Pandas:", pd.__version__)

# Test FFT and IFFT
signal = np.array([1, 2, 3, 4])
frequency = np.fft.fft(signal)
recovered = np.fft.ifft(frequency)

print("Original signal:", signal)
print("Recovered signal:", np.round(recovered.real, 2))

print("All installations successful!")