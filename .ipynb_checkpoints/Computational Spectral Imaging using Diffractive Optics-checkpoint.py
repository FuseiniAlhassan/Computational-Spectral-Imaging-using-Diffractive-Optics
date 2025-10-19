"""
This notebook implements two reconstruction approaches to recover a multispectral
image cube from a single broadband sensor measurement produced by a wavelength-
dependent diffractive optical element (DOE).

Two methods are included:
  A) Physics-based inversion (regularized least-squares / Tikhonov)
  B) Data-driven reconstruction (shallow CNN spectral unmixing)

Design choices for CPU stability:
 - Spatial grid N=64
 - Number of spectral bands: 7 (450 nm to 650 nm)
 - Use CIFAR-10 RGB images resized to N x N as ground truth
 - Precompute transfer functions per wavelength

Outputs saved to ./results:
 - true spectral slices and reconstructions
 - animations of spectral cubes
 - loss curves and model weights

Run locally in Jupyter (CPU)."""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
from matplotlib import animation

# ----------------------------
# 0. Settings
# ----------------------------
os.makedirs('results', exist_ok=True)
device = torch.device('cpu')

N = 64  # spatial grid
physical_size = 2e-3
dx = physical_size / N

# Spectral sampling
num_bands = 7
wavelengths = np.linspace(450e-9, 650e-9, num_bands)

# Propagation distance and DOE parameters
z = 5e-3

# Training params for CNN
batch_size = 16
epochs = 8
lr = 1e-3

# ----------------------------
# 1. Dataset: CIFAR-10 RGB -> resize to N x N
# ----------------------------
transform = T.Compose([
    T.Resize((N, N)),
    T.ToTensor(),
])
train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
val_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
train_subset = torch.utils.data.Subset(train_set, list(range(0, 1000)))
val_subset = torch.utils.data.Subset(val_set, list(range(0, 200)))
train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

# ----------------------------
# 2. Forward model: DOE + angular spectrum per band
# ----------------------------
# DOE: wavelength-dependent phase phi(x,y,lambda) = base_phase(x,y) * (lambda0 / lambda)
# amplitude assumed 1 for simplicity

# Spatial grid
x = np.linspace(-physical_size/2, physical_size/2, N)
X, Y = np.meshgrid(x, x, indexing='ij')

# base phase pattern (random smooth surface) -> will scale with wavelength
rng = np.random.RandomState(42)
base_phase = rng.randn(N, N).astype(np.float32)
# smooth base phase via low-pass (fft filter)
kx = np.fft.fftfreq(N)
KX, KY = np.meshgrid(kx, kx, indexing='ij')
filter_mask = np.exp(- (KX**2 + KY**2) * 10.0)
base_phase = np.real(np.fft.ifft2(np.fft.fft2(base_phase) * filter_mask))
base_phase = (base_phase - base_phase.mean())

# Precompute transfer functions
fx = np.fft.fftfreq(N, d=dx)
FX, FY = np.meshgrid(fx, fx, indexing='ij')
transfer_funcs = {}
for wl in wavelengths:
    k = 2 * np.pi / wl
    term = np.maximum(0.0, 1 - (wl * FX)**2 - (wl * FY)**2)
    H = np.exp(1j * k * z * np.sqrt(term))
    transfer_funcs[wl] = H


def propagate_field(field_complex, H):
    U = np.fft.fft2(field_complex)
    U = U * H
    u_out = np.fft.ifft2(U)
    return u_out


def forward_measurement_rgb(image_rgb):
    # image_rgb: (3, N, N) float [0,1]
    # Convert to spectral cube by simple linear mapping of RGB to bands (for demo)
    # Here we distribute RGB channels across spectral bands with weights
    B = np.zeros((num_bands, N, N), dtype=np.float32)
    # simple mapping: red -> long wavelengths end, blue -> short
    for i, wl in enumerate(wavelengths):
        weight_r = max(0, 1 - abs((wl - 650e-9) / (200e-9)))
        weight_g = max(0, 1 - abs((wl - 550e-9) / (200e-9)))
        weight_b = max(0, 1 - abs((wl - 450e-9) / (200e-9)))
        B[i] = (weight_r * image_rgb[0] + weight_g * image_rgb[1] + weight_b * image_rgb[2])
    # now apply DOE phase per band and propagate, sum intensities
    sensor = np.zeros((N, N), dtype=np.float32)
    for i, wl in enumerate(wavelengths):
        phi = base_phase * (wavelengths[3] / wl)  # scale base phase (lambda0 middle band)
        mask = np.exp(1j * phi)
        amp = np.sqrt(np.clip(B[i], 0, 1))
        field = amp * mask
        out = propagate_field(field, transfer_funcs[wl])
        sensor += np.abs(out)**2
    sensor = sensor / (sensor.max() + 1e-12)
    return sensor, B

# Quick test on one image (save a sample)
sample_img, _ = val_set[0]
sample_img_np = sample_img.numpy()
sensor_sample, B_sample = forward_measurement_rgb(sample_img_np)
plt.imsave('results/sample_sensor.png', sensor_sample, cmap='inferno')
for i in range(num_bands):
    plt.imsave(f'results/sample_band_{i+1}.png', B_sample[i], cmap='gray')

# ----------------------------
# 3. Physics-based inversion (Tikhonov)
# ----------------------------
# We linearize measurement as: y = sum_i |A_i x_i|^2 (nonlinear). For demo, we approximate
# intensity as linear in spectral channels by using small-phase approx or amplitude-based model.
# Here we build a simple linear forward matrix for amplitude transfer (approximation):

print('Building linear forward operator (approx.)...')
# For each band, compute linear mapping matrix from image pixels to sensor pixels
# This matrix will be large (N^2 x N^2); for CPU demo we implement matrix-free CG solver using operators

# Precompute PSF for a point source at each band (impulse response)
psfs = []
for i, wl in enumerate(wavelengths):
    impulse = np.zeros((N, N), dtype=np.float32)
    impulse[N//2, N//2] = 1.0
    phi = base_phase * (wavelengths[3] / wl)
    mask = np.exp(1j * phi)
    field = np.sqrt(impulse) * mask
    out = propagate_field(field, transfer_funcs[wl])
    psf = np.abs(out)**2
    psfs.append(psf)
psfs = np.stack(psfs)  # (num_bands, N, N)
np.save('results/psfs.npy', psfs)

# Define linear operator: given spectral cube X (num_bands x N x N), y = sum_i conv(psf_i, X_i)
import scipy.signal as signal
from scipy.sparse.linalg import LinearOperator, gmres

def linear_forward(X_cube):
    # Initialize y as complex to allow summation of complex convolution results
    y_complex = np.zeros((N, N), dtype=np.complex128)
    for i in range(num_bands):
        # Ensure convolution is performed with complex numbers if necessary
        y_complex += signal.fftconvolve(X_cube[i].astype(np.complex128), psfs[i].astype(np.complex128), mode='same')
    # Return the real part as the sensor measurement is intensity (real)
    return np.real(y_complex)

# Inversion via Tikhonov: solve min ||A x - y||^2 + alpha ||x||^2 via conjugate gradient in matrix-free form
# from scipy.sparse.linalg import cg

def tikhonov_inversion(y, alpha=1e-2, maxiter=50):
    # Flattened variables: size M = num_bands*N*N
    M = num_bands * N * N
    def A_op_matvec(v):
        v = v.astype(np.complex128) # Explicitly cast input vector to complex
        V = v.reshape((num_bands, N, N))
        Av = linear_forward(V)
        # compute adjoint: for convolution, adjoint is convolution with flipped psf
        # here compute A^T A v + alpha v as matvec
        AtAv = np.zeros_like(V, dtype=np.complex128) # Ensure AtAv is complex
        # A^T y corresponds to convolution with flipped and conjugated PSF
        for i in range(num_bands):
            # Convolve with flipped and conjugated PSF
            conv = signal.fftconvolve(Av.astype(np.complex128), np.conj(psfs[i][::-1, ::-1]).astype(np.complex128), mode='same')
            AtAv[i] = conv
        return (AtAv.flatten() + alpha * v)

    # Wrap the matvec function in a LinearOperator, specify dtype
    A_linear_operator = LinearOperator((M, M), matvec=A_op_matvec, dtype=np.complex128)

    # b = A^T y. Ensure b is complex if A_op_matvec produces complex results
    b = np.zeros((num_bands, N, N), dtype=np.complex128)
    for i in range(num_bands):
        # Convolve with flipped and conjugated PSF for A^T operation
        b[i] = signal.fftconvolve(y.astype(np.complex128), np.conj(psfs[i][::-1, ::-1]).astype(np.complex128), mode='same')
    b = b.flatten()

    # Use gmres for complex linear systems
    x, info = gmres(A_linear_operator, b, maxiter=maxiter)
    # The solution x will be complex, take the real part as intensity should be real
    X_cube = np.real(x.reshape((num_bands, N, N)))
    return X_cube

# Test physics inversion on sample sensor
X_rec = tikhonov_inversion(sensor_sample, alpha=1e-2, maxiter=30)
for i in range(num_bands):
    plt.imsave(f'results/tikhonov_rec_band_{i+1}.png', np.clip(X_rec[i],0,1), cmap='gray')

# ----------------------------
# 4. Neural Reconstruction (Shallow CNN)
# ----------------------------
# Model maps single-channel sensor -> num_bands-channel spectral cube
class ReconNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=num_bands, base=32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, base, 3, padding=1)
        self.conv2 = nn.Conv2d(base, base, 3, padding=1)
        self.conv3 = nn.Conv2d(base, base, 3, padding=1)
        self.conv4 = nn.Conv2d(base, out_ch, 1)
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = torch.sigmoid(self.conv4(x))
        return x

model = ReconNet().to(device)
opt = torch.optim.Adam(model.parameters(), lr=lr)
criterion = nn.MSELoss()

# Prepare simple training loop: create synthetic training pairs on the fly
print('Training neural reconstructor...')
for epoch in range(6):
    model.train()
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/6')
    for imgs, _ in pbar:
        # imgs: (B,3,N,N) in [0,1]
        imgs = imgs.numpy()
        B = imgs.shape[0]
        sensors = []
        cubes = []
        for b in range(B):
            sensor, cube = forward_measurement_rgb(imgs[b])
            sensors.append(sensor)
            cubes.append(cube)
        sensors = np.stack(sensors)[:, None, :, :].astype(np.float32)
        cubes = np.stack(cubes).astype(np.float32)
        inp = torch.from_numpy(sensors).to(device)
        tgt = torch.from_numpy(cubes).to(device)
        pred = model(inp)
        loss = criterion(pred, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        pbar.set_postfix({'loss': loss.item()})
    # save epoch example
    with torch.no_grad():
        imgs_val = []
        for i in range(4):
            img, _ = val_set[i]
            imgs_val.append(img.numpy())
        sensors_val = []
        cubes_val = []
        for b in range(4):
            s, c = forward_measurement_rgb(imgs_val[b])
            sensors_val.append(s)
            cubes_val.append(c)
        inp = torch.from_numpy(np.stack(sensors_val))[:,None,:,:].float()
        pred = model(inp).cpu().numpy()
        # save comparison grid
        fig, axes = plt.subplots(3, num_bands, figsize=(num_bands*1.5, 4))
        for i in range(num_bands):
            axes[0,i].imshow(cubes_val[0][i], cmap='gray')
            axes[0,i].axis('off')
            axes[1,i].imshow(pred[0,i], cmap='gray')
            axes[1,i].axis('off')
            axes[2,i].imshow(cubes_val[1][i], cmap='gray')
            axes[2,i].axis('off')
        plt.suptitle(f'Neural Reconstructions Epoch {epoch+1}')
        plt.tight_layout()
        plt.savefig(f'results/neural_epoch_{epoch+1}.png', dpi=200)
        plt.close()

# save model
torch.save(model.state_dict(), 'results/reconnet_multiband.pth')
print('Neural reconstructor saved to results/reconnet_multiband.pth')

# ----------------------------
# 5. Create animations of true vs reconstructed cubes
# ----------------------------
# Using last validation examples
with torch.no_grad():
    inp = torch.from_numpy(np.stack(sensors_val))[:,None,:,:].float()
    pred = model(inp).cpu().numpy()

# True cube (first sample) and neural pred
true_cube = cubes_val[0]
neural_cube = pred[0]

# Save GIFs of spectral slices
fig = plt.figure(figsize=(6,2))
ims = []
for i in range(num_bands):
    im = plt.imshow(true_cube[i], animated=True, cmap='gray')
    plt.axis('off')
    ims.append([im])
ani = animation.ArtistAnimation(fig, ims, interval=400, blit=True)
ani.save('results/true_cube.gif', writer='pillow')
plt.close()

fig = plt.figure(figsize=(6,2))
ims = []
for i in range(num_bands):
    im = plt.imshow(neural_cube[i], animated=True, cmap='gray')
    plt.axis('off')
    ims.append([im])
ani = animation.ArtistAnimation(fig, ims, interval=400, blit=True)
ani.save('results/neural_cube.gif', writer='pillow')
plt.close()

print('Saved spectral cube GIFs and band comparison images in ./result')