# -*- coding: utf-8 -*-
"""
============================================================
Particle Image Velocimetry (PIV) Code
Author: A. F. Forughi
Refactored Version with 600 DPI Export
============================================================
"""

# ==========================================================
# Libraries
# ==========================================================

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tqdm import tqdm
from numba import jit
from joblib import Parallel, delayed

# ==========================================================
# Create output directory
# ==========================================================

OUTPUT_DIR = "PIV_Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# Cross-Correlation Function
# ==========================================================

@jit(nopython=True)
def corr2(c1, c2):
    """
    Normalized cross-correlation between two windows.
    """

    c1 -= c1.mean()
    c2 -= c2.mean()

    denominator = (c1 * c1).sum() * (c2 * c2).sum()

    if denominator > 0.0:
        return (c1 * c2).sum() / np.sqrt(denominator)

    return -1.0


# ==========================================================
# Subpixel Peak Estimation
# ==========================================================

def subpix(R, axis):
    """
    Subpixel estimation using Gaussian/parabolic fit.
    """

    dum = np.floor(np.argmax(R) / R.shape[0])

    R_x = int(dum)
    R_y = int(np.argmax(R) - dum * R.shape[0])

    r = R[R_x, R_y]

    if np.abs(r - 1.0) < 0.01:
        return 0.0

    try:

        if axis == 'y':
            r_e = R[R_x + 1, R_y]
            r_w = R[R_x - 1, R_y]

        else:
            r_e = R[R_x, R_y + 1]
            r_w = R[R_x, R_y - 1]

        # Gaussian fit
        if r_e > 0.0 and r_w > 0.0 and r > 0.0:
            r_e = np.log(r_e)
            r_w = np.log(r_w)
            r   = np.log(r)

        denominator = 2.0 * (r_e + r_w - 2 * r)

        if denominator != 0.0:

            shift = (r_w - r_e) / denominator

            if np.abs(shift) < 1.0:
                return shift

        return 0.0

    except:
        return 0.0


# ==========================================================
# Vector Validation and Correction
# ==========================================================

def fixer(vecx, vecy, vec, rij, r_limit, i_fix):

    fluc = np.zeros(vec.shape)

    # ------------------------------------------------------
    # Compute normalized fluctuations
    # ------------------------------------------------------

    for j in range(1, vec.shape[1] - 1):

        for i in range(1, vec.shape[0] - 1):

            neigh_x = np.array([])
            neigh_y = np.array([])

            for ii in range(-1, 2):
                for jj in range(-1, 2):

                    if ii == 0 and jj == 0:
                        continue

                    neigh_x = np.append(neigh_x,
                                        vecx[i + ii, j + jj])

                    neigh_y = np.append(neigh_y,
                                        vecy[i + ii, j + jj])

            # Residuals
            res_x = neigh_x - np.median(neigh_x)
            res_y = neigh_y - np.median(neigh_y)

            # Normalized residuals
            res_s_x = np.abs(vecx[i, j] - np.median(neigh_x)) / \
                      (np.median(np.abs(res_x)) + 0.1)

            res_s_y = np.abs(vecy[i, j] - np.median(neigh_y)) / \
                      (np.median(np.abs(res_y)) + 0.1)

            fluc[i, j] = np.sqrt(res_s_x**2 + res_s_y**2)

    # ------------------------------------------------------
    # Iterative correction
    # ------------------------------------------------------

    for ii in range(i_fix):

        i_disorder = 0
        vec_diff = 0.0

        for j in range(1, vec.shape[1] - 1):

            for i in range(1, vec.shape[0] - 1):

                if fluc[i, j] > 2.0 or rij[i, j] < r_limit:

                    i_disorder += 1

                    # Bilinear interpolation fix
                    vecx[i, j] = 0.25 * (
                        vecx[i + 1, j] +
                        vecx[i - 1, j] +
                        vecx[i, j + 1] +
                        vecx[i, j - 1]
                    )

                    vecy[i, j] = 0.25 * (
                        vecy[i + 1, j] +
                        vecy[i - 1, j] +
                        vecy[i, j + 1] +
                        vecy[i, j - 1]
                    )

                    vec_diff += (
                        vec[i, j] -
                        np.sqrt(vecx[i, j]**2 + vecy[i, j]**2)
                    )**2

                    vec[i, j] = np.sqrt(
                        vecx[i, j]**2 + vecy[i, j]**2
                    )

        if i_disorder == 0 or vec.mean() == 0.0:
            break

        correction_residual = vec_diff / \
                              (i_disorder * np.abs(vec.mean()))

        if correction_residual < 1.0e-20:
            break

    return vecx, vecy, vec


# ==========================================================
# Load Images
# ==========================================================

img_1 = np.flip(cv2.imread('a1.png', 0), 0).astype('float32')
img_2 = np.flip(cv2.imread('a2.png', 0), 0).astype('float32')

# ==========================================================
# Parameters
# ==========================================================

i_fix   = 500
r_limit = 0.5

l_scale = 1.0
t_scale = 1.0

iw = 51
sw = 81

cores = -1

# ==========================================================
# Grid Preparation
# ==========================================================

ia, ja = img_1.shape

iw = int(2 * np.floor((iw + 1) / 2) - 1)
sw = int(2 * np.floor((sw + 1) / 2) - 1)

margin = int((sw - iw) / 2)

im = int(2 * np.floor((ia - 1 - iw) / (iw - 1)))
jm = int(2 * np.floor((ja - 1 - iw) / (iw - 1)))

# ==========================================================
# Storage Arrays
# ==========================================================

vecx = np.zeros((im, jm))
vecy = np.zeros((im, jm))
vec  = np.zeros((im, jm))
rij  = np.zeros((im, jm))

# ==========================================================
# PIV Search Function
# ==========================================================

def jay_walker(j):

    ivecx = np.zeros(im)
    ivecy = np.zeros(im)
    ivec  = np.zeros(im)
    irij  = np.zeros(im)

    j_d = int(j * (iw - 1) / 2)
    j_u = j_d + iw

    sw_d = max(0, j_d - margin)
    sw_u = min(ja - 1, j_u + margin)

    sw_d_diff = sw_d - (j_d - margin)

    for i in range(im):

        i_l = int(i * (iw - 1) / 2)
        i_r = i_l + iw

        sw_l = max(0, i_l - margin)
        sw_r = min(ia - 1, i_r + margin)

        sw_l_diff = sw_l - (i_l - margin)

        R = np.zeros((sw - iw + 1,
                      sw - iw + 1)) - 1

        c1 = np.array(
            img_1[i_l:i_l + iw,
                  j_d:j_d + iw]
        )

        for jj in range(sw_d, sw_u + 1 - iw):

            for ii in range(sw_l, sw_r + 1 - iw):

                c2 = np.array(
                    img_2[ii:ii + iw,
                          jj:jj + iw]
                )

                R[ii - sw_l,
                  jj - sw_d] = corr2(c1, c2)

        irij[i] = R.max()

        if irij[i] >= r_limit:

            dum = np.floor(np.argmax(R) / R.shape[0])

            ivecy[i] = dum - \
                       (margin - sw_l_diff) + \
                       subpix(R, 'y')

            ivecx[i] = np.argmax(R) - \
                       dum * R.shape[0] - \
                       (margin - sw_d_diff) + \
                       subpix(R, 'x')

            ivec[i] = np.sqrt(
                ivecx[i]**2 + ivecy[i]**2
            )

    return j, ivec, ivecx, ivecy, irij


# ==========================================================
# Parallel Reconstruction
# ==========================================================

reconst = Parallel(n_jobs=cores)(
    delayed(jay_walker)(j)
    for j in tqdm(range(jm))
)

for row in reconst:

    vec[:, row[0]]  = row[1]
    vecx[:, row[0]] = row[2]
    vecy[:, row[0]] = row[3]
    rij[:, row[0]]  = row[4]

# ==========================================================
# Post Processing
# ==========================================================

vecx, vecy, vec = fixer(
    vecx,
    vecy,
    vec,
    rij,
    r_limit,
    i_fix
)

# ==========================================================
# Scaling
# ==========================================================

X, Y = np.meshgrid(
    np.arange(0.5 * iw,
              0.5 * iw * (jm + 1),
              0.5 * iw),

    np.arange(0.5 * iw,
              0.5 * iw * (im + 1),
              0.5 * iw)
)

X *= l_scale
Y *= l_scale

vecx *= (l_scale / t_scale)
vecy *= (l_scale / t_scale)
vec  *= (l_scale / t_scale)

# ==========================================================
# Save Numerical Data
# ==========================================================

np.savez(
    os.path.join(OUTPUT_DIR, 'results.npz'),
    vecx=vecx,
    vecy=vecy,
    vec=vec,
    rij=rij
)

# ==========================================================
# Figure 1: Quiver Plot
# ==========================================================

fig, ax = plt.subplots(
    figsize=(8, 8 * ia / ja),
    dpi=600
)

plt.imshow(
    img_1,
    cmap='gray',
    vmin=0,
    vmax=255,
    origin='lower'
)

ax.quiver(
    X,
    Y,
    vecx,
    vecy,
    units='width',
    color='red'
)

plt.title('Velocity Vector Field')
plt.xlabel('X')
plt.ylabel('Y')

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, 'quiver_plot.png'),
    dpi=600,
    bbox_inches='tight'
)

plt.show()

# ==========================================================
# Figure 2: Correlation Coefficient
# ==========================================================

fig, ax = plt.subplots(
    figsize=(8, 8 * ia / ja),
    dpi=600
)

contour = plt.contourf(
    X[0],
    np.transpose(Y)[0],
    rij,
    cmap='jet',
    levels=np.arange(
        rij.min(),
        min(rij.max() + 0.1, 1.0),
        0.01
    )
)

plt.colorbar(contour, label='Correlation Coefficient R')

plt.title('Correlation Coefficient Field')
plt.xlabel('X')
plt.ylabel('Y')

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR,
                 'correlation_contour.png'),
    dpi=600,
    bbox_inches='tight'
)

plt.show()

# ==========================================================
# Figure 3: Streamline Plot
# ==========================================================

fig, ax = plt.subplots(
    figsize=(8, 8 * ia / ja),
    dpi=600
)

stream = plt.streamplot(
    X,
    Y,
    vecx,
    vecy,
    density=3,
    linewidth=0.8,
    color=vec
)

plt.colorbar(stream.lines, label='Velocity Magnitude')

plt.title('Velocity Streamlines')
plt.xlabel('X')
plt.ylabel('Y')

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR,
                 'streamplot_velocity.png'),
    dpi=600,
    bbox_inches='tight'
)

plt.show()

# ==========================================================
# End of Program
# ==========================================================

print("\n================================================")
print("PIV analysis completed successfully.")
print(f"Results saved in folder: {OUTPUT_DIR}")
print("================================================\n")
