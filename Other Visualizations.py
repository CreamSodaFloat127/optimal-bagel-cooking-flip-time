# Other Visualizations

"""Heat equation on a torus. This is to model the heating of a bagel, so that we can see
    what the optimal flip time for a bagel should be in the toaster."""

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib import cm

# Initializes Spacial Variables

N = 64

x_start = -10.0
x_end = 10.0
y_start = x_start
y_end = x_end
delta = (x_end - x_start)/N

# Toaster Heat Function Parameters

toaster_heat = 20.0
cook_time = 20.0
rest_time = 5.0

# Time Parameters

t_start = 0.0
t_end = cook_time + rest_time
delta_t = 1/8
t_span = [t_start, t_end]
t_eval = np.arange(t_start, t_end + delta_t, delta_t)
delta_t = t_eval[1] - t_eval[0]


# Heat Equation Diffusion Constant

c = 1.0

# Partial Derivative Matrices from Central Difference

# Matrix A - Laplacian matrix

main_diag = -4*np.ones(N**2)

A_D = sp.spdiags(data = [main_diag], diags = 0, m = N**2, n = N**2)

boundary_diag_y_lower = np.zeros(N)
boundary_diag_y_lower[0] = 1
boundary_diag_y_lower = np.concatenate([boundary_diag_y_lower]*N)

boundary_diag_y_upper = np.zeros(N)
boundary_diag_y_upper[-1] = 1
boundary_diag_y_upper = np.concatenate([boundary_diag_y_upper]*N)

upper_first_diag = np.ones(N**2)
lower_first_diag = np.ones(N**2)

for i in range(N):
    upper_first_diag[N*i] = 0.0

for i in range(N):
    lower_first_diag[N*i - 1] = 0.0

data_y = np.array([upper_first_diag, lower_first_diag, boundary_diag_y_upper, boundary_diag_y_lower])

A_y = sp.spdiags(data = data_y, diags = [1, -1, N-1, -(N-1)], m = N**2, n = N**2)

data_x = np.ones((4, N**2))

A_x = sp.spdiags(data = data_x, diags = [N, -N, N**2 - N, -(N**2 - N)], m = N**2, n = N**2)

A = A_D + A_x + A_y

A = (1/(delta**2))*A

# Toaster Heat Function

def f(X, Y, t, flip_time):
    conditions = [
        (Y == 5) & (t <= flip_time),
        (Y == -5) & (t >= flip_time) & (t <= cook_time)
    ]
    choices = [
        toaster_heat,
        toaster_heat
    ]
        
    return np.select(conditions, choices, default=0)

# Matrix for Backward Euler

M = sp.spdiags(data = [np.ones(N**2)], diags = [0]) - (c*delta_t)*A

M_csc = M.tocsc()

solver = sp.linalg.factorized(M_csc)

# Initial Conditions

def initial_u(X, Y):
    return np.zeros_like(X)

u0 = np.zeros(N**2)

x = np.arange(x_start, x_end, delta)
y = np.arange(y_start, y_end, delta)

X_flat, Y_flat = np.meshgrid(x,y)

u0_matrix = initial_u(X_flat, Y_flat)

u0 = u0_matrix.flatten(order = 'F')


# 3D z = u(x,y) Heat Contour Plotter in Time
def plot_contour_in_time():
    flip_time = 14.0 # Set to desired flip_time

    sol = np.zeros((N**2, len(t_eval)))
    sol[:, 0] = u0

    for j in range(len(t_eval) - 1):
        f_vec = f(X_flat, Y_flat, delta_t*j, flip_time).flatten(order = 'F')
        b_j = sol[:, j] + delta_t*f_vec
        sol[:, j+1] = solver(b_j)

    plt.ion()

    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection='3d')

    for i in range(0, len(t_eval), 2):
        u = sol[:, i]

        X, Y = np.meshgrid(x, y)
        Z = np.flipud(np.reshape(u, (N, N), order='F'))

        ax.clear()  # Clear previous frame
        ax.plot_surface(X, Y, Z, cmap = 'coolwarm', vmin = 0, vmax = 10)

        ax.set_title(f'3D Plot (t = {t_eval[i]:.3f})')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        ax.set_zlim(0, 20)

        plt.pause(0.01)   # brief pause lets GUI update

    plt.ioff()  # (optional) turn off interactive mode at end
    
# 2D Heat Map Plotter Top Down on Square in Time

def plot_square_in_time():
    flip_time = 14.0 # Set to desired flip_time

    plt.ion()

    fig, ax = plt.subplots(figsize=(10, 8))

    # sol_Fourier.y = np.fliplr(sol_Fourier.y) If used iterates backwards in time

    sol = np.zeros((N**2, len(t_eval)))
    sol[:, 0] = u0

    for j in range(len(t_eval) - 1):
        f_vec = f(X_flat, Y_flat, delta_t*j, flip_time).flatten(order = 'F')
        b_j = sol[:, j] + delta_t*f_vec
        sol[:, j+1] = solver(b_j)

    for i in range(0, len(sol.T), 2):
        psi = sol[:, i]

        X, Y = np.meshgrid(x, y)
        Z = np.reshape(psi, (N, N), order = 'F')

        ax.clear()  # Clear previous frame
        plt.imshow(Z, origin = 'lower', cmap='coolwarm', vmin=0, vmax=10)

        ax.set_title(f'2D Plot (t = {t_eval[i]:.3f})')
        ax.set_xlabel('x')
        ax.set_ylabel('y')

        plt.pause(0.01)   # brief pause lets GUI update

    plt.ioff()  # (optional) turn off interactive mode at end
    plt.show()

