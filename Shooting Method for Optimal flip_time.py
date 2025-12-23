# Shooting Method for Optimal Flip Time

"""Heat equation on a torus. This is to model the heating of a bagel, so that we can see
    what the optimal flip time for a bagel should be in the toaster."""

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.animation import FuncAnimation, PillowWriter

# Initializing Variables

N = 64

x_start = -10.0
x_end = 10.0
y_start = x_start
y_end = x_end
delta = (x_end - x_start)/N

t_start = 0.0
t_end = 25.0
delta_t = (1/2)**8
t_span = [t_start, t_end]
t_eval = np.arange(t_start, t_end + delta_t, delta_t)
delta_t = t_eval[1] - t_eval[0]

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

toaster_heat = 20.0
cook_time = 20.0

def f(X, Y, t, flip_time):
    conditions = [
        (Y == 5) & (t <= flip_time),
        (Y == -5) & (t > flip_time) & (t <= cook_time)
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

# Shooting Method for flip_time

flip_time = 10.0 # guess for optimal_flip_time

flip_time_step_size = 1.0 # time step size for shooting method
previous_flip_time = flip_time - flip_time_step_size # Flip time one step in the past of shooting. Needed for parabola-ish shape.

# Calculate variance at flip_time step one flip_time_step before the initial flip_time guess

sol = np.zeros((N**2, len(t_eval)))
sol[:, 0] = u0

for j in range(len(t_eval) - 1):
    f_vec = f(X_flat, Y_flat, delta_t*j, previous_flip_time).flatten(order = 'F') # previous_flip_time
    b_j = sol[:, j] + delta_t*f_vec
    sol[:, j+1] = solver(b_j)

final_u_vec = sol[:, -1]
final_u_matrix = final_u_vec.reshape((N,N), order = 'F')
circle_slice_at_x = final_u_matrix[:, 0] # Taking slice at fixed x value to calculate variance; symmetry of f implies all x slices identical

variance_at_previous_flip_time = np.var(circle_slice_at_x)


# Shooting Method for optimal_flip_time

TOL = (1/2)**8 # Tolerance for flip_time in Shooting Method
shooting_attempts = 1000 # Number of times that we shoot for the answer before we give up. Make large to guarantee tolerance satisfied
booleanSatisfiedTolerance = False # Used to generate response that we either did or did not satisfy tolerance after shooting

for i in range(shooting_attempts):
    # Solve PDE at flip_time
    sol = np.zeros((N**2, len(t_eval)))
    sol[:, 0] = u0

    for j in range(len(t_eval) - 1):
        f_vec = f(X_flat, Y_flat, delta_t*j, flip_time).flatten(order = 'F')
        b_j = sol[:, j] + delta_t*f_vec
        sol[:, j+1] = solver(b_j)

    # Calculate Variance at flip_time

    final_u_vec = sol[:, -1]
    final_u_matrix = final_u_vec.reshape((N,N), order = 'F')
    circle_slice_at_x = final_u_matrix[:, 0] # Taking slice at fixed x value to calculate variance; symmetry of f implies all x slices identical

    variance_at_flip_time = np.var(circle_slice_at_x)

    # Check if increasing or decreasing and turn around if and only if non-decreasing

    if (variance_at_flip_time - variance_at_previous_flip_time < 0):
        pass
    else:
        # Check if 2*flip_time_step_size <= TOL. Implies that absolute difference of optimal_flip_time guess and theoretical <= TOL.
        if (2*np.abs(flip_time_step_size) <= TOL):
            booleanSatisfiedTolerance = True # We satisfied tolerance!
            break
        # We check before updating step size as otherwise would have to check 4*flip_time_step_size <= TOL.
        flip_time_step_size = -flip_time_step_size/2

    
    # Update variance at previous flip_time and previous flip_time to new variance_at_flip_time and new flip_time
    variance_at_previous_flip_time = variance_at_flip_time
    previous_flip_time = flip_time

    # Step/Shoot in the direction towards minimization
    flip_time += flip_time_step_size

optimal_flip_time = flip_time # Set optimal_flip_time to value obtained from shooting method

# Check if we satisfied tolerance and print appropriate response and value obtained from shooting method
if (booleanSatisfiedTolerance):
    print('Satisfied Tolerance')
    print('Optimal Flip Time Within Tolerance: ', optimal_flip_time)
else:
    print('Not Guaranteed to Satify Tolerance')
    print('Optimal Flip Time NOT Necessarily Within Tolerance: ', optimal_flip_time)


# Torus Plotter in Time with Top and Bottom of Bagel

"""
flip_time = optimal_flip_time

sol = np.zeros((N**2, len(t_eval)))

sol[:, 0] = u0

for j in range(len(t_eval) - 1):
    f_vec = f(X_flat, Y_flat, delta_t*j, flip_time).flatten(order = 'F')
    b_j = sol[:, j] + delta_t*f_vec
    sol[:, j+1] = solver(b_j)

#  Function to connect boundary of square on bagel so that there is no gap
def wrap_data(grid_2d):
    
    # Appends the first column to the right and the first row to the bottom.
    # Input: (N, N) array
    # Output: (N+1, N+1) array
    
    # 1. Append the first column to the end (wraps phi)
    wrapped_col = np.hstack([grid_2d, grid_2d[:, 0:1]])
    
    # 2. Append the first row to the bottom (wraps theta)
    # Note: We must append the row from the *already column-wrapped* array
    # to ensure the corner (N+1, N+1) is filled.
    wrapped_all = np.vstack([wrapped_col, wrapped_col[0:1, :]])
    
    return wrapped_all

# Torus Geometry Parameters
R_major = 5.0  # Distance from center of hole to center of tube
r_minor = 2.0  # Radius of the tube itself

# Map grid (x, y) -> Angles (theta, phi)
theta = 2 * np.pi * (X_flat - x_start) / (x_end - x_start)
phi = 2 * np.pi * (Y_flat - y_start) / (y_end - y_start)

# --- 1. PRE-CALCULATE GEOMETRY FOR BOTH PLOTS ---

# Common Theta grid
theta_grid = np.reshape(theta, (N, N), order='F')

# --- LEFT PLOT GEOMETRY (Modified with flipud) ---
phi_grid_left = np.flipud(np.reshape(phi, (N, N), order='F'))

X_left = (R_major + r_minor * np.cos(phi_grid_left)) * np.cos(theta_grid)
Y_left = (R_major + r_minor * np.cos(phi_grid_left)) * np.sin(theta_grid)
Z_left = r_minor * np.sin(phi_grid_left)

X_L_wrapped = wrap_data(X_left)
Y_L_wrapped = wrap_data(Y_left)
Z_L_wrapped = wrap_data(Z_left)

# --- RIGHT PLOT GEOMETRY (Standard) ---
phi_grid_right = np.reshape(phi, (N, N), order='F')

X_right = (R_major + r_minor * np.cos(phi_grid_right)) * np.cos(theta_grid)
Y_right = (R_major + r_minor * np.cos(phi_grid_right)) * np.sin(theta_grid)
Z_right = r_minor * np.sin(phi_grid_right)

X_R_wrapped = wrap_data(X_right)
Y_R_wrapped = wrap_data(Y_right)
Z_R_wrapped = wrap_data(Z_right)


# --- 2. PLOTTING LOOP ---
plt.ion()
# Make figure wider to accommodate two plots
fig = plt.figure(figsize=(16, 8)) 

# Create two subplots
ax1 = fig.add_subplot(1, 2, 1, projection='3d') # Left
ax2 = fig.add_subplot(1, 2, 2, projection='3d') # Right

norm = plt.Normalize(vmin=0, vmax=10)

# Pre-define view limits
lim = R_major + r_minor + 1

for i in range(0, len(t_eval), int(1 // delta_t)):
    u = sol[:, i]
    
    # Reshape u to match the grid (N x N)
    u_grid = np.reshape(u, (N, N), order='F')
    
    # Wrap the heat data
    u_wrapped = wrap_data(u_grid)
    
    # Map heat values to RGBA colors
    heatmap_colors = cm.coolwarm(norm(u_wrapped))

    # --- PLOT LEFT (Top of Torus / Flipped Phi) ---
    ax1.clear()
    ax1.plot_surface(X_L_wrapped, Y_L_wrapped, Z_L_wrapped, 
                     facecolors=heatmap_colors, 
                     rstride=1, cstride=1, 
                     shade=True)
    
    ax1.set_title("Top of Bagel")
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_zlim(-lim/2, lim/2)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_zticks([])

    # --- PLOT RIGHT (Bottom of Torus / Standard Phi) ---
    ax2.clear()
    ax2.plot_surface(X_R_wrapped, Y_R_wrapped, Z_R_wrapped, 
                     facecolors=heatmap_colors, 
                     rstride=1, cstride=1, 
                     shade=True)
    
    ax2.set_title("Bottom of Bagel")
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_zlim(-lim/2, lim/2)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_zticks([])
    
    # Main title for time
    plt.suptitle(f'Time: {t_eval[i]:.3f}')

    plt.pause(0.01)

plt.ioff()
plt.show()
"""


# Torus GIF Creator to Visualize Heating

"""
flip_time = optimal_flip_time # Set to desired flip_time

sol = np.zeros((N**2, len(t_eval)))

sol[:, 0] = u0

for j in range(len(t_eval) - 1):
    f_vec = f(X_flat, Y_flat, delta_t*j, flip_time).flatten(order = 'F')
    b_j = sol[:, j] + delta_t*f_vec
    sol[:, j+1] = solver(b_j)

#  Function to connect boundary of square on bagel so that there is no gap
def wrap_data(grid_2d):
    
    # Appends the first column to the right and the first row to the bottom.
    # Input: (N, N) array
    # Output: (N+1, N+1) array
    
    # 1. Append the first column to the end (wraps phi)
    wrapped_col = np.hstack([grid_2d, grid_2d[:, 0:1]])
    
    # 2. Append the first row to the bottom (wraps theta)
    # Note: We must append the row from the *already column-wrapped* array
    # to ensure the corner (N+1, N+1) is filled.
    wrapped_all = np.vstack([wrapped_col, wrapped_col[0:1, :]])
    
    return wrapped_all

# Torus Geometry Parameters
R_major = 5.0  # Distance from center of hole to center of tube
r_minor = 2.0  # Radius of the tube itself

# Map grid (x, y) -> Angles (theta, phi)
theta = 2 * np.pi * (X_flat - x_start) / (x_end - x_start)
phi = 2 * np.pi * (Y_flat - y_start) / (y_end - y_start)

# --- 1. PRE-CALCULATE GEOMETRY FOR BOTH PLOTS ---

# Common Theta grid
theta_grid = np.reshape(theta, (N, N), order='F')

# --- LEFT PLOT GEOMETRY (Modified with flipud) ---
phi_grid_left = np.flipud(np.reshape(phi, (N, N), order='F'))

X_left = (R_major + r_minor * np.cos(phi_grid_left)) * np.cos(theta_grid)
Y_left = (R_major + r_minor * np.cos(phi_grid_left)) * np.sin(theta_grid)
Z_left = r_minor * np.sin(phi_grid_left)

X_L_wrapped = wrap_data(X_left)
Y_L_wrapped = wrap_data(Y_left)
Z_L_wrapped = wrap_data(Z_left)

# --- RIGHT PLOT GEOMETRY (Standard) ---
phi_grid_right = np.reshape(phi, (N, N), order='F')

X_right = (R_major + r_minor * np.cos(phi_grid_right)) * np.cos(theta_grid)
Y_right = (R_major + r_minor * np.cos(phi_grid_right)) * np.sin(theta_grid)
Z_right = r_minor * np.sin(phi_grid_right)

X_R_wrapped = wrap_data(X_right)
Y_R_wrapped = wrap_data(Y_right)
Z_R_wrapped = wrap_data(Z_right)


# --- 2. ANIMATION SETUP ---

# Create figure
fig = plt.figure(figsize=(16, 8)) 

# Create two subplots
ax1 = fig.add_subplot(1, 2, 1, projection='3d') # Left
ax2 = fig.add_subplot(1, 2, 2, projection='3d') # Right

norm = plt.Normalize(vmin=0, vmax=10)
lim = R_major + r_minor + 1

# Define the frames you want to capture
frame_indices = range(0, len(t_eval), int(1 // delta_t))

def update(i):
    
    # Update function called for every frame of the animation.
    # i: the index from frame_indices
    
    u = sol[:, i]
    
    u_grid = np.reshape(u, (N, N), order='F')
    
    # Wrap the heat data
    u_wrapped = wrap_data(u_grid)
    
    # Map heat values to RGBA colors
    heatmap_colors = cm.coolwarm(norm(u_wrapped))

    # --- PLOT LEFT (Top of Torus) ---
    ax1.clear()
    ax1.plot_surface(X_L_wrapped, Y_L_wrapped, Z_L_wrapped, 
                     facecolors=heatmap_colors, 
                     rstride=1, cstride=1, 
                     shade=True)
    
    ax1.set_title("Top of Bagel")
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_zlim(-lim/2, lim/2)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_zticks([])

    # --- PLOT RIGHT (Bottom of Torus) ---
    ax2.clear()
    ax2.plot_surface(X_R_wrapped, Y_R_wrapped, Z_R_wrapped, 
                     facecolors=heatmap_colors, 
                     rstride=1, cstride=1, 
                     shade=True)
    
    ax2.set_title("Bottom of Bagel")
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_zlim(-lim/2, lim/2)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_zticks([])
    
    # Main title
    plt.suptitle(f'Time: {t_eval[i]:.3f}')

# Create the Animation Object
ani = FuncAnimation(fig, update, frames=frame_indices, repeat=False)

# Save the GIF
# fps = 5 controls the playback speed
ani.save(f"cooking_bagel_flip_time={flip_time:.3f}.gif", writer=PillowWriter(fps=5))
"""