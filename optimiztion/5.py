import numpy as np
import matplotlib.pyplot as plt

L = 1.0                 # domain 0 < x < 1
a2 = 1.0                # U_t = a2 * U_xx
Nx = 100
dx = L / Nx

# Stability for explicit scheme
dt = 0.9 * dx**2 / (2 * a2)
r = a2 * dt / dx**2

T = 0.1
times_to_show = [0.0, 0.01, 0.05, 0.10]

print(f"dx = {dx:.6f}, dt = {dt:.6f}, r = {r:.4f} (<=0.5 stable)")


def f0(x):
    return 1 - x**2   # U(x,0) - CORRECTED from x^3 to x^2

def analytical_solution(x_vals, t, M=100, L=L, a2=a2):

    x_vals = np.asarray(x_vals)
    out = np.zeros_like(x_vals)
    
    for n in range(1, M+1):
        # Eigenvalues for mixed BC: U_x(0)=0, U(L)=0
        lambda_n = (2*n - 1) * np.pi / (2 * L)
        lam = lambda_n
    
        
        # At x=L:
        upper = ((1-L**2)*np.sin(lam*L)/lam + 
                 2*L*np.cos(lam*L)/lam**2 - 
                 2*np.sin(lam*L)/lam**3)
        # At x=0:
        lower = 0  # sin(0)=0
        
        integral = upper - lower
        A_n = (2/L) * integral
        
        # Eigenfunction and time decay
        phi_n = np.cos(lambda_n * x_vals)
        decay = np.exp(-a2 * lambda_n**2 * t)
        
        out += A_n * decay * phi_n
    
    return out

x = np.linspace(0, L, Nx+1)
u_now = f0(x)
u_next = np.zeros_like(u_now)

nsteps = int(np.round(T/dt))
snap_exp = {}
snap_exp[0.0] = u_now.copy()

target_steps = {float(t): int(np.round(t/dt)) for t in times_to_show}

# EXPLICIT SCHEME with mixed BCs
for k in range(1, nsteps+1):
    # Interior points
    for i in range(1, Nx):
        u_next[i] = u_now[i] + r*(u_now[i+1] - 2*u_now[i] + u_now[i-1])
    
    u_next[0] = u_now[0] + 2*r*(u_now[1] - u_now[0])
    
    # RIGHT BC: U(L,t) = 0
    u_next[-1] = 0.0
    
    u_now[:] = u_next[:]
    
    for t_req, step_idx in target_steps.items():
        if k == step_idx and t_req not in snap_exp:
            snap_exp[t_req] = u_now.copy()


# IMPLICIT SCHEME with mixed BCs
u_now = f0(x)
snap_imp = {}
snap_imp[0.0] = u_now.copy()

def thomas_algorithm(a, b, c, d):
    """Solve tridiagonal system"""
    n = len(d)
    c_star = np.zeros(n)
    d_star = np.zeros(n)
    x = np.zeros(n)

    c_star[0] = c[0]/b[0]
    d_star[0] = d[0]/b[0]
    for i in range(1, n):
        denom = b[i] - a[i]*c_star[i-1]
        if i < n-1:
            c_star[i] = c[i]/denom
        d_star[i] = (d[i] - a[i]*d_star[i-1])/denom

    x[-1] = d_star[-1]
    for i in reversed(range(n-1)):
        x[i] = d_star[i] - c_star[i]*x[i+1]
    return x

for k in range(1, nsteps+1):
    n = Nx  # Number of unknowns (u[0] to u[Nx-1])
    
    a_vec = np.zeros(n)
    b_vec = np.zeros(n)
    c_vec = np.zeros(n)
    d_vec = np.zeros(n)
    
    # First equation (i=0): Neumann BC
    a_vec[0] = 0
    b_vec[0] = 1 + 2*r
    c_vec[0] = -2*r
    d_vec[0] = u_now[0]
    
    # Interior equations (i=1 to Nx-2)
    for i in range(1, Nx-1):
        a_vec[i] = -r
        b_vec[i] = 1 + 2*r
        c_vec[i] = -r
        d_vec[i] = u_now[i]
    
    # Last equation (i=Nx-1): adjacent to Dirichlet BC
    a_vec[Nx-1] = -r
    b_vec[Nx-1] = 1 + 2*r
    c_vec[Nx-1] = 0  # No u[Nx] term (or it's absorbed into RHS)
    d_vec[Nx-1] = u_now[Nx-1]  # u[Nx]=0 contributes nothing to RHS
    
    # Solve the system
    u_solution = thomas_algorithm(a_vec, b_vec, c_vec, d_vec)
    
    u_now[0:Nx] = u_solution
    u_now[Nx] = 0.0  # Right boundary condition
    
    for t_req, step_idx in target_steps.items():
        if k == step_idx and t_req not in snap_imp:
            snap_imp[t_req] = u_now.copy()

# PLOTTING
fig1, axes1 = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
axes1 = axes1.ravel()

for ax, t in zip(axes1, times_to_show):
    ua = analytical_solution(x, t)
    un = snap_exp[t]
    ax.plot(x, un, label="Explicit (FTCS)", color="b", linewidth=2)
    ax.plot(x, ua, label="Analytical", linestyle="--", color="r", linewidth=2)
    ax.set_title(f"Analytical vs Explicit | t = {t:.3f}", fontsize=12, fontweight='bold')
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("U(x,t)", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

plt.suptitle("Mixed BCs: U_x(0,t)=0, U(1,t)=0", fontsize=14, fontweight='bold')
plt.show()

fig2, axes2 = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
axes2 = axes2.ravel()

for ax, t in zip(axes2, times_to_show):
    ua = analytical_solution(x, t)
    ui = snap_imp[t]
    ax.plot(x, ui, label="Implicit (Thomas)", color="g", linewidth=2)
    ax.plot(x, ua, label="Analytical", linestyle="--", color="r", linewidth=2)
    ax.set_title(f"Analytical vs Implicit | t = {t:.3f}", fontsize=12, fontweight='bold')
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("U(x,t)", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

plt.suptitle("Mixed BCs: U_x(0,t)=0, U(1,t)=0", fontsize=14, fontweight='bold')
plt.show()
