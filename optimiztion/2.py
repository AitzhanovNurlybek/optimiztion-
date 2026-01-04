import numpy as np
import matplotlib.pyplot as plt

def analytical(x: float):
    """return # YOUR ANALYTICAL SOLUTION"""
    # u(x) = -5x^4/12 - x^3/6 - 3x^2/2 + 31x/6 + 1
    return -5*x**4/12 - x**3/6 - 3*x**2/2 + 31*x/6 + 1

def initial(x: float):
    """return # YOUR FUNCTION"""
    return 5*x**2 + x + 3

N = 100  # number of steps
dx = 1 / N  # step size: (right-left) / n
x = np.linspace(0, 1, N+1)

A = 1 / dx**2  # THOMAS ALGORITHM'S COEFFICIENT
B = -2 / dx**2  # THOMAS ALGORITHM'S COEFFICIENT
C = 1 / dx**2  # THOMAS ALGORITHM'S COEFFICIENT
# D = -f(x*i)  # ALWAYS FOR YOUR NUMERICAL SOLUTION

alphas = [0]  # your first alpha that you get from left boundary
betas = [1]   # your first beta that you get from left boundary

for i in range(1, N+1):  # sweep method from left to right
    if i < N:
        # Interior points
        alphas.append(-C / (B + A * alphas[i-1]))
        betas.append((-initial(x[i]) - A * betas[i-1]) / (B + A * alphas[i-1]))
    else:
        # Last point with Neumann BC: u_x(1) = 0
        # Modified equation: 2u_{N-1} - 2u_N = dx^2 * (-f(x_N))
        A_N = 2 / dx**2
        B_N = -2 / dx**2
        alphas.append(0 / (B_N + A_N * alphas[i-1]))
        betas.append((-initial(x[i]) - A_N * betas[i-1]) / (B_N + A_N * alphas[i-1]))

P = [betas[-1] / (1 - alphas[-1])]  # your last u_N that you got from right boundary

for i in range(N-1, -1, -1):  # sweep method from right to left
    P.insert(0, alphas[i+1] * P[0] + betas[i+1])

analytical_solution = []

for i in range(len(x)):
    analytical_solution.append(analytical(x[i]))

max_error = max([abs(P[i] - analytical_solution[i]) for i in range(len(P))])

print(f"Maximum error is {max_error}")

plt.plot(x, analytical_solution, label="Analytical", color="BLUE")
plt.plot(x, P, label="Numerical", color="RED")
plt.xlabel("x")
plt.ylabel("u(x)")
plt.title("Comparison: f(x) = 5x² + x + 3, u(0)=1, u'(1)=0")
plt.legend()
plt.grid()
plt.show()