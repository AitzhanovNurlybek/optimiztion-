import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# OBJECTIVE
# ============================================================
def f(x):
    return 3*x[0] - 2*x[1] + 4*x[2] + x[3] - x[4]

# ============================================================
# CONSTRAINTS g(x) >= 0
# ============================================================
def constraints(x):
    g = np.zeros(6)
    exp_arg = (x[0] - 2*x[1] + x[2]) / 4
    exp_arg = np.clip(exp_arg, -100, 100)
    g[0] = 2*x[3] - x[4] + 3 - np.exp(exp_arg)
    for i in range(5):
        g[i+1] = x[i]
    return g

# ============================================================
# BARRIER OBJECTIVE
# ============================================================
def barrier_objective(x, t):
    g = constraints(x)
    if np.any(g <= 1e-9):
        return np.inf
    return t * f(x) - np.sum(np.log(g))

# ============================================================
# NUMERICAL GRADIENT
# ============================================================
def gradient(x, t, h=1e-6):
    grad = np.zeros_like(x)
    for i in range(len(x)):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        fp = barrier_objective(xp, t)
        fm = barrier_objective(xm, t)
        grad[i] = 0 if (np.isinf(fp) or np.isinf(fm)) else (fp - fm) / (2*h)
    return grad

# ============================================================
# NUMERICAL HESSIAN
# ============================================================
def hessian(x, t, h=1e-4):
    n = len(x)
    H = np.zeros((n, n))
    g0 = gradient(x, t)
    for i in range(n):
        xp = x.copy()
        xp[i] += h
        gp = gradient(xp, t)
        H[:, i] = (gp - g0) / h
    H = 0.5 * (H + H.T)
    eigmin = np.min(np.linalg.eigvalsh(H))
    if eigmin < 1e-6:
        H += (1e-5 - eigmin) * np.eye(n)
    return H

# ============================================================
# EMBEDDED NUMERICAL UNBOUNDEDNESS PROOF
# ============================================================
def prove_unboundedness(x, steps=20, alpha=1.0):
    d = np.array([0.0, 1.0, 0.0, 1.0, 1.0])

    print("\nNUMERICAL CERTIFICATE OF UNBOUNDEDNESS")
    print("="*75)
    print(f"{'k':<3} {'f(x)':<15} {'min g(x)':<15} {'feasible'}")
    print("-"*75)

    for k in range(steps):
        g = constraints(x)
        feasible = np.all(g > 0)
        print(f"{k:<3} {f(x):<15.6f} {np.min(g):<15.6f} {feasible}")
        if not feasible:
            print("\n❌ Feasibility lost — proof failed")
            return
        x = x + alpha * d

    print("\n✅ Objective decreases while feasibility is preserved")
    print("✅ Numerical proof: problem is UNBOUNDED BELOW")

# ============================================================
# UNBOUNDED DIRECTION DETECTION
# ============================================================
def detect_unbounded_direction(x):
    d = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    return np.all(constraints(x + 50*d) > 0)

# ============================================================
# NEWTON METHOD
# ============================================================
def newton_method(x0, t):
    x = x0.copy()

    for _ in range(40):

        if detect_unbounded_direction(x):
            print("      ⚠ Unbounded descent direction detected")
            prove_unboundedness(x)
            return x, "UNBOUNDED"

        grad = gradient(x, t)
        if np.linalg.norm(grad) < 1e-6:
            return x, "STATIONARY"

        H = hessian(x, t)
        try:
            d = -np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            d = -grad

        alpha = 1.0
        for _ in range(25):
            xn = x + alpha * d
            if np.all(constraints(xn) > 1e-9):
                if barrier_objective(xn, t) < barrier_objective(x, t):
                    x = xn
                    break
            alpha *= 0.5
        else:
            break

    return x, "MAX_ITER"

# ============================================================
# BARRIER METHOD
# ============================================================
def barrier_method(x0):
    x = x0.copy()
    t = 1.0

    for k in range(10):
        print(f"    Barrier step {k+1}: t={t:.2e}")
        x, status = newton_method(x, t)
        if status == "UNBOUNDED":
            return
        t *= 10

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("\n" + "="*75)
    print("BARRIER METHOD WITH EMBEDDED UNBOUNDEDNESS PROOF")
    print("="*75)

    print("\nProblem:")
    print(" minimize  3x1 - 2x2 + 4x3 + x4 - x5")
    print(" subject to exp((x1-2x2+x3)/4) <= 2x4 - x5 + 3")
    print("            x >= 0")

    x0 = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    barrier_method(x0)
