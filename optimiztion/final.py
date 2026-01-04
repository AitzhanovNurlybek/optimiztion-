import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json
import os

class BarrierMethodOptimizer:
    def __init__(self, num_vars=5, minima_file='local_minima.json'):
        self.num_vars = num_vars
        self.all_trials_data = []
        self.minima_file = minima_file
        self.saved_minima = self.load_minima()
        
    def load_minima(self):
        """Load previously found local minima from file"""
        if os.path.exists(self.minima_file):
            try:
                with open(self.minima_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                print(f"Loaded {len(data)} previously found local minima")
                return data
            except Exception as e:
                print(f"Warning: Could not load minima file: {e}")
                return []
        return []
    
    def save_minima(self, solutions):
        """Save found local minima to file for next run"""
        minima_to_save = []
        for sol in solutions:
            minima_to_save.append({
                'x': sol['x'].tolist(),
                'objective': float(sol['objective']),
                'g1': float(self.constraint_g1(sol['x'])),
                'g2': float(self.constraint_g2(sol['x'])),
                'timestamp': datetime.now().isoformat()
            })
        
        try:
            with open(self.minima_file, 'w', encoding='utf-8') as f:
                json.dump(minima_to_save, f, indent=2)
            print(f"Saved {len(minima_to_save)} local minima to {self.minima_file}")
        except Exception as e:
            print(f"Warning: Could not save minima: {e}")
    
    def get_starting_points(self, num_points=5):
        """Generate starting points from saved minima + new random points"""
        starting_points = []
        
        # First, use saved minima as starting points
        if self.saved_minima:
            for i, minimum in enumerate(self.saved_minima[:num_points]):
                x = np.array(minimum['x'])
                # Add small perturbation to explore neighborhood
                perturbation = np.random.normal(0, 0.05, len(x))
                x_perturbed = x * (1 + perturbation)
                
                # Ensure feasibility
                x_perturbed = np.maximum(x_perturbed, 0.1)
                if self.is_feasible(x_perturbed):
                    starting_points.append(('saved', x_perturbed))
                    print(f"  Using saved minimum {i+1}: f(x)={minimum['objective']:.8f}")
        
        # Fill remaining with random feasible points
        remaining = num_points - len(starting_points)
        for _ in range(remaining):
            x_random = self.find_feasible_point()
            starting_points.append(('random', x_random))
        
        return starting_points
        
    def objective(self, x):
        """
        Minimize: (2*x1 - x2 + 3) / (4*x3 + x4 - 2*x5 + 1)
        """
        numerator = 2*x[0] - x[1] + 3
        denominator = 4*x[2] + x[3] - 2*x[4] + 1
        
        if abs(denominator) < 1e-10:
            return 1e10
        return numerator / denominator
    
    def constraint_g1(self, x):
        """g1(x) = -x1 + 2*x2 - x3 + x5 - 60 >= 0"""
        return -x[0] + 2*x[1] - x[2] + x[4] - 60
    
    def constraint_g2(self, x):
        """g2(x) = 3*x4 + 2*x5 - 39 >= 0"""
        return 3*x[3] + 2*x[4] - 39
    
    def approximate_gradient(self, x, h=1e-6):
        """Compute approximate gradient using central finite differences"""
        grad = np.zeros(len(x))
        fx = self.objective(x)
        
        for i in range(len(x)):
            x_plus = x.copy()
            x_plus[i] += h
            grad[i] = (self.objective(x_plus) - fx) / h
        
        return grad
    
    def barrier_hessian_fd(self, x, t, h=1e-4):
        """
        Approximate Hessian of the BARRIER function via finite differences of barrier gradient.
        H[:,j] ≈ (gradF_barrier(x+he_j) - gradF_barrier(x-he_j)) / (2h)
        This is the CORRECT Hessian for Newton's method on the barrier problem.
        """
        n = len(x)
        H = np.zeros((n, n))
        
        for j in range(n):
            ej = np.zeros(n)
            ej[j] = 1.0
            
            xp = x + h*ej
            xm = x - h*ej
            
            # Keep feasibility for the barrier domain
            if not (self.constraint_g1(xp) > 0 and self.constraint_g2(xp) > 0 and np.all(xp > 1e-8)):
                xp = x + (h*0.5)*ej
            if not (self.constraint_g1(xm) > 0 and self.constraint_g2(xm) > 0 and np.all(xm > 1e-8)):
                xm = x - (h*0.5)*ej
            
            gp = self.barrier_gradient(xp, t)
            gm = self.barrier_gradient(xm, t)
            H[:, j] = (gp - gm) / (2.0*h)
        
        return 0.5*(H + H.T)
    
    def barrier_function(self, x, t):
        """
        Barrier function: f(x) - (1/t) * [ln(g1(x)) + ln(g2(x)) + sum(ln(xi))]
        Includes penalty for x >= 0 constraints
        """
        g1 = self.constraint_g1(x)
        g2 = self.constraint_g2(x)
        
        # Check all constraints
        if g1 <= 1e-8 or g2 <= 1e-8:
            return 1e10
        
        for xi in x:
            if xi <= 1e-8:
                return 1e10
        
        # Barrier includes non-negativity constraints
        barrier_term = -(1/t) * (np.log(g1) + np.log(g2) + np.sum(np.log(x)))
        return self.objective(x) + barrier_term
    
    def barrier_gradient(self, x, t, h=1e-6):
        """Approximate gradient of barrier function"""
        grad = np.zeros(len(x))
        fx_t = self.barrier_function(x, t)
        
        for i in range(len(x)):
            x_plus = x.copy()
            x_plus[i] += h
            grad[i] = (self.barrier_function(x_plus, t) - fx_t) / h
        
        return grad
    
    def backtracking_line_search(self, x, direction, t, shrink=0.5, c=1e-4, max_iter=50):
        """
        Backtracking line search with:
          - Strict feasibility check: g1>0, g2>0, ALL x>0
          - Armijo decrease condition on barrier function
        """
        step = 1.0
        f0 = self.barrier_function(x, t)
        g0 = self.barrier_gradient(x, t)
        slope = np.dot(g0, direction)
        
        for _ in range(max_iter):
            x_new = x + step*direction
            
            # Strict feasibility check - must satisfy ALL constraints including x>0
            if (self.constraint_g1(x_new) > 0 and 
                self.constraint_g2(x_new) > 0 and 
                np.all(x_new > 1e-8)):
                
                f_new = self.barrier_function(x_new, t)
                
                # Armijo condition
                if np.isfinite(f_new) and (f_new <= f0 + c*step*slope):
                    return step, x_new
            
            step *= shrink
        
        return step, x
    
    def newton_step(self, x, t, h=1e-4):
        """
        Compute Newton step for the BARRIER function (CORRECT version).
        Solves: H_barrier(x,t) * deltax = -gradF_barrier(x,t)
        """
        grad = self.barrier_gradient(x, t, h=1e-6)
        H = self.barrier_hessian_fd(x, t, h=h)
        
        # Regularize for stability
        H_reg = H + 1e-6*np.eye(len(x)) 
        
        try:
            direction = -np.linalg.solve(H_reg, grad)
        except np.linalg.LinAlgError:
            direction = -grad / (np.linalg.norm(grad) + 1e-12)
        
        # Ensure descent direction
        if np.dot(grad, direction) >= 0:
            direction = -grad
        
        return direction
    
    def solve_barrier_subproblem(self, x, t, max_newton_iter=30, tol=1e-4):
        """Solve barrier subproblem using Newton's method with line search"""
        iteration_data = []
        
        try:
            for newton_iter in range(max_newton_iter):
                # Check strict feasibility including x > 0
                if not (self.constraint_g1(x) > 0 and self.constraint_g2(x) > 0 and np.all(x > 1e-8)):
                    break
                
                grad = self.barrier_gradient(x, t)
                grad_norm = np.linalg.norm(grad)
                current_value = self.barrier_function(x, t)
                
                iteration_data.append({
                    'newton_iter': newton_iter,
                    'x': x.copy(),
                    'barrier_value': current_value,
                    'objective_value': self.objective(x),
                    'grad_norm': grad_norm,
                    'constraint_g1': self.constraint_g1(x),
                    'constraint_g2': self.constraint_g2(x)
                })
                
                if grad_norm < tol:
                    break
                
                direction = self.newton_step(x, t)
                step_size, x_new = self.backtracking_line_search(x, direction, t)
                
                if step_size < 1e-10:
                    break
                
                x = x_new
        except Exception as e:
            print(f"Warning in subproblem solver: {str(e)}")
        
        return x, iteration_data
    
    def is_feasible(self, x):
        """Check if point satisfies all constraints"""
        return (self.constraint_g1(x) > 1e-6 and 
                self.constraint_g2(x) > 1e-6 and 
                np.all(x > -1e-6))
    
    def find_feasible_point(self):
        """Find a feasible starting point for the problem"""
        # For problem: -x1 + 2*x2 - x3 + x5 >= 60 and 3*x4 + 2*x5 >= 39
        # Try: x5 large enough to satisfy g2, then adjust others for g1
        max_attempts = 100
        
        for attempt in range(max_attempts):
            x5 = np.random.uniform(20, 50)
            x4 = np.random.uniform(1, 20)
            
            # Ensure g2: 3*x4 + 2*x5 >= 39
            if 3*x4 + 2*x5 < 39:
                x5 = (39 - 3*x4) / 2 + 1
            
            x1 = np.random.uniform(0.1, 5)
            x3 = np.random.uniform(0.1, 5)
            
            # Ensure g1: -x1 + 2*x2 - x3 + x5 >= 60
            x2 = (60 + x1 + x3 - x5) / 2 + 1
            
            x = np.array([x1, x2, x3, x4, x5])
            
            if self.is_feasible(x):
                return x
        
        # Fallback: construct a clearly feasible point
        x5 = 30
        x4 = 10
        x1 = 1
        x3 = 1
        x2 = (60 + x1 + x3 - x5) / 2 + 10
        return np.array([x1, x2, x3, x4, x5])
    
    def solve(self, x0=None, num_random_starts=5, t_init=1, t_mult=10, max_barrier_iter=50, tol=1e-4):
        """Main barrier method solver with multiple random starting points"""
        if x0 is None:
            x0 = self.find_feasible_point()
        
        print(f"Using initial point: {x0}")
        print(f"Is feasible: {self.is_feasible(x0)}\n")
        
        best_solutions = []
        
        # Get starting points (mix of saved minima and random)
        print("Generating starting points...")
        starting_points = self.get_starting_points(num_points=num_random_starts)
        print()
        
        for trial, (point_type, x) in enumerate(starting_points):
            print(f"Trial {trial + 1}/{len(starting_points)} ({point_type}) starting...")
            try:
                trial_solutions = []
                t = t_init
                trial_iterations = []
                
                for barrier_iter in range(max_barrier_iter):
                    x_new, iter_data = self.solve_barrier_subproblem(x, t, max_newton_iter=30)
                    
                    if len(iter_data) > 0:
                        trial_iterations.append({
                            'barrier_iter': barrier_iter,
                            't': t,
                            'x': x_new.copy(),
                            'objective': self.objective(x_new),
                            'g1': self.constraint_g1(x_new),
                            'g2': self.constraint_g2(x_new),
                            'newton_steps': len(iter_data),
                            'final_grad_norm': iter_data[-1]['grad_norm']
                        })
                        
                        trial_solutions.append({
                            'x': x_new.copy(),
                            'objective': self.objective(x_new),
                            'barrier_iter': barrier_iter,
                            't': t,
                            'newton_steps': len(iter_data)
                        })
                    
                    if len(iter_data) > 0 and iter_data[-1]['grad_norm'] < tol * t:
                        break
                    
                    x = x_new
                    t *= t_mult
                
                if trial_solutions:
                    best_trial = min(trial_solutions, key=lambda s: s['objective'])
                    best_solutions.append(best_trial)
                    self.all_trials_data.append({
                        'trial': trial,
                        'point_type': point_type,
                        'x0': x0 if trial == 0 else starting_points[trial][1],
                        'best_solution': best_trial,
                        'iterations': trial_iterations
                    })
                    print(f"Trial {trial + 1} completed. Best objective: {best_trial['objective']:.8f}")
            
            except Exception as e:
                print(f"Trial {trial + 1} encountered error: {str(e)}")
                continue
        
        if best_solutions:
            best = min(best_solutions, key=lambda s: s['objective'])
            best_trial_idx = min(range(len(best_solutions)), 
                                key=lambda i: best_solutions[i]['objective'])
            print(f"\n Optimization complete. Found {len(best_solutions)} feasible solutions.")
            print(f"\nSolutions found from each trial:")
            for i, sol in enumerate(best_solutions):
                point_type = self.all_trials_data[i]['point_type'] if i < len(self.all_trials_data) else 'unknown'
                print(f"  Trial {i+1} ({point_type}): f(x) = {sol['objective']:12.8f}")
            print(f"\nBest solution: f(x) = {best['objective']:12.8f}")
            
            # Save all found solutions for next run
            self.save_minima(best_solutions)
            
            return best, best_trial_idx
        
        print("No feasible solution found")
        return None, -1
    
    def generate_report(self, best_solution, best_trial_idx=0, filename='optimization_report.txt'):
        """Generate a formatted printed report"""
        report = []
        report.append("="*80)
        report.append("BARRIER METHOD OPTIMIZATION REPORT")
        report.append("="*80)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        report.append("PROBLEM STATEMENT")
        report.append("-"*80)
        report.append("Minimize: (2*x₁ - x₂ + 3) / (4*x₃ + x₄ - 2*x₅ + 1)")
        report.append("")
        report.append("Subject to:")
        report.append("  g₁(x) = -x₁ + 2*x₂ - x₃ + x₅ - 60 ≥ 0")
        report.append("  g₂(x) = 3*x₄ + 2*x₅ - 39 ≥ 0")
        report.append("  x ≥ 0")
        report.append("")
        
        report.append("LOCAL MINIMA FOUND")
        report.append("-"*80)
        report.append(f"Total: {len(self.all_trials_data)}")
        report.append("")
        report.append(f"{'Trial':<8} {'Type':<10} {'f(x)':<18} {'Iterations':<15} {'Steps':<15}")
        report.append("-"*80)
        
        for trial_data in self.all_trials_data:
            sol = trial_data['best_solution']
            point_type = trial_data.get('point_type', 'unknown')
            report.append(f"{trial_data['trial']+1:<8} {point_type:<10} {sol['objective']:<18.8f} "
                        f"{sol['barrier_iter']+1:<15} {sol['newton_steps']:<15}")
        report.append("")
        
        report.append("BEST SOLUTION SELECTED")
        report.append(f"Optimal point x*:")
        for i, val in enumerate(best_solution['x']):
            report.append(f"  x[{i+1}] = {val:12.8f}")
        report.append("")
        report.append(f"Optimal objective value: f(x*) = {best_solution['objective']:12.8f}")
        report.append("")
        
        g1_val = self.constraint_g1(best_solution['x'])
        g2_val = self.constraint_g2(best_solution['x'])
        report.append("CONSTRAINTS")
        
        report.append(f"g₁(x*) = {g1_val:12.8f}  {'✓' if g1_val > 0 else '✗'}")
        report.append(f"g₂(x*) = {g2_val:12.8f}  {'✓' if g2_val > 0 else '✗'}")
        report.append(f"x ≥ 0:  {'✓' if all(best_solution['x'] >= -1e-6) else '✗'}")
        report.append("")
        
        report.append("SOLUTION DETAILS")
        report.append(f"Barrier iterations: {best_solution['barrier_iter'] + 1}")
        report.append(f"Newton steps: {best_solution['newton_steps']}")
        report.append(f"Penalty parameter t: {best_solution['t']:.6f}")
        report.append("")
        
        report.append("ITERATION HISTORY")
        if best_trial_idx < len(self.all_trials_data) and self.all_trials_data[best_trial_idx]['iterations']:
            iterations = self.all_trials_data[best_trial_idx]['iterations']
            report.append(f"{'Iter':<5} {'t':<12} {'f(x)':<15} {'g₁':<12} {'g₂':<12} {'Steps':<8}")
            
            for it in iterations:
                report.append(f"{it['barrier_iter']:<5} {it['t']:<12.4f} {it['objective']:<15.8f} "
                            f"{it['g1']:<12.6f} {it['g2']:<12.6f} {it['newton_steps']:<8}")
        report.append("")
        
        report.append("END OF REPORT")
        
        report_text = "\n".join(report)
        
        print(report_text)
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"\n Report saved to: {filename}")
        return report_text
        """Generate a formatted printed report"""
        report = []
        report.append("BARRIER METHOD OPTIMIZATION REPORT")
    
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Problem Statement
        report.append("PROBLEM STATEMENT")
    
        report.append("Minimize: (2*x₁ - x₂ + 3) / (4*x₃ + x₄ - 2*x₅ + 1)")
        report.append("")
        report.append("Subject to:")
        report.append("  g₁(x) = -x₁ + 2*x₂ - x₃ + x₅ - 60 ≥ 0")
        report.append("  g₂(x) = 3*x₄ + 2*x₅ - 39 ≥ 0")
        report.append("  x ≥ 0")
        report.append("")
        report.append("Problem Type: Non-convex constrained optimization")
        report.append("")
        
        # Summary of all solutions
        report.append("LOCAL MINIMA FOUND")
        report.append(f"Total number of local minima found: {len(self.all_trials_data)}")
        report.append("")
        report.append("Summary of solutions from each trial:")
        report.append(f"{'Trial':<8} {'Objective f(x)':<18} {'Barrier Iters':<15} {'Newton Steps':<15}")
    
        
        for trial_data in self.all_trials_data:
            sol = trial_data['best_solution']
            report.append(f"{trial_data['trial']+1:<8} {sol['objective']:<18.8f} "
                        f"{sol['barrier_iter']+1:<15} {sol['newton_steps']:<15}")
        report.append("")
        
        # Best solution highlighted
        report.append("BEST SOLUTION SELECTED")
        report.append(f"Optimal point x*:")
        for i, val in enumerate(best_solution['x']):
            report.append(f"  x[{i+1}] = {val:12.8f}")
        report.append("")
        report.append(f"Optimal objective value: f(x*) = {best_solution['objective']:12.8f}")
        report.append("")
        
        # Constraint Verification
        g1_val = self.constraint_g1(best_solution['x'])
        g2_val = self.constraint_g2(best_solution['x'])
        report.append("CONSTRAINT SATISFACTION")
        report.append(f"g₁(x*) = {g1_val:12.8f}  (required ≥ 0) {'✓ SATISFIED' if g1_val > 0 else '✗ VIOLATED'}")
        report.append(f"g₂(x*) = {g2_val:12.8f}  (required ≥ 0) {'✓ SATISFIED' if g2_val > 0 else '✗ VIOLATED'}")
        report.append(f"All x ≥ 0: {'✓ SATISFIED' if all(best_solution['x'] >= -1e-6) else '✗ VIOLATED'}")
        report.append("")
        
        # Solution Details
        report.append("SOLUTION DETAILS")
        report.append(f"Number of barrier iterations: {best_solution['barrier_iter'] + 1}")
        report.append(f"Total Newton steps: {best_solution['newton_steps']}")
        report.append(f"Final penalty parameter t: {best_solution['t']:.6f}")
        report.append("")
        
        # Iteration Summary Table
        report.append("BARRIER METHOD ITERATION SUMMARY")
        report.append("-"*80)
        if self.all_trials_data and self.all_trials_data[0]['iterations']:
            iterations = self.all_trials_data[0]['iterations']
            report.append(f"{'Iter':<5} {'t':<12} {'f(x)':<15} {'g₁(x)':<12} {'g₂(x)':<12} {'Newton Steps':<12}")
            report.append("-"*80)
            
            for it in iterations:
                report.append(f"{it['barrier_iter']:<5} {it['t']:<12.4f} {it['objective']:<15.8f} "
                            f"{it['g1']:<12.8f} {it['g2']:<12.8f} {it['newton_steps']:<12}")
        report.append("")
          
        report_text = "\n".join(report)
        
        # Print to console
        print(report_text)
        
        # Save to file with UTF-8 encoding
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"\n Report saved to: {filename}")
        return report_text


# Main execution
if __name__ == "__main__":
    print("Starting Barrier Method Optimization...")    
    optimizer = BarrierMethodOptimizer(num_vars=5)
    
    # Find a feasible starting point automatically
    x0 = optimizer.find_feasible_point()
    
    # Solve with multiple random starting points
    result = optimizer.solve(x0=x0, num_random_starts=5, t_init=1.0, t_mult=10)
    
    # Unpack result
    if isinstance(result, tuple):
        best_solution, best_trial_idx = result
    else:
        best_solution = result
        best_trial_idx = 0
    
    # Generate report
    if best_solution:
        optimizer.generate_report(best_solution, best_trial_idx=best_trial_idx, 
                                 filename='optimization_report.txt')
    else:
        print("ERROR: No feasible solution found!")