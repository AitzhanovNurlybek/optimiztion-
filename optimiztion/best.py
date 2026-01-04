import numpy as np
import numba as nb
from numba import jit, prange
import time
import matplotlib.pyplot as plt
from datetime import timedelta

# NUMBA-ОПТИМИЗИРОВАННЫЕ ФУНКЦИИ

@jit(nopython=True, cache=True, fastmath=True)
def f(x, y):
    """Целевая функция с оптимизацией"""
    return (np.sin(x + y)**2 + 5 + np.cos(y)**2 - 
            np.exp(-(x**2 + y**2 + 146*y + 54*x + 6058)/25))

@jit(nopython=True, cache=True, fastmath=True)
def gradient(x, y):
    """Градиент функции"""
    sin_xy = np.sin(x + y)
    cos_xy = np.cos(x + y)
    sin_y = np.sin(y)
    cos_y = np.cos(y)
    
    exp_arg = -(x**2 + y**2 + 146*y + 54*x + 6058)/25
    exp_term = np.exp(exp_arg)
    
    dx = 2 * sin_xy * cos_xy + (2*x + 54)/25 * exp_term
    dy = (2 * sin_xy * cos_xy - 2 * cos_y * sin_y + 
          (2*y + 146)/25 * exp_term)
    
    return np.array([dx, dy])

@jit(nopython=True, cache=True, fastmath=True)
def hessian(x, y):
    """Гессиан функции"""
    cos_2xy = np.cos(2*(x + y))
    cos_2y = np.cos(2*y)
    
    exp_arg = -(x**2 + y**2 + 146*y + 54*x + 6058)/25
    exp_term = np.exp(exp_arg)
    
    d2x = 2*cos_2xy + (2/25 - (2*x + 54)**2/625) * exp_term
    d2y = 2*cos_2xy - 2*cos_2y + (2/25 - (2*y + 146)**2/625) * exp_term
    dxy = 2*cos_2xy + (-(2*x + 54)*(2*y + 146)/625) * exp_term
    
    return np.array([[d2x, dxy], [dxy, d2y]])

@jit(nopython=True, cache=True)
def backtracking_line_search(x, y, grad_x, grad_y, dx, dy, alpha=0.3, beta=0.8, max_backtrack=20):
    """Улучшенный backtracking line search"""
    t = 1.0
    f_current = f(x, y)
    grad_dot = grad_x * dx + grad_y * dy
    
    for _ in range(max_backtrack):
        x_new = x + t * dx
        y_new = y + t * dy
        f_new = f(x_new, y_new)
        
        if f_new <= f_current + alpha * t * grad_dot:
            return t
        t *= beta
    return t

# УЛУЧШЕННЫЙ ГРАДИЕНТНЫЙ СПУСК

@jit(nopython=True, parallel=True, cache=True)
def batch_gradient_descent_improved(points, max_iter=300, tol=1e-12):
    """Улучшенный градиентный спуск"""
    n = points.shape[0]
    results = np.zeros((n, 4))
    
    for i in prange(n):
        x = points[i, 0]
        y = points[i, 1]
        f_val = f(x, y)
        
        for iter_count in range(max_iter):
            g = gradient(x, y)
            grad_norm = np.sqrt(g[0]**2 + g[1]**2)
            
            if grad_norm < tol:
                break
            
            dx = -g[0]
            dy = -g[1]
            
            t = backtracking_line_search(x, y, g[0], g[1], dx, dy)
            
            x_new = x + t * dx
            y_new = y + t * dy
            f_new = f(x_new, y_new)
            
            if f_new < f_val:
                x = x_new
                y = y_new
                f_val = f_new
            else:
                break
        
        results[i, 0] = x
        results[i, 1] = y
        results[i, 2] = f_val
        results[i, 3] = iter_count + 1
    
    return results

# КАРДИНАЛЬНО УЛУЧШЕННЫЙ МЕТОД НЬЮТОНА

@jit(nopython=True, parallel=True, cache=True)
def batch_newton_method_improved(points, max_iter=300, tol=1e-12):
    """
    УЛУЧШЕННЫЙ метод Ньютона:
    - Те же max_iter что и у градиентного
    - Единый критерий остановки (норма градиента)
    - Damped Newton с адаптивной регуляризацией
    - Лучший fallback механизм
    """
    n = points.shape[0]
    results = np.zeros((n, 4))
    
    for i in prange(n):
        x = points[i, 0]
        y = points[i, 1]
        f_val = f(x, y)
        
        for iter_count in range(max_iter):
            g = gradient(x, y)
            grad_norm = np.sqrt(g[0]**2 + g[1]**2)
            
            # ЕДИНЫЙ критерий остановки - норма градиента
            if grad_norm < tol:
                break
            
            H = hessian(x, y)
            
            # Damped Newton с адаптивной регуляризацией
            det = H[0,0]*H[1,1] - H[0,1]*H[1,0]
            
            # Проверка положительной определенности
            trace = H[0,0] + H[1,1]
            is_pos_def = (det > 1e-10) and (trace > 0)
            
            if is_pos_def:
                # Чистый шаг Ньютона
                dx = -(H[1,1]*g[0] - H[0,1]*g[1]) / det
                dy = -(H[0,0]*g[1] - H[1,0]*g[0]) / det
            else:
                # Регуляризация: H + λI
                lambda_reg = max(1e-6, -min(H[0,0], H[1,1]) + 0.01)
                H_reg_00 = H[0,0] + lambda_reg
                H_reg_11 = H[1,1] + lambda_reg
                
                det_reg = H_reg_00*H_reg_11 - H[0,1]*H[1,0]
                
                if abs(det_reg) > 1e-10:
                    dx = -(H_reg_11*g[0] - H[0,1]*g[1]) / det_reg
                    dy = -(H_reg_00*g[1] - H[1,0]*g[0]) / det_reg
                else:
                    # Крайний fallback - градиентный спуск
                    dx = -g[0]
                    dy = -g[1]
            
            # Проверка направления убывания
            grad_dot = g[0]*dx + g[1]*dy
            if grad_dot > 0:  # Не направление убывания
                dx = -g[0]
                dy = -g[1]
            
            # Line search с теми же параметрами
            t = backtracking_line_search(x, y, g[0], g[1], dx, dy)
            
            x_new = x + t * dx
            y_new = y + t * dy
            f_new = f(x_new, y_new)
            
            if f_new < f_val:
                x = x_new
                y = y_new
                f_val = f_new
            else:
                # Если не улучшили, попробуем градиентный шаг
                dx = -g[0]
                dy = -g[1]
                t = backtracking_line_search(x, y, g[0], g[1], dx, dy)
                x_new = x + t * dx
                y_new = y + t * dy
                f_new = f(x_new, y_new)
                
                if f_new < f_val:
                    x = x_new
                    y = y_new
                    f_val = f_new
                else:
                    break
        
        results[i, 0] = x
        results[i, 1] = y
        results[i, 2] = f_val
        results[i, 3] = iter_count + 1
    
    return results

# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ

def analyze_function_structure():
    return -27.0, -73.0

def generate_strategic_points(quadrant, n_points, domain_size=5000):
    """Стратегическая генерация точек"""
    center_x, center_y = -27.0, -73.0
    
    if quadrant == 1: 
        x_min, x_max, y_min, y_max = 0, domain_size, 0, domain_size
    elif quadrant == 2: 
        x_min, x_max, y_min, y_max = -domain_size, 0, 0, domain_size
    elif quadrant == 3: 
        x_min, x_max, y_min, y_max = -domain_size, 0, -domain_size, 0
    elif quadrant == 4: 
        x_min, x_max, y_min, y_max = 0, domain_size, -domain_size, 0
    
    points = []
    
    # Плотная сетка вокруг центра
    if x_min <= center_x <= x_max and y_min <= center_y <= y_max:
        n_center = n_points // 2
        radius = 50
        x_center = np.random.uniform(center_x - radius, center_x + radius, n_center)
        y_center = np.random.uniform(center_y - radius, center_y + radius, n_center)
        points.append(np.column_stack((x_center, y_center)))
    
    # Тригонометрические минимумы
    n_trig = n_points // 3
    k_values = np.arange(-1000, 1000, 10)
    x_trig = []
    y_trig = []
    
    for k in k_values[:n_trig//2]:
        y_val = np.pi/2 + np.pi * k
        if y_min <= y_val <= y_max:
            for m in range(2):
                x_val = np.pi * k - y_val
                if x_min <= x_val <= x_max:
                    x_trig.append(x_val)
                    y_trig.append(y_val)
    
    if x_trig:
        points.append(np.column_stack((x_trig, y_trig)))
    
    # Случайные точки
    n_remaining = n_points - sum(len(p) for p in points)
    if n_remaining > 0:
        x_rand = np.random.uniform(x_min, x_max, n_remaining)
        y_rand = np.random.uniform(y_min, y_max, n_remaining)
        points.append(np.column_stack((x_rand, y_rand)))
    
    return np.vstack(points)[:n_points]

def cluster_minima_fast(results, position_tol=0.5, value_tol=1e-4):
    """Быстрая кластеризация минимумов"""
    if len(results) == 0:
        return []
    
    sorted_idx = np.argsort(results[:, 2])
    sorted_results = results[sorted_idx]
    
    clusters = []
    
    for i in range(len(sorted_results)):
        x, y, val = sorted_results[i, :3]
        
        found = False
        for cluster in clusters:
            cx, cy, cv = cluster
            dist = np.sqrt((x - cx)**2 + (y - cy)**2)
            val_diff = abs(val - cv)
            
            if dist < position_tol and val_diff < value_tol:
                found = True
                break
        
        if not found:
            clusters.append([x, y, val])
    
    return sorted(clusters, key=lambda x: x[2])

def format_time(seconds):
    return str(timedelta(seconds=int(seconds)))

def print_section(title):
    print(f"\n{'='*70}")
    print(f"{title:^70}")
    print(f"{'='*70}")

# ГЛАВНАЯ ФУНКЦИЯ

def main():
    print_section("УЛУЧШЕННАЯ ОПТИМИЗАЦИЯ С ЧЕСТНЫМ СРАВНЕНИЕМ")
    
    print("\nПараметры:")
    print("  • Одинаковые max_iter=300 для обоих методов")
    print("  • Единый критерий остановки: ||∇f|| < 1e-12")
    print("  • Улучшенный метод Ньютона с регуляризацией")
    print("  • 10,000 точек (2500 на квадрант)")
    
    # Генерация точек
    np.random.seed(42)
    n_points_per_quadrant = 2500
    domain_size = 5000
    
    quadrant_names = [
        "Квадрант I   (x≥0, y≥0)",
        "Квадрант II  (x<0, y≥0)",
        "Квадрант III (x<0, y<0)",
        "Квадрант IV  (x≥0, y<0)"
    ]
    
    all_quadrant_points = {}
    for i in range(1, 5):
        points = generate_strategic_points(i, n_points_per_quadrant, domain_size)
        all_quadrant_points[i] = points
    
    # Методы оптимизации
    methods = [
        ("Gradient Descent", batch_gradient_descent_improved),
        ("Newton Method", batch_newton_method_improved)
    ]
    
    all_results = {}
    
    for method_name, method_func in methods:
        print_section(f"МЕТОД: {method_name.upper()}")
        
        method_start_time = time.time()
        quadrant_results = {}
        
        for quadrant_num, quadrant_name in enumerate(quadrant_names, 1):
            print(f"\n{quadrant_name}:")
            points = all_quadrant_points[quadrant_num]
            
            # Прогрев Numba
            if quadrant_num == 1 and method_name == "Gradient Descent":
                print("  [Компиляция Numba...]", end=" ")
                _ = method_func(points[:10], max_iter=10)
                print("готово")
            
            print(f"  Оптимизация {len(points)} точек...", end=" ")
            start = time.time()
            results = method_func(points)
            exec_time = time.time() - start
            
            print(f"завершено за {exec_time:.2f}s")
            
            # Статистика
            avg_iters = np.mean(results[:, 3])
            best_idx = np.argmin(results[:, 2])
            best_point = results[best_idx]
            
            print(f"    Лучшее: f({best_point[0]:.4f}, {best_point[1]:.4f}) = {best_point[2]:.10f}")
            print(f"    Средн. итераций: {avg_iters:.1f}")
            
            quadrant_results[quadrant_num] = results
        
        method_total_time = time.time() - method_start_time
        
        # Кластеризация
        all_results_method = np.vstack([quadrant_results[i] for i in range(1, 5)])
        unique_minima = cluster_minima_fast(all_results_method)
        
        print(f"\nРезультаты {method_name}:")
        print(f"  Уникальных минимумов: {len(unique_minima)}")
        print(f"  Общее время: {method_total_time:.2f}s")
        
        # ТОП-5
        print(f"\n  ТОП-5 минимумов:")
        for i, (x, y, val) in enumerate(unique_minima[:5], 1):
            deviation = abs(val - 4.0)
            print(f"    {i}. f({x:8.4f}, {y:8.4f}) = {val:.10f}  (откл: {deviation:.2e})")
        
        all_results[method_name] = {
            'quadrant_results': quadrant_results,
            'unique_minima': unique_minima,
            'total_time': method_total_time
        }
    
    # ФИНАЛЬНОЕ СРАВНЕНИЕ
    print_section("ФИНАЛЬНОЕ СРАВНЕНИЕ")
    
    print(f"\n{'Метод':<20} {'Лучшее значение':<20} {'Время':<15} {'Точек/сек':<15}")
    print(f"{'-'*70}")
    
    for method_name in ["Gradient Descent", "Newton Method"]:
        best = all_results[method_name]['unique_minima'][0]
        total_time = all_results[method_name]['total_time']
        throughput = 10000 / total_time
        
        print(f"{method_name:<20} {best[2]:<20.10f} {total_time:<15.2f} {throughput:<15.1f}")
    
    # Глобальный минимум
    print(f"\n{'='*70}")
    gd_best = all_results["Gradient Descent"]['unique_minima'][0]
    newton_best = all_results["Newton Method"]['unique_minima'][0]
    
    print(f"GRADIENT DESCENT лучшее: {gd_best[2]:.12f}")
    print(f"NEWTON METHOD лучшее:    {newton_best[2]:.12f}")
    
    if newton_best[2] < gd_best[2]:
        improvement = gd_best[2] - newton_best[2]
        print(f"\n✓ NEWTON лучше на {improvement:.2e}")
        print(f"  Координаты: ({newton_best[0]:.10f}, {newton_best[1]:.10f})")
    elif gd_best[2] < newton_best[2]:
        improvement = newton_best[2] - gd_best[2]
        print(f"\n✓ GRADIENT DESCENT лучше на {improvement:.2e}")
        print(f"  Координаты: ({gd_best[0]:.10f}, {gd_best[1]:.10f})")
    else:
        print(f"\n= Методы показали одинаковый результат")
    
    print(f"{'='*70}")
    
    # Визуализация
    plot_comparison(all_results, domain_size)

def plot_comparison(all_results, domain_size):
    """Улучшенная визуализация с подробными пояснениями"""
    fig = plt.figure(figsize=(20, 13))
    
    methods = ["Gradient Descent", "Newton Method"]
    quadrant_names = ['Q1 (x≥0, y≥0)', 'Q2 (x<0, y≥0)', 'Q3 (x<0, y<0)', 'Q4 (x≥0, y<0)']
    
    # Добавляем общий заголовок с подробным описанием
    fig.suptitle('СРАВНЕНИЕ МЕТОДОВ ОПТИМИЗАЦИИ\n' + 
                 'Каждая точка = результат оптимизации из начальной точки | ' +
                 'Цвет: зеленый = хорошо (≈4.0),  желтый = средне,  красный = плохо (≥5.0)\n' +
                 '★ красная звезда = ЛУЧШИЙ результат в квадранте | ✕ синий крестик = центр экспоненты (-27, -73)',
                 fontsize=13, fontweight='bold', y=0.99)
    
    # Графики по квадрантам
    for method_idx, method_name in enumerate(methods):
        quadrant_results = all_results[method_name]['quadrant_results']
        
        for quad_idx in range(1, 5):
            ax = plt.subplot(3, 4, method_idx * 4 + quad_idx)
            
            results = quadrant_results[quad_idx]
            
            # Цветовая карта: зеленый = хорошо (близко к 4.0), красный = плохо (далеко от 4.0)
            scatter = ax.scatter(results[:, 0], results[:, 1], 
                               c=results[:, 2], cmap='RdYlGn_r',
                               alpha=0.5, s=12, vmin=4.0, vmax=5.5)
            
            # Лучшая точка в этом квадранте
            best_idx = np.argmin(results[:, 2])
            best = results[best_idx]
            ax.scatter(best[0], best[1], c='red', s=250, 
                      marker='*', edgecolors='black', linewidths=2.5,
                      label=f'★ Best: {best[2]:.4f}', zorder=5)
            
            # Центр экспоненты - рисуем ТОЛЬКО если он в этом квадранте
            center_x, center_y = -27, -73
            if quad_idx == 1 and center_x >= 0 and center_y >= 0:
                ax.scatter(center_x, center_y, c='blue', s=150, marker='x', 
                          linewidths=4, label='✕ Центр exp', zorder=5)
            elif quad_idx == 2 and center_x < 0 and center_y >= 0:
                ax.scatter(center_x, center_y, c='blue', s=150, marker='x', 
                          linewidths=4, label='✕ Центр exp', zorder=5)
            elif quad_idx == 3 and center_x < 0 and center_y < 0:
                ax.scatter(center_x, center_y, c='blue', s=150, marker='x', 
                          linewidths=4, label='✕ Центр exp', zorder=5)
            elif quad_idx == 4 and center_x >= 0 and center_y < 0:
                ax.scatter(center_x, center_y, c='blue', s=150, marker='x', 
                          linewidths=4, label='✕ Центр exp', zorder=5)
            
            # Статистика квадранта
            n_good = np.sum(results[:, 2] < 4.5)  # близко к оптимуму
            n_bad = np.sum(results[:, 2] > 5.0)   # далеко от оптимума
            
            ax.set_title(f'{method_name} | {quadrant_names[quad_idx-1]}\n' +
                        f'Точек: {len(results)} | Хороших (<4.5): {n_good} | Плохих (>5.0): {n_bad}', 
                        fontweight='bold', fontsize=9)
            ax.set_xlabel('x', fontsize=9)
            ax.set_ylabel('y', fontsize=9)
            ax.legend(fontsize=8, loc='best', framealpha=0.9)
            ax.grid(True, alpha=0.3)
            
            # Colorbar с подробным пояснением
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('f(x,y)', fontsize=8)
            cbar.ax.axhline(y=4.0, color='lime', linewidth=2, linestyle='--', alpha=0.8)
    
    # Сравнительная гистограмма
    ax_hist = plt.subplot(3, 2, 5)
    
    gd_best = all_results["Gradient Descent"]['unique_minima'][0][2]
    newton_best = all_results["Newton Method"]['unique_minima'][0][2]
    
    bars = ax_hist.bar(['Gradient\nDescent', 'Newton\nMethod'], 
                       [gd_best, newton_best],
                       color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
    
    ax_hist.axhline(y=4.0, color='green', linestyle='--', linewidth=2, label='Теор. минимум (4.0)')
    ax_hist.set_ylabel('Лучшее значение f(x,y)', fontweight='bold')
    ax_hist.set_title('Сравнение лучших результатов', fontweight='bold', fontsize=12)
    ax_hist.legend()
    ax_hist.grid(True, alpha=0.3, axis='y')
    
    # Добавляем значения на столбцы
    for bar, val in zip(bars, [gd_best, newton_best]):
        height = bar.get_height()
        ax_hist.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.8f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Сравнение времени выполнения
    ax_time = plt.subplot(3, 2, 6)
    
    gd_time = all_results["Gradient Descent"]['total_time']
    newton_time = all_results["Newton Method"]['total_time']
    
    bars_time = ax_time.bar(['Gradient\nDescent', 'Newton\nMethod'], 
                            [gd_time, newton_time],
                            color=['#3498db', '#e74c3c'], alpha=0.7, edgecolor='black')
    
    ax_time.set_ylabel('Время выполнения (сек)', fontweight='bold')
    ax_time.set_title('Сравнение скорости', fontweight='bold', fontsize=12)
    ax_time.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars_time, [gd_time, newton_time]):
        height = bar.get_height()
        ax_time.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}s',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('improved_comparison.png', dpi=200, bbox_inches='tight')
    print(f"\nГрафик сохранен: 'improved_comparison.png'")
    plt.show()

if __name__ == "__main__":
    total_start = time.time()
    main()
    total_time = time.time() - total_start
    print(f"\n{'='*70}")
    print(f"ОБЩЕЕ ВРЕМЯ: {format_time(total_time)} ({total_time:.2f}s)")
    print(f"{'='*70}")