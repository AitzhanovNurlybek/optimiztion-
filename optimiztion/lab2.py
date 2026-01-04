import numpy as np
import numba as nb
from numba import jit, prange
import time
import matplotlib.pyplot as plt
from datetime import timedelta

# NUMBA-ОПТИМИЗИРОВАННЫЕ ФУНКЦИИ (МАКСИМАЛЬНАЯ СКОРОСТЬ)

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

# ИСПРАВЛЕННАЯ ФУНКЦИЯ backtracking line search
@jit(nopython=True, cache=True)
def backtracking_line_search(x, y, grad_x, grad_y, dx, dy, alpha=0.01, beta=0.5, max_backtrack=15):
    """Исправленный backtracking line search"""
    t = 1.0
    f_current = f(x, y)
    grad_dot = grad_x * dx + grad_y * dy  # скалярное произведение градиента и направления
    
    for _ in range(max_backtrack):
        x_new = x + t * dx
        y_new = y + t * dy
        f_new = f(x_new, y_new)
        
        # Условие Армихо
        if f_new <= f_current + alpha * t * grad_dot:
            return t
        t *= beta
    return t


# ПАРАЛЛЕЛЬНЫЕ МЕТОДЫ ОПТИМИЗАЦИИ

@jit(nopython=True, parallel=True, cache=True)
def batch_gradient_descent_fast(points, max_iter=300, tol=1e-12):  # Увеличена точность
    """
    Ультрабыстрый градиентный спуск с параллелизацией.
    Обрабатывает все точки одновременно на всех ядрах CPU.
    """
    n = points.shape[0]
    results = np.zeros((n, 4))  # [x, y, f_value, iterations]
    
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
            
            # Исправленный вызов backtracking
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

# МАССОВЫЙ МЕТОД НЬЮТОНА

@jit(nopython=True, parallel=True, cache=True)
def batch_newton_method_fast(points, max_iter=100, tol=1e-12):
    """
    Ультрабыстрый метод Ньютона с параллелизацией.
    Использует Newton decrement как stopping criterion.
    """
    n = points.shape[0]
    results = np.zeros((n, 4))
    
    for i in prange(n):
        x = points[i, 0]
        y = points[i, 1]
        f_val = f(x, y)
        
        for iter_count in range(max_iter):
            g = gradient(x, y)
            H = hessian(x, y)
            
            # Решение системы 2x2 вручную (быстрее чем linalg.solve)
            det = H[0,0]*H[1,1] - H[0,1]*H[1,0]
            
            if abs(det) > 1e-12:
                dx = -(H[1,1]*g[0] - H[0,1]*g[1]) / det
                dy = -(H[0,0]*g[1] - H[1,0]*g[0]) / det
            else:
                # Fallback к градиентному спуску
                dx = -g[0]
                dy = -g[1]
            
            # STOPPING CRITERION: λ²/2 ≤ 
            
            # Newton decrement: λ² = ∇f(x)ᵀ ∇²f(x)⁻¹ ∇f(x) = -∇f(x)ᵀ Δx
            lambda_sq = -(dx*g[0] + dy*g[1])
            
            if lambda_sq/2 <= tol:
                break
            
            # Line search
            t = backtracking_line_search(x, y, g[0], g[1], dx, dy)
            
            x_new = x + t * dx
            y_new = y + t * dy
            f_val = f(x_new, y_new)
            
            # Update
            x = x_new
            y = y_new
        
        results[i, 0] = x
        results[i, 1] = y
        results[i, 2] = f_val
        results[i, 3] = iter_count + 1
    
    return results

# УМНАЯ ГЕНЕРАЦИЯ ТОЧЕК ПО КВАДРАНТАМ (УЛУЧШЕННАЯ)

def analyze_function_structure():
    """
    Анализ структуры функции:
    f(x,y) = sin²(x+y) + 5 + cos²(y) - exp(-(x²+y²+146y+54x+6058)/25)
    
    Завершение квадратов в экспоненте:
    x² + 54x = (x+27)² - 729
    y² + 146y = (y+73)² - 5329
    Итого: (x+27)² + (y+73)² - 6058 + 6058 = (x+27)² + (y+73)²
    
    Центр экспоненты: (-27, -73) - здесь exp-член максимален (=1)
    """
    return -27.0, -73.0

def generate_strategic_points(quadrant, n_points, domain_size=5000):
    """Стратегическая генерация точек для поиска минимума ~4"""
    center_x, center_y = -27.0, -73.0
    
    # Определяем границы квадранта
    if quadrant == 1: 
        x_min, x_max, y_min, y_max = 0, domain_size, 0, domain_size
    elif quadrant == 2: 
        x_min, x_max, y_min, y_max = -domain_size, 0, 0, domain_size
    elif quadrant == 3: 
        x_min, x_max, y_min, y_max = -domain_size, 0, -domain_size, 0
    elif quadrant == 4: 
        x_min, x_max, y_min, y_max = 0, domain_size, -domain_size, 0
    
    points = []
    
    # Стратегия 1: Плотная сетка вокруг центра экспоненты (40%)
    if x_min <= center_x <= x_max and y_min <= center_y <= y_max:
        n_center = n_points // 2
        # Увеличиваем плотность вокруг центра
        radius = 50  # Уменьшили радиус для большей плотности
        x_center = np.random.uniform(center_x - radius, center_x + radius, n_center)
        y_center = np.random.uniform(center_y - radius, center_y + radius, n_center)
        points.append(np.column_stack((x_center, y_center)))
    
    # Стратегия 2: Тригонометрические минимумы (30%)
    n_trig = n_points // 3
    # Точки где sin²(x+y) ≈ 0 и cos²(y) ≈ 0
    k_values = np.arange(-1000, 1000, 10)  # Более частые значения
    x_trig = []
    y_trig = []
    
    for k in k_values[:n_trig//2]:
        # sin²(x+y) = 0 когда x+y = πk
        # cos²(y) = 0 когда y = π/2 + πm
        y_val = np.pi/2 + np.pi * k
        if y_min <= y_val <= y_max:
            for m in range(2):  # Несколько x для каждого y
                x_val = np.pi * k - y_val
                if x_min <= x_val <= x_max:
                    x_trig.append(x_val)
                    y_trig.append(y_val)
    
    if x_trig:
        points.append(np.column_stack((x_trig, y_trig)))
    
    # Стратегия 3: Случайные точки для покрытия (оставшиеся)
    n_remaining = n_points - sum(len(p) for p in points)
    if n_remaining > 0:
        x_rand = np.random.uniform(x_min, x_max, n_remaining)
        y_rand = np.random.uniform(y_min, y_max, n_remaining)
        points.append(np.column_stack((x_rand, y_rand)))
    
    return np.vstack(points)[:n_points]

def cluster_minima_fast(results, position_tol=0.5, value_tol=1e-4):
    """
    Быстрая кластеризация минимумов для удаления дубликатов.
    """
    if len(results) == 0:
        return []
    
    # Сортируем по значению функции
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


# ДОПОЛНИТЕЛЬНЫЕ ФУНКЦИИ ДЛЯ АНАЛИЗА


def find_global_minimum_candidates(results, threshold=4.1):
    """Поиск кандидатов в глобальные минимумы"""
    candidates = []
    for i in range(len(results)):
        x, y, val, iters = results[i]
        if val < threshold:
            # Проверяем компоненты
            sin_val = np.sin(x + y)**2
            cos_val = np.cos(y)**2
            exp_val = np.exp(-(x**2 + y**2 + 146*y + 54*x + 6058)/25)
            
            # Идеальный кандидат: sin²≈0, cos²≈0, exp≈1
            score = abs(sin_val) + abs(cos_val) + abs(exp_val - 1)
            
            candidates.append({
                'x': x, 'y': y, 
                'value': val,
                'score': score,
                'components': (sin_val, cos_val, exp_val),
                'iterations': iters
            })
    
    # Сортируем по качеству приближения к теоретическому минимуму
    return sorted(candidates, key=lambda x: x['score'])

# ГЛАВНАЯ ФУНКЦИЯ С АНАЛИЗОМ ПО КВАДРАНТАМ

def format_time(seconds):
    """Форматирование времени"""
    return str(timedelta(seconds=int(seconds)))

def print_section(title):
    """Красивый вывод заголовка"""
    print(f"\n{'='*70}")
    print(f"{title:^70}")
    print(f"{'='*70}")

def main():
    print_section("БЫСТРАЯ ОПТИМИЗАЦИЯ С РАЗДЕЛЕНИЕМ НА КВАДРАНТЫ")
    
    print("\nПараметры задачи:")
    print(f"  Область: квадрат с центром (0, 0), сторона = 10000")
    print(f"  Разбиение: 4 квадранта")
    print(f"  Теоретический минимум: ≈ 4.0")
    
    # Анализ структуры функции
    center_x, center_y = analyze_function_structure()
    print(f"\nАнализ функции:")
    print(f"  Центр экспоненты: ({center_x}, {center_y})")
    print(f"  Минимум sin²(x+y): 0 (когда x+y = πk)")
    print(f"  Минимум cos²(y): 0 (когда y = π/2 + πk)")
    print(f"  Максимум exp-члена: 1 (в центре)")
    print(f"  Теоретический минимум: 0 + 5 + 0 - 1 = 4.0")
    
    # Параметры
    n_points_per_quadrant = 2500  # 2500 × 4 = 10000 точек
    domain_size = 5000
    
    quadrant_names = [
        "Квадрант I   (x≥0, y≥0)",
        "Квадрант II  (x<0, y≥0)",
        "Квадрант III (x<0, y<0)",
        "Квадрант IV  (x≥0, y<0)"
    ]
    
    # Проверяем, в каком квадранте находится центр
    if center_x < 0 and center_y < 0:
        center_quadrant = "III (x<0, y<0)"
    elif center_x >= 0 and center_y < 0:
        center_quadrant = "IV (x≥0, y<0)"
    elif center_x < 0 and center_y >= 0:
        center_quadrant = "II (x<0, y≥0)"
    else:
        center_quadrant = "I (x≥0, y≥0)"
    
    print(f"  Центр экспоненты находится в квадранте {center_quadrant}")
    
    # Генерация всех точек
    print_section("ГЕНЕРАЦИЯ НАЧАЛЬНЫХ ТОЧЕК")
    
    np.random.seed(42)
    all_quadrant_points = {}
    
    total_gen_start = time.time()
    for i, quadrant_name in enumerate(quadrant_names, 1):
        start = time.time()
        points = generate_strategic_points(i, n_points_per_quadrant, domain_size)
        gen_time = time.time() - start
        
        all_quadrant_points[i] = points
        print(f"{quadrant_name}: {len(points)} точек сгенерировано за {gen_time:.3f}s")
    
    total_gen_time = time.time() - total_gen_start
    print(f"\nВсего сгенерировано: {sum(len(p) for p in all_quadrant_points.values())} точек за {total_gen_time:.3f}s")
    
    # Методы оптимизации
    methods = [
        ("Gradient Descent", batch_gradient_descent_fast),
        ("Newton Method", batch_newton_method_fast)
    ]
    
    all_results = {}
    
    # Запуск оптимизации для каждого метода
    for method_name, method_func in methods:
        print_section(f"МЕТОД: {method_name.upper()}")
        
        method_start_time = time.time()
        quadrant_results = {}
        quadrant_times = {}
        
        for quadrant_num, quadrant_name in enumerate(quadrant_names, 1):
            print(f"\n{quadrant_name}:")
            points = all_quadrant_points[quadrant_num]
            
            # Прогрев Numba (первый запуск компилируется)
            if quadrant_num == 1 and method_name == "Gradient Descent":
                print("  [Компиляция Numba...]", end=" ")
                _ = method_func(points[:10], max_iter=10)
                print("готово")
            
            # Оптимизация
            print(f"  Оптимизация {len(points)} точек...", end=" ")
            start = time.time()
            results = method_func(points)
            exec_time = time.time() - start
            
            print(f"завершено за {exec_time:.2f}s")
            
            # Статистика
            avg_iters = np.mean(results[:, 3])
            min_val = np.min(results[:, 2])
            max_val = np.max(results[:, 2])
            mean_val = np.mean(results[:, 2])
            best_idx = np.argmin(results[:, 2])
            best_point = results[best_idx]
            
            print(f"    Лучшее значение: f({best_point[0]:.4f}, {best_point[1]:.4f}) = {best_point[2]:.10f}")
            print(f"    Среднее значение: {mean_val:.6f}")
            print(f"    Средн. итераций: {avg_iters:.1f}")
            
            quadrant_results[quadrant_num] = results
            quadrant_times[quadrant_num] = exec_time
        
        method_total_time = time.time() - method_start_time
        
        # Кластеризация всех результатов метода
        print(f"\nАнализ результатов {method_name}:")
        all_results_method = np.vstack([quadrant_results[i] for i in range(1, 5)])
        unique_minima = cluster_minima_fast(all_results_method)
        
        print(f"  Всего уникальных минимумов: {len(unique_minima)}")
        print(f"  Общее время: {format_time(method_total_time)} ({method_total_time:.2f}s)")
        
        # Топ-10 минимумов
        print(f"\n  ТОП-10 минимумов:")
        for i, (x, y, val) in enumerate(unique_minima[:10], 1):
            deviation = abs(val - 4.0)
            print(f"    {i:2d}. f({x:8.4f}, {y:8.4f}) = {val:.10f}  (откл. от 4.0: {deviation:.2e})")
        
        # Детальный анализ лучшей точки
        if unique_minima:
            best = unique_minima[0]
            x, y, val = best
            
            sin_part = np.sin(x + y)**2
            cos_part = np.cos(y)**2
            exp_arg = -(x**2 + y**2 + 146*y + 54*x + 6058)/25
            exp_part = np.exp(exp_arg)
            
            print(f"\n  Детальный анализ лучшей точки:")
            print(f"    Координаты: x = {x:.10f}, y = {y:.10f}")
            print(f"    Компоненты функции:")
            print(f"      sin²(x+y)   = {sin_part:.12f}")
            print(f"      cos²(y)     = {cos_part:.12f}")
            print(f"      константа   = 5.000000000000")
            print(f"      exp-член    = {exp_part:.12f}")
            print(f"      ────────────────────────────")
            print(f"      Сумма       = {sin_part + 5 + cos_part - exp_part:.12f}")
            print(f"    Проверка: f(x,y) = {val:.12f}")
            print(f"    Отклонение от теор. минимума (4.0): {abs(val - 4.0):.2e}")
        
        all_results[method_name] = {
            'quadrant_results': quadrant_results,
            'quadrant_times': quadrant_times,
            'unique_minima': unique_minima,
            'total_time': method_total_time
        }
    
    # Финальное сравнение
    print_section("ФИНАЛЬНОЕ СРАВНЕНИЕ МЕТОДОВ")
    
    print(f"\n{'Метод':<20} {'Лучшее значение':<20} {'Время':<15} {'Точек/сек':<15}")
    print(f"{'-'*70}")
    
    for method_name in ["Gradient Descent", "Newton Method"]:
        best = all_results[method_name]['unique_minima'][0]
        total_time = all_results[method_name]['total_time']
        throughput = 10000 / total_time
        
        print(f"{method_name:<20} {best[2]:<20.10f} {total_time:<15.2f} {throughput:<15.1f}")
    
    # Глобальный минимум
    print(f"\n{'='*70}")
    all_minima = []
    for method_name in ["Gradient Descent", "Newton Method"]:
        all_minima.extend(all_results[method_name]['unique_minima'])
    
    global_best = min(all_minima, key=lambda x: x[2])
    
    print(f"ГЛОБАЛЬНЫЙ МИНИМУМ:")
    print(f"  Координаты: ({global_best[0]:.10f}, {global_best[1]:.10f})")
    print(f"  Значение: {global_best[2]:.12f}")
    print(f"  Отклонение от 4.0: {abs(global_best[2] - 4.0):.2e}")
    print(f"{'='*70}")
    
    # Дополнительный анализ: поиск кандидатов в глобальные минимумы
    print_section("АНАЛИЗ КАНДИДАТОВ В ГЛОБАЛЬНЫЕ МИНИМУМЫ")
    
    for method_name in ["Gradient Descent", "Newton Method"]:
        results = all_results[method_name]['quadrant_results']
        all_points = np.vstack([results[i] for i in range(1, 5)])
        candidates = find_global_minimum_candidates(all_points, threshold=4.1)
        
        print(f"\n{method_name}: найдено {len(candidates)} кандидатов с f(x) < 4.1")
        if candidates:
            print("Топ-5 кандидатов (по качеству приближения к 4.0):")
            for i, cand in enumerate(candidates[:5]):
                sin_val, cos_val, exp_val = cand['components']
                print(f"  {i+1}. f({cand['x']:.6f}, {cand['y']:.6f}) = {cand['value']:.10f}")
                print(f"     sin²: {sin_val:.6f}, cos²: {cos_val:.6f}, exp: {exp_val:.6f}")
                print(f"     score: {cand['score']:.6f}")
    
    # Визуализация
    plot_quadrant_results(all_results, domain_size)

# ВИЗУАЛИЗАЦИЯ


def plot_quadrant_results(all_results, domain_size):
    """Красивая визуализация результатов по квадрантам"""
    fig = plt.figure(figsize=(20, 10))
    
    methods = ["Gradient Descent", "Newton Method"]
    quadrant_names = ['Q1 (x≥0,y≥0)', 'Q2 (x<0,y≥0)', 'Q3 (x<0,y<0)', 'Q4 (x≥0,y<0)']
    
    for method_idx, method_name in enumerate(methods):
        quadrant_results = all_results[method_name]['quadrant_results']
        
        for quad_idx in range(1, 5):
            ax = plt.subplot(2, 4, method_idx * 4 + quad_idx)
            
            results = quadrant_results[quad_idx]
            
            # Отображаем точки с цветовой картой
            scatter = ax.scatter(results[:, 0], results[:, 1], 
                               c=results[:, 2], cmap='viridis',
                               alpha=0.6, s=5, vmin=4.0, vmax=6.0)
            
            # Лучшая точка в квадранте
            best_idx = np.argmin(results[:, 2])
            best = results[best_idx]
            ax.scatter(best[0], best[1], c='red', s=100, 
                      marker='*', edgecolors='black', linewidths=1.5,
                      label=f'Best: {best[2]:.6f}', zorder=5)
            
            # Центр экспоненты
            ax.scatter(-27, -73, c='yellow', s=80, marker='x', 
                      linewidths=2, label='Center', zorder=5)
            
            ax.set_title(f'{method_name}\n{quadrant_names[quad_idx-1]}')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            
            # Colorbar
            plt.colorbar(scatter, ax=ax, label='f(x,y)')
    
    plt.tight_layout()
    plt.savefig('quadrant_optimization_fast.png', dpi=200, bbox_inches='tight')
    print(f"\nГрафик сохранен: 'quadrant_optimization_fast.png'")
    plt.show()

if __name__ == "__main__":
    total_start = time.time()
    main()
    total_time = time.time() - total_start
    print(f"\n{'='*70}")
    print(f"ОБЩЕЕ ВРЕМЯ ВЫПОЛНЕНИЯ: {format_time(total_time)} ({total_time:.2f}s)")
  