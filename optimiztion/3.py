import numpy as np

def simplex_method(c, A, b, constraint_types=None):

    m = len(A)  # количество ограничений
    n = len(c)  # количество переменных
    
    # Если типы ограничений не указаны, считаем все "<="
    if constraint_types is None:
        constraint_types = ['<='] * m
    
    # Проверка на отрицательные b и корректировка
    for i in range(m):
        if b[i] < 0:
            b[i] = -b[i]
            A[i] = [-x for x in A[i]]
            # Меняем тип ограничения на противоположный
            if constraint_types[i] == '<=':
                constraint_types[i] = '>='
            elif constraint_types[i] == '>=':
                constraint_types[i] = '<='
    
    # Определяем, нужна ли двухфазная процедура
    needs_two_phase = any(ct in ['>=', '='] for ct in constraint_types)
    
    if needs_two_phase:
        print("Обнаружены ограничения >= или =. Используется двухфазный метод.\n")
        return two_phase_simplex(c, A, b, constraint_types)
    else:
        return single_phase_simplex(c, A, b, constraint_types)


def single_phase_simplex(c, A, b, constraint_types):
    """Однофазный симплекс-метод (все ограничения <= с b >= 0)"""
    m = len(A)
    n = len(c)
    
    # Создаем расширенную таблицу: [A | I | b]
    # Последняя строка: [-c | 0 | 0]
    tableau = np.zeros((m + 1, n + m + 1))
    
    # Заполняем коэффициенты ограничений
    for i in range(m):
        tableau[i, :n] = A[i]
        tableau[i, n + i] = 1  # slack-переменные
        tableau[i, -1] = b[i]
    
    # Целевая функция (приводим к виду Z - c₁x₁ - c₂x₂... = 0)
    tableau[-1, :n] = -np.array(c)
    
    # Базисные переменные (изначально - все slack-переменные)
    basic_vars = list(range(n, n + m))
    
    return simplex_iterations(tableau, basic_vars, n, m, is_phase_one=False)


def two_phase_simplex(c, A, b, constraint_types):
    """Двухфазный симплекс-метод"""
    m = len(A)
    n = len(c)
    
    # Фаза 1: Найти начальное допустимое базисное решение
    print("ФАЗА 1: Поиск начального допустимого решения")
    
    # Подсчитываем количество искусственных переменных
    n_artificial = sum(1 for ct in constraint_types if ct in ['>=', '='])
    n_slack = sum(1 for ct in constraint_types if ct == '<=')
    n_surplus = sum(1 for ct in constraint_types if ct == '>=')
    
    # Создаем таблицу для Фазы 1
    # Столбцы: [исходные | slack | surplus | artificial | RHS]
    total_cols = n + n_slack + n_surplus + n_artificial + 1
    tableau = np.zeros((m + 1, total_cols))
    
    basic_vars = []
    slack_idx = n
    surplus_idx = n + n_slack
    artificial_idx = n + n_slack + n_surplus
    
    # Заполняем ограничения
    for i in range(m):
        tableau[i, :n] = A[i]
        
        if constraint_types[i] == '<=':
            tableau[i, slack_idx] = 1
            basic_vars.append(slack_idx)
            slack_idx += 1
        elif constraint_types[i] == '>=':
            tableau[i, surplus_idx] = -1  # surplus переменная
            tableau[i, artificial_idx] = 1  # искусственная переменная
            basic_vars.append(artificial_idx)
            surplus_idx += 1
            artificial_idx += 1
        else:  # '='
            tableau[i, artificial_idx] = 1
            basic_vars.append(artificial_idx)
            artificial_idx += 1
        
        tableau[i, -1] = b[i]
    
    # Целевая функция Фазы 1: минимизировать сумму искусственных переменных
    # (для максимизации делаем коэффициенты отрицательными)
    for j in range(n + n_slack + n_surplus, n + n_slack + n_surplus + n_artificial):
        tableau[-1, j] = -1
    
    # Приводим целевую строку к каноническому виду
    # (вычитаем строки с искусственными базисными переменными)
    for i, var in enumerate(basic_vars):
        if var >= n + n_slack + n_surplus:  # искусственная переменная
            tableau[-1] -= tableau[i]
    
    # Решаем Фазу 1
    tableau, basic_vars = simplex_iterations(
        tableau, basic_vars, n + n_slack + n_surplus, m, is_phase_one=True
    )
    
    if tableau is None:
        return None, None
    
    # Проверяем, что все искусственные переменные = 0
    if abs(tableau[-1, -1]) > 1e-6:
        print("ЗАДАЧА НЕРАЗРЕШИМА: не существует допустимого решения")
        return None, None
    
    print("ФАЗА 1 ЗАВЕРШЕНА: Найдено начальное допустимое решение")
    
    # Фаза 2: Оптимизируем исходную целевую функцию
    print("ФАЗА 2: Оптимизация целевой функции")
    
    # Удаляем искусственные переменные из таблицы
    cols_to_keep = list(range(n + n_slack + n_surplus)) + [-1]
    tableau = tableau[:, cols_to_keep]
    
    # Заменяем целевую строку на исходную целевую функцию
    tableau[-1, :] = 0
    tableau[-1, :n] = -np.array(c)
    
    # Приводим целевую строку к каноническому виду
    for i, var in enumerate(basic_vars):
        if var < n and abs(tableau[-1, var]) > 1e-10:
            # Если базисная переменная - исходная переменная
            tableau[-1] -= tableau[-1, var] * tableau[i]
    
    return simplex_iterations(tableau, basic_vars, n + n_slack + n_surplus, m, is_phase_one=False)


def simplex_iterations(tableau, basic_vars, n_vars, m, is_phase_one=False):
    """Основной цикл симплекс-метода"""
    iteration = 0
    max_iterations = 100
    
    phase_name = "Фаза 1" if is_phase_one else "Фаза 2" if "ФАЗА 2" in str(tableau) else "Симплекс-метод"
    
    while True:
        iteration += 1
        if iteration > max_iterations:
            print(f"\nДостигнуто максимальное количество итераций ({max_iterations}).")
            return None, None
    
        print(f"Итерация {iteration}")

        
        # Вывод таблицы
        print_tableau(tableau, basic_vars, n_vars, m)
        
        # Проверка оптимальности (все коэффициенты в Z-строке >= 0)
        tolerance = 1e-10
        if all(tableau[-1, j] >= -tolerance for j in range(n_vars)):
            if is_phase_one:
                print("ФАЗА 1 ЗАВЕРШЕНА")
            else:
                print("ОПТИМАЛЬНОЕ РЕШЕНИЕ НАЙДЕНО!")
            
            print_solution(tableau, basic_vars, n_vars, m, is_phase_one)
            return tableau, basic_vars
        
        # Выбор входящей переменной (правило Бланда: наименьший индекс среди отрицательных)
        pivot_col = None
        for j in range(n_vars):
            if tableau[-1, j] < -tolerance:
                pivot_col = j
                break
        
        print(f"\n→ Входящая переменная: x{pivot_col + 1}")
        
        # Проверка на неограниченность
        if all(tableau[i, pivot_col] <= tolerance for i in range(m)):
            print("ЗАДАЧА НЕОГРАНИЧЕНА")
            print("Целевая функция может расти бесконечно")
            return None, None
        
        # Выбор выходящей переменной (минимальное отношение, правило Бланда)
        min_ratio = float('inf')
        pivot_row = -1
        
        for i in range(m):
            if tableau[i, pivot_col] > tolerance:
                ratio = tableau[i, -1] / tableau[i, pivot_col]
                # Правило Бланда: при равных отношениях выбираем меньший индекс
                if ratio < min_ratio - tolerance or (abs(ratio - min_ratio) < tolerance and basic_vars[i] < basic_vars[pivot_row]):
                    min_ratio = ratio
                    pivot_row = i
        
        print(f"→ Выходящая переменная: x{basic_vars[pivot_row] + 1} (строка {pivot_row + 1}, отношение = {min_ratio:.4f})")
        print(f"→ Pivot элемент: tableau[{pivot_row}][{pivot_col}] = {tableau[pivot_row, pivot_col]:.4f}")
        
        # Обновляем базисные переменные
        basic_vars[pivot_row] = pivot_col
        
        # Pivot операция (преобразование Гаусса-Жордана)
        pivot = tableau[pivot_row, pivot_col]
        tableau[pivot_row] /= pivot
        
        for i in range(m + 1):
            if i != pivot_row:
                multiplier = tableau[i, pivot_col]
                tableau[i] -= multiplier * tableau[pivot_row]
    
    return tableau, basic_vars


def print_tableau(tableau, basic_vars, n_vars, m):
    """Красивый вывод симплекс-таблицы"""
    print("\nСимплекс-таблица:")
    
    # Заголовок
    headers = [f"x{i+1}" for i in range(n_vars)] + ["RHS"]
    header_line = f"{'Базис':<10}" + "".join(f"{h:>10}" for h in headers)
    print(header_line)
    print("—" * len(header_line))
    
    # Z-строка
    z_line = f"{'Z':<10}" + "".join(f"{tableau[-1,j]:>10.4f}" for j in range(n_vars + 1))
    print(z_line)
    print("—" * len(header_line))
    
    # Строки ограничений
    for i in range(m):
        row_line = f"x{basic_vars[i]+1:<9}" + "".join(f"{tableau[i,j]:>10.4f}" for j in range(n_vars + 1))
        print(row_line)


def print_solution(tableau, basic_vars, n_vars, m, is_phase_one):
    """Вывод финального решения"""
    print("\nФинальная таблица:")
    final_table = np.round(tableau, 4)
    print(final_table)
    
    if not is_phase_one:
        # Извлекаем значения всех переменных
        print("РЕШЕНИЕ:")
        
        x_vals = np.zeros(n_vars)
        for i in range(m):
            if basic_vars[i] < n_vars:
                x_vals[basic_vars[i]] = tableau[i, -1]
        
        # Определяем количество исходных переменных (без slack/surplus)
        # Предполагаем, что первые переменные - исходные
        n_original = min(n_vars, len([v for v in basic_vars if v < n_vars]) + 1)
        
        for i in range(n_original):
            if i < len(x_vals):
                print(f"x{i+1} = {x_vals[i]:.6f}")
        
        print(f"\nМаксимальное значение целевой функции:")
        print(f"Z_max = {tableau[-1, -1]:.6f}")

if __name__ == "__main__":
    print("СИМПЛЕКС-МЕТОД ДЛЯ ЗАДАЧИ МАКСИМИЗАЦИИ")
    print("\nПоддерживаемые типы ограничений: <=, >=, =")
    print("Программа автоматически обрабатывает все случаи.\n")
    
    n = int(input("Введите количество переменных n: "))
    m = int(input("Введите количество ограничений m: "))
    
    print("\nВведите коэффициенты целевой функции Z = c₁x₁ + c₂x₂ + ... (через пробел):")
    c = list(map(float, input().split()))
    
    print("\nВведите коэффициенты ограничений и их типы:")
    A = []
    constraint_types = []
    
    for i in range(m):
        print(f"\nОграничение {i + 1}:")
        print(f"  Коэффициенты (через пробел):")
        row = list(map(float, input().split()))
        A.append(row)
        
        print(f"  Тип ограничения (<=, >=, =):")
        ct = input().strip()
        constraint_types.append(ct)
    
    print("\nВведите правые части ограничений (через пробел):")
    b = list(map(float, input().split()))

    print("НАЧАЛО РЕШЕНИЯ")
    
    # Решаем задачу
    simplex_method(c, A, b, constraint_types)