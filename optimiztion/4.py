#много баллов жб 

import numpy as np

def simplex_method(c, A, b, max_iterations=100):

    m = len(A)  # количество ограничений
    n = len(c)  # количество переменных

    # Создаем симплекс-таблицу
    tableau = np.zeros((m + 1, n + m + 1))#m + 1 — количество строк( n + m + 1 — количество столбцов)
    
    # Заполняем таблицу коэффициентами ограничений
    for i in range(m):
        tableau[i, :n] = A[i] #записываются коэффициенты перед x₁, x₂, ..., xₙ из матрицы A.
        tableau[i, n + i] = 1  # slack-переменные просто один слак добавляем 
        tableau[i, -1] = b[i] #заполняем правую часть 
    
    # Целевая функция
    tableau[-1, :n] = -np.array(c) #мы приводим функцию к виду Z-c1x1-c2x2...=0 
    
    basic_vars = list(range(n, n + m)) #тут мы создаем индексы для слак варибл 
    iteration = 0
    
    print("Решение симплекс-методом")
    print(f"Максимальное количество итераций: {max_iterations}")

    
    while True:
        iteration += 1
        if iteration > max_iterations:
            print(f"\nДостигнуто максимальное количество итераций ({max_iterations}).")
            return None, None
        print(f"\nИтерация {iteration}")
        
        
        # Вывод таблицы
        print("\nТаблица:")
        headers = [f"x{i+1}" for i in range(n+m)] + ["RHS"]
        print(f"{'Базис':<8}" + "".join(f"{h:>8}" for h in headers))
        print(f"{'Z':<7}" + "".join(f"{tableau[m,j]:>8.2f}" for j in range(n+m+1)))
        for i in range(m):
            print(f"x{basic_vars[i]+1:<7}" + "".join(f"{tableau[i,j]:>8.2f}" for j in range(n+m+1)))
        
        # Значения переменных
        x_vals = np.zeros(n + m) #храним индексы базисных переменных.
        for i in range(m):
            x_vals[basic_vars[i]] = tableau[i, -1]
        
        print(f"\nБазисные переменные:", end=" ")
        for i in range(m):
            print(f"x{basic_vars[i]+1}={tableau[i,-1]:.2f}", end="  ")
        print(f"\nZ = {tableau[-1, -1]:.4f}")
        
        # Проверка оптимальности
        if all(tableau[m, j] >= -1e-10 for j in range(n + m)):
            print("Оптимальное решение найдено!")
            
            
            # Показываем финальную таблицу как матрицу
            print("\nФинальная симплекс-таблица:")
            final_table = np.vstack([tableau[-1], tableau[:-1]])
            print(np.round(final_table, 2))
            
            print("\nРезультат:")
            for i in range(n):
                print(f"x{i+1} = {x_vals[i]:.4f}")
            print(f"Z max = {tableau[m, -1]:.4f}")
            break
        
        # Входящая переменная (наиболее отрицательная в Z)
        pivot_col = np.argmin(tableau[m, :-1])
        print(f"\nВходящая переменная: x{pivot_col + 1}")

        #
        valid = [(tableau[i, -1] / tableau[i, pivot_col], i)
                 for i in range(m) if tableau[i, pivot_col] > 1e-10]
        
        if not valid:
            print("\nfunction is unbounded")
            # Вывод финальной таблицы для диагностики
            print("\nФинальная таблица (неограниченное решение):")
            final_table = np.vstack([tableau[-1], tableau[:-1]])
            print(np.round(final_table, 2))
            return tableau, basic_vars
        
        pivot_row = min(valid)[1]
        print(f"Выходящая переменная: x{basic_vars[pivot_row] + 1}")
        
        basic_vars[pivot_row] = pivot_col
        
        # Pivot (преобразование таблицы)
        pivot = tableau[pivot_row, pivot_col]
        tableau[pivot_row] /= pivot
        for i in range(m + 1):
            if i != pivot_row:
                tableau[i] -= tableau[i, pivot_col] * tableau[pivot_row]
    
    return tableau, basic_vars


# Ввод данных
print("Симплекс-метод для задачи максимизации")

n = int(input("Введите количество переменных n(variables): "))
m = int(input("Введите количество ограничений m(constrains): "))

print("\nВведите коэффициенты целевой функции z (через пробел):")
c = list(map(float, input().split()))

print("\nВведите коэффициенты ограничений (по строкам):")
A = []
for i in range(m):
    print(f"Ограничение {i + 1} (через пробел):")
    row = list(map(float, input().split()))
    A.append(row)

print("\nВведите правые части ограничений (через пробел):")
b = list(map(float, input().split()))

# Решаем (max_iterations по умолчанию = 100)
simplex_method(c, A, b)