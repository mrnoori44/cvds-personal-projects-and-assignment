#محمدرضا نوری
#E5 ==> defining a factorial function with dynamic stack variable

def factorial_dynamic_stack(n):
    stack = []
    result = 1

    while n > 0:
        stack.append(n)
        n -= 1

    while stack:
        result *= stack.pop()

    return result

n = 6
print(f"The factorial of {n} is: {factorial_dynamic_stack(n)}")









