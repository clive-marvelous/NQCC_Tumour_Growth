from global_parameters import *

# qubit count
def configure_qubit_count(device_key):
    while True:
        try:
            n = int(input(f"   How many qubits do you want? (1-{MAX_QUBITS}): "))
            if 1 <= n <= MAX_QUBITS:
                return n
        except ValueError:
            print("   Please enter a valid integer.")

# tumour type
def choose_tumor_type():
    tumor_types = ['irregular', 'spiculated', 'lobulated', 'heterogeneous']
    print("\nAvailable tumor types:")
    for i, t in enumerate(tumor_types, start=1):
        print(f"   {i}. {t.title()}")

    while True:
        try:
            choice = int(input("   Choose tumor type (1-4): "))
            if 1 <= choice <= 4:
                return tumor_types[choice - 1]
        except ValueError:
            print("   Please enter a valid integer.")

# privacy configuration
def configure_privacy():
    levels = [0, 0.1, 1.0, 5.0]
    names = ["No Privacy", "Maximum", "Standard", "Light"]

    print("\n🔒 Privacy levels:")
    for i, (name, val) in enumerate(zip(names, levels)):
        desc = f"(ε = {val})" if val else ""
        print(f"   {i}. {name} {desc}")

    while True:
        try:
            choice = int(input("   Choose privacy option: "))
            if 0 <= choice <= 5:
                epsilon = levels[choice]
                level = levels[choice]
                break
        except ValueError:
            print("   Please enter a valid integer.")

    return epsilon, level

# Fourier layers
def choose_fourier_layers():
    while True:
        try:
            choice = int(input("   Choose number of Fourier layers (1-12): "))
            if 1 <= choice <= 12:
                return choice
        except ValueError:
            print("   Please enter a valid integer.")



