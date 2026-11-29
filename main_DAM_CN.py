from CN_upwind import integrate_cn_upwind
import numpy as np
from DAM import (integrate, plot_results, k_space, initial_condition, rhs, integrate_chunked, apply_bc, initial_condition_gaussian, rhs_action,
                rhs_correct)

eta1 = 216
eta2 = 162

k, dlnk = k_space(1e-3, 1, 500)

n_k = initial_condition(1.0, k, -2/3)
n_left_fix = n_k[:6].copy() 

print("\n")
print("************************* Starting the simulation ************************* ")

ts1, ns1 = integrate_cn_upwind(
    n_k, (0.0, 1e-8), 1e-14, k,
    n_left_fix, dlnk, eta1, eta2, n_iter = 100,
    save_step = 1000
)

plot_results(ts1, ns1, n_snap = 7, k = k, save_path = "outputs_DAM/CN_upwind_results.png", show = False)

print("************************ Simulation completed ************************* ")
print("\n")