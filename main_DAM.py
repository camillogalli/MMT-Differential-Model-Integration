import numpy as np
from DAM import (integrate, plot_results, k_space, initial_condition, rhs, integrate_chunked, apply_bc, initial_condition_gaussian,
                rhs_correct)
from scipy.integrate import solve_ivp

eta1 = 216
eta2 = 162

k, dlnk = k_space(1e-3, 1, 100)
k0 = k[15] 
eps = 1e-4

n_k = initial_condition(1.0*k[0]**(2/3), k, -2/3) 
n_k_gaus = initial_condition_gaussian(1.0*k[0]**(5/6), k, k0, 0.4, 0.3, -5/6)

n_left_fix = n_k[:6].copy() 
n_left_fix_g = n_k_gaus[:6].copy()

ln_k = np.log(k)

print("\n")
print("************************* Starting the simulation ************************* ")

#-----------------------------SOLVE_IVP METHOD ---------------------------------#

t_eval = np.linspace(0.0, 40.0, 1000001)

ns_ivp = solve_ivp(rhs_correct, (0, t_eval[-1]), n_k, args=(k, n_left_fix, dlnk, eta1, eta2),
                 method="BDF", t_eval=t_eval, rtol=1e-6, atol=1e-10)

plot_results(ns_ivp.t, ns_ivp.y.T, n_snap = 7, k = k, save_path = "outputs_DAM/DAM_results_solve_ivp.png", show = False)

p_final_ivp = np.gradient(np.log(np.maximum(ns_ivp.y[:, -1], 1e-30)), ln_k)
p_final_ivp = np.mean(p_final_ivp[55:65])

print("errore relativo sull'ultimo esponente di power law con solve_ivp: ", np.abs(p_final_ivp + 5/6))

#-------------------------------------------------------------------------------#

print(".............. Simulation ongoing ..............")

ts, ns = integrate_chunked(
    rhs_correct, n_k, (0.0, 40.0), dt_chunk=1e-2,
    apply_bc_func=apply_bc,
    bc_args=(k, n_left_fix, 6, 15, 20),
    rhs_args=(k, n_left_fix, dlnk, eta1, eta2),
    rtol=1e-6, atol=1e-10
)

plot_results(ts, ns, n_snap = 7, k = k, save_path = "outputs_DAM/DAM_results.png", show = False)

p_final = np.gradient(np.log(np.maximum(ns[-1], 1e-30)), ln_k)
p_final = np.mean(p_final[55:65])

print("errore relativo sull'ultimo esponente di power law: ", np.abs(p_final + 5/6))

print(".............. Simulation ongoing ..............")

tsg, nsg = integrate_chunked(
    rhs_correct, n_k_gaus, (0.0, 40.0), dt_chunk=1e-2,
    apply_bc_func=apply_bc,
    bc_args=(k, n_left_fix_g, 6, 15, 4),
    rhs_args=(k, n_left_fix_g, dlnk, eta1, eta2),
    rtol=1e-5, atol=1e-10
)

plot_results(tsg, nsg, n_snap = 7, k = k, save_path = "outputs_DAM/DAM_results_gaussian_bump.png", show = False)


print("************************* Simulation completed ************************* ")
print("\n")

#-----------------------------VANILLA METHOD----------------------------#

#tsv, nsv = integrate(rhs, n_k, (0.0, 0.1),  1e-6, k, n_left_fix, dlnk, eta1, eta2)

#plot_results(tsv, nsv, n_snap = 7, k = k, save_path = "outputs_DAM/DAM_results_vanilla.png", show = False)

#p_final_vanilla = np.gradient(np.log(np.maximum(nsv[-1], 1e-30)), ln_k)
#p_final_vanilla = np.mean(p_final[135:165])

#print("errore relativo sull'ultimo esponente di power law con metodi vanilla: ", np.abs(p_final_vanilla + 5/6))

#-----------------------------------------------------------------------#