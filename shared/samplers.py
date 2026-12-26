"""The names of the samplers and schedulers a job may ask for, in the order a picker shows them.

The backend holds the code (`backend/sampling`); the client only needs the names. A test keeps the two lists equal."""

SAMPLERS = ("euler", "euler_ancestral", "heun", "heunpp2", "dpm_2", "dpm_2_ancestral", "lms", "dpmpp_2s_ancestral", "dpmpp_sde",
            "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_2m_sde_heun", "dpmpp_3m_sde", "ddpm", "lcm", "ipndm", "ipndm_v", "deis",
            "res_multistep", "res_multistep_ancestral", "gradient_estimation", "er_sde", "seeds_2", "seeds_3", "sa_solver",
            "sa_solver_pece", "exp_heun_2_x0", "exp_heun_2_x0_sde")
# for MiniMax H3 only: the few-step samplers made for its distilled flow, and consistency (fresh noise back after each clean guess)
H3_EXTRA = ("dflow_ord1", "dflow_ord2", "dflow_ord2_ab2", "consistency", "h3_adaptive", "h3_detail")
SCHEDULERS = ("simple", "normal", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta", "beta57", "linear_quadratic", "kl_optimal")
H3_SAMPLERS = SAMPLERS + H3_EXTRA
H3_SCHEDULERS = SCHEDULERS + ("h3_balanced", "h3_refine")
LTX_SAMPLERS = SAMPLERS + ("consistency", "h3_adaptive", "h3_detail")   # consistency, per-stage noise, a detail touch-up
LTX_SCHEDULERS = ("ltx_distilled", "ltx") + SCHEDULERS
