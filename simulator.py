import math
import numpy as np
import warnings

import pandas as pd
import pyomo.environ as pyo
from datetime_utils import TimeWindow

from milp import create_model
from modules import BatteryConfig, GridConfig, LoadConfig, PvConfig
from solver import SolverInterface


class Simulator:
    def __init__(
        self, 
        battery_config: BatteryConfig,
        grid_config: GridConfig,
        load_config: LoadConfig,
        pv_config: PvConfig
    ) -> None:
        
        self.battery_config = battery_config
        self.grid_config = grid_config
        self.load_config = load_config
        self.pv_config = pv_config
        self.solver = SolverInterface('glpk')

    def simulate(
        self, 
        time_windows: list[TimeWindow], 
        horizon: int = 1,
        load_bias: list[float] | None = None
    ):
        assert len(time_windows) >= horizon >= 1
        
        if load_bias is None:
            load_bias = np.ones(horizon) # multiply true forecast by one, effectively introducing no error
        else:
            assert len(load_bias) == horizon

        results = []
        for i in range(len(time_windows) - horizon + 1):
            batch = time_windows[i:i+horizon]
            
            self.load_config.forecaster.bias = load_bias
            model = create_model(
                batch,
                self.battery_config,
                self.grid_config,
                self.load_config,
                self.pv_config,
            )

            try:
                model, _ = self.solver.solve(model)
            except Exception as e:
                warnings.warn(f"Exception on step {i}: {e}")
                break

            t0 = model.t.first()
            result = {
                'obj': pyo.value(model.obj),
                'b_to_l': pyo.value(model.b_to_l[t0]), 
                'g_to_b': pyo.value(model.g_to_b[t0]), 
                'g_to_l': pyo.value(model.g_to_l[t0]), 
                'p_to_b': pyo.value(model.p_to_b[t0]), 
                'p_to_g': pyo.value(model.p_to_g[t0]), 
                'p_to_l': pyo.value(model.p_to_l[t0]), 
                'time_window': batch[0]
            }
            results.append(result)

            # Update module states
            self.step(model)

        return pd.DataFrame(results).set_index('time_window')

    def step(self, model):
        soc = pyo.value(model.b.soc[model.t.first()])
        if math.isclose(soc, 0, abs_tol=1e-9):
            # NOTE: this is a quick fix for when the MILP model returns values for
            # the battery soc that are almost equal to zero, but not quite, e.g.
            # -1.3877787807814457e-17
            soc = 0
        self.battery_config.soc = soc