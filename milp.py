from functools import partial

from pyomo import environ as pyo
from pyomo.environ import units as u

from modules import BatteryConfig, GridConfig, LoadConfig, PvConfig


# TODO: index with int instead of time window, and update time window list
# for each batch, but keep the rest of the parameters the same

def battery_rule(
    b: pyo.Block,
    inlet: pyo.Var | pyo.Expression,
    outlet: pyo.Var | pyo.Expression, 
    config: BatteryConfig
) -> pyo.Block:
    
    # Root model
    m = b.model()

    # Variables
    b.inlet = inlet
    b.outlet = outlet
    b.x = pyo.Var(
        m.t, 
        domain=pyo.Binary, 
        doc="Whether to charge (1) or discharge (0)"
    )

    # Expressions
    def power_rule(b, t):
        return config.charge_efficiency * inlet[t] - \
              config.discharge_efficiency * outlet[t]
    b.power = pyo.Expression(m.t, rule=power_rule)

    def dsoc_rule(b, t):
        energy = b.power[t] * m.dt[t]
        return energy / config.capacity
    b.dsoc = pyo.Expression(m.t, rule=dsoc_rule)        
    
    # import numpy as np
    # NOTE: this is a crappy way to do this, but at least it works
    # soc_cum = dict(zip(m.t.data(), np.cumsum(b.dsoc)))
    
    # def soc_rule(b, t):
        # return config.soc + soc_cum[soc_cum[t]]
    def soc_rule(b, t_end):
        soc = config.soc
        for t in m.t:
            soc += b.dsoc[t]
            if t is t_end:
                return soc        
    b.soc = pyo.Expression(m.t, rule=soc_rule)

    # Constraints
    def max_power_in_rule(b, t):
        return b.inlet[t] <= b.x[t] * config.capacity * config.max_c_rate 
    b.max_charge_rate_ct = pyo.Constraint(m.t, rule=max_power_in_rule)
    
    def max_power_out_rule(b, t):
        return b.outlet[t] <= (1 - b.x[t]) * config.capacity * config.max_c_rate 
    b.max_discharge_rate_ct = pyo.Constraint(m.t, rule=max_power_out_rule)

    def min_soc_rule(b, t):
        return b.soc[t] >= config.min_soc
    b.min_soc_ct = pyo.Constraint(m.t, rule=min_soc_rule)

    def max_soc_rule(b, t):
        return b.soc[t] <= config.max_soc
    b.max_soc_ct = pyo.Constraint(m.t, rule=max_soc_rule)

    return b


def grid_rule(
    b: pyo.Block,
    inlet: pyo.Var | pyo.Expression,
    outlet: pyo.Var | pyo.Expression, 
    config: GridConfig
) -> pyo.Block:
    
    # Root model
    m = b.model()

    # Variables
    b.inlet = inlet
    b.outlet = outlet
    
    b.x = pyo.Var(
        m.t, 
        domain=pyo.Binary, 
        doc="Whether to import from (1) or export to (0) the grid"
    )

    b.import_price = pyo.Param(
        initialize=config.import_price,
        domain=pyo.Reals, 
        units=1/u.kWh, # EUR/kWh
        doc="Price for buying energy from the grid"
    )   
    
    b.export_price = pyo.Param(
        initialize=config.export_price,
        domain=pyo.Reals, 
        units=1/u.kWh, # EUR/kWh
        doc="Price for selling energy to the grid"
    )   

    # Expressions
    def opex_rule(b, t):
        return (
            b.import_price * b.outlet[t] - b.export_price * b.inlet[t] 
        ) * m.dt[t]
    b.opex = pyo.Expression(m.t, rule=opex_rule)

    # Constraints
    def max_power_in_rule(b, t):
        return b.inlet[t] <= b.x[t] * config.max_power_in
    b.max_power_in_ct = pyo.Constraint(m.t, rule=max_power_in_rule)
    
    def max_power_out_rule(b, t):
        return b.outlet[t] <= (1 - b.x[t]) * config.max_power_out
    b.max_power_out_ct = pyo.Constraint(m.t, rule=max_power_out_rule)

    return b


def load_rule(
    b: pyo.Block,
    inlet: pyo.Var | pyo.Expression,
    config: LoadConfig
) -> pyo.Block:
    
    # Root model
    m = b.model()

    # Variables
    b.inlet = inlet
    
    forecast = config.forecaster.forecast(m.t.data())
    forecast = {
        tw: forecast.demand.sel(time_window=tw).item()
        for tw in m.t.data()
    }
    b.forecast = pyo.Param(
        m.t, 
        initialize=forecast,
        units=u.kWh,
        doc="Power demand"
    )

    b.max_over_supply = pyo.Param(
        initialize=config.max_over_supply,
        units=u.kWh,
        doc="Max demand overshoot"
    )   
    
    b.max_under_supply = pyo.Param(
        initialize=config.max_under_supply,
        units=u.kW,
        doc="Max demand overshoot"
    )   

    # Constraints 
    def max_over_supply_rule(b, t):
        return (b.inlet[t] + b.max_over_supply) * m.dt[t] <= b.forecast[t]
    b.max_over_supply_ct = pyo.Constraint(m.t, rule=max_over_supply_rule)
    
    def max_under_supply_rule(b, t):
        return (b.inlet[t] - b.max_under_supply) * m.dt[t] >= b.forecast[t]
    b.max_under_supply_ct = pyo.Constraint(m.t, rule=max_under_supply_rule)

    return b


def pv_rule(
    b: pyo.Block,
    outlet: pyo.Var | pyo.Expression,
    config: PvConfig
) -> pyo.Block:
    
    # Root model
    m = b.model()

    # Variables
    b.outlet = outlet
    
    forecast = config.weather_forecaster.forecast(m.t.data())
    max_power_forecast = {
        tw: config.max_power(forecast.irradiance.sel(time_window=tw).item())
        for tw in m.t.data()
    }
    b.max_power_forecast = pyo.Param(
        m.t, 
        initialize=max_power_forecast,
        units=u.kW,
        doc="Maximum power output"
    )

    # Constraints 
    def max_power_out_rule(b, t):
        return b.outlet[t] <= b.max_power_forecast[t]
    b.max_over_supply_ct = pyo.Constraint(m.t, rule=max_power_out_rule)
    
    return b


def create_model(
    time_windows, 
    b_config: BatteryConfig,
    g_config: GridConfig,
    l_config: LoadConfig,
    p_config: PvConfig,
) -> pyo.ConcreteModel:
    
    m = pyo.ConcreteModel()
    
    # Sets
    m.t = pyo.Set(
        initialize=time_windows, 
        domain=pyo.Any, 
        doc='Time window'
    )

    # Parameters
    m.dt = pyo.Param(
        m.t, 
        rule=lambda _, t: t.duration('h'), 
        units=u.h, 
        doc='Time window duration'
    )

    # Arcs
    m.b_to_l = pyo.Var(m.t, domain=pyo.NonNegativeReals, units=u.kW, doc="Battery to load") 
    m.g_to_b = pyo.Var(m.t, domain=pyo.NonNegativeReals, units=u.kW, doc="Grid to battery") 
    m.g_to_l = pyo.Var(m.t, domain=pyo.NonNegativeReals, units=u.kW, doc="Grid to load") 
    m.p_to_b = pyo.Var(m.t, domain=pyo.NonNegativeReals, units=u.kW, doc="Solar panel to battery") 
    m.p_to_g = pyo.Var(m.t, domain=pyo.NonNegativeReals, units=u.kW, doc="Solar panel to grid") 
    m.p_to_l = pyo.Var(m.t, domain=pyo.NonNegativeReals, units=u.kW, doc="Solar panel to load") 

    # Battery
    b_inlet = pyo.Expression(
        m.t, rule=lambda _, t: m.g_to_b[t] + m.p_to_b[t], doc='Power in'
    )
    b_outlet = pyo.Expression(
        m.t, rule=lambda _, t: m.b_to_l[t], doc='Power out'
    )
    m.b = pyo.Block(
        rule=partial(
            battery_rule, 
            inlet=b_inlet, 
            outlet=b_outlet, 
            config=b_config
        ), 
        doc='Battery'
    )
    
    # Grid
    g_inlet = pyo.Expression(
        m.t, rule=lambda _, t: m.p_to_g[t], doc='Power in'
    )
    g_outlet = pyo.Expression(
        m.t, rule=lambda _, t: m.g_to_b[t] + m.g_to_l[t], doc='Power out'
    )
    m.g = pyo.Block(
        rule=partial(
            grid_rule, 
            inlet=g_inlet, 
            outlet=g_outlet, 
            config=g_config
        ), 
        doc='Grid'
    )
    
    # Load
    l_inlet = pyo.Expression(
        m.t, 
        rule=lambda _, t: m.b_to_l[t] + m.g_to_l[t] + m.p_to_l[t], 
        doc='Power in'
    )
    m.l = pyo.Block(
        rule=partial(
            load_rule, 
            inlet=l_inlet, 
            config=l_config
        ), 
        doc='Load'
    )
    
    # Solar panels
    p_outlet = pyo.Expression(
        m.t, 
        rule=lambda _, t: m.p_to_b[t] + m.p_to_g[t] + m.p_to_l[t], 
        doc='Power out'
    )
    m.p = pyo.Block(
        rule=partial(
            pv_rule, 
            outlet=p_outlet, 
            config=p_config
        ), 
        doc='Solar panels'
    )

    # Add objective
    def obj_rule(m: pyo.ConcreteModel) -> pyo.Expression:
        return pyo.summation(m.g.opex)
    m.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    return m


# def solve_model(horizon):

#     # TODO: time windows to solve for should be input, not determined in func itself
#     # Time
#     now = datetime.now()
#     timestamps = [now + i * timedelta(hours=1) for i in range(horizon)]
#     time_windows = TimeWindow.from_timestamps(timestamps)




#     battery_config = BatteryConfig(
#         capacity=100, 
#         soc=1.0
#     )
    
#     grid_config = GridConfig(
#         max_power_in=55.2,
#         max_power_out=55.2,
#         import_price=1,
#         export_price=1
#     )
    
#     load_data = xr.Dataset(
#         data_vars={
#             'demand': ('time', list([4] * len(timestamps)))
#         },
#         coords={
#             'time': ('time', list(timestamps))
#         }
#     )



#     # TODO: let this be determined by SAlib
#     load_model_bias = [1] * len(time_windows)

#     load_config = LoadConfig(
#         forecaster=BiasedForecaster(load_data, bias=load_model_bias),
#         max_over_supply=0.0,
#         max_under_supply=0.0
#     )

#     weather_data = xr.Dataset(
#         data_vars={
#             'irradiance': ('time', list([1] * len(timestamps)))
#         },
#         coords={
#             'time': ('time', list(timestamps))
#         }
#     )
    
#     pv_config = PvConfig(
#         weather_forecaster=Forecaster(weather_data),
#         max_over_supply=0.0,
#         max_under_supply=0.0
#     )

#     model = create_model(
#         time_windows, 
#         battery_config,
#         grid_config,
#         load_config,
#         pv_config
#     )

#     solver = SolverInterface('glpk')
#     model, _ = solver.solve(model)

#     for tw in time_windows:
#         print('\n', tw, '\n')
#         for var in [
#             model.b_to_l,
#             model.g_to_b,
#             model.g_to_l,
#             model.p_to_b,
#             model.p_to_g,
#             model.p_to_l
#         ]:
#             print(var.name, pyo.value(var[tw]))

#     print('\nobj', pyo.value(model.obj))
    

# if __name__ == '__main__':
#     solve_model(horizon=3)
