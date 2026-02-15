from typing import Annotated

from annotated_types import Interval
from pydantic import BaseModel, ConfigDict, NonNegativeFloat, PositiveFloat
from pydantic_utils.validators import ge_validator

from forecaster import Forecaster

PercentFraction = Annotated[float, Interval(ge=0, le=1)]


class BaseConfig(BaseModel):
    model_config = ConfigDict(
        extra='forbid', 
        arbitrary_types_allowed=True, 
        validate_assignment=True
    )


class BatteryConfig(BaseConfig):
    capacity: PositiveFloat
    soc: PercentFraction
    min_soc: PercentFraction = 0.0
    max_soc: PercentFraction = 1.0
    max_c_rate: NonNegativeFloat = 1.0
    charge_efficiency: PercentFraction = 1.0
    discharge_efficiency: PercentFraction = 1.0
    
    # validators
    check_soc = ge_validator('max_soc', 'soc', 'min_soc')


class GridConfig(BaseConfig):
    max_power_in: NonNegativeFloat
    max_power_out: NonNegativeFloat
    import_price: float
    export_price: float
    

class LoadConfig(BaseConfig):
    forecaster: Forecaster
    max_over_supply: NonNegativeFloat | None = None
    max_under_supply: NonNegativeFloat | None = None
    

class PvConfig(BaseConfig):
    weather_forecaster: Forecaster
    surface_area: NonNegativeFloat 
    conversion_efficiency: PercentFraction = 1.0

    def max_power(self, irradiance):
        return irradiance * self.surface_area * self.conversion_efficiency