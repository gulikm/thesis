from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Iterable, Protocol

import xarray as xr

from datetime_utils import TimeWindow
from xarray_utils import accessor

PathLike = str | os.PathLike
"""A path-like object."""


class Visitor(Protocol):
    """Protocol for the visitor pattern.

    See: https://refactoring.guru/design-patterns/visitor
    """
    def visit(self) -> Any: ...


class DataSource(Protocol):
    """Protocol for fetching time-series data with a uniform API."""
    def read(self, start_time: datetime, end_time: datetime) -> xr.Dataset: ...


class InMemoryDataSource:
    """Fetch time-series data from memory or from a file on disk."""
    def __init__(
        self, 
        filepath_or_dataset: PathLike | xr.Dataset, 
        **xarray_kwargs
    ) -> None:

        if isinstance(filepath_or_dataset, xr.Dataset):
            self.ds = filepath_or_dataset
        else:   
            self.ds = xr.open_dataset(filepath_or_dataset, **xarray_kwargs)

    def read(self, start_time: datetime, end_time: datetime) -> xr.Dataset:
        return self.ds.ts.slice(start_time, end_time)


class Forecaster:
    def __init__(self, datasource: PathLike | xr.Dataset | DataSource) -> None:
        if isinstance(datasource, (PathLike, xr.Dataset)):
            self.datasource = InMemoryDataSource(datasource)
        else:
            self.datasource = datasource

    def forecast(self, time_windows: Iterable[TimeWindow]) -> xr.Dataset:
        # Read data for all time windows in one go to minimize API calls
        envelope = TimeWindow.envelope(time_windows)
        data = self.datasource.read(envelope.start, envelope.end)

        forecast = [
            data.ts.average(tw.start, tw.end).assign_coords(time_window=tw)
            for tw in time_windows
        ]
        
        return xr.concat(forecast, dim='time_window')


class BiasedForecaster(Forecaster):
    def __init__(self, datasource, bias=None):
        super().__init__(datasource)
        self.bias = bias

    def forecast(self, time_windows: Iterable[TimeWindow]) -> xr.Dataset:
        if len(time_windows) != len(self.bias):
            raise ValueError("time windows and bias must have the same length")
        return super().forecast(time_windows) * self.bias
    
    def forecast_true(self, time_windows: Iterable[TimeWindow]) -> xr.Dataset:
        return super().forecast(time_windows)
