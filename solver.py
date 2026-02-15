from __future__ import annotations

import pyomo.environ as pyo
from pyomo.opt import (
    OptSolver, 
    SolverFactory, 
    SolverResults, 
    TerminationCondition,
    check_available_solvers
)


class SolverError(Exception):
    pass


class SolverInterface:
    _SAFE_TERMINATION_CONDITIONS = (            
        TerminationCondition.maxTimeLimit,
        TerminationCondition.maxIterations,
        TerminationCondition.minFunctionValue,
        TerminationCondition.minStepLength,
        TerminationCondition.globallyOptimal,
        TerminationCondition.locallyOptimal,
        TerminationCondition.feasible,
        TerminationCondition.optimal,
        TerminationCondition.maxEvaluations,
        TerminationCondition.other
    )

    def __init__(self, name: str) -> None: 
        self.solver: OptSolver = SolverFactory(name) 
        
    def solve(
        self, 
        model: pyo.ConcreteModel,
        **kwargs
    ) -> tuple[pyo.ConcreteModel, SolverResults]:
        """...
        
        Args:
            model (pyo.ConcreteModel): The model to solve.
            **kwargs: Additional keyword arguments to pass to `OptSolver.solve`.

        Returns:
            SolverResults: ...
        """
        safe_termination_conditions = kwargs.pop(
            'safe_termination_conditions', self._SAFE_TERMINATION_CONDITIONS
        )
        
        results: SolverResults = self.solver.solve(model, **kwargs)

        if results.solver.termination_condition not in safe_termination_conditions:
            raise SolverError(
                f"Termination condition: {results.solver.termination_condition}"
            )
        
        return model, results

    @classmethod
    def first_available_solver(cls) -> SolverInterface:
        """Returns a SolverInterface for the first available solver.
        
        Raises:
            SolverError: If no solver is available.
        """
        DEFAULT_SOLVERS = ('cbc', 'glpk', 'gurobi')
        try:
            name = check_available_solvers(*DEFAULT_SOLVERS)[0]
        except IndexError:
            raise SolverError(f"No solvers available, tried {DEFAULT_SOLVERS}")
        return cls(name)
    
    @property
    def name(self) -> str:
        return self.solver.name

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.name})"