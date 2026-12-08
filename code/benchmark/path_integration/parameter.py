from typing import Union, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field, field_validator, model_validator, ConfigDict
from pathlib import Path
import math
import numpy as np
from benchmark.utils.parameter import DatasetParameters, KQGRDatasetParams
from benchmark.path_integration.constrained_foraging_path import (
    LevyFlightStrategy, SimpleRandomWalkStrategy, PhysicsWalkStrategy,
    PolygonBoundary, IntervalBoundary, NoBoundary,
    SoftBoundary, LinearSoftBoundary, QuadraticSoftBoundary, CubicSoftBoundary,
    generate_polygon_points, stretch_polygon
)
from project.boolean_reservoir.code.utils.param_utils import DynamicParams, ExpressionEvaluator

def strategy_factory(p: DynamicParams):
    """Factory function to create strategy objects"""
    strategy_map = {
        'LevyFlightStrategy': LevyFlightStrategy,
        'SimpleRandomWalkStrategy': SimpleRandomWalkStrategy,
        'PhysicsWalkStrategy': PhysicsWalkStrategy,
    }

    if p.name not in strategy_map:
        raise ValueError(f"Unsupported strategy type: {p.name}. Available: {list(strategy_map.keys())}")

    return p.call(strategy_map[p.name])
    
def boundary_factory(p: DynamicParams):
    """Factory function to create boundary objects"""
    evaluator = ExpressionEvaluator(symbols={'pi': math.pi})
    
    if p.name == 'PolygonBoundary':
        points = p.call(generate_polygon_points, evaluator=evaluator)
        boundary = PolygonBoundary(points=points)
        return p.call(stretch_polygon, evaluator=evaluator, boundary=boundary)
    
    elif p.name == 'IntervalBoundary':
        return p.call(IntervalBoundary)
    
    elif p.name == 'NoBoundary':
        return p.call(NoBoundary)

    elif p.name == 'LinearSoftBoundary':
        return p.call(LinearSoftBoundary)

    elif p.name == 'QuadraticSoftBoundary':
        return p.call(QuadraticSoftBoundary)

    elif p.name == 'CubicSoftBoundary':
        return p.call(CubicSoftBoundary)

    else:
        raise ValueError(f"Unsupported boundary type: {p.name}. Available: ['PolygonBoundary', 'IntervalBoundary', 'NoBoundary', 'LinearSoftBoundary', 'QuadraticSoftBoundary', 'CubicSoftBoundary']")


WALK, QUERY = 'walk', 'query'   # a PI task's input ports (PathIntegrationDatasetParams.input_ports)


class QueryParams(BaseModel):
    """Retroactive query: after the walk, 'where were you after step q?' — target
    positions[q]. The query is the input layer's 'query' port (its own input nodes, silent
    during the walk, written in a later phase than the 'walk' port), so its code is that
    port's encoder fields; this block is the task: which q are asked, the number that encodes
    each (count), and the held steps after it."""
    model_config = ConfigDict(extra='forbid')
    mix: Optional[Tuple[int, ...]] = Field(
        None,
        json_schema_extra={'expand': False},
        description=(
            "Query steps q, stratified over these values (each in 1..steps; 0, the origin, with count 'back'). A tuple, like "
            "steps_mix, so it never grid-expands. None = the query port exists but no query "
            "is asked (the KQGR pool: same model width, silent query port)."))
    lower: Optional[Tuple[int, ...]] = Field(
        None,
        json_schema_extra={'expand': False},
        description=(
            "Lower bounds a (each in 0..steps-1): the target is the walk integrated from step a to step q, "
            "positions[q] - positions[a], and the query step carries both numbers (the query port's features "
            "a then q). Every pair a < q of lower x mix is asked equally often. None = from the origin "
            "(selection, a = 0, one number)."))
    count: Union[Literal['start', 'back'], List[str]] = Field(
        'start', description="The number encoded: 'start' = q / steps; 'back' = the steps back from the walk's "
                             "end, (steps - q) / resolution (the query port's), so under tally exactly "
                             "steps - q ones and the silent code asks for the current position.")
    hold: Union[int, List[int]] = Field(
        0, description="Input steps after the query step during which every input is held (written "
                       "as the perturbation's identity input), so the reservoir runs on before the "
                       "readout; each step ends with input_layer.ticks LUT updates like any other, so hold "
                       "adds hold x ticks LUT updates (exactly free ticks for the final state; the "
                       "summed-states readout also adds each held step's state). The engine runs one "
                       "tick count per step, so query-only ticks are expressed as held steps. "
                       "0 = the readout follows the query step directly.")

    @field_validator('hold')
    @classmethod
    def _non_negative(cls, v):
        if any(x < 0 for x in (v if isinstance(v, list) else [v])):
            raise ValueError("query hold must be >= 0")
        return v

    @property
    def asked(self) -> tuple:
        """What the query asks: the q values, or with lower bounds the (a, q) pairs, a < q."""
        if self.lower is None:
            return tuple(sorted(set(self.mix or ())))
        return tuple((a, q) for q in sorted(set(self.mix or ())) for a in sorted(set(self.lower)) if a < q)

    def value(self, q: np.ndarray, steps: int, resolution: int) -> np.ndarray:
        """The number each q encodes (see count), in the encoders' [0, 1]; resolution: the query port's."""
        q = np.asarray(q, dtype=np.float32)
        return q / steps if self.count == 'start' else (steps - q) / resolution


class LeakyHead(BaseModel):
    """A dataset.heads target from a leaky integrator, read at the walk's last step. Before each step the integrator
    stages above the input are scaled by lam, so an input's effect on the target fades by lam per step and the
    target forgets old steps in terms of what the reservoir receives; lam 1 is the walk's quantity itself.
      leak 'state'     position and velocity leak: the walk's own integrator (PhysicsWalkStrategy.leaky_replay);
                       lam 0 keeps the last step's acceleration alone
      leak 'position'  only position leaks: sum_t lam^(T-t) displacement_t; lam 0 keeps the last displacement
      leak 'input'     the stages above the kinematic variable (LEAK_OF_INPUT): acceleration input feeds both
                       stages, velocity and displacement input only the position stage"""
    model_config = ConfigDict(extra='forbid', frozen=True)
    lam: float = Field(..., ge=0, le=1, description="The fraction of the leaking stages kept per step.")
    quantity: Literal['position', 'velocity'] = 'position'
    leak: Literal['input', 'state', 'position'] = 'input'

    @model_validator(mode='after')
    def _velocity_leaks_with_the_state(self):
        if self.quantity == 'velocity' and self.leak == 'position':
            raise ValueError("a position-only leak leaves the velocity as it is: use quantity 'position'")
        return self

    @property
    def name(self) -> str:
        return f'{self.quantity}_lam{self.lam:g}' + ('' if self.leak == 'input' else f'_{self.leak}')

    def resolved(self, mode: str) -> str:
        """The stages that leak for this input mode ('state' or 'position')."""
        return LEAK_OF_INPUT[mode] if self.leak == 'input' else self.leak


LEAK_OF_INPUT = {'acceleration': 'state', 'velocity': 'position', 'displacement': 'position'}   # stages above the input


class WindowHead(BaseModel):
    """A dataset.heads target: the sum of the walk's last w input steps, the kinematic variable integrated over a
    window of w steps (for displacement input, the position change over the window). It depends on those w steps
    alone, the steps a KQ/GR setting with placement 'last' and tau w freezes; the steps before it do not enter."""
    model_config = ConfigDict(extra='forbid', frozen=True)
    w: int = Field(..., ge=1, description="Input steps in the window, counted back from the walk's last step.")

    @property
    def name(self) -> str:
        return f'window{self.w}'


class PathIntegrationDatasetParams(DatasetParameters):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra='forbid')
    name: Literal["path_integration"] = "path_integration"
    init: str = Field('PathIntegration', json_schema_extra={'expand': False})
    coordinate: Union[str, List[str]] = Field('cartesian', description='Coordinate system for inputs: cartesian or polar')
    output_coordinate: Union[str, List[str]] = Field('cartesian', description='Coordinate system for target output: cartesian or polar')
    mode: Union[str, List[str]] = Field('displacement', description="Input representation from optimistic trajectory: 'displacement' (sum=p_final), 'velocity', or 'acceleration' (a_ext+a_bnd_opt)")
    dimensions: Union[int, List[int]] = Field(2, description="Number of dimensions")
    steps: int = Field(
        10,
        description=(
            "Single fixed step count per dataset. Multi-length datasets use steps_mix "
            "(the only multi-length form — list values in YAML remain grid axes everywhere, "
            "so the per-dataset length spec is deliberately a separate field; steps axes for "
            "grid search go through the multiverse."))
    steps_mix: Optional[Tuple[int, ...]] = Field(
        None,
        json_schema_extra={'expand': False},
        description=(
            "If set: per-sample step counts drawn with EXACT per-value counts (stratified) "
            "from these values; x is zero-padded to max(steps_mix) and each sample's true "
            "length rides in the dataset 'n' array. Mutually exclusive with steps — when "
            "steps_mix is set, steps is dropped and ignored. Deliberately a TUPLE, not a "
            "list: pydantic coerces YAML lists to tuples, while param_utils._extract_axes "
            "grid-expands every list field and has_list_in_a_field() blocks path generation "
            "(the list form of steps stays a grid axis; the tuple typing dodges both mechanisms)."
        ))
    query: Optional[QueryParams] = Field(
        None, description="Retroactive-query task (see QueryParams); exclusive with steps_mix.")
    heads: Optional[Tuple[Union[Literal['position', 'displacement', 'velocity', 'acceleration'], LeakyHead, WindowHead], ...]] = Field(
        None, json_schema_extra={'expand': False}, description=(
            "Extra targets read from the SAME walks and reservoir run, one readout each, logged per head in "
            "logging.targets (glm.ReadoutGroup, un-indexed) under head_names: each quantity at the walk's last "
            "step, so one input is read at several integration depths (acceleration input: acceleration 0, "
            "velocity 1, position 2), a LeakyHead ({lam: 0.5}: the position of an integrator that forgets old "
            "steps) or a WindowHead ({w: 3}: the sum of the last w input steps). y stays the task's position. Stored with the walks, so it enters the data hash when set. A "
            "tuple, like steps_mix, so it is neither a grid axis nor a block on path generation."))
    washout: Union[int, List[int]] = Field(0, description=(
        "Unscored random steps before each walk, so the walk starts from a sample-dependent state "
        "instead of the shared reset state (the origin's reference). Each step is a real walk step "
        "drawn at random from the dataset, from its own seeded stream. Like the cue, processing "
        "only: the raw walks do not change."))
    cue: Union[Literal['none', 'ones', 'zeros', 'rest', 'hold'], List[str]] = Field('none', description=(
        "Constant input for cue_length unscored steps after the washout, before the walk: 'ones' / 'zeros' "
        "set every input bit (the extreme codes of the encoding, e.g. base2's largest and smallest value), "
        "'rest' is the code of a zero step, 'hold' is the perturbation's no-op input (free ticks; from the "
        "reset state, an input-free warmup). The walk then starts from the cue's state, a reference if the "
        "cue drives every sample to the same one."))
    cue_length: Union[int, List[int]] = Field(10, description="Steps of the cue (ignored at cue 'none').")

    strategy: Union[DynamicParams, List[DynamicParams]] = Field(
        default=DynamicParams(
            name='SimpleRandomWalkStrategy',
        ),
        description="Strategy configuration"
    )

    boundary: Union[DynamicParams, List[DynamicParams]] = Field(
        default=DynamicParams(
            name='PolygonBoundary',
            params={'n_sides': 4, 'radius': 1.0, 'rotation': math.pi/4, 'stretch_x': 1.0, 'stretch_y': 1.0}
        ),
        description="Boundary configuration"
    )

    @model_validator(mode='before')
    def _drop_steps_when_steps_mix_set(cls, values):
        # steps_mix wins over steps (deliberate drop, not a raise,
        # because a strict mutual-exclusion validator would false-positive on every
        # generate_param_combinations revalidation: _item_at re-validates from
        # P.model_dump(), which ALWAYS carries both keys (steps at its default).
        if isinstance(values, dict) and values.get('steps_mix') is not None:
            values.pop('steps', None)
        return values

    @model_validator(mode='after')
    def _check_query(self):
        if self.query is None:
            return self
        # a silent query port (no mix) may ride on a mixed-length walk: the linear task then builds the query
        # task's reservoirs, since content seeding hashes the port widths (provenance.reservoir_content)
        if self.steps_mix is not None and self.query_mix:
            raise ValueError("a query (query.mix) and steps_mix are mutually exclusive")
        first = 0 if self.query.count == 'back' else 1   # q 0 asks for the origin: a code only 'back' has
        bad = [q for q in (self.query.mix or ()) if not first <= q <= self.steps]
        if bad:
            raise ValueError(f"query.mix values must lie in {first}..steps={self.steps}, got {bad}")
        if self.query.lower is not None:
            if not self.query_mix:
                raise ValueError("query.lower needs query.mix (the upper bounds)")
            if any(not 0 <= a < self.steps for a in self.query.lower) or not self.query.asked:
                raise ValueError(f"query.lower values must lie in 0..steps-1 and below some q, got {self.query.lower}")
        return self

    @model_validator(mode='after')
    def _check_head_names(self):
        if len(set(self.head_names)) != len(self.head_names):
            raise ValueError(f"dataset.heads repeat a name: {self.head_names}")
        shortest = min(self.steps_mix) if self.steps_mix else self.steps
        wide = [h.name for h in self.heads or () if isinstance(h, WindowHead) and h.w > shortest]
        if wide:
            raise ValueError(f"window heads {wide} are wider than the shortest walk ({shortest} steps)")
        return self

    @model_validator(mode='after')
    def _check_lead_in(self):
        if isinstance(self.washout, list) or isinstance(self.cue, list) or isinstance(self.cue_length, list):
            return self   # not yet expanded
        if self.washout < 0 or self.cue_length < 1:
            raise ValueError("washout must be >= 0 and cue_length >= 1")
        if self.cue not in ('none', 'ones', 'zeros', 'rest', 'hold'):
            raise ValueError(f"unknown cue {self.cue!r}")
        if self.lead_in and self.query_mix:
            raise NotImplementedError("a lead-in (washout / cue) is not implemented for the query task")
        return self

    @property
    def lead_in(self) -> int:
        """Unscored steps before the walk: the washout, then the cue."""
        if isinstance(self.washout, list) or isinstance(self.cue, list) or isinstance(self.cue_length, list):
            return 0
        return self.washout + (self.cue_length if self.cue != 'none' else 0)

    @property
    def input_ports(self) -> tuple[str, ...]:
        """The walk, and the query when the task asks one (see DatasetParameters.input_ports)."""
        return (WALK, QUERY) if self.query is not None else (WALK,)

    @property
    def head_names(self) -> tuple[str, ...]:
        """The heads' log names, in target order."""
        return tuple(h if isinstance(h, str) else h.name for h in self.heads or ())

    @property
    def query_mix(self):
        """The query steps actually asked (None: no query, or a silent query port)."""
        return self.query.mix if self.query else None

    @model_validator(mode='after')
    def update_path_after_init(self):
        self.path = self._generate_path()
        return self

    @property
    def strategy_obj(self):
        """Property that constructs the strategy object using factory"""
        return strategy_factory(self.strategy)
    
    @property
    def boundary_obj(self):
        """Property that constructs the boundary object using factory"""
        return boundary_factory(self.boundary)

    @property
    def init_obj(self):
        from project.path_integration.code.dataset_init import PathIntegrationDatasetInit
        return PathIntegrationDatasetInit()
        
    def _generate_path(self) -> Path:
        """Generate path based on parameters"""
        if self.has_list_in_a_field(): # not yet expanded (doesnt check recursively)
            return

        strategy_str = self.strategy.name[:3].upper()  # First 3 chars of name
        strategy_hash = self._hash_params(self.strategy.params)
        resolution_bits = self.strategy.params.model_dump().get('resolution_bits', None)
        res_str = f'res-{resolution_bits}' if resolution_bits is not None else 'res-cont'

        boundary_str = self.boundary.name[:3].upper()  # First 3 chars of name
        boundary_hash = self._hash_params(self.boundary.params)

        # Full hash of all data-generating fields — catches any param not explicit in the path above
        full_hash_dict = {
            'coordinate': self.coordinate,
            'output_coordinate': self.output_coordinate,
            'dimensions': self.dimensions,
            'steps': self.steps,
            'mode': self.mode,
            'strategy': self.strategy.model_dump(),
            'boundary': self.boundary.model_dump(),
            'samples': self.samples,
            'seed': self.seed,
            'reset': self.reset,
        }
        # Per-sample mixes and heads enter the hash ONLY when set (an unconditional None entry would
        # move every cached npz). Of the query only the mix shapes the raw data; its count, hold and
        # port (input_layer) are processing, so their arms share one npz.
        for mix in ('steps_mix', 'query_mix'):
            if getattr(self, mix):
                full_hash_dict[mix] = sorted(getattr(self, mix))
        if self.query_mix and self.query.lower is not None:
            full_hash_dict['query_lower'] = sorted(self.query.lower)
        if self.heads:   # ordered: head t is targets[:, t]
            full_hash_dict['heads'] = [h if isinstance(h, str) else h.model_dump() for h in self.heads]
        full_hash = self._hash_dict(full_hash_dict, n_chars=8)

        # s-mix segment lists the sorted mix; 'steps' only when no mix (mutually exclusive)
        s_segment = (f's-mix-{"-".join(map(str, sorted(self.steps_mix)))}'
                     if self.steps_mix else f's-{self.steps}')
        if self.query_mix:
            s_segment += f'_q-{"-".join(map(str, sorted(self.query_mix)))}'
            if self.query.lower is not None:
                s_segment += f'_a-{"-".join(map(str, sorted(self.query.lower)))}'
        return (
            Path('data/path_integration')
            / f'c-{self.coordinate}'
            / f'oc-{self.output_coordinate}'
            / f'd-{self.dimensions}'
            / s_segment
            / f'm-{self.mode}'
            / strategy_str
            / strategy_hash
            / res_str
            / boundary_str
            / boundary_hash
            / self._base_data_path()
            / full_hash
            / 'dataset.npz'
        )

    def update_path(self):
        """Update the path based on current parameters"""
        self.path = self._generate_path()


class KQGRPathIntegrationDatasetParams(KQGRDatasetParams, PathIntegrationDatasetParams):
    """PathIntegration dataset augmented with KQGR fields (tau, evaluation).

    steps_mix / query are ALLOWED here: the train universe carries them
    (training) alongside tau/tau_mode (kqgr freeze). The kqgr probe never
    consumes that framing — build_kqgr_probe starts from kqgr_pool(), so the
    probe only ever sees plain fixed-length walks (with a silent query port,
    so the model keeps its width).
    """

    def kqgr_pool(self) -> 'KQGRPathIntegrationDatasetParams':
        # Defined HERE, not on PathIntegrationDatasetParams: KQGRDatasetParams
        # precedes it in the MRO and its default would shadow a base override.
        D = self.model_copy(deep=True)
        if D.steps_mix:
            D.steps = max(D.steps_mix)   # the widest training window
            D.steps_mix = None
        if D.query:                      # the query is task framing, not input statistics;
            D.query = D.query.model_copy(update={'mix': None})   # the port stays (model width)
        D.heads = None                   # so are the extra targets
        D.update_path()
        return D
