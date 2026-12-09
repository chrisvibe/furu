import re
from pydantic import BaseModel, Field, model_validator, field_validator, field_serializer, PrivateAttr, ConfigDict, computed_field
import yaml
from typing import Annotated, Dict, Any, List, Union, Optional, Literal
from pathlib import Path
from benchmark.path_integration.parameter import PathIntegrationDatasetParams, KQGRPathIntegrationDatasetParams
from benchmark.temporal.parameter import TemporalDatasetParams, KQGRTemporalDatasetParams
from benchmark.neurogym.parameter import NeuroGymDatasetParams, KQGRNeuroGymDatasetParams
from project.boolean_reservoir.code import legacy
from project.boolean_reservoir.code.utils.param_utils import pydantic_init, DynamicParams, CallParams, ExpressionEvaluator, expand_ticks
import copy
from shutil import copy as shutil_copy
pydantic_init()


def deep_merge(base: dict, override: dict) -> dict:
    if not isinstance(base, dict) or not isinstance(override, dict):
        return copy.deepcopy(override)

    # Type-Swap Protector: if dataset type changes, discard base entirely
    if 'name' in base and 'name' in override and base['name'] != override['name']:
        return copy.deepcopy(override)

    merged = copy.deepcopy(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


EncodingName = Literal['base2', 'base2_lsb', 'primes', 'tally', 'binary_embedding', 'gray', 'rate',
                       'delta_sigma', 'delta_sigma_free', 'base2_delta_sigma', 'phase', 'hamming_weight']

class PortParams(BaseModel):
    """One named input port (InputParams.ports): how its values become its input bits (the encoder
    fields, which BooleanEncoder reads with the layer's seed) and when those bits are written.
    Across steps: the ports of one phase are written in the same input steps, the phases follow each
    other in increasing order, and a port is silent before its phase and held after it
    (encoding.compose_ports). Within a step: serial spreads the port's bits over sub-steps
    (InputParams.substeps)."""
    model_config = ConfigDict(extra='forbid')
    encoding: Union[EncodingName, List[EncodingName]] = Field('base2', description="Binary encoding type")
    interleaving: Union[int, List[int]] = Field(0, description=(
        "Multidimensionsional weaving of inputs, int dictates group size. n=1: abc, def -> ad, be, cf -> adb, ecf | "
        "n=2: abcd, efgh -> ab, ef, cd, gh -> abef, cdgh"))
    features: Union[int, List[int]] = Field(1, description="Values per input step before binary encoding")
    resolution: Union[int, List[int]] = Field(description="Bits per value before redundancy")
    redundancy: Union[int, List[int]] = Field(1, description="Copies of each encoded bit")
    permute: Optional[Union[str, List[str]]] = Field(None, description=(
        "Permutation of (features, redundancy, resolution) dims applied during redundancy expansion. "
        "E.g. '021' interleaves the redundancy copies. None = block repeat."))
    phase: Union[int, List[int]] = Field(0, description="When the port is written (see the class docstring)")
    serial: Union[Literal['feature', 'bit', None], List[Literal['feature', 'bit', None]]] = Field(None, description=(
        "Sub-steps within a step: None writes the port's bits in one sub-step; 'feature' writes one value "
        "after the other, 'bit' one encoded bit (with its redundancy copies) after the other."))

    @field_validator('features', 'resolution', 'redundancy')
    @classmethod
    def _positive(cls, v, info):
        if any(x < 1 for x in (v if isinstance(v, list) else [v])):
            raise ValueError(f"port {info.field_name} must be >= 1")
        return v

    @field_validator('phase')
    @classmethod
    def _non_negative(cls, v):
        if any(x < 0 for x in (v if isinstance(v, list) else [v])):
            raise ValueError("port phase must be >= 0")
        return v

    @model_validator(mode='after')
    def _serial_needs_the_block_layout(self):
        """A serial port's sub-steps are runs of its bits (the encoder's block layout)."""
        if any(isinstance(v, list) for v in (self.serial, self.permute, self.interleaving)):
            return self
        if self.serial and (self.permute or self.interleaving):
            raise ValueError("a serial port needs permute None and interleaving 0")
        return self

    @property
    def bits(self) -> int | None:
        """The port's input bits (None while a field is an unexpanded grid list)."""
        f, r, k = self.features, self.resolution, self.redundancy
        return None if any(isinstance(v, list) for v in (f, r, k)) else f * r * k

    def groups(self) -> list[range] | None:
        """The port's bits (0-based, within the port) that each of its sub-steps writes (see serial):
        values are runs of resolution x redundancy bits, an encoded bit a run of its redundancy copies."""
        if self.bits is None or isinstance(self.serial, list):
            return None
        run = {None: self.bits, 'feature': self.resolution * self.redundancy, 'bit': self.redundancy}[self.serial]
        return [range(i, i + run) for i in range(0, self.bits, run)]


class InputParams(BaseModel):
    """The input layer: its ports, how a step's input bits are written into the input nodes
    (perturbation), how many input nodes, and the reservoir ticks after each input sub-step. Every
    size is derived from the ports (bits, substeps), never stored."""
    model_config = ConfigDict(extra='forbid')
    seed: Optional[int] = Field(
        None, description="Random seed, None disables seed")
    perturbation: Union[Literal['xor', 'and', 'or', 'override'], List[Literal['xor', 'and', 'or', 'override']]] = Field(
        'xor', description=(
            "How the incoming input bit is combined with the current I-node state. "
            "'override': I[i] ← input[i] (pure replacement). "
            "'xor': I[i] ← I[i] ⊕ input[i]. "
            "'and': I[i] ← I[i] & input[i]. "
            "'or':  I[i] ← I[i] | input[i]. "
            "Only I-nodes are written; w_bi defines which input bits map to which I-nodes."
        ))
    ports: Dict[str, PortParams] = Field(default_factory=dict, description=(
        "The input ports by name, one per input the dataset feeds (its input_ports). Their bits sit side "
        "by side in this order (B), and a later port's edges are each node's more significant inputs "
        "(wiring.input_rank), so a silent port leaves the others' tables as they were. No ports: no input."))
    n_nodes: Optional[Union[int, List[int]]] = Field(
        None, description="Input nodes (I); None: one per input bit. A dump writes None for that default.")
    ticks: Union[str, List[str]] = Field(
        '1', description=(
            "Reservoir ticks after each input sub-step: one count for every sub-step, or one per sub-step "
            "('2{3}1{2}': three 2-tick sub-steps, then two 1-tick ones). Ticks per step = sum(ticks_expanded)."))

    @model_validator(mode='after')
    def _derive(self):
        """n_nodes follows the bits unless set; ticks give one count or one per sub-step."""
        if self.n_nodes is None and self.bits is not None:
            self.n_nodes = self.bits
        if self.ticks_expanded is not None and len(expand_ticks(self.ticks)) not in (1, len(self.substeps)):
            raise ValueError(f"ticks {self.ticks!r}: one count, or one per sub-step ({len(self.substeps)})")
        return self

    @field_serializer('n_nodes')
    def _n_nodes_default(self, v):
        return None if v == self.bits else v

    @property
    def bits(self) -> int | None:
        """The input bits: the ports side by side (None while a port field is an unexpanded grid list)."""
        widths = [p.bits for p in self.ports.values()]
        return None if None in widths else sum(widths)

    @property
    def substeps(self) -> list[list[int]] | None:
        """The input bits (0-based) each sub-step of an input step writes, in order: sub-step k writes
        every port's k-th group (PortParams.groups), the ports starting together. At least one sub-step,
        empty without input, so a step always ticks."""
        out, start = [], 0
        for p in self.ports.values():
            groups = p.groups()
            if groups is None:
                return None
            for k, g in enumerate(groups):
                if k == len(out):
                    out.append([])
                out[k].extend(start + i for i in g)
            start += p.bits
        return out or [[]]

    @property
    def ticks_expanded(self) -> str | None:
        """Ticks after each sub-step, one character each (None while unexpanded)."""
        if isinstance(self.ticks, list) or self.substeps is None:
            return None
        t = expand_ticks(self.ticks)
        return t * len(self.substeps) if len(t) == 1 else t

    @property
    def port(self) -> PortParams:
        """The layer's one port: what a dataset with one input feeds (DatasetParameters.input_ports)."""
        if len(self.ports) != 1:
            raise ValueError(f"one input port expected, got {list(self.ports)}")
        return next(iter(self.ports.values()))

    def port_slice(self, name: str) -> slice:
        """Port `name`'s bits within the layer's input bits (the ports side by side, in order)."""
        start = 0
        for n, c in self.ports.items():
            if n == name:
                return slice(start, start + c.bits)
            start += c.bits
        raise KeyError(f"no input port {name!r} (have {list(self.ports)})")


_INIT_PATTERN = re.compile(
    r'^(random|zeros|ones|every_other)(-warmup(-\d+)?)?$'
)


class ReservoirParams(BaseModel):
    seed: Optional[int] = Field(
        None, description="Random seed, None disables seed")
    n_nodes: Optional[Union[int, List[int]]] = Field(
        None, description="Number of reservoir nodes (R) excluding input nodes (I)")
    p: Union[float, List[float]] = Field(
        0.5, description="Probability for 1 in LUT (look up table)")
    reset: Optional[Union[bool, List[bool]]] = Field(
        True, description=(
            "If True, reset states_parallel to initial_states at the start of each forward() call. "
            "Set False for tasks where reservoir state must persist across calls "
            "(e.g. path integration with continuous trajectories)."
        ))
    init: Union[str, List[str]] = Field(
        'random',
        description=(
            "Init strategy: base or base-warmup or base-warmup-N. "
            "Base: random | zeros | ones | every_other. "
            "'-warmup' warms up for ticks[0] ticks; '-warmup-N' warms up for exactly N ticks."
        )
    )

    @field_validator('init', mode='before')
    @classmethod
    def _validate_init(cls, v):
        for item in (v if isinstance(v, list) else [v]):
            if not _INIT_PATTERN.match(str(item)):
                raise ValueError(
                    f"Invalid init strategy '{item}'. "
                    f"Expected base[-warmup[-N]] where base ∈ "
                    f"{{random, zeros, ones, every_other}}"
                )
        return v


# TODO add w_out and distribution like in input_layer. atm we assume full readout of R
class OutputParams(BaseModel):
    seed: Optional[int] = Field(
        None, description="Random seed, None disables seed")
    n_nodes: Union[int, List[int]] = Field(
        1, description="Dimension of output data")
    activation: Optional[Union[str, List[str]]] = Field(
        None, description=(
            "Activation applied to the linear readout output. "
            "Also controls what forward() returns and how O-node states are set: "
            "None → forward() returns raw linear readout, O-nodes set to (raw > 0.5); "
            "'sigmoid' → forward() returns sigmoid output, O-nodes set to (sigmoid > 0.5). "
            "Default None (linear) is correct for regression (the 'gaussian' GLM), for "
            "MSE reporting on classification, and for BCEWithLogitsLoss (sigmoid is applied "
            "inside the loss). "
            "Use 'sigmoid' only when the criterion is BCELoss, which expects inputs in (0,1). "
            "With optim='bernoulli' (Bernoulli/logit GLM fit) None is "
            "correct: fit and decision rule (P(y=1|x)>0.5 ⟺ logit>0) operate on the raw logit, "
            "and the fitter applies the sigmoid itself for the reported CE loss. "
            "WARNING: combining 'sigmoid' with optim='gaussian' is incorrect — "
            "the Gaussian/identity GLM minimises MSE on the pre-sigmoid output so the training "
            "objective and evaluation are mismatched; use None (linear readout) whenever the "
            "Gaussian family is in the optimizer sweep."
        ))
    encoding: Optional[Union[Literal['binary', 'bipolar'], List[Literal['binary', 'bipolar']]]] = Field(
        "binary", description="Encoding of reservoir states for readout: 'binary'={0,1}, 'bipolar'={-1,1}")
    mode: Optional[Union[Literal['final-state', 'summed'], List[Literal['final-state', 'summed']]]] = Field(
        "final-state", description="'final-state': single readout from final state. 'summed': sum readouts from all steps, activation applied once on the sum.")
    heads: Optional[List[Literal['final-state', 'summed']]] = Field(
        None, json_schema_extra={'expand': False}, description=(
            "Readout heads fitted on ONE reservoir run (shared forward passes and seeds: a "
            "paired comparison, ~40% cheaper than a mode grid axis). Each head is fitted "
            "exactly as a single-mode run of that mode; results land per head in "
            "logging.heads, and loaders expand them into one row per head. Exclusive with a "
            "mode LIST (the grid axis = separate runs, independent seeds); mode is then the "
            "model's own readout and defaults to the first head."))

    @field_validator('mode', 'heads', mode='before')
    @classmethod
    def _legacy_readout_names(cls, v):
        return legacy.readout(v)

    @model_validator(mode='after')
    def _heads(self):
        if self.heads is None:
            return self
        if isinstance(self.mode, list):
            raise ValueError("output_layer: use either heads (one shared run) or a mode list "
                             "(a grid axis of separate runs), not both")
        if not self.heads or len(set(self.heads)) != len(self.heads):
            raise ValueError(f"output_layer.heads must be distinct modes, got {self.heads}")
        if self.mode not in self.heads:
            self.mode = self.heads[0]
        return self


class TrainingParams(BaseModel):
    seed: Optional[int] = Field(
        None, description="Random seed, None disables seed")
    batch_size: Union[int, List[int]] = Field(
        128, description="Number of samples per forward pass")
    criterion: Optional[Union[str, List[str]]] = Field(
        'MSE', description="ML criterion, fex MSE, BCE")
    epochs: Union[int, List[int]] = Field(100, description="Number of epochs")
    accuracy_threshold: Union[float, List[float]] = Field(
        0.5, description="Threshold for generic accuracy metric")
    evaluation: Optional[str] = Field(
        'test', description="test, dev, train etc")
    shuffle: bool = Field(True, description="Shuffle dataset")
    drop_last: bool = Field(True, description="Drop last")
    optim: Union[DynamicParams, List[DynamicParams]] = Field(
        # NOTE: the 'adam' default is a legacy stub that now RAISES at fit time
        # (normalize_family rejects it) — every real config sets optim explicitly.
        default=DynamicParams(name='adam', params={
                              'lr': 1e-3, 'weight_decay': 1e-3}),
        description="Readout fit: GLM family name — 'gaussian' "
                    "(Gaussian/identity GLM, closed form) or 'bernoulli' "
                    "(Bernoulli/logit GLM, Newton–IRLS). One name per family "
                    ": the historical 'ridge'/'logistic' are "
                    "retired and raise at fit time. "
                    "params.alpha = the ONE scale-aware strength; 0 = "
                    "minimum-norm OLS"
    )
    accuracy: Optional[str] = Field(
        None,
        description="Accuracy function: 'Euclidean' or 'Boolean'. None infers from dataset type.",
        json_schema_extra={'expand': False}
    )

    @property
    def accuracy_obj(self):
        from project.boolean_reservoir.code.train_model import EuclideanDistanceAccuracy, BooleanAccuracy
        mapping = {'Euclidean': EuclideanDistanceAccuracy, 'Boolean': BooleanAccuracy}
        if self.accuracy not in mapping:
            raise ValueError(f"Unknown accuracy '{self.accuracy}'. Available: {list(mapping)}")
        return mapping[self.accuracy]().accuracy


class _WiringBase(BaseModel):
    """One block of the patchwork (see wiring.py): source layer(s) → target layer(s).

    Layers: B (input bits), I, R, O, joined with '+' (e.g. source 'I+R'). B only ever
    feeds I, as its own block 'B' → 'I'. Selectors (ChainedSelector chains) restrict the
    block to some source rows / target columns, indexed over the layers as written; the
    block is drawn on the selected nodes only."""
    model_config = ConfigDict(extra='forbid')
    source: str
    target: str
    source_selector: Optional[str] = None
    target_selector: Optional[str] = None

    @field_validator('source', 'target')
    @classmethod
    def _layers(cls, v: str) -> str:
        parts = v.split('+')
        if not all(p in ('B', 'I', 'R', 'O') for p in parts) or len(set(parts)) != len(parts):
            raise ValueError(f"{v!r}: expected distinct layers from B, I, R, O joined with '+' (e.g. 'I+R')")
        return v

    @model_validator(mode='after')
    def _b_only_feeds_i(self):
        if 'B' in self.target.split('+') or ('B' in self.source.split('+') and (self.source, self.target) != ('B', 'I')):
            raise ValueError(f"{self.source}→{self.target}: the input bits B only feed I, as the block 'B' → 'I'")
        return self


class _RandomWiringBase(_WiringBase):
    k_avg: Union[float, str]
    k_min: Union[int, str] = 0
    k_max: Union[int, str] = 'n_nodes'
    self_loops: Optional[Union[float, str]] = None
    mode: Union[str, List[str]] = 'heterogeneous'  # literal, variable reference (e.g. "R_mode"), or grid-search list
    degree: Literal['in', 'out'] = 'in'


class GNMWiring(_RandomWiringBase):
    """G(n,m) random wiring: exactly k_avg*n_nodes edges distributed via pigeonhole."""
    type: Literal['gnm'] = 'gnm'


class GNPWiring(_RandomWiringBase):
    """G(n,p) random wiring: each node's degree drawn from Binomial(k_max-k_min, p)."""
    type: Literal['gnp'] = 'gnp'


# Keep alias for any code that still imports RandomWiring directly
RandomWiring = GNMWiring


class NetworkXWiring(_WiringBase):
    """Wraps any NetworkX graph generator as reservoir wiring.

    Same-layer (source == target): uses nx.<graph.name>(n=tgt_size, **graph.params).
    Cross-layer (source != target): uses nx.bipartite.<graph.name>(n=src_size, m=tgt_size, **graph.params)
    and extracts the biadjacency matrix.

    graph.params values can be numeric literals or structural-variable expressions
    (I_n_nodes, R_n_nodes, src_size, tgt_size, n_nodes, and non-string model.variables).
    """
    type: Literal['networkx'] = 'networkx'
    graph: DynamicParams
    directed: bool = True  # only applies to same-layer; bipartite extraction is always directed
    k_max: Optional[int] = None  # clip in-degree to this value; required for scale-free graphs where hub nodes would overflow the LUT


class ExplicitWiring(_WiringBase):
    """Load a pre-existing graph via any NetworkX reader or converter.

    graph.name: a top-level networkx function, e.g. 'read_edgelist', 'read_adjlist',
                'read_graphml', 'read_gml'. graph.params: its kwargs (e.g. path).
    The loaded graph must have exactly tgt_size nodes (for same-layer wiring)
    or src_size + tgt_size nodes (cross-layer, bipartite extraction).
    graph.params values support structural-variable expressions.
    """
    type: Literal['explicit'] = 'explicit'
    graph: DynamicParams
    directed: bool = True


class PatternWiring(_WiringBase):
    """A fixed mapping (BipartiteMappingStrategy): 'identity', 'zeroes', 'stub-…', 'in-…', 'out-…'.
    Degree-based patterns take their k_avg from model.variables['R_k_avg'], not from the block."""
    type: Literal['pattern'] = 'pattern'
    pattern: str  # 'identity' | 'zeroes'


WiringConfig = Annotated[
    Union[GNMWiring, GNPWiring, NetworkXWiring, ExplicitWiring, PatternWiring],
    Field(discriminator='type')
]


class ModelParams(BaseModel):
    variables: Dict[str, Any] = Field(
        default_factory=dict,
        description="Named scalars used in wiring expressions (e.g. R_k_avg, R_k_min). "
                    "List values trigger grid-search expansion."
    )
    input_layer: InputParams
    reservoir_layer: ReservoirParams
    output_layer: OutputParams
    training: TrainingParams
    wiring: List[WiringConfig] = Field(
        default_factory=list, json_schema_extra={'expand': False}
    )

    @property
    def I(self):
        return self.input_layer

    @property
    def R(self):
        return self.reservoir_layer

    @property
    def O(self):
        return self.output_layer

    @property
    def T(self):
        return self.training

    @property
    def n_nodes(self):
        return self.I.n_nodes + self.R.n_nodes + self.O.n_nodes


class GridSearchParams(BaseModel):
    seed: Optional[int] = Field(
        None, description="Random seed, None disables seed")
    n_samples: Optional[int] = Field(
        1, ge=1, description="Number of samples per configuration in grid search")
    seeding: Literal['index', 'content'] = Field(
        'index', description=(
            "How a job's seed is derived (provenance.py). 'index': from the grid seed, the config index i and the "
            "sample j, so seeds move when the grid's lists change. 'content': from the grid seed, the reservoir's "
            "content and j, so the same reservoir comes back in any grid that contains it."))
    run: List[str] = Field(
        default=['train'],
        description=(
            "Per-config run control: 'train' runs training, 'kqgr' runs KQGR metrics. "
            "Defaults to ['train']. Override per-universe via logging.grid_search.run."
        ),
        json_schema_extra={'expand': False}
    )


class HistoryParams(BaseModel):
    record: Optional[bool] = Field(
        False, description="Reservoir dynamics state recording")
    buffer_size: Optional[int] = Field(
        64, description="Number of batched snapshots per output file")
    save_path: Optional[Path] = Field(
        Path('out/history'), description="Where model is saved when recording history")
    persist_to_disk: Optional[bool] = Field(False, description="Save state history in files not RAM")

class ReservoirMetrics(BaseModel):
    spectral_radius: float | None = None
    lut_p: float | None = None

class TrainLog(BaseModel):
    config: int | None = None
    sample: int | None = None
    # Per-split metrics from _score_splits (train / evaluation / test), one key
    # per metric per split — split-explicit, no bare aliases. T.evaluation
    # ('dev' in the campaigns) is accuracy_dev/loss_dev; the train-vs-dev gap is
    # the generalization signal, test is logged but never used for selection.
    # No 'epoch': the optimizers are closed-form single-shot fits; epoch was a
    # vestige of the removed SGD trainer and had zero readers.
    accuracy_train: float | None = None
    loss_train: float | None = None
    accuracy_dev: float | None = None
    loss_dev: float | None = None
    accuracy_test: float | None = None
    loss_test: float | None = None
    # The loss of the best constant guess on the same rows (the rows' mean; for BCE their base
    # rate): the variance for MSE, the base-rate entropy for BCE. nloss_<split> = loss / null_loss
    # (NMSE, or BCE in units of the entropy): 0 is perfect, 1 no better than the guess.
    null_loss_train: float | None = None
    null_loss_dev: float | None = None
    null_loss_test: float | None = None
    # Fit diagnostics: was the readout fit well-defined? Filled by
    # glm.train_readout; None on rows fitted before these existed (and for the
    # Gaussian family where the field is meaningless). The α=0 Bernoulli
    # well-definedness decision reads fit_converged and
    # fit_lstsq_fallbacks; the collinearity picture is fit_rank and fit_n_unique.
    fit_iters: int | None = None            # Newton steps used, max over output columns; 1 for Gaussian
    fit_converged: bool | None = None       # False if any column stopped without meeting tol on a full step (or ended saturated at alpha=0); always True for Gaussian
    fit_lstsq_fallbacks: int | None = None  # singular-Hessian lstsq Newton steps (IRLS)
    fit_guard_events: int | None = None     # fit-guard activations: IRLS step-halvings + guard stops; Gaussian solver fallbacks
    fit_saturated: bool | None = None       # Bernoulli: the logit saturated on every training row (the fit separates the train set); None for Gaussian
    fit_w_norm: float | None = None         # ||w_slopes||_2, max over output columns — runaway at alpha=0 on separable designs
    fit_n_unique: int | None = None         # unique design rows after dedup (Bernoulli); None for Gaussian
    fit_rank: int | None = None             # numerical rank: matrix_rank(XtX) for Gaussian, matrix_rank(Xu) for Bernoulli

    @property
    def accuracy(self):
        # Pre-6445a2d view-compat alias: the dashboards' bare metric_col
        # 'T_accuracy' historically held the T.evaluation-split metric (dev in
        # the campaigns). The split-explicit keys above are the real fields;
        # this alias keeps the {'accuracy', 'loss'} extraction field-sets and
        # every saved view meaningful. NOT a field: model_dump ignores it.
        return self.accuracy_dev

    @property
    def loss(self):
        return self.loss_dev

    # computed fields: written into the row with the rest, so fast (unvalidated) loads read them too;
    # None where the null loss is missing (rows from before it was logged) or 0 (a constant target)
    @computed_field
    @property
    def nloss_train(self) -> float | None:
        return _ratio(self.loss_train, self.null_loss_train)

    @computed_field
    @property
    def nloss_dev(self) -> float | None:
        return _ratio(self.loss_dev, self.null_loss_dev)

    @computed_field
    @property
    def nloss_test(self) -> float | None:
        return _ratio(self.loss_test, self.null_loss_test)

    @property
    def nloss(self):
        return self.nloss_dev


def _ratio(a, b):
    return a / b if a is not None and b else None


class KQGRMetrics(BaseModel):
    config: int | None = None
    sample: int | None = None
    # readout-representation ranks: what the ridge readout actually sees
    # (summed per-step states in summed mode, final state otherwise)
    kq: int | None = None
    gr: int | None = None
    delta: int | None = None
    # final-state ranks: Snyder's original construction, kept for
    # comparability with Snyder 2012/2013 (identical to kq/gr/delta in
    # final-state output mode)
    kq_last: int | None = None
    gr_last: int | None = None
    delta_last: int | None = None
    # steps-axis retention ranks (gr_steps_probe): only computed when the
    # universe's native KQGR runs on the resolution axis (PI), where the
    # stock GR never probes multi-step retention. delta_steps = kq - gr_steps.
    gr_steps: int | None = None
    gr_steps_last: int | None = None
    delta_steps: int | None = None
    tau_steps: int | None = None
    # the setting measured: filled in kqgr_sweep entries only (a plain kqgr row's
    # setting is its universe's dataset fields)
    tau: int | None = None
    tau_mode: str | None = None
    evaluation: str | None = None
    independent: bool | None = None

class WalkQueryMetrics(BaseModel):
    """The walk x query split of the readout states (tasks with a walk_query_probe: PI's
    retroactive query): every KQ walk under every q, split two-way into walk, query and
    interaction parts (kq_and_gr_metric.walk_query_split). Its own procedure, so its own group."""
    kq: int | None = None                 # rank of every walk under every query
    rank_walk: int | None = None
    rank_query: int | None = None
    rank_interaction: int | None = None
    interaction_energy: float | None = None
    interaction_share: float | None = None

class HeadLog(BaseModel):
    """One readout head's measurements of a shared reservoir run (output_layer.heads).
    One group per measurement procedure; a procedure that does not apply leaves its
    group None. Same groups as LoggingParams' single-mode fields."""
    train: TrainLog | None = None                 # the task readout: one fit for every row
    step_readouts: TrainLog | None = None         # one readout per step, each row scored by its q's (query tasks)
    train_by_q: dict[str, TrainLog] | None = None            # train on the rows asking each q ('q<v>')
    step_readouts_by_q: dict[str, TrainLog] | None = None    # step_readouts on the rows asking each q (q >= 1)
    targets: dict[str, TrainLog] | None = None    # one readout per named target, scored on every row (dataset.heads)
    kqgr: KQGRMetrics | None = None               # walk KQ / GR ranks
    kqgr_sweep: dict[str, KQGRMetrics] | None = None   # the same, per dataset.sweep setting (same reservoir)
    walk_query: WalkQueryMetrics | None = None    # walk x query split of the states (query tasks)


class LoggingParams(BaseModel):
    timestamp_utc: Optional[str] = Field(None, description="timestamp utc")
    out_path: Path = Field(
        Path('out'), description="Where to save all logs for this config")
    save_path: Optional[Path] = Field(
        Path('out'), description="Where last run was saved")
    last_checkpoint: Optional[Path] = Field(
        None, description="Where last checkpoint was saved")
    grid_search: Optional[GridSearchParams] = Field(None)
    history: HistoryParams = Field(
        default_factory=HistoryParams, description="Parameters pertaining to recoding of reservoir dynamics")
    universe: str | None = None
    reservoir_id: str | None = Field(None, description="The reservoir's content + seeds (provenance.py)")
    results_version: int | None = Field(None, description="provenance.RESULTS_VERSION the row was made under")
    git_commit: str | None = Field(None, description="The commit the grid ran on, '+dirty' with uncommitted changes")
    train: TrainLog | None = None
    step_readouts: TrainLog | None = None
    train_by_q: dict[str, TrainLog] | None = None
    step_readouts_by_q: dict[str, TrainLog] | None = None
    targets: dict[str, TrainLog] | None = None
    kqgr: KQGRMetrics | None = None
    kqgr_sweep: dict[str, KQGRMetrics] | None = None
    walk_query: WalkQueryMetrics | None = None
    heads: dict[str, HeadLog] | None = Field(
        None, description="Per-head measurement groups (HeadLog) of an output_layer.heads run (else the groups above)")
    reservoir_metrics: ReservoirMetrics | None = None
    save_keys: Optional[List[str]] = Field(
        default=['parameters', 'w_bi', 'graph', 'wiring',
                 'init_state', 'lut', 'weights'],
        description="Only save these model objects",
        json_schema_extra={'expand': False}  # Mark as non-expandable
    )

    @field_validator('save_keys', mode='before')
    @classmethod
    def _convert_string_to_list(cls, v):
        if isinstance(v, str):
            return [v]
        return v

    @property
    def M(self):
        return self.kqgr

    @property
    def T(self):
        return self.train


class UniverseWrapper:
    """Lazy wrapper that deep-merges universe overrides into child Params on access."""

    def __init__(self, mother: 'Params', overrides: dict):
        self._mother = mother
        self._overrides = overrides or {}
        self._cache: dict = {}

    def __getattr__(self, name: str) -> 'Params':
        if name.startswith('_'):
            raise AttributeError(name)
        if name not in self._cache:
            if name in self._overrides:
                merged = deep_merge(self._mother.model_dump(), self._overrides[name])
                self._cache[name] = Params(**merged)
            else:
                self._cache[name] = self._mother
        return self._cache[name]

# =============================================================================
# YAML CONFIGURATION GUIDE
# =============================================================================
# When crafting YAML configuration files, the `wiring` blocks can accept both 
# hardcoded numbers and mathematical string equations. 
# 
# Follow these three rules to avoid "Variable Soup" and crashes:
#
# 1. STRUCTURAL VARIABLES (Auto-injected - DO NOT declare in `variables`):
#    The system automatically calculates and provides the following variables 
#    based on your network size. You can use them freely in any string equation:
#      - I_n_nodes : Number of nodes in the Input layer
#      - R_n_nodes : Number of nodes in the Reservoir layer
#      - src_size  : Total number of nodes sending connections in a wiring block
#      - tgt_size  : Total number of nodes receiving connections in a wiring block
#      - n_nodes   : Alias for tgt_size
#    *Example usage:* k_max: "R_n_nodes"
#
# 2. CUSTOM HYPERPARAMETERS (MUST declare in `variables`):
#    If you invent a variable name because you want to grid-search it or easily
#    tweak it from the top of the file, you MUST define it in the `variables:` 
#    block under `model:`. If the math engine sees a string it doesn't recognize, 
#    it will crash.
#    *Example usage:* k_avg: "R_k_avg"  <-- R_k_avg must be in variables block
#
# 3. HARDCODED CONSTANTS (No quotes, no variables):
#    If a value is static and won't be modified by a grid search or override, 
#    just write the number. Do not create unnecessary variables.
#    *Example usage:* k_min: 0
#
# EXAMPLE WIRING BLOCK:
#    - type: random
#      source: R
#      target: R
#      k_avg: "R_k_avg"      # Custom hyperparameter (Rule 2)
#      k_min: 0              # Hardcoded constant (Rule 3)
#      k_max: "R_n_nodes"    # Auto-injected structural variable (Rule 1)
# =============================================================================

class Params(BaseModel):
    version: Literal['1.0'] = Field('1.0', description="Config schema version — bump when breaking changes require migration")
    model: ModelParams
    logging: LoggingParams = Field(LoggingParams())
    dataset: Optional[Union[KQGRTemporalDatasetParams, KQGRPathIntegrationDatasetParams, KQGRNeuroGymDatasetParams, PathIntegrationDatasetParams, TemporalDatasetParams, NeuroGymDatasetParams]] = None
    multiverse_overrides: Optional[dict] = Field(default=None, json_schema_extra={'expand': False})

    _universes: Optional[UniverseWrapper] = PrivateAttr(default=None)

    @model_validator(mode='after')
    def _check_ports(self):
        """The input layer's ports are the dataset's input_ports, by name (none named: one port, or
        none for a reservoir that runs without input)."""
        if self.dataset is not None:
            feeds, names = self.dataset.input_ports, tuple(self.model.input_layer.ports)
            if (set(names) != set(feeds)) if feeds is not None else len(names) > 1:
                raise ValueError(f"the dataset feeds the input ports {feeds or '(one, any name)'}; "
                                 f"input_layer.ports must match, got {names or 'none'}")
        return self

    @property
    def U(self) -> UniverseWrapper:
        if self._universes is None:
            self._universes = UniverseWrapper(self, self.multiverse_overrides)
        return self._universes

    @property
    def M(self):
        return self.model

    @property
    def L(self):
        return self.logging

    @property
    def D(self):
        return self.dataset

    @property
    def dataset_init_obj(self):
        return self.D.init_obj

    @property
    def accuracy_obj(self):
        from project.boolean_reservoir.code.train_model import EuclideanDistanceAccuracy, BooleanAccuracy
        from benchmark.path_integration.parameter import PathIntegrationDatasetParams
        if self.M.T.accuracy is not None:
            return self.M.T.accuracy_obj
        # Infer from dataset type so existing YAML configs need no changes
        if isinstance(self.D, PathIntegrationDatasetParams):
            return EuclideanDistanceAccuracy().accuracy
        return BooleanAccuracy().accuracy


def load_yaml_config(filepath):
    with open(filepath, 'r') as file:
        config = yaml.safe_load(file)
    params = Params(**config)
    return params

def save_yaml_config(base_model: BaseModel, output_dir_path: Path, file_name='parameters', copy_from_original_file_path=None):
    if copy_from_original_file_path:
        shutil_copy(copy_from_original_file_path, output_dir_path / (file_name + '_original.yaml'))
    _save_yaml_config(base_model, output_dir_path / (file_name + '_short.yaml'), exclude_none=True, exclude_defaults=True)
    _save_yaml_config(base_model, output_dir_path / (file_name + '.yaml'))

def _save_yaml_config(base_model: BaseModel, filepath: Path, **kwargs):
    with open(filepath, 'w') as file:
        yaml.dump(base_model.model_dump(**kwargs), file)
