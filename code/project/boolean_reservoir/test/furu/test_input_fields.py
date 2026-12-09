"""pytest: analyze_design_choices.input_fields reads the input fan-out from both results versions, and raises when it
is missing, since a missing fan-out would pool every fan-out into one group (it loaded as None, silently, on the
results-version-2 code before the fix)."""
import pytest

from project.boolean_reservoir.test.furu.analyze_design_choices import input_fields


def test_version_1_layer_fan_out():
    I = {'perturbation': 'override', 'redundancy': 64, 'ticks': '1', 'n_nodes': 64}
    assert input_fields(I) == {'perturbation': 'override', 'ticks': '1', 'redundancy': 64}


def test_version_2_port_fan_out():
    I = {'perturbation': 'xor', 'ticks': '2', 'ports': {'input': {'encoding': 'base2', 'redundancy': 16}}}
    assert input_fields(I) == {'perturbation': 'xor', 'ticks': '2', 'redundancy': 16}


def test_missing_fan_out_raises():
    with pytest.raises(ValueError, match='no input fan-out'):
        input_fields({'perturbation': 'override', 'ticks': '1', 'ports': {'walk': {'redundancy': 4}}})
