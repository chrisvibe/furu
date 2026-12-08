"""Reading configs and data written under old names. Every shim lives here and is entered from two places only:
OutputParams' validator (configs, and stored params validated into Params) and load_save.explode_heads (every row a
grid load or probe reads). Retiring a shim is deleting it here and, with the last one, this module and both calls.

readout names (2026-11-02): the readouts took the papers' names, 'final-state' (was 'classification') and 'summed'
(was 'time-series'). Old rows carry the old names in model.output_layer.mode / .heads and as logging.heads keys.
Retire once no data from before the rename is read: furu's final run re-run on the new names, and hegg's
preliminary runs no longer read.
"""

READOUT_NAMES = {'classification': 'final-state', 'time-series': 'summed'}


def readout(v):
    """A readout name, or a list of them, under its current name; anything else passes through."""
    if isinstance(v, (list, tuple)):
        return type(v)(READOUT_NAMES.get(x, x) if isinstance(x, str) else x for x in v)
    return READOUT_NAMES.get(v, v) if isinstance(v, str) else v


def upgrade_row(d: dict) -> dict:
    """A stored params dict under the current names, renamed in place (the caller's freshly parsed dict)."""
    O = ((d.get('model') or {}).get('output_layer')) or {}
    for k in ('mode', 'heads'):
        if k in O:
            O[k] = readout(O[k])
    L = d.get('logging') or {}
    if L.get('heads'):
        L['heads'] = {readout(h): log for h, log in L['heads'].items()}
    return d
