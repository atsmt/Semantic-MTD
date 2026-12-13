"""JSON config loading with single-level inheritance.

A config may name a base file with ``"_base": "nyu_base.json"`` (relative to the
config's own folder). The config is deep-merged on top of the base: nested dicts
merge key by key, every other value replaces the base value.
"""

import copy
import json
import os


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str) -> dict:
    with open(path, encoding='utf-8') as f:
        cfg = json.load(f)
    base = cfg.pop('_base', None)
    if base:
        cfg = deep_merge(load_config(os.path.join(os.path.dirname(path), base)), cfg)
    return cfg
