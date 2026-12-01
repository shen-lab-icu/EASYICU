"""Resolve portable extension arguments against the installed declaration."""

from .methods_ext import _survival_table_binding as survival
from .methods_ext.registry import discover
from .receipts import read_analysis


def replay_extension_arguments(args, ctx):
    if args["method"] not in survival.SURVIVAL_BUILD_KEY_METHODS:
        return args
    params = args["params"]
    build = read_analysis(ctx)["tables"][params["table_path"]]
    return args | {"params": params | {"table_path": survival.build_table_key(build)}}


def recipe_extension_schema(args, minimum):
    methods, _ = discover()
    model = methods[args["method"]].params_model
    model.model_validate(args["params"], context={"min_cell": minimum})
    return model.model_json_schema()
