"""Resolve portable extension arguments against the installed declaration."""

from .methods_ext.registry import discover


def recipe_extension_schema(args, minimum):
    methods, _ = discover()
    model = methods[args["method"]].params_model
    model.model_validate(args["params"], context={"min_cell": minimum})
    return model.model_json_schema()
