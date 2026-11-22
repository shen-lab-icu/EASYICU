"""Assertions for the user-authorized omission shared by the card surfaces."""


def assert_covariate_omission_option(options, omitted_covariates):
    option_id = "remove_unoperationalizable_covariates"
    assert not any(option["option_id"].startswith("drop_covariate__") for option in options)
    assert [
        (option["kind"], option["action"], option["omitted_covariates"])
        for option in options
        if option["option_id"] == option_id
    ] == [("decision", "drop_covariate", omitted_covariates)]
    return option_id
