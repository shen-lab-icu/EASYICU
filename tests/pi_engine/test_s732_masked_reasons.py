from easyicu.pi_engine.errors import mask, masked_cause


def test_typed_reason_discards_value():
    assert mask("unsupported_database:secret_key") == "unsupported_database"
    assert mask("unsupported_database: secret_key") == "unsupported_database"
    assert (
        masked_cause(ValueError("unsupported_database:secret_key"))
        == "ValueError: unsupported_database"
    )


def test_non_ascii_message_has_explicit_fallback():
    assert masked_cause(ValueError("不支持的数据库: 示例")) == (
        "ValueError: <message not ASCII; reason unavailable>"
    )
    assert mask("错误: 123") == "<message not ASCII; reason unavailable>"


def test_exception_reason_precedes_message():
    exc = ValueError("other_reason:private_key")
    exc.reason = "missing_feature"
    assert masked_cause(exc) == "ValueError: missing_feature"
    del exc.reason
    exc.code = "unsupported_feature"
    assert masked_cause(exc) == "ValueError: unsupported_feature"


def test_redacted_message_requires_informative_text():
    fallback = "<message not ASCII; reason unavailable>"
    assert (
        masked_cause(ValueError("无法读取文件 /data/x/y.parquet"))
        == f"ValueError: {fallback}"
    )
    assert mask("错误: 12345 abcdef0123456789") == fallback
    assert mask("... /private/file 12345 abcdef0123456789") == fallback
    exc = ValueError("无法读取文件 /data/x/y.parquet")
    exc.reason = "missing_source"
    assert masked_cause(exc) == "ValueError: missing_source"
    assert mask("failed at /private/secret with 12345 and abcdef0123456789") == (
        "failed at <path> with # and <id>"
    )
