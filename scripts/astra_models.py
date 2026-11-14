"""Model settings only; importing this module performs no I/O or network work."""

DEFAULT_MODEL = "gpt-6.1-sol"
LEGACY_MODEL = "gpt-6-astra"
SUPPORTED_MODELS = (DEFAULT_MODEL, LEGACY_MODEL)
REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")
CONTEXT_WINDOW_TOKENS = 1_050_000


def validate_model(model, effort="medium"):
    if model not in SUPPORTED_MODELS:
        raise ValueError("Unsupported motion-supervisor model")
    if effort not in REASONING_EFFORTS:
        raise ValueError("This model requires low, medium, high, xhigh, or max reasoning")
    return model
