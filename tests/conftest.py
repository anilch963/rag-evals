import os

# Both libraries report usage by default, and DeepEval does it from a pytest plugin.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
