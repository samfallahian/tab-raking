"""Third-party baseline comparisons for TabJEPA-Flow.

Deliberately outside `src/tabjepa`: nothing in the main package imports from here, so
the baselines can depend on the pipeline (for the schema, the split and the evaluator)
without the pipeline ever depending on them.
"""
