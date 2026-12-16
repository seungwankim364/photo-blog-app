"""Agents that look at a photo and decide how to edit it. Each one is a short loop:
the model calls a tool, the tool does the work in code (warp, crop, measure) and
shows the model the result, until the model calls finish.

The models only ever return numbers and short reasons. Every edit is applied by
our own code to the original file, so colors and pixels are never generated.
"""
