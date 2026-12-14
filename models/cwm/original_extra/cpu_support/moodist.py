"""Import-time stand-in for `moodist` (Meta's CUDA distributed backend). `cwm/common/environment.py` imports it at
module level (fastgen's cache imports that module for metrics) but only calls it when setting up a distributed
"moodist" backend, which single-process CPU inference never does."""
