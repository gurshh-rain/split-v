import os

# Apple silicon memory limits for the MPS allocator, as ratios of the GPU's recommended working set (11.8 GB on a
# 16 GB M5). Video training changes the token count every batch, so the caching allocator keeps buffers of
# hundreds of sizes; with the defaults (high 1.7) it grew to 12 GB and pushed the rest of the machine into swap,
# stalling training. Low = start freeing cached buffers (~5.9 GB), high = raise out-of-memory (~8.3 GB) instead of
# swapping. Must be set before torch initialises MPS; export the variables to override on a bigger machine.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.7")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")
