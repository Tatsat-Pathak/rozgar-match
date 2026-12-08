import os

# transformers can download speed-up "kernels" from the Hugging Face Hub when a model switches to training mode.
# We do not need them; downloading remote code also hurts reproducibility and can hit Hub rate limits.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # harmless Windows cache warning