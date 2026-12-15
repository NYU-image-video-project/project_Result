"""Download and verify the T3 data (stimulus images and sub-01–05 EEG by default) without training."""
from run_t3 import main


if __name__ == "__main__":
    main(prepare_only=True)
