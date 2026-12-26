"""Compatibility command. Keep conflicting copies, even with a different index."""
from k34_sync import copy, main


if __name__ == "__main__":
    main(sync=False)
