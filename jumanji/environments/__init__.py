# Copyright 2022 InstaDeep Ltd. Apache-2.0.
import sys


def is_colab() -> bool:
    return "google.colab" in sys.modules


def is_notebook() -> bool:
    return "ipykernel" in sys.modules
