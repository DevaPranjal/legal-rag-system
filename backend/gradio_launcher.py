"""Gradio launcher for Legal RAG application."""

import subprocess
import sys


def main():
    """Launch the Gradio application."""
    subprocess.run(
        [sys.executable, "-m", "src.gradio_app"],
        check=True,
    )


if __name__ == "__main__":
    main()
