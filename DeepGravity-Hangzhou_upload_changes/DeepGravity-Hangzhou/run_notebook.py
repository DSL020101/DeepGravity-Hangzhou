"""Open or execute the Hangzhou notebook using project-local runtime files."""

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
NOTEBOOK = PROJECT_ROOT / "notebooks" / "hangzhou_inference.ipynb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run all cells and save the executed notebook")
    args = parser.parse_args()

    runtime = PROJECT_ROOT / ".runtime"
    directories = {
        "TEMP": runtime / "temp",
        "TMP": runtime / "temp",
        "JUPYTER_DATA_DIR": runtime / "jupyter-data",
        "JUPYTER_CONFIG_DIR": runtime / "jupyter-config",
        "JUPYTER_RUNTIME_DIR": runtime / "jupyter-runtime",
        "IPYTHONDIR": runtime / "ipython",
        "MPLCONFIGDIR": runtime / "matplotlib",
    }
    for name, directory in directories.items():
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(directory)
    tempfile.tempdir = None
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONNOUSERSITE"] = "1"

    if importlib.util.find_spec("ipykernel") is None:
        raise RuntimeError("Install the notebook dependencies from environment.yml in the active environment")
    kernelspec = directories["JUPYTER_DATA_DIR"] / "kernels" / "deepgravity-hangzhou"
    kernelspec.mkdir(parents=True, exist_ok=True)
    (kernelspec / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "DeepGravity Hangzhou",
        "language": "python",
    }, indent=2), encoding="utf-8")

    print("Python {}".format(sys.executable), flush=True)
    print("Notebook {}".format(NOTEBOOK), flush=True)
    print("Runtime {}".format(runtime), flush=True)
    if args.execute:
        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        import nbformat
        from nbclient import NotebookClient

        notebook = nbformat.read(str(NOTEBOOK), as_version=4)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
        client = NotebookClient(
            notebook, timeout=600, kernel_name="deepgravity-hangzhou",
            resources={"metadata": {"path": str(PROJECT_ROOT)}},
        )
        client.execute()
        nbformat.write(notebook, str(NOTEBOOK))
        print("All cells completed and outputs saved", flush=True)
    else:
        from notebook.notebookapp import NotebookApp

        NotebookApp.launch_instance(argv=["--notebook-dir=" + str(PROJECT_ROOT), str(NOTEBOOK)])


if __name__ == "__main__":
    main()
