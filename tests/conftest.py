"""Runs the real pipeline on fictional data inside a temporary project folder."""
import hashlib
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest
import yaml

import run_pipeline
from fictional_panel import make_fictional_panel
from mutual_fund_ml import config as project_config


@contextmanager
def use_project_root(root):
    """Points every pipeline path at `root`, so no real project file is touched."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(project_config, "get_project_root", lambda: Path(root))
        yield


class Project:
    def __init__(self, root, is_local=False):
        self.root = Path(root)
        self.is_local = is_local
        with use_project_root(self.root):
            self.config = project_config.load_config()
        paths = self.config["paths"]
        self.raw_path = self.root / paths["raw_data_dir"] / paths["raw_filename"]

    def _require(self, path):
        """Private data may be absent (skip). Fictional data must exist (fail)."""
        if self.is_local and not path.exists():
            pytest.skip(f"Private data not available: {path.name}")
        assert path.exists(), f"The pipeline did not create {path.name}"
        return path

    def raw_file(self):
        return self._require(self.raw_path)

    def raw(self):
        return pd.read_excel(self.raw_file(), sheet_name="Rawdata")

    def processed(self, mode):
        folder = self.root / self.config["paths"]["processed_data_dir"]
        path = self._require(folder / f"modelling_dataset_{mode}.csv")
        return pd.read_csv(path).rename(columns={"Unnamed: 0": "row_id"})

    def raw_hash(self):
        return hashlib.sha256(self.raw_file().read_bytes()).hexdigest()


def build_fictional_project(root, edit_config=None):
    """Creates the project, then runs validation and preprocessing in both modes."""
    config = project_config.load_config()
    if edit_config:
        edit_config(config)
    config_path = Path(root) / "config" / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    project = Project(root)
    project.raw_path.parent.mkdir(parents=True)
    panel = make_fictional_panel(config["schema"]["pca_variables"])
    panel.to_excel(project.raw_path, sheet_name="Rawdata", index=False)
    project.original_hash = project.raw_hash()

    with use_project_root(root):
        run_pipeline.run_validate()
        for mode in ("explanatory", "forecasting"):
            run_pipeline.run_preprocess(mode)
    return project


@pytest.fixture(scope="session")
def fictional_project(tmp_path_factory):
    return build_fictional_project(tmp_path_factory.mktemp("fictional"))


@pytest.fixture(params=["fictional", "private"])
def project(request):
    """Fictional data always runs. Private data runs where present, otherwise skips."""
    if request.param == "fictional":
        return request.getfixturevalue("fictional_project")
    return Project(project_config.get_project_root(), is_local=True)
