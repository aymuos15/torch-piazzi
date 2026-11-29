# Data

Notebooks and scripts that need a dataset download it into `data/downloads/` the first time they run, and reuse it afterwards. The folder is ignored by git: nothing in it is committed, and you can delete it at any time to free the space (the next run downloads again).

- **Location.** `data/downloads/` at the root of the repository. The notebooks find it from the folder they run in. Set the environment variable `PIAZZI_DATA_DIR` to use another folder, for example to share one download between several clones or git worktrees. In Google Colab, which does not clone the repository, the data goes to `data/downloads/` in the session's working directory and disappears with the session.
- **Adding a dataset.** Download into `data/downloads/<dataset>/`, check for the file first, and list the dataset in the table below with its source, size, licence or terms, and the notebooks that use it.

| Dataset | Used by | Source | Size |
|---|---|---|---|
| `deepfluoro/subject01/volume.nii.gz`: the CT of subject 1 of the DeepFluoro dataset | `notebooks/xray_registration.ipynb` | [`eigenvivek/xvr-data`](https://huggingface.co/datasets/eigenvivek/xvr-data) on Hugging Face, as used by the [`nanodrr`](https://github.com/eigenvivek/nanodrr) tutorials; the DeepFluoro dataset is by Grupp et al., *Automatic annotation of hip anatomy in fluoroscopy for robust and efficient 2D/3D registration*, International Journal of Computer Assisted Radiology and Surgery 15, 759-769 (2020), and the dataset card asks users to cite it and respect its licence (CC BY-NC 4.0 for DeepFluoro; non-commercial use) | 94 MB |
| `nist/<problem>.dat`: the 27 NIST StRD nonlinear regression data files | `notebooks/nist_strd.ipynb` and `tests/test_nist_benchmark.py` | [NIST Statistical Reference Datasets](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml), `https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/<problem>.dat`; U.S. government data, in the public domain | 160 KB |
| `bal/problem-49-7776-pre.txt.bz2`: the "Ladybug" problem with 49 cameras and 7776 points | `notebooks/bundle_adjustment.ipynb` | [Bundle Adjustment in the Large](https://grail.cs.washington.edu/projects/bal/) (Agarwal, Snavely, Seitz and Szeliski, *Bundle Adjustment in the Large*, ECCV 2010), `https://grail.cs.washington.edu/projects/bal/data/ladybug/problem-49-7776-pre.txt.bz2`; see the BAL page for the terms of use | 450 KB |

