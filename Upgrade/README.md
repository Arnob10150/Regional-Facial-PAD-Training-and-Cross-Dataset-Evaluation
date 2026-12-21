# Training and evaluation

## What the code learns

The input is a single aligned portrait and a requested annotation scheme. The MT output estimates whether the portrait belongs to the makeup directory. The CelebA output estimates the Heavy_Makeup annotation. Neither output estimates presentation attack status. The Male field is used in a diagnostic control only. No appearance-based decision should be used to grant or deny access.

SPIGA and the ImageNet-pretrained MobileNetV2 encoder stay fixed. The training routine initializes all supervised projections and classifiers anew. It fits the global and local branches and six fusion classifiers for each of three seeds. The primary seed adds three full-face loss controls and one local loss control. All partitions stay fixed across these runs. The notebook reports a single internal held-out evaluation per task. It does not use the official CelebA test set.

## Input sources

- [BeautyGAN Makeup Transfer dataset publication](https://doi.org/10.1145/3240508.3240618) and [archive record](https://github.com/InanBerkin/Styled-Makeup-Synthesis-and-Removal). The download is a RAR5 archive with a legacy .zip filename. Only the two image-label directories are used.
- [CelebA distribution](https://huggingface.co/datasets/flwrlabs/celeba) at revision 2d738f56e0e7f925ea36ae7c808ea925264aacec. The configuration is img_align+identity+attr. Training shards 00000 and 00001 of 00019 each supply 8,567 rows. Selection follows shard order. It is not a random sample of the full collection.
- [SPIGA](https://github.com/andresprados/SPIGA) with WFLW weights and [MobileNetV2](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth) with ImageNet weights. Checks are in prepare.py.

Use the source providers' terms, including applicable noncommercial research limits. Source photographs, per-portrait feature caches and third-party model weights are excluded from the archives. The local results folder includes derived per-record information. Keep it private. Review the terms before distributing trained checkpoints or predictions.

## Run from the Upgrade directory

Keep all Python modules alongside the notebook. Use a CUDA-enabled Python 3.13 environment. The run used a 12 GB RTX 3060, PyTorch 2.7.1 with CUDA 11.8, and 7-Zip. Reserve about 12 GB of working space outside the manuscript folder. The project defaults to a dedicated ArrayPAD26 folder under the system temporary directory. For a fresh run set ARRAY_CACHE to a new empty directory with adequate free space before starting Python or Jupyter. The default path of 7z.exe is C:\Program Files\7-Zip\7z.exe. Set ARRAY_7Z to override it.

In a clean virtual environment with CUDA support use these commands.

```powershell
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-deps spiga==0.0.6
python -m ipykernel install --user --name python313 --display-name "Python 3.13"
python datasets_local.py
python -u build_notebook.py run
```

The last command regenerates and executes the notebook and overwrites the local results. Use a separate working copy to preserve the supplied run. A different kernel name can be set using ARRAY_KERNEL. Interactive execution works by opening MultiDataset.ipynb with its working directory set to Upgrade and running all cells after provisioning the data. If a provider changes its access procedures, obtain authorized files from that provider and place them in ARRAY_CACHE as MT.zip, full0.parquet and full1.parquet. Rerun datasets_local.py for integrity tests. Pretrained weights reside under ../work. The original run used the same SPIGA wheel unpacked in ../work/vendor and setuptools 80.9.0 to provide pkg_resources.

### Integrity and repeatability

sources.json records the three file hashes. The CelebA hashes are checked against the pinned distribution. The MT archive is tested with 7-Zip and its locally measured digest is compared with the recorded value. The preprocessing stage computes fixed descriptors from complete dataset records. Previously completed feature blocks are reused. The provenance check compares every cached input digest, label and metadata record with the verified inputs before fitting. If changing preprocessing, use a new cache so descriptors are recomputed.

The split uses a graph over supplied identities and perceptual neighbours. Its seed is 87. Training seeds are 2026, 2027 and 2028. The primary seed is fixed in advance. Threshold selection and checkpoint selection use validation data. Hardware kernels and floating point arithmetic can introduce small run-to-run differences. The replay test uses an absolute tolerance of 0.003 for normalized maps and scores. All three runs save trained modules and per-run diagnostics. The primary run also saves attribution arrays for plotting.

