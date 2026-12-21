# Regional PAD research code

This repository contains the training, evaluation, diagnostics and plotting code. Both notebooks start with empty outputs. Keep the directories together and run each notebook in its own directory.

1. Follow [the environment and data instructions](Upgrade/README.md) in Upgrade. Run MultiDataset.ipynb to extract features, train the appearance models and generate results. Run python audit.py after executing the complete notebook.
2. Open Revision/RegionalPAD.ipynb in the same environment. It fits the source and landmark classifiers, generates the diagram and figures, and checks the reconstructed detector. For a scripted run use python notebook.py from Revision. Four official CelebA annotation files are downloaded and checked in ARRAY_CACHE/official. The experiment uses landmark metadata for 202,599 records.
3. Install draw.io Desktop and put drawio on PATH for automatic PDF export. If the executable is absent the notebook still writes Architecture.drawio. The figure builder downloads the five credited icons on first use. Check the usage terms for each asset before distribution.

The original disguise and SiW-Mv2 images are access-controlled. A fresh NUAA print-attack experiment extracts frozen MobileNetV2 features and refits class-balanced logistic classifiers. Run print_pad.py and nuaa_experiment.py from Revision after provisioning the NUAA archive described by the manuscript. This tests printed-photo attacks and does not assess makeup disguise.

A reconstructed network forward pass is executable from Revision/RegionalPAD.ipynb. Original training requires the authors' authorized image files, labels, splits and SiW-Mv2 access.

## Diagram credits

Keep the icon credits alongside the graphic. [Face recognition by Iconic Artisan](https://www.flaticon.com/free-icon/face-recognition_18052512) and [Neural network by Freepik](https://www.flaticon.com/free-icon/neural-network_16849039), [warning shield by Freepik](https://www.flaticon.com/free-icon/warning-shield_1832), [focus target by VectorPortal](https://www.flaticon.com/free-icon/focus-target_12178141) and [verified shield by Design View](https://www.flaticon.com/free-icon/verified-shield_16416127) via Flaticon. Author review of third-party illustration and photograph reuse terms is necessary before distribution. The project includes no standalone icon library.
