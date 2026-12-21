# Regional PAD research code

This repository contains the training, evaluation, diagnostics and plotting code. Both notebooks start with empty outputs. Keep the directories together and run each notebook in its own directory.

1. Follow [the environment and data instructions](Upgrade/README.md) in Upgrade. Run MultiDataset.ipynb to extract features, train the appearance models and generate results. Run python audit.py after executing the complete notebook.
2. Open Revision/RegionalPAD.ipynb in the same environment. It fits the source and landmark classifiers, generates the diagram and figures, and checks the reconstructed detector. For a scripted run use python notebook.py from Revision. Four official CelebA annotation files are downloaded and checked in ARRAY_CACHE/official. The experiment uses landmark metadata for 202,599 records.
3. Install draw.io Desktop and put drawio on PATH for automatic PDF export. If the executable is absent the notebook still writes Architecture.drawio. The figure builder downloads the five credited icons on first use. Check the usage terms for each asset before distribution.

The auxiliary models predict cosmetic attributes. The original presentation attack results are historical aggregates. Training the reconstructed PAD network requires authorized attack labels and image files.

The optional PAD training cell accepts PAD_MANIFEST or data/portraits.json with 1,572 aligned portrait records, including 853 verified attacks. Each JSON object contains file relative to the manifest, label (0 bona fide or 1 attack), group for related images, integer fold and boxes containing seven source-pixel rectangles in left, top, right, bottom order. Use forehead, image-left eye, image-right eye, image-left cheek, nose, image-right cheek and mouth/chin. This is a reconstructed schedule. The original acquisition, fold assignments and scoring protocol require the authors' records. [MSU requires a signed SiW-Mv2 release agreement](https://cvlab.cse.msu.edu/pdfs/DRA_form_SIWMv2.pdf).

## Diagram credits

Keep the icon credits alongside the graphic. [Face recognition by Iconic Artisan](https://www.flaticon.com/free-icon/face-recognition_18052512) and [Neural network by Freepik](https://www.flaticon.com/free-icon/neural-network_16849039), [warning shield by Freepik](https://www.flaticon.com/free-icon/warning-shield_1832), [focus target by VectorPortal](https://www.flaticon.com/free-icon/focus-target_12178141) and [verified shield by Design View](https://www.flaticon.com/free-icon/verified-shield_16416127) via Flaticon. Author review of third-party illustration and photograph reuse terms is necessary before distribution. The project includes no standalone icon library.
