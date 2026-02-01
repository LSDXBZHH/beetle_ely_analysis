# Code and Data Analysis for Elytral Phenotype Study

```
.
├── Color/        # Color feature extraction
│
├── R/       # R scripts
│
├── demo_data/          # Example input data
│
├── Segmentation/          # Elytra segmentation
│
├── SIMCLR/               # Morphological feature extraction
│
├── forest_plot.py            
│
├── xgboost.py             
│
├── seg_demo.ipynb            # Demo code for elytral segmentation
│
└── README.md

```





## Environment and Dependencies

The code has been tested under the following software environment:

### Python Packages

- `torch` == 1.9.0+cu111
- `mmcv` == 2.0.0
- `mmsegmentation` == 1.2.1
- `numpy` == 1.24.4
- `matplotlib` == 3.4.3
- `opencv-python` == 4.8.1.78





```
seg_demo
```

The demo performs:

- Automatic segmentation of dorsal-view beetle images
- Output of  elytral mask for subsequent feature extraction