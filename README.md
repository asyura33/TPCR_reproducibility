TPCR minimal reproducibility package
====================================

Root directory
├── data/
│   ├── waypoints_deg_clean.csv
│   ├── worldxy_representative_points.csv
│   └── worldxy_groups_clean.csv
│
├── scripts/
│   ├── m1_nominal_main_0506_add_mc_mp.ipynb
│   └── tpcr_reviewer_figures.py
│
└── README.txt


File description
----------------

data/waypoints_deg_clean.csv
    Cleaned waypoint log exported from the offline programming workflow.
    It contains the external-axis displacement and six joint-angle columns
    used to reconstruct the fixed 7-axis joint path.

data/worldxy_representative_points.csv
    Representative TCP positions in the world coordinate system.
    These points are used to compute local Cartesian path increments for
    fixed-path retiming.

data/worldxy_groups_clean.csv
    Cleaned waypoint-group information used for checking or reproducing
    path segmentation and representative-point grouping. This file is not
    required for the core TPCR calculation but is included for traceability.

scripts/m1_nominal_main_0506_add_mc_mp.ipynb
    Main TPCR notebook. It loads the cleaned waypoint data, generates
    segment-wise retiming candidates, applies the two deployment gates,
    evaluates grey-box power and energy indicators, extracts Pareto fronts
    and representative schedules, runs robustness and local sensitivity
    analyses, and exports the manuscript tables and figure-ready data.
    The current version includes the additional m_c(T) and m_p(T)
    sensitivity calculations.

scripts/tpcr_reviewer_figures.py
    Figure-generation helper script. It reads the exported CSV files from
    the main notebook and regenerates reviewer-facing composite figures,
    including Pareto, baseline-comparison, robustness, and sensitivity plots.


Suggested run order
-------------------

1. Open scripts/m1_nominal_main_0506_add_mc_mp.ipynb.
2. Check that the input paths point to the files in the data/ directory.
3. Run the notebook from top to bottom.
4. The notebook will export result tables and figure-ready CSV files.
5. Run scripts/tpcr_reviewer_figures.py if composite manuscript figures
   need to be regenerated from the exported CSV files.


Expected outputs
----------------

The workflow generates CSV summaries for:
    - nominal TPCR scenario results;
    - representative FAST / BALANCED / ENERGY schedules;
    - TOPP-RA baseline comparison;
    - robustness analysis;
    - one-at-a-time sensitivity analysis including m_c(T) and m_p(T).

It also generates manuscript-ready figures for:
    - admissibility and gate-loss summaries;
    - time--energy Pareto fronts;
    - TOPP-RA comparison;
    - robustness and local sensitivity;
    - parameter-response ranking.
