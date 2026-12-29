# `eo_brew.preprocess`

Scene cleaning and radiometric/terrain calibration before feature engineering: cloud and shadow masking, surface reflectance scaling, illumination modeling and topographic correction, per-band normalization, and empirical CDF histogram matching.

::: eo_brew.preprocess
    options:
      members:
        - apply_mask
        - mask_sentinel2_scl
        - mask_landsat_qa
        - scale_reflectance
        - compute_illumination
        - topo_correct
        - normalize_raster
        - hist_match
        - speckle_filter
        - dos_correct
