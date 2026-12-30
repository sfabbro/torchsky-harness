# Benchmark scorecard index

Committed snapshots for tracking throughput leadership over time. Ephemeral run artifacts remain under `benchmarks_results/` (gitignored).

Archive a new snapshot after a full domain sweep:

```bash
pixi run bench-archive-scorecard -- \
  --label main_domains \
  --runs fits=<fits_run_id>,fitstable=<fitstable_run_id>,wcs=<wcs_run_id>,sphere=<sphere_run_id>
```

| Date | Label | FITS smart | Table smart | WCS large-N | Sphere specialized | Deficits | Git SHA | Snapshot |
|---|---|---:|---:|---:|---:|---:|---|---|
| 20260612 | main_domains | 84/84 | 70/70 | 90/90 | 30/30 | 24 | `193e62eec875` | [20260612_main_domains](20260612_main_domains.md) |
| 20260815 | wcs_sphere_spectral_audit | - | - | 0/0 | 2/3 | 4 | `5f911d00c30c` | [20260815_wcs_sphere_spectral_audit](20260815_wcs_sphere_spectral_audit.md) |
| 20260816 | world_layer | - | - | pending VOS | Mac Ishioka map2alm leads; alm2map ~1.2–1.4×; sparse get_values matches healsparse | 1 | local main | [20260816_world_layer](20260816_world_layer.md) |
| 20260817 | world_layer | - | - | CPU 87/90; CUDA 90/90 large-N | Linux SHT not claimed (`934b02fa` nside=128 ~7–11× healpy). Linux `get_values` 0.84–0.95× hs interleaved. Linux `ud_grade` 2.7–3.5× interleaved | see card | `9e65cbc` + `934b02fa` | [20260817_world_layer](20260817_world_layer.md) |
| 20260819 | sht_polar_fft | - | - | - | Linux SHT not claimed. `425af888` nside=128 alm2map ~52×; `b1f02069` 8-thread cap: interpolate 2.5 ms, polar FFT ~280 ms | see card | `425af888` + `b1f02069` | [20260819_sht_polar_fft](20260819_sht_polar_fft.md) |
| 20260820 | world_layer_pending | - | - | superseded by 20260821 | — | — | local | [20260820_world_layer_pending](20260820_world_layer_pending.md) |
| 20260821 | world_layer | - | - | Paper II mixed; TPV fw 0.92×; CUDA vs CPU astropy | moc contains 0.99×; cone/union not claimed | see card | `775762c2` | [20260821_world_layer](20260821_world_layer.md) |
| 20260831 | map_overlap_background | - | - | - | Global overlap graph: 1.635 projected Mpix/s, 244 MB RSS delta, 83.9 MB exact scratch | compact built-ins; custom tiled estimators fail closed | `85010fda` + working tree | [20260831_map_overlap_background](20260831_map_overlap_background.md) |
| 20260929 | smacs_grid_mapping_validation | - | - | - | 512² footprint grid rejected: m50 ties 28.50 AB; F150W ePSF 5.042 vs 4.790 px | three validation batches; no final depth claim | `5d7978e` + `95a11d8` | [20260928_smacs_grid_mapping_validation](20260928_smacs_grid_mapping_validation.md) |
| 20261020 | sht_runtime_policies_macos_arm64 | - | - | - | Hybrid FFT retained; no SpinMPool scheduler change | ATen-range/pocketfft-only/Accelerate-only unavailable; high timing dispersion | torchsky 0.4.0 wheel | [20261020_sht_runtime_policies_macos_arm64](20261020_sht_runtime_policies_macos_arm64.md) |
| 20261023 | optimization_evidence | - | - | target cache and graph accepted | prepared samplers accepted; PCG deferred; triplane rejected | see card | `dcbab25a` + `1684052` | [20261023_optimization_evidence](20261023_optimization_evidence.md) |
| 20261120 | torchsky_device_validation | - | - | - | torchsky suite: CUDA 5564/5754 pass (6 fail), MPS 5552/5723 pass (2 fail); 246/254 device-absent skips pass on the matching device | 5 torchsky bugs (2 root causes), 2 test assumptions | `601968a7` | [20261120_torchsky_device_validation](20261120_torchsky_device_validation.md) |
| 20261227 | defect_finders | - | - | - | Cosmic-CoNN purer on the 0.4 m telescopes (99.4% against 97.4%); on hits of dark frames on FORS2 deepCR and Cosmic-CoNN find more (91% against 87%, 99.5% against 96.6%); torchsky 1.3 times slower than before; odle has no answers yet, and pyradon has none on MeerLICHT | torchsky best or within two points of the best on all five groups for cosmic rays, and best on hits of dark frames on VIMOS and WFI; trails 167 of 180 with 5 unmatched lines, next tools 123 with 91 and 121 with 29; MeerLICHT 64 of 68, next tool 55 | `60cd1f95` | [20261227_defect_finders](20261227_defect_finders/README.md) |
| 20261228 | defect_finders | - | - | - | On Hubble deepCR's networks are purer (ACS 99.2% against 95.2%, WFC3 99.8% against 98.9%), Cosmic-CoNN on the 0.4 m telescopes (99.4% against 97.3%); torchsky worse on OmegaCAM than before (79.5% against 83.3%) and 1.06 times slower | torchsky best or within 2.1 points of the best for cosmic rays from the ground, and best on hits of dark frames of FORS2, VIMOS and WFI; trails 431 of 450 with 30 unmatched lines, next tools 351 with 6 and 431 with 15,426 | `0d578e5f` | [20261228_defect_finders](20261228_defect_finders/README.md) |
| 20261229 | ramps | - | - | - | On Hubble and Roman torchsky takes two to five times as long as the likelihood method, and on MIRI three to nine times as long as the two-point one; on seven of eleven exposures of NIRCam and NIRISS the two-point method leaves fewer high rates, and on MIRI no method is best | Blind, torchsky leaves 97 of a million rates too high on seven fields of Hubble (likelihood 225, Hubble's pipeline 393) and has the fewest wrong rates on all ten simulated exposures of Roman; on JWST, which guided its development, 22 (two-point 44, likelihood 328) | `1d72b470` | [20261229_ramps](20261229_ramps/README.md) |
