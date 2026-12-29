# JUNO

JUNO produces daily NetCDF maps of ocean temperature fronts and eddies in the Atlantic. Thermal fronts mark boundaries between water masses with different sea-surface temperatures (SST). The project maps them using satellite SST analyses and model forecasts. A separate workflow maps the outlines and movement of eddies from AVISO trajectory data.

+ATLANTIC CoLAB and FEUP developed this work for *JUNO – Robotic exploration of Atlantic waters*, with support from FLAD.

## Daily products

Each filename carries the **date represented by the data**. Paths below are relative to the project's `data/` directory.

| Product | Source and coverage | Output |
| --- | --- | --- |
| MUR thermal fronts | JPL MUR v4.1 satellite SST analysis via NOAA CoastWatch ERDDAP. Uses the 09:00 UTC field from **two days before** the run, on a 0.01° grid covering 35–45°N, 19–5°W. | `MUR_daily_fronts_netcdf/YYYYMMDD00.nc` |
| CMEMS thermal fronts | Copernicus Marine daily 1/12° global ocean model. Uses the near-surface temperature forecast (about 0.5 m depth) for **seven days after** the run and clips the result to the Atlantic study area. | `CMEMS_daily_fronts_netcdf/YYYYMMDD00.nc` |
| AVISO eddies | Near-real-time cyclonic and anticyclonic eddy trajectories. Each map shows the latest available outline per track and its centroid positions from the preceding seven days through the product date, inclusive. | `AVISO_netcdf/eddies_YYYYMMDD.nc` |

Both front products contain `sst` in °C and three independent detection layers. A value of `1` marks a detected front. Other cells are NaN or masked, including land. MUR stores two-dimensional latitude–longitude arrays. CMEMS also includes a one-step time dimension.

## How the maps are made

- **Canny** smooths the SST field and links temperature edges using two gradient thresholds. The MUR implementation uses the Atlantic open-ocean mask to suppress coastline edges.
- **Belkin–O’Reilly (BOA)** applies selective median filtering and measures the temperature gradient. The daily scripts flag values at or above 0.05 for MUR and 0.6 for CMEMS.
- **Cayula–Cornillon (CCA)** examines overlapping windows for two distinct temperature populations and traces the boundary where each population forms a coherent patch.
- **AVISO eddies** uses the track IDs and contours supplied by AVISO. The script groups observations by track, computes polygon centroids and renders four masks in memory. The NetCDF stores cyclonic outlines and centroids in `cyc_shape` and `cyc_centr`, with `anticyc_shape` and `anticyc_centr` for anticyclonic eddies.

The [analysis notebooks](notebooks/) include single-day examples and historical frontal probability maps. These maps show how often each detector identified a front at a grid cell over a selected period. The daily front scripts share the [BOA](src/BOA.py) and [CCA](src/CayulaCornillon_xarray.py) implementations.

## Company server pipeline

The company server runs three Python jobs and five rsync jobs each day. Cron starts them at fixed times in the **server's local time zone**. The project lives at `/home/colabatlantic2/projects/JUNO`, and all three scripts use `/home/colabatlantic2/anaconda3/envs/juno/bin/python`.

### 09:15 · Generate the two thermal-front products

The MUR and CMEMS scripts start independently. Each downloads one temperature field, applies Canny, BOA and CCA, and writes the SST field and the three detection layers into one NetCDF. For example, on a **10 September 2026** run:

| Job | Source file saved under `data/` | Processing and expected output under `data/` |
| --- | --- | --- |
| [MUR](src/MUR_daily_fronts_netcdf3.py) | `MUR_daily_data/sst_20260908.nc` | Downloads the 8 September satellite analysis for the regional grid and uses the open-ocean shapefile to mask the Canny detections. Writes `MUR_daily_fronts_netcdf/2026090800.nc`. |
| [CMEMS](src/CMEMS_daily_fronts_netcdf.py) | `CMEMS_daily_data/CMEMS_2026-09-17.nc` | Downloads the 17 September forecast, runs the detectors on the near-surface model field, then clips the SST and fronts to the Atlantic study area and adds the forecast time. Writes `CMEMS_daily_fronts_netcdf/2026091700.nc`. |

A same-day rerun refreshes that job's source file and output. The following morning each script advances its target date by one day, so a failed generation can leave a gap in the front archive.

### 10:01 and 10:15 · Distribute available products

Each row is a separate rsync invocation. Ripples transfers use SSH. NAS2 transfers write to the mounted filesystem on the company server.

| Time | Local source under `data/` | Destination |
| --- | --- | --- |
| 10:01 | `MUR_daily_fronts_netcdf/` | `ramp@ripples.lsts.pt:/home/ramp/colab/` |
| 10:01 | `MUR_daily_fronts_netcdf/` | `/mnt/nas2/data_lake/MURThermalFronts` |
| 10:15 | `CMEMS_daily_fronts_netcdf/` | `/mnt/nas2/data_lake/CMEMSThermalFronts` |
| 10:15 | `AVISO_netcdf/` | `ramp@ripples.lsts.pt:/home/ramp/colab/eddies` |
| 10:15 | `AVISO_netcdf/` | `/mnt/nas2/EDDIES_AVISO` |

Each transfer scans the source directory and copies missing or changed files. There is no completion check between Python and rsync. MUR has 46 minutes from launch to its scheduled transfer, and CMEMS has one hour. If a file is still being written, rsync can encounter an unfinished product. A completed file that missed its transfer can be picked up on the next day's scan.

### 12:45 · Fill gaps in the eddy archive

1. The [eddy script](src/eddies_cron_complete_no_images.py) reads the AVISO catalogue and selects the latest cyclonic and anticyclonic trajectory files. It takes the end date from the cyclonic filename and compares it with the dated files in `data/AVISO_netcdf/`.
2. It looks for missing dates from the earliest local product through that end date. An empty archive starts with the latest available date. If all dates are present, the job exits before downloading the trajectories.
3. When dates are missing, the script downloads the two trajectory files into `data/AVISO_data/`. It uses `ncks` to retain the track IDs, times, positions and contours. For each missing date, it selects regional observations from the preceding seven days through that date, renders the outlines and centroid positions in memory, and writes `data/AVISO_netcdf/eddies_YYYYMMDD.nc`. It removes intermediate files after processing.

The morning transfers have already run by 12:45. An eddy file generated on 10 September will therefore normally reach **both Ripples and NAS2 at 10:15 on 11 September**, whatever observation date appears in its filename.

### Checking a run

**Paths and dependencies.** In this checkout, set `JUNO_DATA_DIR=/home/colabatlantic2/projects/JUNO/data` to align the front scripts with the server's rsync paths. Their default is `/app/data`. Both expect `atlantic_shapefile/aoi_atlantic_clip.shp` and its sidecar files under the data directory. CMEMS reads `COPERNICUS_USERNAME` and `COPERNICUS_PASSWORD`, or falls back to `copernicus_login.txt` there. The scheduled eddy script uses the company data paths directly and requires `EDDIES_USER`, `EDDIES_PASS` and the NCO `ncks` command.

Start with the expected product date in the local output directory. If the file is absent, check the producing script's `src/<script-name>.log`. The eddy log also reports the latest AVISO date and the number of missing dates, so a run with zero new files can be normal. If the local file exists but has not reached Ripples, check its modification time against the transfer window and read `/home/colabatlantic2/logs/rsync_juno.log` (MUR) or `/home/colabatlantic2/logs/rsync_juno_eddies.log` (AVISO). These logs and the Python logs are overwritten on each run. For NAS2, check the destination directory directly because the supplied cron entries specify no transfer log.

The repository also includes a [Docker deployment guide](docs/Docker.md). The [container crontab](docker/juno.cron) has its own schedule and uses a different eddy script.

## Credits

The front implementations draw on work shared by Shihe Ren (Canny), Benjamin Galuardi (BOA), and Joaquim Luís and Paulo Oliveira (CCA)
