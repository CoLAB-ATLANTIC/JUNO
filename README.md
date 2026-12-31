# JUNO — Production infrastructure

JUNO produces daily NetCDF maps of ocean temperature fronts and eddies in the Atlantic. Thermal fronts are detected from satellite sea-surface temperature (SST) analyses and ocean model forecasts. Eddy products describe the outlines and movement of cyclonic and anticyclonic eddies using AVISO trajectories.

+ATLANTIC CoLAB and FEUP developed this work for *JUNO – Robotic exploration of Atlantic waters*, with support from [FLAD](https://www.flad.pt/en/).

![Project logos](images/two_logos.png)

This README describes the `juno_infra` branch and its deployment on `gen-prod`. It replaces the legacy `colab2` cron/NAS2 operating instructions for this branch. The legacy deployment is independent and must be coordinated separately during cutover.

## Production architecture

```mermaid
flowchart TD
    G[GitHub: juno_infra] --> W[Developer Git workspace]
    W -->|Explicit deployment| P[Production JUNO scripts]
    N[NASA Earthdata MUR] --> MD[MUR downloader]
    C[Copernicus Marine] --> CD[Shared CMEMS downloader]
    MD --> MR[QNAP MUR raw data]
    CD --> CR[QNAP CMEMS raw data]
    MR --> M[MUR fronts service]
    CR --> F[CMEMS fronts service]
    A[AVISO THREDDS] --> E[Eddies service]
    P --> M
    P --> F
    P --> E
    M --> L[Local NetCDF products]
    F --> L
    E --> L
    L --> Q[QNAP public products]
    M -.->|OnSuccess, delivery paused| R[FEUP Ripples]
    E -.->|OnSuccess, delivery paused| R
```

### Code and execution environment

| Component | Location / identity |
| --- | --- |
| Development checkout | `/data/workspace/luisfigueiredo/JUNO` (example maintainer workspace) |
| Production deployment | `/data/production/workflows/JUNO` |
| Shared Conda environment | `/data/envs/shared/juno` |
| Python executable | `/data/envs/shared/juno/bin/python` |
| Production service account | `juno-runner` (primary group `dataadmin`, supplementary `datausers`) |
| Service configuration | `/etc/systemd/system/` |
| JUNO administration | `/etc/juno/juno_services.py` |

The workspace is a Git checkout for development, testing and version control. The production directory is a separate deployed copy of the necessary scripts and resources, not a second Git checkout. Production scripts are owned by root and executed by the dedicated service account. This allows JUNO to operate without depending on an individual maintainer's login or home directory.

A Git push or pull does **not** update production automatically. Deploy changes explicitly after testing. The production data directory is writable by the service account; code and credentials should remain protected.

## Data locations and products

Raw data are stored on QNAP, mounted on `gen-prod` using NFS. MUR and CMEMS ingestion are separate from front detection. AVISO ingestion is handled directly by the eddies workflow.

| Input | Location |
| --- | --- |
| MUR SST | `/mnt/qnap/raw-data/eo/nasa/mur/temperature/portugal/` |
| CMEMS temperature | `/mnt/qnap/raw-data/models/copernicus/cmems/global-physics/temperature/atlantic/` |
| AVISO trajectories | Downloaded temporarily from AVISO THREDDS when needed |

Local products are stored under `/data/production/workflows/JUNO/data/`. Published products are stored under `/mnt/qnap/products/public/marine/ocean-indicators/`.

| Product | Local subdirectory | QNAP subdirectory | Filename |
| --- | --- | --- | --- |
| MUR fronts | `MUR_daily_fronts_netcdf/` | `thermal-fronts/mur/` | `YYYYMMDD00.nc` |
| CMEMS fronts | `CMEMS_daily_fronts_netcdf/` | `thermal-fronts/cmems/` | `YYYYMMDD00.nc` |
| AVISO eddies | `AVISO_netcdf/` | `eddies/` | `eddies_YYYYMMDD.nc` |

Filenames represent the **data date**, not the processing date. For MUR, the `00` suffix is a filename convention; the source analysis is at 09:00 UTC. Both front products contain `sst` in °C and the `Canny`, `BOA` and `CCA` layers (1 = detected front; other cells are NaN or masked). MUR uses latitude–longitude arrays; CMEMS includes a one-step time dimension. Eddy products contain `cyc_shape`, `cyc_centr`, `anticyc_shape` and `anticyc_centr`.

## Daily processing pipeline

### MUR satellite thermal fronts

1. The independent NASA MUR downloader, installed at `/data/production/tools/mur_downloader`, discovers the latest available JPL MUR v4.1 analysis through NASA Earthdata and retrieves the regional 09:00 UTC SST fields using OPeNDAP. This replaces NOAA CoastWatch ERDDAP, which was unreachable during migration.
2. It maintains a rolling seven-day input selection, covering 35–45°N and 19–5°W at 0.01° resolution (1001 × 1401 grid). SST is stored in Celsius. Existing inputs may be refreshed as needed.
3. [`src/MUR_daily_fronts_infra.py`](src/MUR_daily_fronts_infra.py) reads the recent available QNAP inputs. It applies the Atlantic open-ocean shapefile mask before detection, excluding inland water bodies as well as land, and calculates Canny, BOA and CCA fronts.
4. The script checks the masked SST, coordinates and processing configuration against existing products. Unchanged valid products are reused; changed inputs or algorithm code trigger regeneration. It writes verified NetCDFs locally and publishes them to QNAP. A rolling lookback allows recovery from recent missed runs, but is not an unlimited historical backfill.

The mask and its shapefile sidecars are deployed under `data/atlantic_shapefile/`. NASA data availability determines the latest product date; it is not guaranteed to be exactly two days before execution.

### CMEMS model thermal fronts

The shared CMEMS downloader is located at `/data/production/tools/cmems_downloader`. It supplies daily near-surface temperature fields from the Copernicus Marine 1/12° global physics model (approximately 0.5 m depth). JUNO does not download these inputs itself.

[`src/CMEMS_daily_fronts_infra.py`](src/CMEMS_daily_fronts_infra.py) selects available dated inputs from the current UTC date through the available forecast horizon, applies Canny, BOA and CCA, clips the products to the Atlantic study area and publishes the resulting NetCDFs locally and on QNAP. Unlike the legacy workflow, it is not limited to a single D+7 forecast.

**Upstream dependency:** the CMEMS downloader is maintained separately. Its automatic schedule and operational status were not yet confirmed at the time of this documentation (31 December 2026). JUNO can process available inputs, but successful front processing does not prove that the upstream forecasts are fresh. Confirm ingestion with its maintainer before declaring the complete pipeline operational.

### AVISO eddies

[`src/eddies_daily_infra.py`](src/eddies_daily_infra.py) reads the AVISO THREDDS catalogue for the latest near-real-time cyclonic and anticyclonic trajectory datasets. It uses their common available end date and identifies missing products between the earliest local product and that date. An empty archive starts at the latest common date rather than downloading the entire historical archive.

When products are missing, the script downloads both trajectory files, reads the required observations in bounded blocks, selects regional observations from D−7 through D inclusive, groups observations by track and renders the latest outline and centroid positions. It validates and publishes daily NetCDFs and removes temporary downloads. If no products are missing, it avoids downloading the full trajectories. AVISO publication latency means the latest eddy date may be considerably older than the execution date.

## Scheduling and distribution

The new deployment uses systemd timers and oneshot services rather than cron. All scheduled times below are UTC.

| Timer | Service | Baseline schedule |
| --- | --- | --- |
| `mur-downloader.timer` | `mur-downloader.service` | 06:00 daily |
| `juno-eddies.timer` | `juno-eddies.service` | 08:00 daily |
| `juno-mur.timer` | `juno-mur.service` | 09:15 daily |
| `juno-cmems.timer` | `juno-cmems.service` | 09:15 daily |

The MUR downloader runs as `downloader`; the three JUNO generation services run as `juno-runner`. MUR and CMEMS run independently. The JUNO services have retry controls (20-minute retry delay, four starts per six hours). QNAP publication occurs within each processing workflow, not through separate scheduled rsync jobs.

An additional MUR ingestion at 15:00 and processing at 15:15 UTC has been proposed. Its installation has not been confirmed. Check the effective schedules rather than assuming these additional runs are active:

```bash
sudo systemctl list-timers --all | grep -E 'juno|mur-downloader|cmems'
sudo systemctl show mur-downloader.timer juno-mur.timer -p TimersCalendar
```

### FEUP Ripples delivery — paused pending approval

| Service | Destination |
| --- | --- |
| `juno-ripples-mur.service` | `ramp@ripples.lsts.pt:/home/ramp/colab/` |
| `juno-ripples-eddies.service` | `ramp@ripples.lsts.pt:/home/ramp/colab/eddies/` |

These transfer services are triggered through systemd `OnSuccess=` after successful MUR or AVISO processing, not by fixed transfer timers. They use rsync over SSH, select the expected NetCDF filenames, wait for processing locks and do not delete remote files. CMEMS is published to QNAP only.

Keep delivery paused until management approves the cutover. Verify the current setting before manual tests:

```bash
sudo /etc/juno/juno_services.py disable ripples
sudo /etc/juno/juno_services.py status
```

The pause applies to the new deployment only. The legacy server may still send files independently. Coordinate disabling legacy transfers with the project owner before enabling the new delivery.

After approval, the FEUP administrator must authorize the dedicated public key (`/etc/juno/ripples_ed25519.pub`) for the `ramp` account and provide the SSH host key fingerprint through a trusted channel. Pin the verified fingerprint and check delivery readiness:

```bash
sudo /etc/juno/juno_services.py trust 'SHA256:<verified-fingerprint>'
sudo /etc/juno/juno_services.py check ripples
sudo /etc/juno/juno_services.py enable ripples
```

Do not enable delivery until these checks and management approval are complete.

## Credentials and dependencies

- NASA Earthdata: the downloader uses systemd `LoadCredential` with `/etc/mur-downloader/earthdata.token`. Monitor token expiry (approximately 60 days for the token used during migration) and renew before expiry. Use the downloader's credential configuration procedure; verify its installed location before running it.
- AVISO: configure the private user credential file with `src/eddies_daily_infra.py --configure` using the shared Python environment. The installer imports it into root-protected `/etc/juno/aviso.json`; systemd exposes it to the service via `LoadCredential=aviso.json:/etc/juno/aviso.json`. Never commit credentials.
- CMEMS: credentials and ingestion configuration belong to the separate shared downloader, not JUNO.
- Ripples: dedicated SSH key and pinned host key managed under `/etc/juno/`. Never share the private key.

The shared Conda environment provides Python, NumPy, xarray, netCDF4, SciPy, OpenCV, Matplotlib, geospatial libraries and other dependencies. The new eddy workflow does not require the legacy `ncks` preprocessing step. QNAP mounts and appropriate read/write permissions are required.

## Operations and troubleshooting

Run the following on `gen-prod` with appropriate administrative permissions:

```bash
sudo /etc/juno/juno_services.py status
sudo /etc/juno/juno_services.py check jobs
sudo systemctl list-timers --all | grep -E 'juno|mur-downloader'
```

To manually run processing, first verify that Ripples is paused if external delivery is not authorized. These commands generate real products and may update QNAP; they are not dry runs.

```bash
sudo systemctl start juno-mur.service
sudo systemctl start juno-cmems.service
sudo systemctl start juno-eddies.service
```

Inspect logs using the systemd journal:

```bash
sudo journalctl -u mur-downloader.service --since today --no-pager
sudo journalctl -u juno-mur.service --since today --no-pager
sudo journalctl -u juno-cmems.service --since today --no-pager
sudo journalctl -u juno-eddies.service --since today --no-pager
```

A successful oneshot service normally returns to `inactive (dead)` after completion. Check its result and logs, not just its active state. For missing products, check the raw inputs and their represented dates, QNAP mounts and permissions, processing logs, local output and published copy. For AVISO, zero missing dates can be normal. For MUR, reusing verified products can be normal. An `OnSuccess=` message alone does not establish that Ripples delivery occurred.

## Updating production code

The installer `juno_services.py` originally deployed the required scripts and resources from the checkout. For subsequent individual code updates, work in the Git checkout, test the change, commit and push it, and deploy explicitly while affected services are idle. Example for the shared CCA implementation:

```bash
cd /data/workspace/luisfigueiredo/JUNO
git branch --show-current  # expected: juno_infra
git status
# After editing and testing:
git add src/CayulaCornillon_xarray.py
git commit -m "Describe the CCA change"
git push

# Confirm affected services are not running before deploying.
systemctl is-active juno-mur.service juno-cmems.service
sudo install -o root -g root -m 0644 \
    src/CayulaCornillon_xarray.py \
    /data/production/workflows/JUNO/src/CayulaCornillon_xarray.py

sha256sum src/CayulaCornillon_xarray.py \
    /data/production/workflows/JUNO/src/CayulaCornillon_xarray.py
```

Identical SHA-256 hashes verify identical file contents. Python-only updates do not require a systemd daemon reload; changes to unit files do. Keep the Git commit as a rollback reference and redeploy the previous tested version if necessary. Do not copy personal credentials or overwrite production data when deploying code.

### Migration validation status (31 December 2026)

- Automatic MUR, CMEMS and AVISO processing runs completed successfully and products were present locally and on QNAP.
- NASA MUR ingestion completed successfully.
- The CCA empty-population fix was applied and the workspace and production file hashes were confirmed identical. Validation of the corrected algorithm on production NetCDF inputs remains pending. The fix skips candidate thresholds with an empty temperature population before computing means; valid thresholds are unchanged.
- CMEMS upstream automation and the optional afternoon MUR schedule remain to be confirmed.
- Ripples delivery must remain paused pending management approval and SSH verification.

## Scientific methods

The daily workflows use three independent front detection algorithms. The [analysis notebooks](notebooks/) provide single-day examples and historical frontal probability maps. Both production front scripts share [BOA](src/BOA.py) and [CCA](src/CayulaCornillon_xarray.py). Daily BOA thresholds are 0.05 for MUR and 0.6 for CMEMS, as documented in the existing project. Historical probability maps describe the frequency of detected fronts at each grid cell, rather than a probability estimated by the daily detector.

### Canny Algorithm

It is the most widely used gradient-based algorithm for edge detection in 2D images, developed in 1986. Canny comprises several phases: noise reduction and finding the intensity gradient of the image; non-maximum suppression (which converts thick edges into thin ones); and hysteresis thresholding (to decide which edges are edges and which are not) ([LINK](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)).

In our case, for the detection of fronts in an image, the OpenCV (computer vision library) function .canny() is used based on the Ren et al. (2021) study. Several parameters were optimized like the 8-bit image, the minimum and maximum threshold for hysteresis, the aperture size of the Sobel operator (3x3, 5x5 or 7x7), and the L2gradient (a boolean for calculating the magnitude gradient of the image). For each image (matrix with SST values), a Gaussian filter might be applied, and a mask for the definition of the continental zone. With the application of Canny, the algorithm will return an array of pixel values. If a given pixel has been identified as a front, its value will be 1. Otherwise, it will be 0. Depending on the characteristics of the data we are using, namely the resolution, it will be necessary to vary some parameters of the canny_visualization function to obtain the best possible visualization. That trimming was significant in the case of Multi-Scale Ultra High Resolution (MUR) Sea Surface Temperature (SST) data. We applied a gaussian filter with a specific sigma value to reduce image noise, adapted the aperture size to a 5x5 array instead of 3x3, and changed the threshold limits. It also might be helpful to modify parameters that define the data range that the colourmap covers

We want to acknowledge the collaboration of Dr Shihe Ren, who gently shared his [code based on Matlab scripts](https://github.com/cdmpbp123/frontal_detection) which we adapted to Python.

[Canny frontal probabilities notebook](notebooks/canny_frontal_prob.ipynb)

### Belkin-O'Reilly Algorithm (BOA)

Like Canny, it is also a gradient-based algorithm whose main novelty is using a median filter that simultaneously eliminates noise and preserves fronts. It was developed by Belkin and O'Reilly (2009) and is used for chlorophyll and SST images.  

The code for the BOA [implementation was developed in R](https://rdrr.io/github/galuardi/boaR/man/boa.html) by Benjamin Galuardi (NOAA), and it was then necessary to convert it to Python. In the code, the most critical operations are: finding peaks in 5 directions and the maximum of a 5x5 sliding window, performing a median smoothed on the grid, and applying a mask to define the continental zone.  
  
Simplistically, applying the BOA algorithm to SST images allows us to obtain a matrix in which the value of the pixels corresponds to half the temperature difference between adjacent pixels. Thus, if the SST value of a pixel is 20 and the next pixel has a value of 18, then the difference is 2, so the algorithm will return 1 for this pixel.
 
We have to define a threshold value to obtain a frontal probability matrix. If the resulting pixel value is greater than the threshold, it's considered a front; otherwise, it's not.

[BOA frontal probabilities notebook](notebooks/BOA_frontal_prob.ipynb)

### Cayula-Cornillon Algorithm (CCA)

The Cayula-Cornillon algorithm (CCA) is satellite oceanography's most sophisticated edge detection algorithm (Belkin, 2021). It was developed by Jean-François Cayula and Peter Cornillon in the early 90s (Cayula and Cornillon, 1992, 1995). CCA is based on a histogram approach: a histogram of SST values of all pixels within an image of a front separating two water masses, M1 and M2, would always have two modes corresponding to the water masses M1 and M2, while the front is a place of SST values that correspond to a minimum between the two modes. 

The algorithm presented is used as a Single Image Edge Detector (SIED). Its basic idea is to use overlapping windows to investigate the statistical likelihood of an edge. That trend is found by calculating the histogram and detecting its bimodality and edge cohesiveness. The CCA relies on a combination of methods and operates at the picture, the window and the local level. The resulting edge is not based on the absolute strength of the front but on the relative strength depending on the context, thus making the edge detection temperature scale invariant.

CCA is probably the most used algorithm in studies about ocean fronts, even in the Portuguese oceanic region (Relvas et al., 2007). The programming implementation was based on Fortran or Matlab routines which are old or have no open-source usage. But both were used as the source of information for our execution in Python. We want to acknowledge Prof. Joaquim Luís (University of Algarve) for making the CCA [code available in Matlab](https://github.com/joa-quim/mirone/blob/master/src_figs/cayula_cornillon.m) through [Mirone software](http://joa-quim.pt/mirone/main.html) and Dr Paulo Oliveira (IPMA) for the Fortran-based code and guidance on the Python implementation. 

[CCA frontal probabilities notebook](notebooks/CayulaCornillon_frontal_prob.ipynb)


## Credits

The front implementations draw on work shared by Shihe Ren (Canny), Benjamin Galuardi (BOA), and Joaquim Luís and Paulo Oliveira (CCA)


### References

Belkin, I. M., & O'Reilly, J. E. (2009). An algorithm for oceanic front detection in chlorophyll and SST satellite imagery. *Journal of Marine Systems, 78(3)*, 319-326.

Belkin, I. M. (2021). Remote sensing of ocean fronts in marine ecology and fisheries. *Remote Sensing*, 13(5), 883.

Cayula, J. F., & Cornillon, P. (1992). Edge detection algorithm for SST images. *Journal of Atmospheric and Oceanic technology*, 9(1), 67-80.

Cayula, J. F., & Cornillon, P. (1995). Multi-image edge detection for SST images. *Journal of Atmospheric and Oceanic Technology*, 12(4), 821-829. 

Ren, S., Zhu, X., Drevillon, M., Wang, H., Zhang, Y., Zu, Z., & Li, A. (2021). Detection of SST fronts from a high-resolution model and its preliminary results in the south China sea. *Journal of Atmospheric and Oceanic Technology*, 38(2), 387-403.

Relvas, P., Barton, E. D., Dubert, J., Oliveira, P. B., Peliz, A., Da Silva, J. C. B., & Santos, A. M. P. (2007). Physical oceanography of the western Iberia ecosystem: latest views and challenges. *Progress in Oceanography*, 74(2-3), 149-173.


<!-- LICENSE -->
## License

Distributed under the MIT License. See `LICENSE.txt` for more information.

<p align="right">(<a href="#top">back to top</a>)</p>

<!-- CONTACT -->
## Contact

Luís Figueiredo - luis.figueiredo@colabatlantic.com

Nuno Loureiro - nuno.loureiro@colabatlantic.com

Caio Fonteles - caio.fonteles@colabatlantic.com

Renato Mendes - renato.mendes@colabatlantic.com

<p align="right">(<a href="#top">back to top</a>)</p>
