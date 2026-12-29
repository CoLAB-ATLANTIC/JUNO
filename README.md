# JUNO


JUNO produces daily NetCDF maps of ocean temperature fronts and eddies in the Atlantic. Thermal fronts mark boundaries between water masses with different sea-surface temperatures (SST). The project maps them using satellite SST analyses and model forecasts. A separate workflow maps the outlines and movement of eddies from AVISO trajectory data.

+ATLANTIC CoLAB and FEUP developed this work for *JUNO – Robotic exploration of Atlantic waters*, with support from FLAD.


<div id="top"></div>

## Front Detection Algorithms
<div id="top"></div>

<!-- PROJECT SHIELDS -->
[![MIT License][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]
[![Website][website-shield]][website-url]

<!-- MARKDOWN LINKS & IMAGES -->
<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->

<!-- LICENSE: replace with your license url -->
[license-shield]: https://img.shields.io/github/license/othneildrew/Best-README-Template.svg?style=for-the-badge
[license-url]: https://github.com/CoLAB-ATLANTIC/Template/blob/master/LICENSE.txt

<!-- LINKEDIN -->
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://www.linkedin.com/company/colabatlantic/

<!-- Website: Replace with projects website (if any) or leave +ATL website -->
[website-shield]: https://img.shields.io/badge/-Website-black.svg?style=for-the-badge
[website-url]: https://colabatlantic.com/

**Summary:** This project, made in partnership with +ATLANTIC CoLAB associate FEUP is a part of the JUNO project and it aims to provide different algorithms implemented in Python for the detection of oceanic fronts and the calculation of Frontal Probabilities on SST (Sea Surface Temperature) images at a given geographical location for a given period. This repository was supported by "JUNO - Robotic exploration of Atlantic waters" project from the *Fundação Luso-Americana para o Desenvolvimento* ([FLAD](https://www.flad.pt/en/))

![Image of Project](/images/two_logos.png)

<!-- TABLE OF CONTENTS
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details> -->

## About the Project

The landscape of scientific and technological endeavours will change significantly because of the amplification power of networking. Geographic distance is no longer a significant barrier; open-source and open science are "force multipliers". Inspired by open-source principles, the +ATLANTIC team worked on the search, revision and implementation of the main algorithms developed to detect and follow oceanic fronts in the last months. Some were hidden behind several years of dust, and others are uncovered in the open-source world. The search process also included in-person and remote meetings with several researchers who collaborated gently with us to put our idea into practice. After concluding the search, the three main and most used algorithms to detect thermal fronts in the ocean were aggregated, simplified, and adapted partly to a single programming language, Python. The three algorithms chosen were: Canny, BOA and Cayula-Cornillon. They were all applied to historical data (frontal probability maps) and near-real-time both from models and satellite sea surface temperature products. 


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
