# Data credits

Sources, terms and credits for the FlameLength data bundle listed in [data-manifest.csv](data-manifest.csv). The terms
are summarized from each source's published pages and are not legal advice. Terms that haven't been checked at the source
are marked, and listed under [Verification](#verification).

## Bundle contents

| File | Contents | Sources |
|---|---|---|
| `fire-engine/inputs/<fire>.npz` | Model inputs for one fire: fuel codes, slope, wind factor, canopy, hourly wind, moisture and temperature, the start cell, and a mask for each mapped perimeter | LANDFIRE, Cropland Data Layer, HRRR, gridMET, NIFC and NASA perimeters, and a start record |
| `fire-engine/inputs/<fire>.dry.npz` | Fuel codes and wind factor with dry fields burnable | LANDFIRE, Cropland Data Layer |
| `fire-engine/inputs/<fire>.road.npy` | Distance from each cell to the nearest road | OpenStreetMap |

The 65 files cover the 19 benchmark fires and the 4 exam fires. Every layer has been cropped to the fire's window,
resampled to its 30 m grid and modified. **None of it is the original data of the agency named.**

The bundle is archived on Zenodo in two records, one for each license: the `.npz` and `.dry.npz` files in one, and the
`.road.npy` files, under the ODbL, in the other. `flamelength fetch` downloads both.

## Summary

| Source | Used for | Terms | Credit |
|---|---|---|---|
| [LANDFIRE](#landfire) | Fuels, canopy, elevation | Public domain | Requested |
| [USDA Cropland Data Layer](#usda-cropland-data-layer) | Crops and orchards | Public domain | Requested |
| [NOAA HRRR](#noaa-hrrr) | Wind, temperature, humidity | NOAA open data | Requested |
| [NOAA GOES](#noaa-goes) | Checking start and perimeter times | NOAA open data (not checked) | Requested |
| [gridMET](#gridmet) | 100-hour dead fuel moisture | CC0 | Customary |
| [NIFC](#national-interagency-fire-center) | Perimeters, some start records | No license named | Yes |
| [NASA FEDS](#nasa-feds) | Perimeters | No license named | Yes |
| [FPA fire-occurrence database](#fpa-fire-occurrence-database) | Some start records | No license named, free to use | Requested |
| [CAL FIRE incident list](#cal-fire-incident-list) | Some start records | Not checked | Yes |
| [OpenStreetMap](#openstreetmap) | Roads | ODbL 1.0 | **Required** |

## Sources

### LANDFIRE

U.S. Department of the Interior and U.S. Department of Agriculture.

- **Used for:** fuel models, canopy cover, height, base height and bulk density, and elevation, at 30 m.
- **Terms:** public domain. "LANDFIRE data are public domain data with no use restrictions, though if modifications or
  derivatives of the product(s) are created, then please add some descriptive modifier to the data set to avoid
  confusion." This is quoted from a third-party catalog and hasn't been checked on LANDFIRE's own page.
- **Credit:** requested, not required.
- **Modifications:** row crops are made unburnable and orchards are marked, using the Cropland Data Layer. Slope is
  computed from the elevation grid, and a wind factor from the fuel and canopy layers.

### USDA Cropland Data Layer

- **Used for:** crops and orchards, from the last summer before each fire.
- **Terms:** "provided to the public as is and is considered public domain and free to redistribute."
- **Credit:** requested. "United States Department of Agriculture (USDA) National Agricultural Statistics Service (NASS),
  [date], Cropland Data Layer: USDA NASS, USDA NASS Marketing and Information Services Office, Washington, D.C."

### NOAA HRRR

- **Used for:** hourly 10 m wind, and 2 m temperature and humidity.
- **Terms:** "NOAA data disseminated through NODD are open to the public and can be used as desired." "NOAA requests
  attribution for the use or dissemination of unaltered NOAA data. However, it is not permissible to state or imply
  endorsement by or affiliation with NOAA. If you modify NOAA data, you may not state or imply that it is original,
  unaltered NOAA data."
- **Credit:** requested: NOAA.
- **Modifications:** the fields are cropped, regridded to 300 m and rotated to each fire's grid, and the 1-hour and
  10-hour moistures are computed from them. They are not original NOAA data, and NOAA doesn't endorse this work.

### NOAA GOES

- **Used for:** GOES-16, 17 and 18 fire detections, to check start and perimeter times. The bundle contains no GOES data.
- **Terms:** believed to be the same NOAA open data terms as HRRR. The GOES pages haven't been checked.
- **Credit:** requested: NOAA.

### gridMET

- **Used for:** 100-hour dead fuel moisture.
- **Terms:** CC0. "To the extent possible under law, John Abatzoglou has waived all copyright and related or neighboring
  rights to gridMET."
- **Credit:** customary: Abatzoglou (2013), Int. J. Climatol. 33: 121 to 131.

### National Interagency Fire Center

GeoMAC historic perimeters (2017 to 2019), Operational Data Archive (2022 to 2025) and WFIGS incident points.

- **Used for:** mapped perimeters, converted to masks on each fire's grid, and some start points and times.
- **Terms:** **no license is named.** The 2025 archive carries only a liability disclaimer: "The National Interagency Fire
  Center shall not be held liable for improper or incorrect use of the data", with no warranty "as to the accuracy,
  reliability, or completeness of these data". See [Perimeter licensing](#perimeter-licensing).
- **Credit:** "National Interagency Fire Center".

### NASA FEDS

Fire-event perimeters from VIIRS (2018 to 2021).

- **Used for:** mapped perimeters, converted to masks on each fire's grid.
- **Terms:** **no license is named** on the pages checked. The product's metadata describes it as experimental and says
  its perimeters are not the operational kind. See [Perimeter licensing](#perimeter-licensing).
- **Credit:** Chen et al. (2022), Scientific Data 9, 249, doi:10.1038/s41597-022-01343-0; NASA Earth Information System,
  Wildfire Tracking Lab.

### FPA fire-occurrence database

7th edition, US Forest Service.

- **Used for:** some start points and times.
- **Terms:** "can be used without additional permissions or fees". No license is named.
- **Credit:** requested: Short (2026), FPA_FOD_20260615, doi:10.2737/RDS-2013-0009.7.

### CAL FIRE incident list

- **Used for:** some start points and times, as facts. Nothing else is taken from it.
- **Terms:** not checked.
- **Credit:** CAL FIRE.

### OpenStreetMap

- **Used for:** roads and tracks, converted to a distance grid.
- **Terms:** [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The `<fire>.road.npy`
  files are a derived database and are available under the ODbL only. They are kept in separate files so that the ODbL
  doesn't apply to the rest of the bundle.
- **Credit:** **required:** "© OpenStreetMap contributors", <https://www.openstreetmap.org/copyright>, with a statement
  that the data is available under the Open Database License.
- **Modifications:** the roads and tracks in each fire's window were fetched through the Overpass API in November 2026 and
  drawn onto the fire's 30 m grid. Each cell holds its distance in meters to the nearest road cell.

## Perimeter licensing

Every scored perimeter comes from NIFC or NASA, and neither names a license in writing. The masks derived from them are
published on the understanding that NIFC's perimeters are a federal agency's open data release, and that NASA's fall under
its open data policy. There is no written grant to cite for either, and NIFC's archive also holds records made by state
and local agencies. If you need a written license, contact the agency.

[data-manifest.csv](data-manifest.csv) lists which source each fire's perimeters come from.

## Not included

- **CAL FIRE damage inspection points (DINS).** CAL FIRE's page has a liability disclaimer and asks users to contact them
  about terms of use, while a federal catalog lists the same data as CC BY. Until CAL FIRE confirms the terms, the bundle
  leaves out the points and the town model inputs built from them.
- **CAL FIRE perimeters (FRAP).** The page has a disclaimer and no license, and listings of it disagree. These perimeters
  weren't used for fitting.
- **Building outlines.** The town model uses Microsoft's Global ML Building Footprints, licensed under
  CDLA-Permissive-2.0. They are left out along with the other town inputs.
- **Sealed fires.** These are reserved for a future blind test.
- **ELMFIRE.** The bundle has no ELMFIRE code, binaries, input files or output grids, and this project publishes only
  scores computed from its runs. ELMFIRE is CloudFire's, under the AGPL v3 with the Commons Clause. Cite Lautenberger
  (2013), *Fire Safety Journal* 62, 289 to 298.

## Verification

Terms were read at the source on these dates in 2026, except as noted below:

| Date | Sources |
|---|---|
| 4 to 10 November | NIFC layers other than the 2025 archive |
| 13 November | FPA fire-occurrence database |
| 14 November | Cropland Data Layer, HRRR, gridMET, NIFC's 2025 archive, the FEDS collection record, the ODbL, and the third-party quotation of LANDFIRE's terms |

Not checked at the source:

- LANDFIRE's own terms page
- NASA's data policy, and any license for FEDS
- NOAA's GOES pages. The wording on the HRRR page is NOAA's standard text for the program
- CAL FIRE's terms for its incident list
