# GearDesk

GearDesk is a local image workbench for inspecting transmission parts and the fixtures that hold them. It retains original source files and binds measurements and output images to original pixel coordinates. The browser shows the evidence alongside the readings.

## Start

Run `docker compose up --build -d --wait` and open [the workbench](http://127.0.0.1:19937/). Use `docker compose stop` when finished. `GEARDESK_PORT` changes the loopback port and `GEARDESK_VOLUME` changes the persistent volume. A local image build can use `GEARDESK_PIP_INDEX` to select a reachable PyPI mirror. A Python 3.11 virtual environment with the pinned requirements can run `./start.sh`; the script accepts `GEARDESK_PYTHON`, `GEARDESK_DATA`, and `PORT`.

## Open an inspection

Choose an original in the left panel or import an image. Select a tool in the corresponding group. Gear centers, search radii, scale marks and the section guide use original coordinates. To place those marks visually, choose an action below the picture. Drag with **Draw crop** to select an inspection box, then choose **Run measurement**. **Original coordinates** also accepts exact parameters and saves the setup per original. Display tone and orientation only affect the view.

Click the original to probe source pixels. On tools that report source evidence, the point read includes the measurement's original coordinates or explains where evidence is unavailable. Use the table and profile alongside the overlay. Save a reading with a title and optional note, then adopt it when it is the reading you wish to retain for that tool. Reopen it from **Saved readings**. Saved measurements export CSV, PNG and an evidence ZIP with optional original bytes. **Shop dossier** selects multiple originals and their readings for a ZIP. It can also verify downloaded evidence against its included file index. The original docket is available as PDF. Choose **Compare** beside Saved readings for a summary comparison within the current tool.

## Inspection tools

| Area | Readings |
| --- | --- |
| Wheel geometry | Outside contour, bore fit, keyseat openings, rim roundness, radial runout, circular pitch, tooth thickness, flank direction, root curve, tip loss and raised edges |
| Drive fit | Gear pair fit, clearance on a sector or cycle, matched side silhouettes, shaft alignment, fastener seats, bolt circle, bearing seat and travel between two stops |
| Surface evidence | Compound contact area, flank loading, supported contact spans, pitting, root-band crack indications, directional scoring, corrosion cues, texture and oil residue |
| Chain and belt | Chain elongation, roller diameters, chainline, timing pitch, timing crest height, backing straightness, working face width, side deflection, guide grooves and fixture seating steps |
| Capture checks | Optical caliper, face squareness, corrected spans, section intensity, bevel, visibility, unwrapped circular band, radial gauge window, photographic comparison and fixture movement |

## Bundled originals

Every bundled input is simulated. The PNGs were rendered from deterministic geometry, measured image marks and seeded texture. Rebuild them using the pinned dependencies and `python scripts/make_samples.py --output <directory>`.

- **G12** shows a 24-tooth driver and 18-tooth mate, an elliptical bore, an uneven tooth crest and surface marks. Use **Circular pitch** first. **Radial runout** has a separate tooth-tip population setting.
- **G13** is the repeat photograph of the same fixture after a second stop. Use **Travel between stops** for a local angular estimate and **Repeat comparison** for pixel evidence.
- **C07** contains a blue compound impression with an unavailable band through it. Open **Contact impression**, then **Compound mask**, or use **Flank edge loading** to inspect outer lanes.
- **H05** has eight dowel and fastener openings and a bearing seat. Use **Bolt pattern** or **Fastener & dowel holes**.
- **R04** has eleven visible rollers and one covered roller. **Chain elongation** flags the enlarged interval as a gap.
- **T09** shows a timing belt with a low crest and a backing departure. Use **Timing belt pitch**, **Timing tooth wear** or **Belt backing**.
- **F02** shows a groove with varying width. **Guide groove width** is ready at its initial marks. For **Fixture seating step**, set section A and B to (116, 412) and (990, 412).
- **F03** shows the fixture under load, with a rigid camera shift and local movement of a seating pad. Its preset names F02 as the repeat photograph.
- **RB-17** has a tilted ruler with perspective spacing, oilcloth covering short divisions and scratches crowded beside true ticks. Open **Optical caliper**; its zero line is preset so the numbered marks, inferred slots and both scale proposals appear immediately.

## Inputs, scale and interpretation

Import single-frame PNG, JPEG, TIFF or WebP up to 32 MiB, 8192 pixels on either side and 12 million pixels total. EXIF orientation is applied to the analysis image. Original bytes and their SHA-256 are retained. Analysis uses 8-bit RGBA, and a transparent interpolation footprint leaves no measurement. The largest connected-region tools use crops up to 2.2 million pixels, and the two-image difference view accepts up to 1.8 million jointly mapped pixels. Dossier ZIPs accept up to eight originals and 22 readings. Package verification accepts up to 48 MiB of compressed evidence.

Set a known distance before interpreting the millimeter readouts. Optical readings depend on contrast, exposure, marking accuracy and fixture pose. Geometry estimates assume the workpiece orientation described by each tool. Visual color cues, apparent tilt and projected clearances support inspection decisions and require physical confirmation. Source coordinates are image indices with origin at the top left. Rectangular crop dimensions cover whole pixels; the right and bottom bounds are exclusive.

**Engraved ruler numbering.** In **Optical caliper**, choose **Point zero line** and click the zero tick, set **Millimetres per small division** and the **Long mark every N divisions** count (default 5). The detector follows Scale A→B (or an optional direction point), refines a small angle error, numbers every visible true tick by whole division and checks the sequence forwards and backwards. A scratch next to a tick stays unnumbered; covered divisions between visible ticks are reported as inferred and drawn dashed rather than as photographed lines. Compare the **full-ruler scale** from the two farthest reliable marks with the **local scale** fitted to the true marks near the workpiece, then adopt either one (or keep the manual two-point ruler). Adoption is stored in the shared setup. In **Cross-section intensity**, pixel sampling and brightness are unchanged; the adopted ratio only converts distance. A local adoption fills **Distance mm** solely inside the projected span of its supporting true marks and leaves it blank beyond them, while **Distance px** is always retained; a full-ruler adoption converts the whole line.
