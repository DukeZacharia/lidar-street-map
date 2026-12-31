# lidar-street-map

Works out how a car moved from its laser scans alone, and builds a 3D map of the streets on the way. When it comes back to a place it knows, it corrects the whole path. The matching (ICP) and the loop closure are written from scratch, in Python and C++.

![The map grows while the car drives](media/map.gif)

*Real data from KITTI. Small picture: the map from above. [Full video](media/map.mp4)*

![The finished map](media/map.png)

*694 m through a neighbourhood. Red is the path from the laser alone, white is the GPS. The yellow dot is the start.*

## Results

Drift is how far off the car is after every 100 m. GPS is only used for this score, never for the matching.

| Drive | Used for | Length | Method | Drift per 100 m | Worst 100 m | Turn error per 100 m | Off at the end |
|---|---|---:|---|---:|---:|---:|---:|
| 2011_09_26_0009 | building this | 333 m | scan to scan | 0.84 % | 2.32 % | 0.77° | 4.2 m |
| | | | scan to map | 0.88 % | 2.50 % | 0.35° | 3.1 m |
| 2011_09_26_0011 | test | 114 m | scan to scan | 1.09 % | 1.28 % | 0.43° | 1.2 m |
| | | | scan to map | 1.48 % | 1.62 % | 0.18° | 1.8 m |
| 2011_09_30_0027 | test | 694 m | scan to scan | 0.86 % | 1.68 % | 1.04° | 7.7 m |
| | | | scan to map | **0.49 %** | 1.21 % | 0.26° | 1.1 m |
| 2011_09_30_0020 | test | 1234 m | scan to scan | 0.55 % | 2.15 % | 0.51° | 12.6 m |
| | | | scan to map | **0.50 %** | 1.69 % | 0.14° | 3.0 m |
| 2011_10_03_0042, motorway | test | 2587 m | scan to scan | 1.34 % | 5.88 % | 0.49° | 80.6 m |
| | | | scan to map | **0.94 %** | 1.42 % | 0.12° | 20.4 m |

The settings were fixed before each test drive was run. After the first two tests I corrected a mistake at the start of the drives (see below) and ran those two again. The first scores with the map were 1.50 % for drive 0011 and 0.48 % for drive 0027. The last two tests were run once.

- The map always gave the better turn. It did not always give the better distance: on the 114 m drive it was worse, and I don't know why yet.
- That drive is too short to say much, because the drift is measured over 100 m. I added the 694 m drive for that reason.
- The 1.1 m at the end of the 694 m drive is partly luck with the route. The car comes back to its start and matches against its own old map there. The drift per 100 m is the fairer number.

### On a motorway

![The motorway from above](media/motorway.png)

*2.6 km at up to 95 km/h. Red is our path, white is the GPS.*

I expected this one to be hard: high speed, and few walls and houses to match against.

- It never lost its way, but the drift is about twice as high as in the city.
- The map matters most here. Without it, single steps were up to 2.6 m wrong.
- The length is only 0.17 % too long. Most of the error is sideways.
- About half of the drift looks like a fixed angle of 0.5° between laser and GPS. An angle worked out on one half of the drive brings the other half from 0.95 to 0.47 %, and the other way round from 0.91 to 0.39 %. It needs the GPS, so it is not used in the table. I can't say yet if it comes from the sensors or from the matching.

### With loop closure

![Before and after loop closure](media/loop.png)

*The 694 m drive with plain scan matching. Red is our path, white is the GPS.*

| Drive | Used for | Path from | Loops | Off at the end | On average |
|---|---|---|---:|---:|---:|
| 2011_09_30_0027 | building this | scan to scan | 5 | 7.7 to **0.2 m** | 3.7 to 1.1 m |
| | | scan to map | 5 | 1.1 to 0.1 m | 0.7 to 0.6 m |
| 2011_09_30_0020 | test | scan to scan | 153 | 12.6 to **5.0 m** | 5.2 to 2.6 m |
| | | scan to map | 153 | 3.0 to 3.0 m | 2.0 to 2.0 m |

- It repairs the shape of the whole path. The drift per 100 m stays about the same, because that only looks at short stretches.
- On the motorway it found no loops, although the road crosses itself near the end. That is right, the car never drives along the same road twice.
- With the map it adds little here. While the drift is small, the map finds the old street by itself.

**The GPS is off at the start of drive 0020.** In the first 12 scans its positions move 13.1 m, but its own speed says 14.3 m and the laser 14.4 m. All paths are lined up at the first scan, so this error stays in every number above. I noticed it after the test. Scored from scan 30 on, the same paths are 9.8 m off at the end with plain matching, 1.9 m with loop closure and 0.8 m with the map.

## How it works

1. **Clean the scan.** About 120,000 points, ten times a second. Drop our own car and what is too far away.
2. **Guess.** Assume the car keeps moving as it did before.
3. **Match (ICP).** For every point, take the nearest point of the map. Then find the small move that brings all points onto the surfaces there. Repeat until nothing moves.
4. **Add the scan to the map**, one point in every 40 cm cube.
5. **Loop closure**, after the drive:
   - *Recognise:* a small round picture of every place, with the highest point in each direction. Similar pictures may be the same place. This does not use the position, which may be wrong by then.
   - *Check:* match the scan to the old place. At least 85 % of the points must fit. While building this, right places had 90 % or more and the best wrong one 73 %.
   - *Spread:* share the correction over the whole path, so that every step and every loop fits as well as possible (a pose graph).

The core of step 3 measures the distance to the surface and not to the point, because the laser never hits the same spot twice:

```python
A = np.hstack([np.cross(p, n), n])    # what a small turn and a small shift do to each distance
b = ((q - p) * n).sum(axis=1)         # how far each point is from its surface
x = np.linalg.lstsq(A, b, rcond=None)[0]
```

## What went wrong, and how it was solved

| Problem | Cause | Solution | Result |
|---|---|---|---|
| The map made things worse: 1.22 % drift, against 1.02 % without it | Two errors in the scans, see the next two rows | Tested one idea at a time on the practice drive | 0.88 % with the map |
| Scans were slightly bent | The car moves while the laser spins | Move every point to where it was at half time, using the speed from the scan before | A small gain: 1.22 to 1.15 % |
| The car slowly sank, 3.1 m too low at the end | The laser points about 0.2° too low. That is 18 cm at 50 m, and it adds up | Turn every beam up by 0.205°, the value used in KISS-ICP, which credits IMLS-SLAM | Height error 0.5 m, drift 1.15 to 0.88 % |
| Positions after scan 177 would be compared with the wrong GPS point | 4 scans are missing in drive 0009, while the GPS goes on | Pair scans and GPS by their number, and move the first guess further ahead after a gap | The score is right |
| The path was 0.5 m too long after only 15 scans of drive 0011 | The recording starts at 41 km/h, but the code assumed the car stood still, so the first scan stayed bent | Work out the speed from the first two scans, then begin | 0.1 m. The drift hardly changed, 1.50 to 1.48 % |
| Plain matching ended 7.7 m off after 694 m | Small errors add up, and nothing corrects them | Loop closure | 0.2 m |
| The first test said very little | The car stood still for a third of it and drove only 114 m | Added a test drive of 694 m, and kept the first result in the table | A test that means something |

To be sure the two corrections were real, I also applied them the wrong way round. Both times the drift got worse.

**Not solved yet:** the drift on the 114 m drive. The start explains only part of the extra distance. On this drive the GPS positions and its own speed differ by 0.6 m, so a part may be the GPS, but I can't prove it.

## Limits

- Five drives, all from the same car and the same sensors.
- Loop closure runs after the drive, not during it. It was tested on two new drives, and only one of them has loops.
- Moving cars stay in the map as smears.
- The GPS is not perfect. In drive 0009 it reports an accuracy of 0.2 to 0.5 m.

## Run it

Python 3.12. The video also needs ffmpeg. Get the drives from the [KITTI raw data page](https://www.cvlibs.net/datasets/kitti/raw_data.php) (free login): "synced+rectified data" and "calibration", unpacked in `data/`.

```
pip install -r requirements.txt
./build.sh          # the C++ part, needs a C++ compiler. Without it, Python does the same work
mkdir -p out
D=data/2011_09_30/2011_09_30_drive_0027_sync
C=data/2011_09_30
python src/odometry.py $D $C map         # or scan
python src/loops.py $D $C results/2011_09_30_drive_0027_map.txt      # loop closure, about 2 minutes
python src/draw_map.py $D $C results/2011_09_30_drive_0027_map.txt out/map.png
python src/make_video.py $D $C results/2011_09_30_drive_0027_map.txt out/map.mp4
```

## Data and credits

The scans are from the KITTI dataset: A. Geiger, P. Lenz, C. Stiller, R. Urtasun, *Vision meets Robotics: The KITTI Dataset*, IJRR 2013. No KITTI files are in this repo.

The pictures and videos in `media/` and the paths in `results/` are made from that data, so they have the same licence: [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), not for commercial use.

The laser correction is from [KISS-ICP](https://github.com/PRBonn/kiss-icp). Built with NumPy, SciPy, OpenCV and pybind11.
