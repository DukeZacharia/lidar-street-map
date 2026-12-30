# lidar-street-map

Works out how a car moved from its laser scans alone, and builds a 3D map of the streets on the way. The matching (ICP) is written from scratch in NumPy.

![The map grows while the car drives](media/map.gif)

*Real data from KITTI. Small picture: the map from above. [Full video](media/map.mp4)*

![The finished map](media/map.png)

*694 m through a neighbourhood. Red is the path from the laser alone, white is the GPS. The yellow dot is the start.*

## Results

Drift is how far off the car is after every 100 m. GPS is only used for this score, never for the matching.

| Drive | Used for | Length | Method | Drift per 100 m | Worst 100 m | Turn error per 100 m | Off at the end |
|---|---|---:|---|---:|---:|---:|---:|
| 2011_09_26_0009 | building this | 333 m | scan to scan | 0.84 % | 2.32 % | 0.77° | 4.2 m |
| | | | scan to map | 0.88 % | 2.49 % | 0.35° | 3.0 m |
| 2011_09_26_0011 | test | 114 m | scan to scan | 1.12 % | 1.35 % | 0.43° | 1.2 m |
| | | | scan to map | 1.50 % | 1.73 % | 0.15° | 2.0 m |
| 2011_09_30_0027 | test | 694 m | scan to scan | 0.86 % | 1.68 % | 1.04° | 7.7 m |
| | | | scan to map | **0.48 %** | 1.16 % | 0.26° | 1.0 m |

Each test drive was run once, after the settings were fixed.

- The map always gave the better turn. It did not always give the better distance: on the 114 m drive it was worse, and I don't know why yet.
- That drive is too short to say much, because the drift is measured over 100 m. I added the 694 m drive for that reason.
- The 1.0 m at the end of the long drive is partly luck with the route. The car comes back to its start and matches against its own old map there. The drift per 100 m is the fairer number.

## How it works

1. **Clean the scan.** About 120,000 points, ten times a second. Drop our own car and what is too far away.
2. **Guess.** Assume the car keeps moving as it did before.
3. **Match (ICP).** For every point, take the nearest point of the map. Then find the small move that brings all points onto the surfaces there. Repeat until nothing moves.
4. **Add the scan to the map**, one point in every 40 cm cube.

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
| The first test said very little | The car stood still for a third of it and drove only 114 m | Added a test drive of 694 m, and kept the first result in the table | A test that means something |

To be sure the two corrections were real, I also applied them the wrong way round. Both times the drift got worse.

**Not solved yet:** on the 114 m drive the map ends about 1.5 m off in the driving direction. The practice drive doesn't show this. Other map and scan sizes hardly change anything there (0.87 to 0.89 %), so the cause must be something else.

## Limits

- Three drives, all from the same car and the same sensors.
- No real loop closure. Coming back to a known place only helps while the drift is still small.
- Moving cars stay in the map as smears.
- The GPS is not perfect. In drive 0009 it reports an accuracy of 0.2 to 0.5 m.
- About 0.65 s per scan with the map on a laptop (M1 Pro). The laser needs 0.1 s to be live.

## Run it

Python 3.12. The video also needs ffmpeg. Get the drives from the [KITTI raw data page](https://www.cvlibs.net/datasets/kitti/raw_data.php) (free login): "synced+rectified data" and "calibration", unpacked in `data/`.

```
pip install -r requirements.txt
mkdir -p out
D=data/2011_09_30/2011_09_30_drive_0027_sync
C=data/2011_09_30
python src/odometry.py $D $C map         # or scan
python src/draw_map.py $D $C results/2011_09_30_drive_0027_map.txt out/map.png
python src/make_video.py $D $C results/2011_09_30_drive_0027_map.txt out/map.mp4
```

## Data and credits

The scans are from the KITTI dataset: A. Geiger, P. Lenz, C. Stiller, R. Urtasun, *Vision meets Robotics: The KITTI Dataset*, IJRR 2013. No KITTI files are in this repo.

The pictures and videos in `media/` and the paths in `results/` are made from that data, so they have the same licence: [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), not for commercial use.

The laser correction is from [KISS-ICP](https://github.com/PRBonn/kiss-icp). Built with NumPy, SciPy and OpenCV.
