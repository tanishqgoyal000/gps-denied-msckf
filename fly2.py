#!/usr/bin/env python3
"""New version:  python3 fly2.py

Same system as fly.py (LoFTR + KLT + MAGSAC + MSCKF, only the start coordinate from GPS), but the map is matched the way
run_loftr_sat.py did it: the photo is laid flat, north up, at the map's own resolution, inside a wide search window, and
the rotation is swept when a match fails. It measures the camera angle and field of view from the map on the
first level photos (about frame 340: frame 300 is in a banked turn), so it does not depend on `calibrate`. Every comparison is saved as a picture in out_fly2/matches.
"""
from fly import main

if __name__ == "__main__":
    main(wide=True)
