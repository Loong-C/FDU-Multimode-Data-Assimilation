"""Build the optional native library once before the frozen v2 audit spawns workers."""
from badminton.bvp_flight_native import prepare
from scripts.depth9_bvp_v2_audit import main


if __name__ == "__main__":
    prepare()
    main()
