"""Run the held-out trained-decoder depth trace through SEMWEFT's bounded launcher."""
import offline

if __name__ == "__main__":
    offline.MODULES = {"seed_trace"}
    raise SystemExit(offline.main())
