"""Run the seed extension with the repository's bounded offline module launcher."""
import offline

if __name__ == "__main__":
    offline.MODULES = {"seed_experiment", "qualify"}
    raise SystemExit(offline.main())
